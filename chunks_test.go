package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func makeTestAudio(t testing.TB, dir string, seconds float64) string {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	path := filepath.Join(dir, "audio.wav")
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", fmt.Sprintf("sine=frequency=440:duration=%g:sample_rate=16000", seconds),
		"-ar", "16000", "-ac", "1", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	return path
}

// wavPCM validates a standard 44-byte-header WAV and returns its PCM data.
func wavPCM(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) < 44 || string(raw[0:4]) != "RIFF" || string(raw[8:12]) != "WAVE" ||
		string(raw[12:16]) != "fmt " || string(raw[36:40]) != "data" {
		t.Fatalf("%s is not a standard PCM WAV", path)
	}
	if binary.LittleEndian.Uint16(raw[20:22]) != 1 || binary.LittleEndian.Uint16(raw[22:24]) != 1 {
		t.Fatalf("%s: want PCM mono, got format=%d channels=%d", path,
			binary.LittleEndian.Uint16(raw[20:22]), binary.LittleEndian.Uint16(raw[22:24]))
	}
	if binary.LittleEndian.Uint32(raw[24:28]) != 16000 || binary.LittleEndian.Uint16(raw[34:36]) != 16 {
		t.Fatalf("%s: want 16000Hz 16-bit, got rate=%d bits=%d", path,
			binary.LittleEndian.Uint32(raw[24:28]), binary.LittleEndian.Uint16(raw[34:36]))
	}
	dataSize := int(binary.LittleEndian.Uint32(raw[40:44]))
	if dataSize != len(raw)-44 {
		t.Fatalf("%s: data size %d, file has %d", path, dataSize, len(raw)-44)
	}
	if int(binary.LittleEndian.Uint32(raw[4:8])) != len(raw)-8 {
		t.Fatalf("%s: RIFF size mismatch", path)
	}
	return raw[44:]
}

// decodeRef decodes the whole file to raw 16k mono s16le for comparison.
func decodeRef(t *testing.T, path string) []byte {
	t.Helper()
	out, err := exec.Command("ffmpeg", "-v", "error", "-i", path,
		"-f", "s16le", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", "-").Output()
	if err != nil {
		t.Fatalf("ffmpeg decode %s: %v", path, err)
	}
	return out
}

// chunkContent validates the WAV, checks its leading silent pad, and returns
// the chunk's PCM audio without the pad.
func chunkContent(t *testing.T, path string) []byte {
	t.Helper()
	data := wavPCM(t, path)
	if len(data) < chunkPadBytes {
		t.Fatalf("%s: data too short for %d pad bytes", path, chunkPadBytes)
	}
	if !bytes.Equal(data[:chunkPadBytes], make([]byte, chunkPadBytes)) {
		t.Fatalf("%s: leading pad is not silence", path)
	}
	return data[chunkPadBytes:]
}

func probeChunkDuration(t *testing.T, path string) float64 {
	t.Helper()
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not in PATH")
	}
	out, err := exec.Command("ffprobe", "-v", "error",
		"-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path).Output()
	if err != nil {
		t.Fatalf("ffprobe %s: %v", path, err)
	}
	d, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	if err != nil {
		t.Fatalf("parse duration %q: %v", out, err)
	}
	return d
}

func TestSplitChunksSampleAccurateSpans(t *testing.T) {
	cases := []struct {
		duration float64
		want     []chunkSpan
	}{
		{5, []chunkSpan{{0, 5}}},
		{15, []chunkSpan{{0, 15}}},
		{15.2, []chunkSpan{{0, 15.2}}},
		{16.5, []chunkSpan{{0, 15}, {13, 16.5}}},
		{28, []chunkSpan{{0, 15}, {13, 28}}},
		{32, []chunkSpan{{0, 15}, {13, 28}, {26, 32}}},
		{60, []chunkSpan{{0, 15}, {13, 28}, {26, 41}, {39, 54}, {52, 60}}},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("%gs", c.duration), func(t *testing.T) {
			file := makeTestAudio(t, t.TempDir(), c.duration)
			ref := decodeRef(t, file)
			chunks, err := splitChunks(context.Background(), file, t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			if len(chunks) != len(c.want) {
				t.Fatalf("got %d chunks %+v, want %d", len(chunks), chunks, len(c.want))
			}
			for i, c2 := range chunks {
				if math.Abs(c2.start-c.want[i].start) > 1e-6 || math.Abs(c2.end-c.want[i].end) > 1e-6 {
					t.Errorf("chunk %d span = %v-%v, want %v-%v", i, c2.start, c2.end, c.want[i].start, c.want[i].end)
				}
				pcm := chunkContent(t, c2.path)
				wantLen := int(math.Round((c2.end - c2.start) * 32000))
				if len(pcm) != wantLen {
					t.Fatalf("chunk %d has %d PCM bytes, want %d", i, len(pcm), wantLen)
				}
				off := int(math.Round(c2.start * 32000))
				end := off + len(pcm)
				if off < 0 || end > len(ref) {
					t.Fatalf("chunk %d range %d-%d outside decoded audio (%d bytes)", i, off, end, len(ref))
				}
				if !bytes.Equal(pcm, ref[off:end]) {
					t.Errorf("chunk %d PCM differs from decoded audio at offset %d", i, off)
				}
				if i == 0 {
					if got := probeChunkDuration(t, c2.path); math.Abs(got-(c2.end-c2.start+chunkPadSeconds)) > 0.01 {
						t.Errorf("ffprobe duration = %.3f, want %.3f", got, c2.end-c2.start+chunkPadSeconds)
					}
				}
			}
		})
	}
}

func TestSplitChunksSnapsToQuietGap(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	// 12.85s tone, 0.3s silence, 20s tone: the planned 13s cut lands just
	// inside the 12.85-13.15s pause, so a quiet frame in the lookback window
	// should pull the next chunk start into the pause.
	file := filepath.Join(t.TempDir(), "gap.wav")
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=12.85:sample_rate=16000",
		"-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.3",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=20:sample_rate=16000",
		"-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1",
		"-ar", "16000", "-ac", "1", file)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	ref := decodeRef(t, file)
	chunks, err := splitChunks(context.Background(), file, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 3 {
		t.Fatalf("got %d chunks %+v, want 3", len(chunks), chunks)
	}
	if chunks[1].start >= 13.0 || chunks[1].start < 12.7 {
		t.Errorf("second chunk start = %.3f, want snapped before 13s into the pause", chunks[1].start)
	}
	for i, c := range chunks {
		if c.end-c.start > chunkDuration+1e-9 {
			t.Errorf("chunk %d longer than %v: %v", i, chunkDuration, c.end-c.start)
		}
		pcm := chunkContent(t, c.path)
		off := int(math.Round(c.start * 32000))
		if !bytes.Equal(pcm, ref[off:off+len(pcm)]) {
			t.Errorf("chunk %d PCM differs from source at offset %d", i, off)
		}
	}
}

func BenchmarkSplitChunks(b *testing.B) {
	file := makeTestAudio(b, b.TempDir(), 300)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := splitChunks(context.Background(), file, b.TempDir()); err != nil {
			b.Fatal(err)
		}
	}
}

func TestSplitChunksMixedAudioMatchesSource(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	file := filepath.Join(t.TempDir(), "mixed.wav")
	// 12s tone, 1.2s silence, 11s tone, 0.3s silence, 9s tone, 4s silence, 15s tone
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=12:sample_rate=16000",
		"-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=1.2",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=11:sample_rate=16000",
		"-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.3",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=9:sample_rate=16000",
		"-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=4",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=15:sample_rate=16000",
		"-filter_complex", "[0:a][1:a][2:a][3:a][4:a][5:a][6:a]concat=n=7:v=0:a=1",
		"-ar", "16000", "-ac", "1", file)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	ref := decodeRef(t, file)
	chunks, err := splitChunks(context.Background(), file, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 4 {
		t.Fatalf("got only %d chunks for %ds audio", len(chunks), len(ref)/32000)
	}
	dur := float64(len(ref)) / 32000
	if chunks[0].start != 0 || math.Abs(chunks[len(chunks)-1].end-dur) > 0.01 {
		t.Errorf("chunks do not cover audio: first %v, last end %v, dur %v", chunks[0].start, chunks[len(chunks)-1].end, dur)
	}
	for i, c := range chunks {
		length := c.end - c.start
		if length <= 0 || length > chunkDuration+0.5+1e-6 {
			t.Errorf("chunk %d bad length %v", i, length)
		}
		if i > 0 {
			prev := chunks[i-1]
			if overlap := prev.end - c.start; overlap < chunkOverlap-1e-6 {
				t.Errorf("chunk %d overlap with prev = %v, want >= %v", i, overlap, chunkOverlap)
			}
		}
		pcm := chunkContent(t, c.path)
		off := int(math.Round(c.start * 32000))
		if !bytes.Equal(pcm, ref[off:off+len(pcm)]) {
			t.Errorf("chunk %d PCM differs from source at offset %d", i, off)
		}
	}
}

func TestQuietestStart(t *testing.T) {
	const planned = 24000 // 0.75s into the buffer; window starts at 8000
	tone := make([]byte, 32000)
	for i := 0; i < len(tone); i += 2 {
		binary.LittleEndian.PutUint16(tone[i:], 1000)
	}
	if got := quietestStart(tone, planned); got != planned {
		t.Errorf("constant tone: quietestStart = %d, want planned %d", got, planned)
	}
	silent := make([]byte, 32000)
	if got := quietestStart(silent, planned); got != planned {
		t.Errorf("all-silent window: quietestStart = %d, want planned %d", got, planned)
	}
	dip := append([]byte(nil), tone...)
	const dipPos = 8000 + 10*energyFrameBytes // a 20ms frame inside the window
	for i := dipPos; i < dipPos+energyFrameBytes; i += 2 {
		binary.LittleEndian.PutUint16(dip[i:], 0)
	}
	if got := quietestStart(dip, planned); got != dipPos {
		t.Errorf("with 20ms dip at %d: quietestStart = %d", dipPos, got)
	}
	// planned smaller than the lookback window clamps to 0.
	if got := quietestStart(tone, 8000); got != 8000 {
		t.Errorf("clamped window: quietestStart = %d, want 8000", got)
	}
}

func TestSplitChunksCanceledContextFails(t *testing.T) {
	file := makeTestAudio(t, t.TempDir(), 5)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := splitChunks(ctx, file, t.TempDir()); err == nil {
		t.Error("canceled context must fail to split")
	}
}

func TestSplitChunksInvalidFileFails(t *testing.T) {
	bad := filepath.Join(t.TempDir(), "bad.wav")
	if err := os.WriteFile(bad, []byte("not audio"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := splitChunks(context.Background(), bad, t.TempDir()); err == nil {
		t.Error("invalid audio must fail to split")
	}
}
