package main

import (
	"context"
	"math"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestPlanChunks(t *testing.T) {
	cases := []struct {
		name     string
		duration float64
		want     []chunkSpan
	}{
		{"empty", 0, nil},
		{"short audio is one chunk", 10, []chunkSpan{{0, 10}}},
		{"exactly one chunk", 15, []chunkSpan{{0, 15}}},
		{"overlapping pair", 16.5, []chunkSpan{{0, 15}, {13, 16.5}}},
		{"32s yields three overlapping chunks", 32, []chunkSpan{{0, 15}, {13, 28}, {26, 32}}},
	}
	for _, c := range cases {
		got := planChunks(c.duration)
		if len(got) != len(c.want) {
			t.Errorf("%s: planChunks = %v, want %v", c.name, got, c.want)
			continue
		}
		for i := range got {
			if math.Abs(got[i].start-c.want[i].start) > 1e-9 || math.Abs(got[i].end-c.want[i].end) > 1e-9 {
				t.Errorf("%s: planChunks = %v, want %v", c.name, got, c.want)
				break
			}
		}
	}
}

func TestPlanChunksInvariants(t *testing.T) {
	for dur := 0.5; dur <= 120; dur += 0.7 {
		spans := planChunks(dur)
		if len(spans) == 0 {
			t.Fatalf("dur=%v: no chunks", dur)
		}
		if spans[0].start != 0 {
			t.Fatalf("dur=%v: first chunk starts at %v", dur, spans[0].start)
		}
		if math.Abs(spans[len(spans)-1].end-dur) > 1e-9 {
			t.Fatalf("dur=%v: last chunk ends at %v", dur, spans[len(spans)-1].end)
		}
		for i, s := range spans {
			if s.end-s.start > chunkDuration+1e-9 {
				t.Fatalf("dur=%v: chunk %d is %v long, exceeds %v", dur, i, s.end-s.start, chunkDuration)
			}
			if s.end <= s.start {
				t.Fatalf("dur=%v: chunk %d empty (%v-%v)", dur, i, s.start, s.end)
			}
			if i > 0 {
				prev := spans[i-1]
				if s.start > prev.end {
					t.Fatalf("dur=%v: gap between chunk %d and %d (%v > %v)", dur, i-1, i, prev.end, s.start)
				}
				if i < len(spans)-1 && math.Abs((prev.end-s.start)-chunkOverlap) > 1e-9 {
					t.Fatalf("dur=%v: overlap between chunk %d and %d is %v, want %v", dur, i-1, i, prev.end-s.start, chunkOverlap)
				}
			}
		}
		// Any word no longer than the overlap must fit whole in some chunk.
		for wordStart := 0.0; wordStart+chunkOverlap <= dur; wordStart += 1.3 {
			wordEnd := wordStart + chunkOverlap
			fits := false
			for _, s := range spans {
				if s.start <= wordStart && wordEnd <= s.end {
					fits = true
					break
				}
			}
			if !fits {
				t.Fatalf("dur=%v: %.2f-%.2f not wholly inside any chunk %v", dur, wordStart, wordEnd, spans)
			}
		}
	}
}

func makeTestAudio(t *testing.T, dir string, seconds int) string {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	path := filepath.Join(dir, "audio.wav")
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration="+strconv.Itoa(seconds)+":sample_rate=16000",
		"-ar", "16000", "-ac", "1", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	return path
}

func probeChunkDuration(t *testing.T, path string) float64 {
	t.Helper()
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

func TestSplitChunksOverlaps(t *testing.T) {
	file := makeTestAudio(t, t.TempDir(), 32)
	dir := t.TempDir()
	chunks, err := splitChunks(context.Background(), file, dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 3 {
		t.Fatalf("got %d chunks, want 3: %+v", len(chunks), chunks)
	}
	wantDur := []float64{15, 15, 6}
	wantStart := []float64{0, 13, 26}
	for i, c := range chunks {
		if math.Abs(c.start-wantStart[i]) > 1e-6 {
			t.Errorf("chunk %d start = %v, want %v", i, c.start, wantStart[i])
		}
		got := probeChunkDuration(t, c.path)
		if math.Abs(got-wantDur[i]) > 0.05 {
			t.Errorf("chunk %d duration = %.3f, want %.1f", i, got, wantDur[i])
		}
	}
}

func TestSplitChunksShortAudioSingleChunk(t *testing.T) {
	file := makeTestAudio(t, t.TempDir(), 5)
	chunks, err := splitChunks(context.Background(), file, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 || chunks[0].start != 0 {
		t.Fatalf("got chunks %+v, want one at 0", chunks)
	}
	if got := probeChunkDuration(t, chunks[0].path); math.Abs(got-5) > 0.05 {
		t.Errorf("chunk duration = %.3f, want 5", got)
	}
}

func TestSplitChunksManyChunksKeepOrder(t *testing.T) {
	file := makeTestAudio(t, t.TempDir(), 60)
	chunks, err := splitChunks(context.Background(), file, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	want := planChunks(60)
	if len(chunks) != len(want) {
		t.Fatalf("got %d chunks, want %d", len(chunks), len(want))
	}
	for i := range want {
		if math.Abs(chunks[i].start-want[i].start) > 1e-9 || math.Abs(chunks[i].end-want[i].end) > 1e-9 {
			t.Errorf("chunk %d span = %v-%v, want %v-%v", i, chunks[i].start, chunks[i].end, want[i].start, want[i].end)
		}
		if got := probeChunkDuration(t, chunks[i].path); math.Abs(got-(want[i].end-want[i].start)) > 0.05 {
			t.Errorf("chunk %d duration = %.3f, want %.3f", i, got, want[i].end-want[i].start)
		}
	}
}

func TestSplitChunksInvalidFileFails(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.wav")
	if err := exec.Command("sh", "-c", "printf not-audio > "+strconv.Quote(bad)).Run(); err != nil {
		t.Skipf("cannot create bad file: %v", err)
	}
	if _, err := splitChunks(context.Background(), bad, t.TempDir()); err == nil {
		t.Error("invalid audio must fail to split")
	}
}
