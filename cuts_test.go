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

func TestParseSilenceScan(t *testing.T) {
	stderr := `Input #0, wav, from 'sample.wav':
  Duration: 00:00:14.00, bitrate: 256 kb/s
[Parsed_silencedetect_0 @ 0x7f1794001f00] silence_start: 6
[Parsed_silencedetect_0 @ 0x7f1794001f00] silence_end: 8.000063 | silence_duration: 2.000062
`
	dur, spans := parseSilenceScan(stderr)
	if math.Abs(dur-14.0) > 1e-9 {
		t.Errorf("duration = %v, want 14", dur)
	}
	if len(spans) != 1 || spans[0].start != 6 || math.Abs(spans[0].end-8.000063) > 1e-9 {
		t.Errorf("spans = %v, want [{6 8.000063}]", spans)
	}

	// Trailing silence may have no silence_end line at EOF.
	_, spans = parseSilenceScan("Duration: 00:00:30.00\nsilence_start: 20\n")
	if len(spans) != 1 || spans[0].start != 20 || !math.IsInf(spans[0].end, 1) {
		t.Errorf("unclosed trailing silence = %v, want [{20 +Inf}]", spans)
	}

	// No pauses and hours in duration.
	dur, spans = parseSilenceScan("Duration: 01:02:03.50\n")
	if math.Abs(dur-3723.5) > 1e-9 || len(spans) != 0 {
		t.Errorf("no-silence parse = (%v, %v), want (3723.5, [])", dur, spans)
	}

	// Garbage input yields zero duration and no spans.
	dur, spans = parseSilenceScan("not ffmpeg output")
	if dur != 0 || len(spans) != 0 {
		t.Errorf("garbage parse = (%v, %v), want (0, [])", dur, spans)
	}
}

func TestCutPoints(t *testing.T) {
	cases := []struct {
		name     string
		duration float64
		silences []silenceSpan
		want     []float64
	}{
		{"short audio is not cut", 10, nil, nil},
		{"exactly one chunk", 15, nil, nil},
		{"no pauses falls back to 15s cuts", 32, nil, []float64{15, 30}},
		{"wide pause before first limit moves the cut", 32, []silenceSpan{{12, 14}}, []float64{13, 28}},
		{"pause outside the window is ignored", 30, []silenceSpan{{5, 7}}, []float64{15}},
		{"pause straddling the limit cuts at the limit", 30, []silenceSpan{{14, 18}}, []float64{15}},
		{"pause clamped to window start", 30, []silenceSpan{{8, 11}}, []float64{10, 25}},
		{"cuts drift with pauses and never exceed 15s", 45, []silenceSpan{{11, 13}, {24, 26}}, []float64{12, 25, 40}},
		{"trailing silence has no end", 40, []silenceSpan{{20, math.Inf(1)}}, []float64{15, 30}},
	}
	for _, c := range cases {
		got := cutPoints(c.duration, c.silences)
		if len(got) != len(c.want) {
			t.Errorf("%s: cutPoints = %v, want %v", c.name, got, c.want)
			continue
		}
		for i := range got {
			if math.Abs(got[i]-c.want[i]) > 1e-9 {
				t.Errorf("%s: cutPoints = %v, want %v", c.name, got, c.want)
				break
			}
		}
	}
}

func TestCutPointsMaxChunk(t *testing.T) {
	// Every gap, including the tail, must stay within the 15s API limit.
	for dur := 15.1; dur <= 90; dur += 0.7 {
		for _, silences := range [][]silenceSpan{
			nil,
			{{2, 3}, {11, 13}, {27, 29}, {44, 46}, {60, 61}},
			{{10, 11.5}, {20, 22}, {35, 36}, {50, 52}},
		} {
			cuts := cutPoints(dur, silences)
			prev := 0.0
			for _, c := range cuts {
				if c <= prev {
					t.Fatalf("dur=%v silences=%v: cuts %v not increasing", dur, silences, cuts)
				}
				if c-prev > chunkDuration+1e-9 {
					t.Fatalf("dur=%v silences=%v: chunk %v-%v exceeds %v", dur, silences, prev, c, chunkDuration)
				}
				prev = c
			}
			if dur-prev > chunkDuration+1e-9 {
				t.Fatalf("dur=%v silences=%v: tail %v-%v exceeds %v", dur, silences, prev, dur, chunkDuration)
			}
		}
	}
}

// makeTestAudio builds a 32s WAV: 12s tone, 2s silence, 18s tone.
func makeTestAudio(t *testing.T, dir string) string {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	path := filepath.Join(dir, "audio.wav")
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=12:sample_rate=16000",
		"-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=2",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=18:sample_rate=16000",
		"-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1",
		"-ar", "16000", "-ac", "1", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	return path
}

func TestProbeSilencesFindsPause(t *testing.T) {
	file := makeTestAudio(t, t.TempDir())
	dur, spans, err := probeSilences(context.Background(), file)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(dur-32) > 0.1 {
		t.Errorf("duration = %v, want ~32", dur)
	}
	found := false
	for _, s := range spans {
		if math.Abs(s.start-12) < 0.2 && math.Abs(s.end-14) < 0.2 {
			found = true
		}
	}
	if !found {
		t.Errorf("spans = %v, want a pause around [12, 14]", spans)
	}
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

func TestSplitChunksCutsAtPause(t *testing.T) {
	file := makeTestAudio(t, t.TempDir())
	dir := t.TempDir()
	chunks, err := splitChunks(context.Background(), file, dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 3 {
		t.Fatalf("got %d chunks %v, want 3", len(chunks), chunks)
	}
	want := []float64{13, 15, 4}
	for i, w := range want {
		got := probeChunkDuration(t, chunks[i])
		if math.Abs(got-w) > 0.3 {
			t.Errorf("chunk %d duration = %.3f, want ~%.1f", i, got, w)
		}
		if got > chunkDuration+0.2 {
			t.Errorf("chunk %d duration = %.3f exceeds %v", i, got, chunkDuration)
		}
	}
}

func TestSplitChunksNoPauseFallsBack(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	dir := t.TempDir()
	file := filepath.Join(dir, "tone.wav")
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=32:sample_rate=16000",
		"-ar", "16000", "-ac", "1", file)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create test audio: %v: %s", err, out)
	}
	chunks, err := splitChunks(context.Background(), file, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 3 {
		t.Fatalf("got %d chunks %v, want 3", len(chunks), chunks)
	}
}
