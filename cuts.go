package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Silence detection settings and how far before the 15s chunk limit a pause
// may move the cut. The endpoint caps a request around 15s, so cuts only move
// earlier, never later.
const (
	silenceNoise  = "-35dB"
	silenceMinDur = 0.25
	cutWindow     = 5.0
)

// silenceSpan is a pause in the audio, in seconds.
type silenceSpan struct{ start, end float64 }

var (
	durationRE     = regexp.MustCompile(`Duration:\s*(\d+):(\d+):([0-9.]+)`)
	silenceStartRE = regexp.MustCompile(`silence_start:\s*(-?[0-9.]+)`)
	silenceEndRE   = regexp.MustCompile(`silence_end:\s*(-?[0-9.]+)`)
)

// parseSilenceScan extracts the duration and pause spans from ffmpeg
// silencedetect output.
func parseSilenceScan(stderr string) (float64, []silenceSpan) {
	var duration float64
	if m := durationRE.FindStringSubmatch(stderr); m != nil {
		h, _ := strconv.ParseFloat(m[1], 64)
		min, _ := strconv.ParseFloat(m[2], 64)
		sec, _ := strconv.ParseFloat(m[3], 64)
		duration = h*3600 + min*60 + sec
	}

	var spans []silenceSpan
	pending := 0.0
	hasPending := false
	for _, line := range strings.Split(stderr, "\n") {
		if m := silenceStartRE.FindStringSubmatch(line); m != nil {
			if start, err := strconv.ParseFloat(m[1], 64); err == nil {
				pending, hasPending = start, true
			}
			continue
		}
		if m := silenceEndRE.FindStringSubmatch(line); m != nil && hasPending {
			if end, err := strconv.ParseFloat(m[1], 64); err == nil {
				spans = append(spans, silenceSpan{pending, end})
				hasPending = false
			}
		}
	}
	if hasPending {
		// Trailing silence: ffmpeg may not report an end at EOF.
		spans = append(spans, silenceSpan{pending, math.Inf(1)})
	}
	return duration, spans
}

// cutPoints picks chunk boundaries: the middle of the latest pause within
// cutWindow before each 15s limit, or the limit itself when no pause exists.
// Every chunk and the final tail stay <= chunkDuration.
func cutPoints(duration float64, silences []silenceSpan) []float64 {
	var cuts []float64
	pos := 0.0
	for duration-pos > chunkDuration {
		target := pos + chunkDuration
		windowStart := target - cutWindow
		cut := target
		best := -1.0
		for _, s := range silences {
			if s.end < windowStart || s.start > target {
				continue
			}
			c := math.Min(math.Max((s.start+s.end)/2, windowStart), target)
			if c > best {
				best = c
			}
		}
		if best > 0 {
			cut = best
		}
		cuts = append(cuts, cut)
		pos = cut
	}
	return cuts
}

// probeSilences scans file with ffmpeg silencedetect and returns its duration
// and pauses.
func probeSilences(ctx context.Context, file string) (float64, []silenceSpan, error) {
	filter := fmt.Sprintf("silencedetect=noise=%s:d=%g", silenceNoise, silenceMinDur)
	cmd := exec.CommandContext(ctx, "ffmpeg",
		"-hide_banner", "-i", file, "-vn", "-af", filter, "-f", "null", "-")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return 0, nil, fmt.Errorf("silence scan failed: %s", strings.TrimSpace(string(out)))
	}
	dur, spans := parseSilenceScan(string(out))
	if dur <= 0 {
		return 0, nil, fmt.Errorf("silence scan found no duration")
	}
	return dur, spans, nil
}

// splitChunks splits file into 16kHz mono s16le WAV chunks in dir and returns
// their sorted paths. When pauses exist near chunk limits it cuts inside them
// so words are not sliced; otherwise it falls back to fixed 15s cuts.
func splitChunks(ctx context.Context, file, dir string) ([]string, error) {
	args := []string{"-v", "error", "-i", file}
	var cuts []float64
	if dur, spans, err := probeSilences(ctx, file); err == nil {
		cuts = cutPoints(dur, spans)
	}
	if len(cuts) > 0 {
		times := make([]string, len(cuts))
		for i, c := range cuts {
			times[i] = strconv.FormatFloat(c, 'f', 3, 64)
		}
		args = append(args, "-f", "segment", "-segment_times", strings.Join(times, ","))
	} else {
		args = append(args, "-f", "segment", "-segment_time", fmt.Sprintf("%f", chunkDuration))
	}
	args = append(args,
		"-c:a", "pcm_s16le",
		"-ar", "16000",
		"-ac", "1",
		filepath.Join(dir, "chunk_%05d.wav"),
	)

	cmd := exec.CommandContext(ctx, "ffmpeg", args...)
	if output, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("ffmpeg splitting failed: %s", string(output))
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("failed to list chunks: %w", err)
	}
	var chunks []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".wav") {
			chunks = append(chunks, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(chunks)

	if len(chunks) == 0 {
		return nil, fmt.Errorf("no audio chunks created")
	}
	return chunks, nil
}
