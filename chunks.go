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

const (
	chunkDuration = 15.0
	chunkOverlap  = 2.0
)

// chunkSpan is a time range of the input audio, in seconds.
type chunkSpan struct{ start, end float64 }

// audioChunk is one split WAV segment of the input audio.
type audioChunk struct {
	path  string
	start float64
	end   float64
}

// planChunks covers the audio with 15s windows striding 13s, so adjacent
// chunks overlap by 2s and every word fits whole in at least one chunk.
func planChunks(duration float64) []chunkSpan {
	if duration <= 0 {
		return nil
	}
	stride := chunkDuration - chunkOverlap
	var spans []chunkSpan
	for i := 0; ; i++ {
		start := float64(i) * stride
		if start >= duration {
			break
		}
		end := math.Min(start+chunkDuration, duration)
		spans = append(spans, chunkSpan{start, end})
		if end >= duration {
			break
		}
	}
	return spans
}

var durationRE = regexp.MustCompile(`Duration:\s*(\d+):(\d+):([0-9.]+)`)

// probeDuration reads the container duration from ffmpeg's input banner.
func probeDuration(ctx context.Context, file string) (float64, error) {
	out, _ := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-i", file).CombinedOutput()
	m := durationRE.FindStringSubmatch(string(out))
	if m == nil {
		return 0, fmt.Errorf("ffmpeg did not report a duration")
	}
	h, _ := strconv.ParseFloat(m[1], 64)
	min, _ := strconv.ParseFloat(m[2], 64)
	sec, _ := strconv.ParseFloat(m[3], 64)
	dur := h*3600 + min*60 + sec
	if dur <= 0 {
		return 0, fmt.Errorf("invalid audio duration %v", dur)
	}
	return dur, nil
}

// splitChunks splits file into overlapping 16kHz mono s16le WAV chunks and
// returns them in order with their source time ranges.
func splitChunks(ctx context.Context, file, dir string) ([]audioChunk, error) {
	dur, err := probeDuration(ctx, file)
	if err != nil {
		return splitChunksSegment(ctx, file, dir)
	}
	var chunks []audioChunk
	for i, sp := range planChunks(dur) {
		out := filepath.Join(dir, fmt.Sprintf("chunk_%05d.wav", i))
		cmd := exec.CommandContext(ctx, "ffmpeg",
			"-v", "error", "-y",
			"-ss", strconv.FormatFloat(sp.start, 'f', 3, 64),
			"-i", file,
			"-t", strconv.FormatFloat(sp.end-sp.start, 'f', 3, 64),
			"-c:a", "pcm_s16le",
			"-ar", "16000",
			"-ac", "1",
			out,
		)
		if output, err := cmd.CombinedOutput(); err != nil {
			return nil, fmt.Errorf("ffmpeg splitting failed: %s", string(output))
		}
		chunks = append(chunks, audioChunk{path: out, start: sp.start, end: sp.end})
	}
	if len(chunks) == 0 {
		return nil, fmt.Errorf("no audio chunks created")
	}
	return chunks, nil
}

// splitChunksSegment is the fallback for inputs without a known container
// duration: stream-split at 15s with no overlap, approximating chunk starts.
func splitChunksSegment(ctx context.Context, file, dir string) ([]audioChunk, error) {
	cmd := exec.CommandContext(ctx, "ffmpeg",
		"-v", "error",
		"-i", file,
		"-f", "segment",
		"-segment_time", fmt.Sprintf("%f", chunkDuration),
		"-c:a", "pcm_s16le",
		"-ar", "16000",
		"-ac", "1",
		filepath.Join(dir, "chunk_%05d.wav"),
	)
	if output, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("ffmpeg splitting failed: %s", string(output))
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("failed to list chunks: %w", err)
	}
	var paths []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".wav") {
			paths = append(paths, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("no audio chunks created")
	}
	chunks := make([]audioChunk, len(paths))
	for i, p := range paths {
		chunks[i] = audioChunk{path: p, start: float64(i) * chunkDuration, end: float64(i+1) * chunkDuration}
	}
	return chunks, nil
}
