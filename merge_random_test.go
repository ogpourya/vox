package main

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/ogpourya/vox/transcribe"
)

// TestMergeTranscriptsRandomizedOverlap simulates overlapping chunks of
// continuous speech with per-chunk drift, word-level timestamp jitter,
// clipped edge-word fragments and monotonic per-chunk timings, then checks
// that mergeTranscripts reproduces every spoken word exactly once and in order.
func TestMergeTranscriptsRandomizedOverlap(t *testing.T) {
	for _, seed := range []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50} {
		rng := rand.New(rand.NewSource(seed))
		for trial := 0; trial < 500; trial++ {
			type tword struct {
				text       string
				start, end float64
			}
			var trueWords []tword
			tm := 0.0
			n := 15 + rng.Intn(25)
			letters := "abcdefghijklmnopqrstuvwxyz"
			for i := 0; i < n; i++ {
				d := 0.25 + rng.Float64()*0.25
				gap := 0.03 + rng.Float64()*0.12
				tm += gap
				var b strings.Builder
				wordLen := 4 + rng.Intn(11)
				for j := 0; j < wordLen; j++ {
					b.WriteByte(letters[rng.Intn(len(letters))])
				}
				trueWords = append(trueWords, tword{b.String(), tm, tm + d})
				tm += d
			}
			dur := tm + 0.2
			// Simulate 15s chunks with 2-2.5s overlap (quiet-frame snapping can
			// shorten the stride) and one or more seams.
			var starts []float64
			for st := 0.0; st < dur; {
				starts = append(starts, st)
				st += 12.5 + rng.Float64()*0.5
				if dur-st <= 2.5 {
					break
				}
			}
			var chunks []audioChunk
			for i, st := range starts {
				end := math.Min(st+15, dur)
				if i == len(starts)-1 {
					end = dur // final chunk absorbs up to 0.5s slack
				}
				chunks = append(chunks, audioChunk{start: st, end: end})
			}
			var results []*transcribe.Result
			for _, c := range chunks {
				var ws []transcribe.Word
				chunkOffset := (rng.Float64()*2 - 1) * 0.3
				prevEnd := c.start
				for _, tw := range trueWords {
					lo, hi := math.Max(tw.start, c.start), math.Min(tw.end, c.end)
					if hi-lo < 0.1 {
						continue
					}
					text := tw.text
					frac := (hi - lo) / (tw.end - tw.start)
					if frac < 0.85 {
						k := int(math.Ceil(frac * float64(len(text))))
						if k < 2 {
							// Too little of the word was heard to recognize a stub.
							continue
						}
						if hi >= c.end {
							text = text[:k]
						} else if lo <= c.start {
							text = text[len(text)-k:]
						}
					}
					jitter := chunkOffset*0.5 + (rng.Float64()*2-1)*0.25
					rs, re := lo+jitter, hi+jitter
					if rs < prevEnd {
						rs = prevEnd
					}
					if rs < c.start {
						rs = c.start
					}
					if rs > c.end {
						rs = c.end
					}
					if re > c.end {
						re = c.end
					}
					if re < rs {
						re = rs
					}
					prevEnd = re
					ws = append(ws, transcribe.Word{Text: text, Start: rs - c.start, End: re - c.start})
				}
				results = append(results, &transcribe.Result{Words: ws})
			}
			got := mergeTranscripts(chunks, results)
			parts := make([]string, len(trueWords))
			for i, tw := range trueWords {
				parts[i] = tw.text
			}
			if want := strings.Join(parts, " "); got != want {
				t.Logf("chunks: %+v", chunks)
				for i, r := range results {
					t.Logf("res %d: %+v", i, r.Words)
				}
				t.Fatalf("seed %d trial %d dur %.2f\n got: %q\nwant: %q", seed, trial, dur, got, want)
			}
		}
	}
}
