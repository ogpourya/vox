package main

import (
	"math"
	"sort"
	"strings"
	"unicode"

	"github.com/ogpourya/vox/transcribe"
)

// wordOcc is a recognized word placed on the full audio timeline.
type wordOcc struct {
	text  string
	start float64
	end   float64
	edge  float64 // distance from the nearest edge of the chunk it came from
	chunk int
}

// wordGroup is one spoken word, possibly heard by several overlapping chunks.
type wordGroup struct {
	best  wordOcc
	start float64
	end   float64
}

// mergeTranscripts stitches per-chunk transcripts of overlapping chunks.
// Words heard by two chunks are grouped and emitted once, preferring the copy
// farthest from its chunk edge (the unclipped word).
func mergeTranscripts(chunks []audioChunk, results []*transcribe.Result) string {
	var occs []wordOcc
	for i, res := range results {
		if res == nil || i >= len(chunks) {
			continue
		}
		c := chunks[i]
		for _, w := range res.Words {
			text := strings.TrimSpace(w.Text)
			if text == "" {
				continue
			}
			edge := math.Min(w.Start, (c.end-c.start)-w.End)
			occs = append(occs, wordOcc{
				text:  text,
				start: c.start + w.Start,
				end:   c.start + w.End,
				edge:  edge,
				chunk: i,
			})
		}
		if len(res.Words) == 0 {
			if text := strings.TrimSpace(res.Text); text != "" {
				// No timings: keep the text as an ungrouped entry.
				occs = append(occs, wordOcc{
					text:  text,
					start: c.start,
					end:   c.start,
					edge:  math.Inf(1),
					chunk: i,
				})
			}
		}
	}
	if len(occs) == 0 {
		return ""
	}
	sort.SliceStable(occs, func(i, j int) bool { return occs[i].start < occs[j].start })

	var groups []*wordGroup
	var active []*wordGroup
	for _, o := range occs {
		kept := active[:0]
		for _, g := range active {
			if g.end >= o.start-1.0 {
				kept = append(kept, g)
			}
		}
		active = kept

		var match *wordGroup
		bestPriority, bestQuality := 0, 0.0
		for _, g := range active {
			ok, priority, quality := matchScore(g.best, o)
			if !ok {
				continue
			}
			if priority > bestPriority || (priority == bestPriority && quality > bestQuality) {
				match, bestPriority, bestQuality = g, priority, quality
			}
		}
		if match != nil {
			if o.edge > match.best.edge {
				match.best = o
			}
			match.start = math.Min(match.start, o.start)
			match.end = math.Max(match.end, o.end)
			continue
		}
		g := &wordGroup{best: o, start: o.start, end: o.end}
		groups = append(groups, g)
		active = append(active, g)
	}

	sort.SliceStable(groups, func(i, j int) bool { return groups[i].start < groups[j].start })
	texts := make([]string, len(groups))
	for i, g := range groups {
		texts[i] = g.best.text
	}
	return strings.Join(texts, " ")
}

// matchScore reports whether two occurrences from different chunks are the
// same spoken word. Priority 3 is a time-overlap match (also collapses
// conflicting spellings heard at the same moment), 2 is an equal-text match
// near a chunk boundary, 1 is a clipped-word fragment match.
func matchScore(a, b wordOcc) (bool, int, float64) {
	if a.chunk == b.chunk {
		return false, 0, 0
	}
	na, nb := normWord(a.text), normWord(b.text)
	if na == "" || nb == "" {
		return false, 0, 0
	}
	overlap := math.Min(a.end, b.end) - math.Max(a.start, b.start)
	minDur := math.Min(a.end-a.start, b.end-b.start)
	if minDur <= 0.01 {
		if math.Abs(a.start-b.start) <= 0.05 && na == nb {
			return true, 3, 1
		}
	} else if overlap > 0 && overlap/minDur >= 0.5 {
		return true, 3, overlap / minDur
	}

	centerDist := math.Abs((a.start+a.end)/2 - (b.start+b.end)/2)
	gap := math.Max(0, math.Max(a.start, b.start)-math.Min(a.end, b.end))
	if gap > 0.6 || centerDist > 1.0 {
		return false, 0, 0
	}
	if na == nb {
		return true, 2, -centerDist
	}
	if isFragment(na, nb) {
		return true, 1, -centerDist
	}
	return false, 0, 0
}

// normWord lowercases and strips non-alphanumerics for comparison.
func normWord(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// isFragment reports whether one normalized word is a clipped prefix/suffix
// of the other.
func isFragment(a, b string) bool {
	if len(a) == len(b) || len(a) < 2 || len(b) < 2 {
		return false
	}
	short, long := a, b
	if len(short) > len(long) {
		short, long = long, short
	}
	if !strings.HasPrefix(long, short) && !strings.HasSuffix(long, short) {
		return false
	}
	return float64(len(short))/float64(len(long)) >= 0.34 || len(short) >= 3
}
