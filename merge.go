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
	norm  string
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
	multi bool // heard by more than one chunk
}

// mergeTranscripts stitches per-chunk transcripts of overlapping chunks.
// Words heard by two chunks at the same time are grouped first; leftover
// single-chunk words are then matched across chunks by text and nearby time
// (timestamps drift near chunk edges). Each keeps the copy farthest from its
// chunk edge, i.e. the unclipped word.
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
			ws, we := w.Start-c.pad, w.End-c.pad
			occs = append(occs, wordOcc{
				text:  text,
				norm:  normWord(text),
				start: c.start + ws,
				end:   c.start + we,
				edge:  math.Min(ws, (c.end-c.start)-we),
				chunk: i,
			})
		}
		if len(res.Words) == 0 {
			if text := strings.TrimSpace(res.Text); text != "" {
				// No timings: keep the text as an ungrouped entry.
				occs = append(occs, wordOcc{
					text:  text,
					norm:  normWord(text),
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

	// Pass 1: group occurrences that overlap in time.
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
		bestQuality := -1.0
		for _, g := range active {
			if q, ok := timeOverlap(g.best, o); ok && q > bestQuality {
				match, bestQuality = g, q
			}
		}
		if match != nil {
			if o.edge > match.best.edge {
				match.best = o
			}
			match.start = math.Min(match.start, o.start)
			match.end = math.Max(match.end, o.end)
			match.multi = true
			continue
		}
		g := &wordGroup{best: o, start: o.start, end: o.end}
		groups = append(groups, g)
		active = append(active, g)
	}

	// Pass 2: pair leftover single-chunk groups that are the same word seen
	// slightly shifted by the neighbouring chunk.
	sort.SliceStable(groups, func(i, j int) bool { return groups[i].start < groups[j].start })
	used := make([]bool, len(groups))
	var out []*wordGroup
	for i := 0; i < len(groups); i++ {
		if used[i] {
			continue
		}
		gi := groups[i]
		if !gi.multi {
			for j := i + 1; j < len(groups); j++ {
				if used[j] {
					continue
				}
				gj := groups[j]
				if gj.start-gi.end > 1.0 {
					break
				}
				if gj.multi || gj.best.chunk == gi.best.chunk {
					continue
				}
				if looseMatch(gi.best, gj.best) {
					if gj.best.edge > gi.best.edge {
						gi.best = gj.best
					}
					gi.start = math.Min(gi.start, gj.start)
					gi.end = math.Max(gi.end, gj.end)
					gi.multi = true
					used[j] = true
					break
				}
			}
		}
		out = append(out, gi)
	}

	texts := make([]string, len(out))
	for i, g := range out {
		texts[i] = g.best.text
	}
	return strings.Join(texts, " ")
}

// timeOverlap reports the overlap ratio when two occurrences from different
// chunks cover the same time slot; conflicting spellings at the same moment
// also collapse here.
func timeOverlap(a, b wordOcc) (float64, bool) {
	if a.chunk == b.chunk {
		return 0, false
	}
	da, db := a.end-a.start, b.end-b.start
	minDur, maxDur := math.Min(da, db), math.Max(da, db)
	if minDur <= 0.01 {
		if math.Abs(a.start-b.start) <= 0.05 && a.norm == b.norm {
			return 1, true
		}
		return 0, false
	}
	overlap := math.Min(a.end, b.end) - math.Max(a.start, b.start)
	if overlap <= 0 {
		return 0, false
	}
	ratio := overlap / minDur
	if ratio < 0.5 {
		return 0, false
	}
	if a.norm == b.norm || isFragment(a.norm, b.norm) {
		return ratio, true
	}
	// Different words: only the same slot when both spans line up closely in
	// absolute time and duration; a tiny word overlapping a neighbour's tail
	// is timestamp drift, not the same word.
	if ratio >= 0.6 && overlap >= 0.2 && minDur/maxDur >= 0.5 {
		return ratio * (minDur / maxDur), true
	}
	return 0, false
}

// looseMatch reports whether two occurrences are the same word despite
// timestamp drift near a chunk boundary.
func looseMatch(a, b wordOcc) bool {
	if a.chunk == b.chunk || a.norm == "" || b.norm == "" {
		return false
	}
	gap := math.Max(0, math.Max(a.start, b.start)-math.Min(a.end, b.end))
	centerDist := math.Abs((a.start+a.end)/2 - (b.start+b.end)/2)
	if gap > 0.6 || centerDist > 1.0 {
		return false
	}
	return a.norm == b.norm || isFragment(a.norm, b.norm)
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
