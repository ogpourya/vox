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

// mergeTranscripts stitches space-delimited transcripts of overlapping chunks.
func mergeTranscripts(chunks []audioChunk, results []*transcribe.Result) string {
	return mergeTranscriptsJoin(chunks, results, " ")
}

// transcriptSeparator is the string placed between recognized words: a space
// for languages that separate words with spaces, nothing for scripts written
// without spaces (Chinese, Japanese, Thai, ...).
func transcriptSeparator(lang string) string {
	primary := strings.ToLower(strings.SplitN(lang, "-", 2)[0])
	switch primary {
	case "zh", "cmn", "yue", "wuu", "nan", "hak", "hsn", "gan", "cjy", "cdo", "cpx", "czh", "czo",
		"ja", "th", "lo", "km", "my", "bo", "dz", "shn":
		return ""
	}
	return " "
}

// mergeTranscriptsJoin stitches per-chunk transcripts of overlapping chunks.
// Words heard by two chunks at the same time are grouped first; leftover
// single-chunk words are then matched across chunks by text and nearby time
// (timestamps drift near chunk edges). Each keeps the copy farthest from its
// chunk edge, i.e. the unclipped word.
func mergeTranscriptsJoin(chunks []audioChunk, results []*transcribe.Result, sep string) string {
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
			if betterWord(o, match.best) {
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
					if betterWord(gj.best, gi.best) {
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

	// Order by the midpoint of all copies seen for a word: individual chunk
	// timestamps drift by a few tenths of a second, and a single copy (even
	// the least clipped one) can sort before the previous word across a seam.
	sort.SliceStable(out, func(i, j int) bool {
		return out[i].start+out[i].end < out[j].start+out[j].end
	})
	texts := make([]string, len(out))
	for i, g := range out {
		texts[i] = g.best.text
	}
	return strings.Join(texts, sep)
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
	// Nearly identical spellings in the same time slot are the same spoken
	// word misheard two ways ("pauses" / "causes"). Unrelated words are
	// never merged: timestamp drift makes neighbours overlap, and merging
	// them would swallow real words.
	if similarWords(a.norm, b.norm) {
		centerDist := math.Abs((a.start+a.end)/2 - (b.start+b.end)/2)
		if ratio >= 0.6 && overlap >= 0.2 && minDur/maxDur >= 0.5 && centerDist <= 0.1 {
			return ratio * (minDur / maxDur) * (1 - centerDist), true
		}
	}
	return 0, false
}

// similarWords reports whether two normalized words are likely the same
// spoken word with a small recognition/spelling difference. Comparison is
// rune-based and requires at least 4 runes, so short distinct words and
// single-character CJK words are never collapsed here.
func similarWords(a, b string) bool {
	if a == b {
		return true
	}
	ra, rb := []rune(a), []rune(b)
	la, lb := len(ra), len(rb)
	if la < 4 || lb < 4 {
		return false
	}
	if la-lb > 1 || lb-la > 1 {
		return false
	}
	maxLen := max(la, lb)
	return levenshtein(ra, rb) <= max(1, maxLen/4)
}

func levenshtein(a, b []rune) int {
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for j := 0; j <= len(b); j++ {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			cur[j] = min(prev[j]+1, min(cur[j-1]+1, prev[j-1]+cost))
		}
		prev, cur = cur, prev
	}
	return prev[len(b)]
}

// betterWord reports whether candidate is a better copy of a grouped word
// than current: a complete word always beats a clipped fragment, otherwise
// the copy farther from its chunk edge wins.
func betterWord(candidate, current wordOcc) bool {
	if isClippedOf(candidate.norm, current.norm) {
		return false
	}
	if isClippedOf(current.norm, candidate.norm) {
		return true
	}
	return candidate.edge > current.edge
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
	return isClippedOf(a, b) || isClippedOf(b, a)
}

// isClippedOf reports whether short is a proper prefix/suffix fragment of
// full.
func isClippedOf(short, full string) bool {
	if len(short) >= len(full) || len(short) < 2 {
		return false
	}
	if !strings.HasPrefix(full, short) && !strings.HasSuffix(full, short) {
		return false
	}
	return float64(len(short))/float64(len(full)) >= 0.3 || len(short) >= 3
}
