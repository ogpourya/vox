package main

import (
	"container/heap"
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
	pos   int // word index inside its chunk's result
}

// wordGroup is one spoken word, possibly heard by several overlapping chunks.
type wordGroup struct {
	best    wordOcc
	start   float64
	end     float64
	multi   bool // heard by more than one chunk
	members []wordOcc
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
		for wi, w := range res.Words {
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
				pos:   wi,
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
			match.members = append(match.members, o)
			match.start = math.Min(match.start, o.start)
			match.end = math.Max(match.end, o.end)
			match.multi = true
			continue
		}
		g := &wordGroup{best: o, start: o.start, end: o.end, members: []wordOcc{o}}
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
					gi.members = append(gi.members, gj.members...)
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

	out = orderGroups(out)
	texts := make([]string, len(out))
	for i, g := range out {
		texts[i] = g.best.text
	}
	return strings.Join(texts, sep)
}

// orderGroups puts word groups in spoken order. Every chunk is a monotonic
// word sequence, so ordering constraints within each chunk form a DAG; a
// topological sort honors them even when chunk timestamps drift. Unconstrained
// groups are tie-broken by the midpoint of their combined time range.
func orderGroups(groups []*wordGroup) []*wordGroup {
	n := len(groups)
	byChunk := make(map[int][]struct{ pos, group int })
	for gi, g := range groups {
		for _, m := range g.members {
			byChunk[m.chunk] = append(byChunk[m.chunk], struct{ pos, group int }{m.pos, gi})
		}
	}
	adj := make([][]int, n)
	edgeSeen := make([]map[int]bool, n)
	indeg := make([]int, n)
	for _, entries := range byChunk {
		sort.Slice(entries, func(i, j int) bool { return entries[i].pos < entries[j].pos })
		for k := 1; k < len(entries); k++ {
			u, v := entries[k-1].group, entries[k].group
			if u == v {
				continue
			}
			if edgeSeen[u] == nil {
				edgeSeen[u] = make(map[int]bool)
			}
			if edgeSeen[u][v] {
				continue
			}
			edgeSeen[u][v] = true
			adj[u] = append(adj[u], v)
			indeg[v]++
		}
	}

	h := &groupHeap{groups: groups}
	for i := 0; i < n; i++ {
		if indeg[i] == 0 {
			heap.Push(h, i)
		}
	}
	ordered := make([]*wordGroup, 0, n)
	for h.Len() > 0 {
		u := heap.Pop(h).(int)
		ordered = append(ordered, groups[u])
		for _, v := range adj[u] {
			indeg[v]--
			if indeg[v] == 0 {
				heap.Push(h, v)
			}
		}
	}
	if len(ordered) < n {
		// A malformed grouping made a cycle: keep those groups in time order.
		var rest []*wordGroup
		done := make(map[*wordGroup]bool, len(ordered))
		for _, g := range ordered {
			done[g] = true
		}
		for _, g := range groups {
			if !done[g] {
				rest = append(rest, g)
			}
		}
		sort.SliceStable(rest, func(i, j int) bool {
			return rest[i].start+rest[i].end < rest[j].start+rest[j].end
		})
		ordered = append(ordered, rest...)
	}
	return ordered
}

type groupHeap struct {
	groups []*wordGroup
	idxs   []int
}

func (h groupHeap) Len() int { return len(h.idxs) }
func (h groupHeap) Less(i, j int) bool {
	a, b := h.groups[h.idxs[i]], h.groups[h.idxs[j]]
	ma, mb := a.start+a.end, b.start+b.end
	if ma != mb {
		return ma < mb
	}
	return h.idxs[i] < h.idxs[j]
}
func (h groupHeap) Swap(i, j int) { h.idxs[i], h.idxs[j] = h.idxs[j], h.idxs[i] }
func (h *groupHeap) Push(x any)   { h.idxs = append(h.idxs, x.(int)) }
func (h *groupHeap) Pop() any {
	old := h.idxs
	n := len(old)
	x := old[n-1]
	h.idxs = old[:n-1]
	return x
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
	// A clearly shorter prefix/suffix in the same slot is a clipped word
	// fragment even when it covers little of a long word's spelling.
	if ratio >= 0.8 && minDur <= 0.5*maxDur && isFragmentLoose(a.norm, b.norm) {
		return ratio * (minDur / maxDur), true
	}
	// Nearly identical spellings in the same time slot are the same spoken
	// word misheard two ways ("pauses" / "causes"). Unrelated words are
	// never merged: timestamp drift makes neighbours overlap, and merging
	// them would swallow real words.
	if similarWords(a.norm, b.norm) {
		centerDist := math.Abs((a.start+a.end)/2 - (b.start+b.end)/2)
		if ratio >= 0.6 && overlap >= 0.2 && minDur/maxDur >= 0.5 && centerDist <= 0.1+1e-6 {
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
	if isClippedOfAny(candidate.norm, current.norm) {
		return false
	}
	if isClippedOfAny(current.norm, candidate.norm) {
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
	if a.norm == b.norm || isFragment(a.norm, b.norm) {
		return true
	}
	minDur := math.Min(a.end-a.start, b.end-b.start)
	maxDur := math.Max(a.end-a.start, b.end-b.start)
	return minDur <= 0.5*maxDur && isFragmentLoose(a.norm, b.norm)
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

func isFragmentLoose(a, b string) bool {
	return isClippedOfAny(a, b) || isClippedOfAny(b, a)
}

// isClippedOf reports whether short is a substantial prefix/suffix fragment
// of full.
func isClippedOf(short, full string) bool {
	if !isClippedOfAny(short, full) {
		return false
	}
	return float64(len(short))/float64(len(full)) >= 0.25 || len(short) >= 3
}

// isClippedOfAny reports whether short is any proper prefix/suffix fragment
// (at least 2 bytes) of full.
func isClippedOfAny(short, full string) bool {
	if len(short) >= len(full) || len(short) < 2 {
		return false
	}
	return strings.HasPrefix(full, short) || strings.HasSuffix(full, short)
}
