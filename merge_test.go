package main

import (
	"testing"

	"github.com/ogpourya/vox/transcribe"
)

func TestMergeTranscriptsDedupesOverlap(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "customer", Start: 1.0, End: 1.5},
			{Text: "personal", Start: 2.0, End: 2.6},
			{Text: "training", Start: 2.7, End: 3.1},
			{Text: "hello", Start: 12.8, End: 13.2},
		}},
		{Words: []transcribe.Word{
			{Text: "lo", Start: 0.0, End: 0.2},    // abs 13.0-13.2: clipped copy of "hello"
			{Text: "world", Start: 0.5, End: 1.0}, // abs 13.5-14.0
			{Text: "again", Start: 1.2, End: 1.6}, // abs 14.2-14.6
		}},
	}
	got := mergeTranscripts(chunks, results)
	want := "customer personal training hello world again"
	if got != want {
		t.Errorf("mergeTranscripts = %q, want %q", got, want)
	}
}

func TestMergeTranscriptsPicksUnclippedWord(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "we", Start: 1.0, End: 1.3},
			{Text: "train", Start: 14.6, End: 15.0}, // clipped at chunk end, edge 0
		}},
		{Words: []transcribe.Word{
			{Text: "training", Start: 1.6, End: 2.1}, // abs 14.6-15.1, whole in chunk
			{Text: "after", Start: 2.5, End: 3.0},    // abs 15.5-16.0
		}},
	}
	got := mergeTranscripts(chunks, results)
	want := "we training after"
	if got != want {
		t.Errorf("mergeTranscripts = %q, want %q", got, want)
	}
}

func TestMergeTranscriptsFragmentAtNextStart(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "hello", Start: 12.8, End: 13.2},
			{Text: "there", Start: 13.4, End: 13.8},
		}},
		{Words: []transcribe.Word{
			{Text: "lo", Start: 0.0, End: 0.2},     // clipped at next start: abs 13.0-13.2
			{Text: "there", Start: 0.4, End: 0.8},  // abs 13.4-13.8
			{Text: "friend", Start: 1.0, End: 1.4}, // abs 14.0-14.4
		}},
	}
	got := mergeTranscripts(chunks, results)
	if want := "hello there friend"; got != want {
		t.Errorf("mergeTranscripts = %q, want %q", got, want)
	}
}

func TestMergeTranscriptsConflictKeepsOne(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "cant", Start: 13.0, End: 13.5}}}, // abs 13.0-13.5, edge 1.5
		{Words: []transcribe.Word{{Text: "can't", Start: 0.05, End: 0.5}}}, // abs 13.05-13.5, edge 0.05
	}
	got := mergeTranscripts(chunks, results)
	if got != "cant" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "cant")
	}
}

func TestMergeTranscriptsShiftedTimestampsDedupe(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "night", Start: 13.2, End: 13.6}}}, // abs 13.2-13.6
		{Words: []transcribe.Word{{Text: "night", Start: 0.6, End: 0.8}}},   // abs 13.6-13.8
	}
	if got := mergeTranscripts(chunks, results); got != "night" {
		t.Errorf("mergeTranscripts = %q, want single %q", got, "night")
	}
}

func TestMergeTranscriptsShiftedClippedWord(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "train", Start: 14.8, End: 15.0}}},  // clipped, edge 0
		{Words: []transcribe.Word{{Text: "training", Start: 2.0, End: 2.4}}}, // abs 15.0-15.4, edge 2.0
	}
	if got := mergeTranscripts(chunks, results); got != "training" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "training")
	}
}

func TestMergeTranscriptsKeepsRepeatedWords(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "no", Start: 13.0, End: 13.3},
			{Text: "no", Start: 13.4, End: 13.7},
			{Text: "stop", Start: 14.8, End: 15.0},
		}},
		{Words: []transcribe.Word{
			{Text: "no", Start: 0.0, End: 0.3},   // abs 13.0-13.3
			{Text: "no", Start: 0.4, End: 0.7},   // abs 13.4-13.7
			{Text: "stop", Start: 1.8, End: 2.0}, // abs 14.8-15.0
		}},
	}
	if got := mergeTranscripts(chunks, results); got != "no no stop" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "no no stop")
	}
}

func TestMergeTranscriptsAccountsForLeadingPad(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15, pad: chunkPadSeconds}, {start: 13, end: 28, pad: chunkPadSeconds}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "hello", Start: 13.0 + chunkPadSeconds, End: 13.4 + chunkPadSeconds}, // abs 13.0-13.4
			{Text: "world", Start: 13.6 + chunkPadSeconds, End: 14.0 + chunkPadSeconds}, // abs 13.6-14.0
		}},
		{Words: []transcribe.Word{
			{Text: "hello", Start: 0.1 + chunkPadSeconds, End: 0.5 + chunkPadSeconds}, // abs 13.1-13.5
			{Text: "next", Start: 1.0 + chunkPadSeconds, End: 1.4 + chunkPadSeconds},  // abs 14.0-14.4
		}},
	}
	got := mergeTranscripts(chunks, results)
	if got != "hello world next" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "hello world next")
	}
}

func TestMergeTranscriptsKeepsEdgeWordWhenOtherChunkSilent(t *testing.T) {
	// A word near one chunk's edge is still kept when the other chunk is not
	// more interior at that time (single-chunk short tail).
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 16}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "ending", Start: 14.5, End: 14.9}}},
		{Words: []transcribe.Word{{Text: "tail", Start: 1.0, End: 1.5}}}, // abs 14.0-14.5
	}
	got := mergeTranscripts(chunks, results)
	if got != "ending tail" && got != "tail ending" {
		t.Errorf("mergeTranscripts = %q, want both words", got)
	}
}

func TestMergeTranscriptsShiftedShortWordsNoCascade(t *testing.T) {
	// Real timings from two chunks 12.52s apart: the second chunk's word times
	// drift right, so its short words ("words", 0.1s) overlap neighbours.
	chunks := []audioChunk{
		{start: 89.02, end: 104.02, pad: 0.1},
		{start: 101.54, end: 116.54, pad: 0.1},
	}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "no", Start: 12.60, End: 12.90},
			{Text: "words", Start: 12.90, End: 13.20},
			{Text: "lost", Start: 13.20, End: 13.60},
			{Text: "even", Start: 13.60, End: 13.90},
			{Text: "when", Start: 13.90, End: 14.10},
			{Text: "the", Start: 14.10, End: 14.20},
			{Text: "speech", Start: 14.20, End: 14.70},
			{Text: "never", Start: 14.70, End: 15.10},
		}},
		{Words: []transcribe.Word{
			{Text: "no", Start: 0.00, End: 0.70},
			{Text: "words", Start: 0.70, End: 0.80},
			{Text: "lost", Start: 0.80, End: 1.30},
			{Text: "even", Start: 1.30, End: 1.50},
			{Text: "when", Start: 1.50, End: 1.60},
			{Text: "the", Start: 1.60, End: 1.80},
			{Text: "speech", Start: 1.80, End: 2.20},
			{Text: "never", Start: 2.20, End: 2.50},
			{Text: "pauses", Start: 2.50, End: 3.20},
		}},
	}
	got := mergeTranscripts(chunks, results)
	want := "no words lost even when the speech never pauses"
	if got != want {
		t.Errorf("mergeTranscripts = %q, want %q", got, want)
	}
}

func TestMergeTranscriptsZeroDurationDuplicates(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "x", Start: 14.0, End: 14.0}}},
		{Words: []transcribe.Word{{Text: "x", Start: 1.0, End: 1.0}}}, // abs 14.0
	}
	if got := mergeTranscripts(chunks, results); got != "x" {
		t.Errorf("mergeTranscripts = %q, want single %q", got, "x")
	}
}

func TestMergeTranscriptsPrefersFullWordInShortTail(t *testing.T) {
	// The tail chunk is short, so its full word has a smaller edge distance
	// than the clipped fragment in the longer chunk; the full word must win.
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 15.3}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "ibvv", Start: 14.64, End: 14.84}}},
		{Words: []transcribe.Word{{Text: "ibvvuk", Start: 1.89, End: 2.22}}},
	}
	if got := mergeTranscripts(chunks, results); got != "ibvvuk" {
		t.Errorf("mergeTranscripts = %q, want full word %q", got, "ibvvuk")
	}
}

func TestMergeTranscriptsSimilarWordConflict(t *testing.T) {
	// Real timestamps: centers differ by exactly 0.1s, which floating point
	// can land just above the tolerance.
	chunks := []audioChunk{{start: 25.7, end: 40.7, pad: 0.1}, {start: 38.2, end: 53.2, pad: 0.1}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "pauses", Start: 12.3, End: 13.0}, // abs 37.9-38.6
		}},
		{Words: []transcribe.Word{
			{Text: "causes", Start: 0.0, End: 0.5}, // abs 38.1-38.6
		}},
	}
	if got := mergeTranscripts(chunks, results); got != "pauses" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "pauses")
	}
}

func TestSimilarWords(t *testing.T) {
	cases := []struct {
		a, b string
		want bool
	}{
		{"pauses", "causes", true},
		{"hello", "hello", true},
		{"abc", "abd", false},  // too short: distinct short words must not merge
		{"car", "cart", false}, // fragments are handled by isFragment, not here
		{"qlywhm", "sbmxxq", false},
		{"shimmer", "shimmers", true},
		{"cat", "dog", false},
		{"a", "b", false},
		{"天气", "今天", false}, // rune length 2, not similar
		{"天", "太", false},   // single rune CJK must never merge as similar
	}
	for _, c := range cases {
		if got := similarWords(c.a, c.b); got != c.want {
			t.Errorf("similarWords(%q, %q) = %v, want %v", c.a, c.b, got, c.want)
		}
	}
}

func TestMergeTranscriptsKeepsOrderWithDriftedEarlyCopy(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 12.649, end: 17.2}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "first", Start: 12.676, End: 12.95},
			{Text: "second", Start: 13.024, End: 13.466},
		}},
		{Words: []transcribe.Word{
			{Text: "second", Start: 0.0, End: 0.421}, // abs 12.649, drifted early and clipped
		}},
	}
	if got := mergeTranscripts(chunks, results); got != "first second" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "first second")
	}
}

func TestTranscriptSeparator(t *testing.T) {
	cases := []struct {
		lang string
		want string
	}{
		{"en-US", " "},
		{"fr", " "},
		{"ko-KR", " "},
		{"cmn-CN", ""},
		{"zh", ""},
		{"zh-Hant-TW", ""},
		{"yue-Hant-HK", ""},
		{"ja-JP", ""},
		{"th-TH", ""},
		{"lo-LA", ""},
		{"km-KH", ""},
		{"my-MM", ""},
		{"", " "},
	}
	for _, c := range cases {
		if got := transcriptSeparator(c.lang); got != c.want {
			t.Errorf("transcriptSeparator(%q) = %q, want %q", c.lang, got, c.want)
		}
	}
}

func TestMergeTranscriptsJoinWithoutSpaces(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}}
	results := []*transcribe.Result{{Words: []transcribe.Word{
		{Text: "今", Start: 0.1, End: 0.3},
		{Text: "天", Start: 0.3, End: 0.5},
	}}}
	if got := mergeTranscriptsJoin(chunks, results, transcriptSeparator("cmn-CN")); got != "今天" {
		t.Errorf("mergeTranscriptsJoin CJK = %q, want %q", got, "今天")
	}
}

func TestMergeTranscriptsCJKRepeatedChars(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{
			{Text: "天", Start: 13.0, End: 13.3},
			{Text: "天", Start: 13.4, End: 13.7},
		}},
		{Words: []transcribe.Word{
			{Text: "天", Start: 0.0, End: 0.3},
			{Text: "天", Start: 0.4, End: 0.7},
		}},
	}
	if got := mergeTranscriptsJoin(chunks, results, transcriptSeparator("zh")); got != "天天" {
		t.Errorf("mergeTranscriptsJoin = %q, want %q", got, "天天")
	}
}

func TestMergeTranscriptsSkipsMissingChunks(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}, {start: 26, end: 32}}
	results := []*transcribe.Result{
		{Words: []transcribe.Word{{Text: "one", Start: 1, End: 1.4}}},
		nil,
		{Words: []transcribe.Word{{Text: "three", Start: 1, End: 1.5}}},
	}
	if got := mergeTranscripts(chunks, results); got != "one three" {
		t.Errorf("mergeTranscripts = %q, want %q", got, "one three")
	}
}

func TestMergeTranscriptsTextFallback(t *testing.T) {
	chunks := []audioChunk{{start: 0, end: 15}, {start: 13, end: 28}}
	results := []*transcribe.Result{
		{Text: "no timings here"},
		nil,
	}
	if got := mergeTranscripts(chunks, results); got != "no timings here" {
		t.Errorf("mergeTranscripts = %q, want text fallback", got)
	}
}

func TestMergeTranscriptsEmpty(t *testing.T) {
	if got := mergeTranscripts(nil, nil); got != "" {
		t.Errorf("mergeTranscripts = %q, want empty", got)
	}
}
