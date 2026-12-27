package main

import "testing"

func FuzzMergeTextHelpers(f *testing.F) {
	f.Add("pauses", "causes")
	f.Add("hello", "hello")
	f.Add("train", "training")
	f.Add("今天", "今天")
	f.Add("", "")
	f.Fuzz(func(t *testing.T, a, b string) {
		_ = normWord(a)
		_ = isFragment(a, b)
		_ = isClippedOf(a, b)
		_ = similarWords(a, b)
		_ = transcriptSeparator(a)
	})
}
