package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ogpourya/vox/transcribe"
)

func TestValidRate(t *testing.T) {
	cases := []struct {
		rate float64
		want bool
	}{
		{0.25, true},
		{1.0, true},
		{4.0, true},
		{0.24, false},
		{4.01, false},
		{0, false},
		{math.NaN(), false},
		{math.Inf(1), false},
		{math.Inf(-1), false},
	}
	for _, c := range cases {
		if got := validRate(c.rate); got != c.want {
			t.Errorf("validRate(%v) = %v, want %v", c.rate, got, c.want)
		}
	}
}

func TestLangFromVoice(t *testing.T) {
	cases := []struct{ voice, want string }{
		{"en-US-Casual-K", "en-US"},
		{"en-IN-Chirp-HD-D", "en-IN"},
		{"fr-FR-Standard-A", "fr-FR"},
		{"bogus", "en-US"},
		{"", "en-US"},
	}
	for _, c := range cases {
		if got := langFromVoice(c.voice); got != c.want {
			t.Errorf("langFromVoice(%q) = %q, want %q", c.voice, got, c.want)
		}
	}
}

func TestIsSTTInput(t *testing.T) {
	dir := t.TempDir()
	audio := filepath.Join(dir, "talk.mp3")
	if err := os.WriteFile(audio, []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	text := filepath.Join(dir, "notes.txt")
	if err := os.WriteFile(text, []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	sub := filepath.Join(dir, "sub")
	if err := os.Mkdir(sub, 0755); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		args []string
		want bool
	}{
		{"missing audio path still routes to STT for a clear error", []string{filepath.Join(dir, "missing.mp3")}, true},
		{"existing audio file", []string{audio}, true},
		{"existing regular file", []string{text}, true},
		{"directory is never audio", []string{sub}, false},
		{"plain text is spoken", []string{"hey there buddy"}, false},
		{"empty arg ignored", []string{""}, false},
		{"mixed text and audio routes to STT", []string{"hello", audio}, true},
	}
	for _, c := range cases {
		if got := isSTTInput(c.args); got != c.want {
			t.Errorf("%s: isSTTInput(%q) = %v, want %v", c.name, c.args, got, c.want)
		}
	}
}

func TestUniqueFiles(t *testing.T) {
	got := uniqueFiles([]string{"a.mp3", "b.mp3", "a.mp3"})
	if len(got) != 2 || got[0] != "a.mp3" || got[1] != "b.mp3" {
		t.Errorf("uniqueFiles = %q, want [a.mp3 b.mp3]", got)
	}
	// Same file via different spellings is still one file.
	got = uniqueFiles([]string{"a/talk.mp3", "./a/talk.mp3"})
	if len(got) != 1 || got[0] != "a/talk.mp3" {
		t.Errorf("uniqueFiles with ./ prefix = %q, want [a/talk.mp3]", got)
	}
}

func TestResultKeys(t *testing.T) {
	got := resultKeys([]string{"a/talk.mp3", "b/other.mp3"})
	if got[0] != "talk.mp3" || got[1] != "other.mp3" {
		t.Errorf("distinct basenames: got %q", got)
	}

	got = resultKeys([]string{"a/talk.mp3", "b/talk.mp3"})
	if got[0] != "a/talk.mp3" || got[1] != "b/talk.mp3" {
		t.Errorf("colliding basenames must keep full paths, got %q", got)
	}
}

func TestChunkRetryWait(t *testing.T) {
	// Server-specified delays are honored exactly (no jitter), capped at 1m.
	if got := chunkRetryWait(1, &transcribe.APIError{StatusCode: 429, RetryAfter: 34 * time.Second}); got != 34*time.Second {
		t.Errorf("server RetryAfter 34s: got %v, want exactly 34s", got)
	}
	if got := chunkRetryWait(1, &transcribe.APIError{StatusCode: 429, RetryAfter: 10 * time.Minute}); got != time.Minute {
		t.Errorf("server RetryAfter 10m: got %v, want capped 1m", got)
	}
	// Fallback waits stay jittered within [wait/2, wait].
	for attempt := 1; attempt <= 3; attempt++ {
		base := time.Duration(attempt) * time.Second
		got := chunkRetryWait(attempt, &transcribe.APIError{StatusCode: 500})
		if got < base/2 || got > base {
			t.Errorf("attempt %d fallback = %v, want in [%v, %v]", attempt, got, base/2, base)
		}
	}
}

func TestChunkErrorClassification(t *testing.T) {
	if transcribe.IsRetryable(&transcribe.APIError{StatusCode: 400, Body: "bad lang"}) {
		t.Error("400 client errors must not be retried")
	}
	if transcribe.IsRetryable(fmt.Errorf("ffmpeg error: exit status 1")) {
		t.Error("local ffmpeg failures must not be retried")
	}
	if !transcribe.IsRetryable(&transcribe.APIError{StatusCode: 429}) {
		t.Error("429 must be retried")
	}
	if !transcribe.IsRetryable(&transcribe.APIError{StatusCode: 500}) {
		t.Error("500 must be retried")
	}
	if !transcribe.IsRetryable(&transcribe.TransportError{Err: fmt.Errorf("EOF")}) {
		t.Error("transport errors must be retried")
	}
}
