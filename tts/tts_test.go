package tts

import (
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestSynthesizeRetries429(t *testing.T) {
	const audio = "fake-mp3-bytes"
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.Header().Set("Retry-After", "1")
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprintln(w, "quota, try again")
			return
		}
		io.Copy(io.Discard, r.Body)
		fmt.Fprintf(w, `{"audioContent":%q}`, base64.StdEncoding.EncodeToString([]byte(audio)))
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	got, err := Synthesize(context.Background(), "hi", "voice", "en-US", 1.0)
	if err != nil {
		t.Fatalf("Synthesize = %v", err)
	}
	if string(got) != audio {
		t.Errorf("Synthesize = %q, want %q", got, audio)
	}
	if calls.Load() != 2 {
		t.Errorf("server saw %d requests, want 2", calls.Load())
	}
}

func TestSynthesizeRetriesNetworkError(t *testing.T) {
	const audio = "fake-mp3-bytes"
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			hj, ok := w.(http.Hijacker)
			if !ok {
				t.Error("test server does not support hijacking")
				return
			}
			conn, _, _ := hj.Hijack()
			conn.Close()
			return
		}
		io.Copy(io.Discard, r.Body)
		fmt.Fprintf(w, `{"audioContent":%q}`, base64.StdEncoding.EncodeToString([]byte(audio)))
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	got, err := Synthesize(context.Background(), "hi", "voice", "en-US", 1.0)
	if err != nil {
		t.Fatalf("Synthesize = %v", err)
	}
	if string(got) != audio {
		t.Errorf("Synthesize = %q, want %q", got, audio)
	}
	if calls.Load() != 2 {
		t.Errorf("server saw %d requests, want 2", calls.Load())
	}
}

func TestSynthesizeCanceledContext(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(5 * time.Second)
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if _, err := Synthesize(ctx, "hi", "voice", "en-US", 1.0); err == nil {
		t.Fatal("canceled context must fail")
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Errorf("canceled context took %v, want immediate fail", elapsed)
	}
}

func TestRetryWait(t *testing.T) {
	// Fallback 429 (server gave no delay): exponential bases 5s, 10s,
	// 20s, 40s with jitter added on top. Minimum span (jitter=0) is
	// 75s > the 1-minute quota window.
	for i := 0; i < maxAttempts-1; i++ {
		base := 5 * time.Second << i
		if got := retryWait(i, http.StatusTooManyRequests, 0); got < base || got >= 2*base {
			t.Errorf("429 attempt %d: got %v, want in [%v, %v)", i, got, base, 2*base)
		}
	}
	// A server-specified delay is honored exactly (no jitter, no cap
	// here; the caller enforces the total wait budget).
	if got := retryWait(0, http.StatusTooManyRequests, 90*time.Second); got != 90*time.Second {
		t.Errorf("server delay 90s: got %v, want 90s", got)
	}
	if got := retryWait(0, http.StatusInternalServerError, 0); got != time.Second {
		t.Errorf("500 first wait: got %v, want 1s", got)
	}
}

func TestServerDelay(t *testing.T) {
	body := []byte(`{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[` +
		`{"@type":"type.googleapis.com/google.rpc.QuotaFailure"},` +
		`{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"34s"}]}}`)
	if got := serverDelay("", body); got != 34*time.Second {
		t.Errorf("body retryDelay: got %v, want 34s", got)
	}
	if got := serverDelay("7", body); got != 7*time.Second {
		t.Errorf("header wins over body: got %v, want 7s", got)
	}
	if got := serverDelay("", []byte(`{}`)); got != 0 {
		t.Errorf("no delay anywhere: got %v, want 0", got)
	}
}

func TestSynthesize429LongDelayFailsFast(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"error":{"code":429,"message":"quota exceeded","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"3600s"}]}}`)
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	start := time.Now()
	_, err := Synthesize(context.Background(), "hi", "voice", "en-US", 1.0)
	if err == nil {
		t.Fatal("persistent 429 must fail")
	}
	if calls.Load() != 1 {
		t.Errorf("server saw %d requests, want 1 (3600s delay exceeds wait budget)", calls.Load())
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Errorf("took %v, want fail-fast", elapsed)
	}
	if !strings.Contains(err.Error(), "VOX_GOOGLE_API_KEY") {
		t.Errorf("error %q must point at VOX_GOOGLE_API_KEY", err)
	}
}

func TestSynthesizeFailsAfterRetries(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusInternalServerError)
		fmt.Fprintln(w, "boom")
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	if _, err := Synthesize(context.Background(), "hi", "voice", "en-US", 1.0); err == nil {
		t.Error("persistent 500 must fail after retries")
	} else if !strings.Contains(err.Error(), "boom") {
		t.Errorf("error %q must include the server response body", err)
	}
}

func TestSynthesizeClientErrorFailsFast(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprintln(w, "bad voice")
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "/synthesize?key=%s"
	defer func() { apiURLFormat = old }()

	if _, err := Synthesize(context.Background(), "hi", "bogus", "en-US", 1.0); err == nil {
		t.Error("400 must fail")
	}
	if calls.Load() != 1 {
		t.Errorf("400 retried %d times, want exactly 1 request", calls.Load())
	}
}
