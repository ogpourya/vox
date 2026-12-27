package transcribe

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ogpourya/vox/config"
	"time"
)

func TestBuildSpeechRequest(t *testing.T) {
	audio := []byte{0, 1, 2, 250, 251, 252}
	for _, lang := range []string{"en-US", `quote"lang`} {
		body, err := buildSpeechRequest(audio, lang)
		if err != nil {
			t.Fatal(err)
		}
		var got recordingSpeechRequest
		if err := json.Unmarshal(body, &got); err != nil {
			t.Fatalf("lang %q: invalid JSON body: %v", lang, err)
		}
		if got.Config.LanguageCode != lang || got.Config.Encoding != "LINEAR16" ||
			got.Config.SampleRateHertz != 16000 || !got.Config.EnableWordTimeOffsets {
			t.Errorf("lang %q: config = %+v", lang, got.Config)
		}
		decoded, err := base64.StdEncoding.DecodeString(got.Audio.Content)
		if err != nil || string(decoded) != string(audio) {
			t.Errorf("lang %q: audio content mismatch (%v)", lang, err)
		}
	}
}

func BenchmarkBuildSpeechRequest(b *testing.B) {
	audio := make([]byte, 15*32000)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := buildSpeechRequest(audio, "en-US"); err != nil {
			b.Fatal(err)
		}
	}
}

func TestParseSpeechResponseWithWords(t *testing.T) {
	resp := `{
	  "results": [
	    {"alternatives": [{"transcript": "hello world",
	      "words": [
	        {"startTime": "0.100s", "endTime": "0.400s", "word": "hello"},
	        {"startTime": "0.5s", "endTime": "1s", "word": "world"}
	      ]}]}
	  ]
	}`
	got, err := parseSpeechResponse([]byte(resp))
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "hello world" {
		t.Errorf("Text = %q, want %q", got.Text, "hello world")
	}
	if len(got.Words) != 2 {
		t.Fatalf("got %d words, want 2", len(got.Words))
	}
	if got.Words[0].Text != "hello" || math.Abs(got.Words[0].Start-0.1) > 1e-9 || math.Abs(got.Words[0].End-0.4) > 1e-9 {
		t.Errorf("word 0 = %+v, want hello 0.1-0.4", got.Words[0])
	}
	if got.Words[1].Text != "world" || got.Words[1].Start != 0.5 || got.Words[1].End != 1 {
		t.Errorf("word 1 = %+v, want world 0.5-1", got.Words[1])
	}
}

func TestParseSpeechResponseMultipleResults(t *testing.T) {
	resp := `{"results":[
	  {"alternatives":[{"transcript":"hello","words":[{"startTime":"0s","endTime":"0.5s","word":"hello"}]}]},
	  {"alternatives":[{"transcript":"world","words":[{"startTime":"0.6s","endTime":"1s","word":"world"}]}]}
	]}`
	got, err := parseSpeechResponse([]byte(resp))
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "hello world" {
		t.Errorf("Text = %q, want %q", got.Text, "hello world")
	}
	if len(got.Words) != 2 || got.Words[1].Text != "world" {
		t.Errorf("Words = %+v, want hello+world", got.Words)
	}
}

func TestParseSpeechResponseEmpty(t *testing.T) {
	for _, resp := range []string{"{}", `{"results":[]}`, `{"results":[{"alternatives":[]}]}`} {
		got, err := parseSpeechResponse([]byte(resp))
		if err != nil {
			t.Fatalf("parseSpeechResponse(%q) error: %v", resp, err)
		}
		if got.Text != "" || len(got.Words) != 0 {
			t.Errorf("parseSpeechResponse(%q) = %+v, want empty", resp, got)
		}
	}
}

func TestParseSpeechResponseMalformed(t *testing.T) {
	if _, err := parseSpeechResponse([]byte("not json")); err == nil {
		t.Error("malformed response must error")
	}
}

func TestParseRetryAfter(t *testing.T) {
	if got := parseRetryAfter("30"); got != 30*time.Second {
		t.Errorf("parseRetryAfter(30) = %v", got)
	}
	if got := parseRetryAfter("bogus"); got != 0 {
		t.Errorf("parseRetryAfter(bogus) = %v, want 0", got)
	}
	if got := parseRetryAfter(""); got != 0 {
		t.Errorf("parseRetryAfter(empty) = %v, want 0", got)
	}
}

type recordingSpeechRequest struct {
	Config struct {
		Encoding              string `json:"encoding"`
		SampleRateHertz       int    `json:"sampleRateHertz"`
		LanguageCode          string `json:"languageCode"`
		EnableWordTimeOffsets bool   `json:"enableWordTimeOffsets"`
	} `json:"config"`
	Audio struct {
		Content string `json:"content"`
	} `json:"audio"`
}

// The retry loop must resend the full body: reusing one http.Request
// transmits 0 bytes because the reader is already drained.
func TestTranscribeWAVRetriesWithFullBody(t *testing.T) {
	const wavSize = 8000
	payload := make([]byte, wavSize)
	for i := range payload {
		payload[i] = byte(i)
	}
	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, payload, 0644); err != nil {
		t.Fatal(err)
	}

	var calls atomic.Int32
	var retryBodyLen atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		body, _ := io.ReadAll(r.Body)
		if n == 1 {
			hj, ok := w.(http.Hijacker)
			if !ok {
				t.Error("test server does not support hijacking")
				return
			}
			conn, _, _ := hj.Hijack()
			conn.Close()
			return
		}
		var req recordingSpeechRequest
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("bad request JSON: %v", err)
			return
		}
		if req.Config.Encoding != "LINEAR16" || req.Config.SampleRateHertz != 16000 ||
			req.Config.LanguageCode != "en-US" || !req.Config.EnableWordTimeOffsets {
			t.Errorf("unexpected config: %+v", req.Config)
		}
		decoded, err := base64.StdEncoding.DecodeString(req.Audio.Content)
		if err != nil {
			t.Errorf("audio content not base64: %v", err)
			return
		}
		retryBodyLen.Store(int32(len(decoded)))
		if string(decoded) != string(payload) {
			t.Error("audio content changed on retry")
		}
		fmt.Fprintln(w, `{"results":[{"alternatives":[{"transcript":"hey there","words":[
		  {"startTime":"0s","endTime":"0.5s","word":"hey"},
		  {"startTime":"0.5s","endTime":"1s","word":"there"}]}]}]}`)
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	got, err := TranscribeWAV(context.Background(), wav, "en-US")
	if err != nil {
		t.Fatalf("TranscribeWAV = %v", err)
	}
	if got.Text != "hey there" {
		t.Errorf("TranscribeWAV text = %q, want %q", got.Text, "hey there")
	}
	if len(got.Words) != 2 || got.Words[0].Text != "hey" || got.Words[1].Text != "there" {
		t.Errorf("TranscribeWAV words = %+v, want hey+there", got.Words)
	}
	if calls.Load() != 2 {
		t.Fatalf("server saw %d requests, want 2", calls.Load())
	}
	if retryBodyLen.Load() != wavSize {
		t.Errorf("retry sent %d audio bytes, want full %d", retryBodyLen.Load(), wavSize)
	}
}

func TestTranscribeWAVNoTrailingSleepAfterLastAttempt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Error("test server does not support hijacking")
			return
		}
		conn, _, _ := hj.Hijack()
		conn.Close()
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, []byte{1, 2, 3}, 0644); err != nil {
		t.Fatal(err)
	}

	start := time.Now()
	if _, err := TranscribeWAV(context.Background(), wav, "en-US"); err == nil {
		t.Fatal("want error from closed connections")
	}
	// Three attempts sleep 1s + 2s between them (~3s); sleeping after the
	// final failed attempt too would push this past 5s.
	if elapsed := time.Since(start); elapsed > 4500*time.Millisecond {
		t.Errorf("took %v, want no sleep after the final attempt", elapsed)
	}
}

func TestTranscribeWAVReusesConnectionsAcrossConcurrentChunks(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, []byte{1, 2, 3, 4}, 0644); err != nil {
		t.Fatal(err)
	}
	var newConns atomic.Int32
	const batch = 6
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"results":[{"alternatives":[{"transcript":"x","words":[{"startTime":"0s","endTime":"0.1s","word":"x"}]}]}]}`)
	}))
	srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		if s == http.StateNew {
			newConns.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	runBatch := func() {
		var wg sync.WaitGroup
		for i := 0; i < batch; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				if _, err := TranscribeWAV(context.Background(), wav, "en-US"); err != nil {
					t.Errorf("TranscribeWAV: %v", err)
				}
			}()
		}
		wg.Wait()
	}
	runBatch()
	first := newConns.Load()
	runBatch()
	// The pooled transport keeps all idle connections; the default transport
	// (2 idle per host) would open 4 new connections for the second batch.
	if opened := newConns.Load() - first; opened > 2 {
		t.Errorf("second batch opened %d new connections, want pooled reuse", opened)
	}
}

func TestMalformedOKResponseIsRetryable(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "<html>temporary gateway page</html>")
	}))
	defer srv.Close()
	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, []byte{1, 2, 3}, 0644); err != nil {
		t.Fatal(err)
	}
	_, err := TranscribeWAV(context.Background(), wav, "en-US")
	if err == nil {
		t.Fatal("want error for non-JSON response")
	}
	if !IsRetryable(err) {
		t.Errorf("malformed 200 response must be retryable, got %v", err)
	}
}

func TestTranscribeWAVParsesRetryInfo(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprintln(w, `{"error":{"code":429,"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"5s"}]}}`)
	}))
	defer srv.Close()
	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, []byte{1, 2, 3}, 0644); err != nil {
		t.Fatal(err)
	}
	_, err := TranscribeWAV(context.Background(), wav, "en-US")
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("err = %v, want *APIError", err)
	}
	if apiErr.StatusCode != http.StatusTooManyRequests || apiErr.RetryAfter != 5*time.Second {
		t.Errorf("APIError = %+v, want 429 with RetryAfter 5s", apiErr)
	}
	if !IsRetryable(err) {
		t.Error("429 must be retryable")
	}
}

func TestParseRetryDelay(t *testing.T) {
	body := []byte(`{"error":{"code":429,"message":"Quota exceeded","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"34s"}]}}`)
	if got := parseRetryDelay("", body); got != 34*time.Second {
		t.Errorf("parseRetryDelay from body = %v, want 34s", got)
	}
	if got := parseRetryDelay("7", body); got != 7*time.Second {
		t.Errorf("parseRetryDelay header should win = %v, want 7s", got)
	}
	if got := parseRetryDelay("", []byte("not json")); got != 0 {
		t.Errorf("parseRetryDelay garbage = %v, want 0", got)
	}
}

func TestParseSeconds(t *testing.T) {
	cases := map[string]float64{"1.300s": 1.3, "2s": 2, "0.5s": 0.5, "1.5": 1.5, "garbage": 0, "": 0}
	for in, want := range cases {
		if got := parseSeconds(in); math.Abs(got-want) > 1e-9 {
			t.Errorf("parseSeconds(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestTranscribeConvertsInputToWav(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	in := filepath.Join(t.TempDir(), "input.wav")
	// 44.1kHz stereo input must arrive at the API as 16kHz mono LINEAR16 WAV.
	cmd := exec.Command("ffmpeg", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=44100",
		"-ac", "2", in)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg failed to create input: %v: %s", err, out)
	}

	var gotReq recordingSpeechRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, &gotReq); err != nil {
			t.Errorf("bad request JSON: %v", err)
		}
		fmt.Fprintln(w, `{"results":[{"alternatives":[{"transcript":"tone","words":[{"startTime":"0s","endTime":"1s","word":"tone"}]}]}]}`)
	}))
	defer srv.Close()
	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	res, err := Transcribe(context.Background(), in, "en-US")
	if err != nil {
		t.Fatalf("Transcribe = %v", err)
	}
	if res.Text != "tone" || len(res.Words) != 1 || res.Words[0].Text != "tone" {
		t.Errorf("Transcribe result = %+v, want tone", res)
	}
	if gotReq.Config.Encoding != "LINEAR16" || gotReq.Config.SampleRateHertz != 16000 || gotReq.Config.LanguageCode != "en-US" {
		t.Errorf("config = %+v", gotReq.Config)
	}
	decoded, err := base64.StdEncoding.DecodeString(gotReq.Audio.Content)
	if err != nil {
		t.Fatalf("audio content not base64: %v", err)
	}
	if len(decoded) < 44 || string(decoded[0:4]) != "RIFF" || string(decoded[8:12]) != "WAVE" {
		t.Fatal("converted audio is not a RIFF/WAVE file")
	}
	rate := binary.LittleEndian.Uint32(decoded[24:28])
	channels := binary.LittleEndian.Uint16(decoded[22:24])
	if rate != 16000 || channels != 1 {
		t.Errorf("converted audio = %dHz %d channels, want 16000Hz mono", rate, channels)
	}
}

func TestParseRetryAfterDate(t *testing.T) {
	future := time.Now().Add(time.Hour).UTC().Format(http.TimeFormat)
	if got := parseRetryAfter(future); got <= 0 {
		t.Errorf("parseRetryAfter(future date) = %v, want positive", got)
	}
	past := time.Now().Add(-time.Hour).UTC().Format(http.TimeFormat)
	if got := parseRetryAfter(past); got != 0 {
		t.Errorf("parseRetryAfter(past date) = %v, want 0", got)
	}
}

func TestAPIErrorTruncates(t *testing.T) {
	err := &APIError{StatusCode: 500, Body: strings.Repeat("x", 10000)}
	if got := err.Error(); len(got) > maxErrBody+100 {
		t.Errorf("Error() is %d chars, want bounded", len(got))
	}
	if err.Body != strings.Repeat("x", 10000) {
		t.Error("Error() must not mutate the stored body")
	}
}

func TestParseWebSpeechResponsePicksLongestAlternative(t *testing.T) {
	body := []byte("{\"result\":[]}\n" +
		"{\"result\":[{\"alternative\":[{\"transcript\":\"سلام سلام\",\"confidence\":0.93}," +
		"{\"transcript\":\"سلام سلام این یه تست کامل\"}],\"result_index\":0}]}\n")
	got, err := parseWebSpeechResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if got != "سلام سلام این یه تست کامل" {
		t.Errorf("parseWebSpeechResponse = %q, want longest alternative", got)
	}
}

func TestParseWebSpeechResponseMultipleResults(t *testing.T) {
	body := []byte("{\"result\":[{\"alternative\":[{\"transcript\":\"hello\"}]}," +
		"{\"alternative\":[{\"transcript\":\"world there\"},{\"transcript\":\"world\"}]}]}\n")
	got, err := parseWebSpeechResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if got != "hello world there" {
		t.Errorf("parseWebSpeechResponse = %q, want %q", got, "hello world there")
	}
}

// wavWithSpeech writes 16kHz mono s16le WAV: speech amplitude alternating
// +amp/-amp for the first speechSec seconds, silence for the rest.
func wavWithSpeech(seconds, speechSec float64, amp int16) []byte {
	const rate = 16000
	n := int(seconds * rate)
	pcm := make([]byte, n*2)
	speechN := int(speechSec * rate)
	for i := 0; i < speechN; i++ {
		v := amp
		if i%2 == 0 {
			v = -amp
		}
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(v))
	}
	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(36+len(pcm)))
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1)
	binary.LittleEndian.PutUint16(hdr[22:24], 1)
	binary.LittleEndian.PutUint32(hdr[24:28], rate)
	binary.LittleEndian.PutUint32(hdr[28:32], rate*2)
	binary.LittleEndian.PutUint16(hdr[32:34], 2)
	binary.LittleEndian.PutUint16(hdr[34:36], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(len(pcm)))
	return append(hdr[:], pcm...)
}

func TestHasUncoveredSpeech(t *testing.T) {
	// 2s audio: speech for 1.6s, silence for 0.4s.
	wav := wavWithSpeech(2.0, 1.6, 1000)
	if !hasUncoveredSpeech(wav, []Word{{Text: "hi", Start: 0, End: 0.4}}) {
		t.Error("words covering only 0.4s of 1.6s speech must be flagged")
	}
	if hasUncoveredSpeech(wav, []Word{{Text: "hi", Start: 0, End: 1.6}}) {
		t.Error("words covering all speech must not be flagged")
	}
	silence := wavWithSpeech(2.0, 0, 0)
	if hasUncoveredSpeech(silence, nil) {
		t.Error("silent audio must not be flagged")
	}
	if hasUncoveredSpeech([]byte{1, 2, 3}, nil) {
		t.Error("non-WAV data must not be flagged")
	}
}

func TestTranscribeWAVFallsBackWhenCloudTruncates(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not in PATH")
	}
	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, wavWithSpeech(2.0, 1.6, 1000), 0644); err != nil {
		t.Fatal(err)
	}

	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"results":[{"alternatives":[{"transcript":"سلام","words":[
		  {"startTime":"0s","endTime":"0.4s","word":"سلام"}]}]}]}`)
	}))
	defer cloud.Close()
	var webCalls atomic.Int32
	var gotLang, gotKey, gotType string
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		webCalls.Add(1)
		gotLang = r.URL.Query().Get("lang")
		gotKey = r.URL.Query().Get("key")
		gotType = r.Header.Get("Content-Type")
		fmt.Fprintln(w, `{"result":[]}`)
		fmt.Fprintln(w, `{"result":[{"alternative":[{"transcript":"سلام"},{"transcript":"سلام سلام این یه تست"}]}]}`)
	}))
	defer web.Close()

	oldAPI, oldWeb := apiURLFormat, webSpeechURLFormat
	apiURLFormat = cloud.URL + "?key=%s"
	webSpeechURLFormat = web.URL + "?output=json&lang=%s&key=%s"
	defer func() { apiURLFormat, webSpeechURLFormat = oldAPI, oldWeb }()

	got, err := TranscribeWAV(context.Background(), wav, "fa-IR")
	if err != nil {
		t.Fatalf("TranscribeWAV = %v", err)
	}
	if got.Text != "سلام سلام این یه تست" {
		t.Errorf("Text = %q, want fallback transcript", got.Text)
	}
	if len(got.Words) != 0 {
		t.Errorf("Words = %+v, want none from fallback", got.Words)
	}
	if webCalls.Load() != 1 {
		t.Fatalf("web speech calls = %d, want 1", webCalls.Load())
	}
	if gotLang != "fa-IR" || gotKey != config.APIKey() || gotType != "audio/x-flac; rate=16000" {
		t.Errorf("web request lang=%q key=%q type=%q", gotLang, gotKey, gotType)
	}
}

func TestTranscribeWAVSkipsFallbackWhenComplete(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, wavWithSpeech(2.0, 1.6, 1000), 0644); err != nil {
		t.Fatal(err)
	}
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"results":[{"alternatives":[{"transcript":"full","words":[
		  {"startTime":"0s","endTime":"1.6s","word":"full"}]}]}]}`)
	}))
	defer cloud.Close()
	var webCalls atomic.Int32
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		webCalls.Add(1)
	}))
	defer web.Close()

	oldAPI, oldWeb := apiURLFormat, webSpeechURLFormat
	apiURLFormat = cloud.URL + "?key=%s"
	webSpeechURLFormat = web.URL + "?lang=%s&key=%s"
	defer func() { apiURLFormat, webSpeechURLFormat = oldAPI, oldWeb }()

	got, err := TranscribeWAV(context.Background(), wav, "en-US")
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "full" || webCalls.Load() != 0 {
		t.Errorf("Text=%q webCalls=%d, want no fallback", got.Text, webCalls.Load())
	}
}

func TestTranscribeWAVCanceledContext(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(10 * time.Second)
	}))
	defer srv.Close()

	old := apiURLFormat
	apiURLFormat = srv.URL + "?key=%s"
	defer func() { apiURLFormat = old }()

	wav := filepath.Join(t.TempDir(), "chunk.wav")
	if err := os.WriteFile(wav, []byte{1, 2, 3}, 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TranscribeWAV(ctx, wav, "en-US"); err == nil {
		t.Error("canceled context must fail, not block on the server")
	}
}
