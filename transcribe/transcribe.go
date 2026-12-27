package transcribe

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/ogpourya/vox/config"
)

const (
	maxHTTPAttempts = 3
	// maxResponseBytes caps how much of an STT response we buffer.
	maxResponseBytes = 1 << 20
	// maxErrBody is how much of an error response surfaces in Error().
	maxErrBody = 500
)

// apiURLFormat builds the STT request URL from the API key. A variable
// rather than the config const directly so tests can redirect it.
var apiURLFormat = config.GoogleSpeechAPIURL

// webSpeechURLFormat is the classic Google Web Speech endpoint. It shares the
// same key but takes FLAC and returns no word timings. Cloud's fa-IR model
// often stops after the first few words of fast conversational speech while
// this endpoint returns the complete utterance, so it is used as a fallback.
var webSpeechURLFormat = "https://www.google.com/speech-api/v2/recognize?output=json&lang=%s&key=%s"

// httpClient is shared across chunk requests so keep-alive connections are
// reused; the default transport keeps only 2 idle connections per host while
// vox uploads up to 10 chunks concurrently.
var httpClient = func() *http.Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.MaxIdleConns = 32
	tr.MaxIdleConnsPerHost = 16
	tr.IdleConnTimeout = 90 * time.Second
	return &http.Client{Timeout: 60 * time.Second, Transport: tr}
}()

// Word is one recognized word with its time range inside the audio.
type Word struct {
	Text  string
	Start float64 // seconds from the start of the audio
	End   float64
}

// Result is a transcription with word-level timings.
type Result struct {
	Text  string
	Words []Word
}

// APIError is a non-2xx response from the transcription endpoint.
type APIError struct {
	StatusCode int
	Body       string
	// RetryAfter honors the server's Retry-After header (0 if absent).
	RetryAfter time.Duration
}

func (e *APIError) Error() string {
	body := e.Body
	if len(body) > maxErrBody {
		body = body[:maxErrBody] + "…"
	}
	return fmt.Sprintf("Google API error %d: %s", e.StatusCode, body)
}

// TransportError is a network-level failure after our internal retries.
type TransportError struct {
	Err error
}

func (e *TransportError) Error() string { return e.Err.Error() }
func (e *TransportError) Unwrap() error { return e.Err }

// IsRetryable reports whether err is worth retrying at the chunk level:
// rate limits and server errors yes, client errors and local failures no.
func IsRetryable(err error) bool {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		return apiErr.StatusCode == http.StatusTooManyRequests || apiErr.StatusCode >= 500
	}
	var transportErr *TransportError
	return errors.As(err, &transportErr)
}

// Transcribe converts an audio file of any format and transcribes it.
func Transcribe(ctx context.Context, audioPath, lang string) (*Result, error) {
	if _, err := os.Stat(audioPath); err != nil {
		return nil, fmt.Errorf("input audio file error: %w", err)
	}

	tmpWav, err := os.CreateTemp("", "vox_temp_*.wav")
	if err != nil {
		return nil, fmt.Errorf("failed to create temp WAV file: %w", err)
	}
	tmpWavPath := tmpWav.Name()
	tmpWav.Close()
	defer os.Remove(tmpWavPath)

	if err := convertToWav(ctx, audioPath, tmpWavPath); err != nil {
		return nil, err
	}

	return transcribeWavFile(ctx, tmpWavPath, lang)
}

// TranscribeWAV transcribes a WAV file that is already 16kHz mono s16le,
// skipping the redundant ffmpeg conversion (used for pre-split chunks).
func TranscribeWAV(ctx context.Context, wavPath, lang string) (*Result, error) {
	if _, err := os.Stat(wavPath); err != nil {
		return nil, fmt.Errorf("input audio file error: %w", err)
	}
	return transcribeWavFile(ctx, wavPath, lang)
}

type speechConfig struct {
	Encoding              string `json:"encoding"`
	SampleRateHertz       int    `json:"sampleRateHertz"`
	LanguageCode          string `json:"languageCode"`
	EnableWordTimeOffsets bool   `json:"enableWordTimeOffsets"`
}

type speechResponse struct {
	Results []struct {
		Alternatives []struct {
			Transcript string `json:"transcript"`
			Words      []struct {
				StartTime string `json:"startTime"`
				EndTime   string `json:"endTime"`
				Word      string `json:"word"`
			} `json:"words"`
		} `json:"alternatives"`
	} `json:"results"`
}

func transcribeWavFile(ctx context.Context, wavPath, lang string) (*Result, error) {
	audioData, err := os.ReadFile(wavPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read WAV file: %w", err)
	}

	reqBody, err := buildSpeechRequest(audioData, lang)
	if err != nil {
		return nil, fmt.Errorf("failed to encode request: %w", err)
	}

	url := fmt.Sprintf(apiURLFormat, config.APIKey())

	var resp *http.Response
	var lastErr error
	for i := 0; i < maxHTTPAttempts; i++ {
		// Build the request fresh each attempt: reusing one request
		// resends an empty body because the reader is already drained.
		req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(reqBody))
		if err != nil {
			return nil, fmt.Errorf("failed to create HTTP request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")

		resp, lastErr = httpClient.Do(req)
		if lastErr == nil {
			break
		}
		if i+1 == maxHTTPAttempts {
			break
		}
		select {
		case <-ctx.Done():
			return nil, &TransportError{Err: fmt.Errorf("HTTP request error after retries: %w", ctx.Err())}
		case <-time.After(time.Second * time.Duration(i+1)):
		}
	}
	if lastErr != nil {
		return nil, &TransportError{Err: fmt.Errorf("HTTP request error after retries: %w", lastErr)}
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &APIError{
			StatusCode: resp.StatusCode,
			Body:       string(body),
			RetryAfter: parseRetryDelay(resp.Header.Get("Retry-After"), body),
		}
	}

	res, err := parseSpeechResponse(body)
	if err != nil {
		// A 200 with a broken body (proxy page, truncated JSON) is transient.
		return nil, &TransportError{Err: err}
	}
	if hasUncoveredSpeech(audioData, res.Words) {
		if alt, ferr := transcribeWebSpeech(ctx, wavPath, lang); ferr == nil && alt != nil &&
			len([]rune(alt.Text)) > len([]rune(res.Text)) {
			return alt, nil
		}
	}
	return res, nil
}

// transcribeWebSpeech sends the audio as FLAC to the classic Google Web
// Speech endpoint and returns the best (longest) alternative per result.
// The response has no word timings.
func transcribeWebSpeech(ctx context.Context, wavPath, lang string) (*Result, error) {
	flac, err := encodeFLAC(ctx, wavPath)
	if err != nil {
		return nil, err
	}
	reqURL := fmt.Sprintf(webSpeechURLFormat, url.QueryEscape(lang), url.QueryEscape(config.APIKey()))
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, bytes.NewReader(flac))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "audio/x-flac; rate=16000")
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, &TransportError{Err: fmt.Errorf("web speech request error: %w", err)}
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to read web speech response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &APIError{
			StatusCode: resp.StatusCode,
			Body:       string(body),
			RetryAfter: parseRetryDelay(resp.Header.Get("Retry-After"), body),
		}
	}
	text, err := parseWebSpeechResponse(body)
	if err != nil {
		return nil, &TransportError{Err: err}
	}
	return &Result{Text: text}, nil
}

// encodeFLAC transcodes a WAV file to 16kHz mono FLAC bytes via ffmpeg.
func encodeFLAC(ctx context.Context, wavPath string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-i", wavPath,
		"-ar", "16000", "-ac", "1", "-c:a", "flac", "-f", "flac", "-")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("ffmpeg flac encode failed: %v: %s", err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}

// parseWebSpeechResponse reads the newline-delimited JSON from the Web Speech
// endpoint. Each result's alternatives are n-best variants; the longest one is
// the most complete transcription. Multiple lines/results are joined by space.
func parseWebSpeechResponse(body []byte) (string, error) {
	var parts []string
	for _, line := range bytes.Split(body, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var parsed struct {
			Result []struct {
				Alternative []struct {
					Transcript string `json:"transcript"`
				} `json:"alternative"`
			} `json:"result"`
		}
		if err := json.Unmarshal(line, &parsed); err != nil {
			return "", fmt.Errorf("failed to parse web speech response: %w", err)
		}
		for _, r := range parsed.Result {
			best := ""
			for _, alt := range r.Alternative {
				t := strings.TrimSpace(alt.Transcript)
				if len([]rune(t)) > len([]rune(best)) {
					best = t
				}
			}
			if best != "" {
				parts = append(parts, best)
			}
		}
	}
	return strings.Join(parts, " "), nil
}

// hasUncoveredSpeech reports whether the WAV audio still contains clear speech
// energy after the last word the recognizer returned. Cloud STT can stop early
// on long/fast speech while still billing and reporting the full duration.
func hasUncoveredSpeech(wavData []byte, words []Word) bool {
	pcm, ok := wavPCM(wavData)
	if !ok {
		return false
	}
	const frameBytes = 3200 // 100ms of 16-bit mono 16kHz
	frames := len(pcm) / frameBytes
	if frames < 5 {
		return false
	}
	rms := make([]float64, frames)
	maxRMS := 0.0
	for i := 0; i < frames; i++ {
		chunk := pcm[i*frameBytes : (i+1)*frameBytes]
		var sum float64
		for j := 0; j+2 <= len(chunk); j += 2 {
			s := float64(int16(binary.LittleEndian.Uint16(chunk[j : j+2])))
			sum += s * s
		}
		rms[i] = math.Sqrt(sum / float64(frameBytes/2))
		if rms[i] > maxRMS {
			maxRMS = rms[i]
		}
	}
	if maxRMS < 80 {
		return false // silence or quiet room noise only
	}
	lastEnd := 0.0
	for _, w := range words {
		if w.End > lastEnd {
			lastEnd = w.End
		}
	}
	// Estimate the speech level from frames covered by recognized words.
	var coveredSum float64
	coveredN := 0
	for i, r := range rms {
		mid := (float64(i) + 0.5) * 0.1
		for _, w := range words {
			if mid >= w.Start && mid <= w.End {
				coveredSum += r
				coveredN++
				break
			}
		}
	}
	speechRMS := maxRMS
	if coveredN > 0 && coveredSum > 0 {
		speechRMS = coveredSum / float64(coveredN)
	}
	threshold := math.Max(80, 0.2*speechRMS)
	tailStart := lastEnd + 0.25
	loud := 0
	for i, r := range rms {
		if (float64(i)+0.5)*0.1 >= tailStart && r >= threshold {
			loud++
		}
	}
	return loud >= 5 // at least 0.5s of speech-level audio after the last word
}

// wavPCM extracts PCM payload from a 16kHz mono 16-bit RIFF/WAVE file.
func wavPCM(data []byte) ([]byte, bool) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, false
	}
	validFmt := false
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		body := data[pos+8:]
		if size < 0 || size > len(body) {
			size = len(body)
		}
		switch id {
		case "fmt ":
			if size >= 16 {
				audioFormat := binary.LittleEndian.Uint16(body[0:2])
				channels := binary.LittleEndian.Uint16(body[2:4])
				rate := binary.LittleEndian.Uint32(body[4:8])
				bits := binary.LittleEndian.Uint16(body[14:16])
				validFmt = audioFormat == 1 && channels == 1 && rate == 16000 && bits == 16
			}
		case "data":
			if validFmt {
				return body[:size], true
			}
			return nil, false
		}
		pos += 8 + size
		if size%2 == 1 {
			pos++
		}
	}
	return nil, false
}

// buildSpeechRequest encodes the recognize JSON body, streaming the base64
// audio directly into the buffer to avoid a second full-size copy.
func buildSpeechRequest(audioData []byte, lang string) ([]byte, error) {
	cfgJSON, err := json.Marshal(speechConfig{
		Encoding:              "LINEAR16",
		SampleRateHertz:       16000,
		LanguageCode:          lang,
		EnableWordTimeOffsets: true,
	})
	if err != nil {
		return nil, err
	}
	var b bytes.Buffer
	b.Grow(len(cfgJSON) + base64.StdEncoding.EncodedLen(len(audioData)) + 32)
	b.WriteString(`{"config":`)
	b.Write(cfgJSON)
	b.WriteString(`,"audio":{"content":"`)
	enc := base64.NewEncoder(base64.StdEncoding, &b)
	if _, err := enc.Write(audioData); err != nil {
		return nil, err
	}
	if err := enc.Close(); err != nil {
		return nil, err
	}
	b.WriteString(`"}}`)
	return b.Bytes(), nil
}

func parseSpeechResponse(body []byte) (*Result, error) {
	var parsed speechResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("failed to parse response: %w", err)
	}

	res := &Result{}
	var parts []string
	for _, result := range parsed.Results {
		if len(result.Alternatives) == 0 {
			continue
		}
		alt := result.Alternatives[0]
		if transcript := strings.TrimSpace(alt.Transcript); transcript != "" {
			parts = append(parts, transcript)
		}
		for _, w := range alt.Words {
			res.Words = append(res.Words, Word{
				Text:  w.Word,
				Start: parseSeconds(w.StartTime),
				End:   parseSeconds(w.EndTime),
			})
		}
	}
	res.Text = strings.Join(parts, " ")
	return res, nil
}

// parseSeconds reads Google's duration strings ("1.300s", "2s") as seconds.
func parseSeconds(s string) float64 {
	s = strings.TrimSpace(s)
	if d, err := time.ParseDuration(s); err == nil {
		return d.Seconds()
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return f
	}
	return 0
}

// parseRetryDelay extracts the server-requested wait: the Retry-After header
// if present, else RetryInfo.retryDelay in a Google error body (quota resets).
func parseRetryDelay(header string, body []byte) time.Duration {
	if d := parseRetryAfter(header); d > 0 {
		return d
	}
	var parsed struct {
		Error struct {
			Details []struct {
				RetryDelay string `json:"retryDelay"`
			} `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &parsed) != nil {
		return 0
	}
	for _, d := range parsed.Error.Details {
		if delay, err := time.ParseDuration(d.RetryDelay); err == nil && delay > 0 {
			return delay
		}
	}
	return 0
}

func parseRetryAfter(header string) time.Duration {
	if secs, err := strconv.Atoi(strings.TrimSpace(header)); err == nil && secs > 0 {
		return time.Duration(secs) * time.Second
	}
	// Retry-After may also be an HTTP date.
	if t, err := http.ParseTime(header); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

func convertToWav(ctx context.Context, inputPath, outputPath string) error {
	// Suppress ffmpeg output to keep logs clean
	cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-y", "-i", inputPath, "-vn", "-ar", "16000", "-ac", "1", outputPath)

	var stderr bytes.Buffer
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		return fmt.Errorf("ffmpeg error: %v, details: %s", err, stderr.String())
	}
	return nil
}
