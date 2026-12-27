package transcribe

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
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
	return res, nil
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
