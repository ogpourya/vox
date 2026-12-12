package tts

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/ogpourya/vox/config"
)

type ttsRequest struct {
	Input struct {
		Text string `json:"text"`
	} `json:"input"`
	Voice struct {
		LanguageCode string `json:"languageCode"`
		Name         string `json:"name"`
	} `json:"voice"`
	AudioConfig struct {
		AudioEncoding string  `json:"audioEncoding"`
		SpeakingRate  float64 `json:"speakingRate"`
	} `json:"audioConfig"`
}

const (
	maxResponseBytes = 32 << 20 // TTS audio payloads can be large
	maxAttempts      = 5
	// maxTotalWait bounds cumulative backoff per call (mirrors the STT
	// chunk budget in vox.go): a server delay beyond it — e.g. a daily
	// quota — fails fast instead of parking the CLI.
	maxTotalWait = 2 * time.Minute
)

// apiURLFormat builds the TTS request URL from the key. A variable rather
// than the config const directly so tests can redirect it.
var apiURLFormat = config.GoogleTTSAPIURL

func Synthesize(ctx context.Context, text, voice, lang string, rate float64) ([]byte, error) {
	var reqBody ttsRequest
	reqBody.Input.Text = text
	reqBody.Voice.LanguageCode = lang
	reqBody.Voice.Name = voice
	reqBody.AudioConfig.AudioEncoding = "MP3"
	reqBody.AudioConfig.SpeakingRate = rate

	data, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("failed to build TTS request: %w", err)
	}

	url := fmt.Sprintf(apiURLFormat, config.APIKey())
	client := &http.Client{Timeout: 60 * time.Second}

	var resp *http.Response
	var waited time.Duration
	for i := 0; i < maxAttempts; i++ {
		// Fresh body each attempt: a reused reader resends 0 bytes.
		req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("failed to build TTS request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json; charset=utf-8")

		r, err := client.Do(req)
		if err != nil {
			if i+1 < maxAttempts && sleepOrDone(ctx, time.Second*time.Duration(i+1)) {
				continue
			}
			if ctx.Err() != nil {
				return nil, fmt.Errorf("TTS request error: %w", ctx.Err())
			}
			return nil, fmt.Errorf("TTS request error after retries: %w", err)
		}

		// Only rate limits and server errors are worth retrying.
		if r.StatusCode != http.StatusTooManyRequests && r.StatusCode < 500 {
			resp = r
			break
		}
		// Read (not discard) the error body: Google puts the exact
		// quota-reset delay in it as RetryInfo.retryDelay.
		errBody, _ := io.ReadAll(io.LimitReader(r.Body, 8192))
		r.Body.Close()
		if i+1 == maxAttempts {
			return nil, ttsError(r.StatusCode, errBody)
		}
		wait := retryWait(i, r.StatusCode, serverDelay(r.Header.Get("Retry-After"), errBody))
		if waited+wait > maxTotalWait {
			return nil, ttsError(r.StatusCode, errBody)
		}
		if !sleepOrDone(ctx, wait) {
			return nil, fmt.Errorf("TTS request error: %w", ctx.Err())
		}
		waited += wait
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to read TTS response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Google TTS error %d: %s", resp.StatusCode, string(body))
	}

	var result struct {
		AudioContent string `json:"audioContent"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("failed to parse TTS response: %w", err)
	}
	if result.AudioContent == "" {
		return nil, fmt.Errorf("TTS returned empty audio")
	}

	audio, err := base64.StdEncoding.DecodeString(result.AudioContent)
	if err != nil {
		return nil, fmt.Errorf("failed to decode TTS audio: %w", err)
	}
	return audio, nil
}

// retryWait is the backoff before the next attempt. A server-specified
// delay (header or body) is honored exactly. Otherwise a 429 backs off
// exponentially (bases 5s, 10s, 20s, 40s — minimum span 75s, past the
// per-minute quota reset) with jitter added on top so instances sharing
// the built-in key don't retry in lockstep. Other retryable errors use
// a short linear backoff.
func retryWait(attempt, status int, serverDelay time.Duration) time.Duration {
	if serverDelay > 0 {
		return serverDelay
	}
	if status == http.StatusTooManyRequests {
		base := 5 * time.Second << attempt
		return base + time.Duration(rand.Int63n(int64(base)))
	}
	return time.Second * time.Duration(attempt+1)
}

// serverDelay extracts the server-requested wait: the Retry-After
// header if present, else RetryInfo.retryDelay in a Google error body.
func serverDelay(retryAfterHeader string, body []byte) time.Duration {
	if d := parseRetryAfter(retryAfterHeader); d > 0 {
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

// ttsError formats a terminal API failure, including the server's
// message (truncated) and, for quota errors, the own-key remedy.
func ttsError(status int, body []byte) error {
	if len(body) > 512 {
		body = body[:512]
	}
	if status == http.StatusTooManyRequests {
		return fmt.Errorf("Google TTS error %d: %s; quota on the shared built-in key is exhausted — set VOX_GOOGLE_API_KEY to use your own key", status, body)
	}
	return fmt.Errorf("Google TTS error %d: %s", status, body)
}

// sleepOrDone waits d unless ctx is canceled, reporting whether it waited.
func sleepOrDone(ctx context.Context, d time.Duration) bool {
	select {
	case <-ctx.Done():
		return false
	case <-time.After(d):
		return true
	}
}

func parseRetryAfter(header string) time.Duration {
	if secs, err := strconv.Atoi(strings.TrimSpace(header)); err == nil && secs > 0 {
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(header); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}
