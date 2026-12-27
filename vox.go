package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ogpourya/vox/transcribe"
	"github.com/ogpourya/vox/tts"
)

const maxConcurrentUploads = 10
const maxRetries = 10

// maxConcurrentFiles caps simultaneous files (each spawns an ffmpeg split).
const maxConcurrentFiles = 4

// maxChunkWait bounds total backoff per chunk so sustained quota errors
// fail in minutes, not tens of minutes.
const maxChunkWait = 2 * time.Minute

// uploadSem caps concurrent transcription uploads process-wide
// (a per-file semaphore would multiply the cap by the file count).
var uploadSem = make(chan struct{}, maxConcurrentUploads)

// fileSem caps concurrent files for the same reason.
var fileSem = make(chan struct{}, maxConcurrentFiles)

// transcribeChunk is a variable so tests can stub the network call.
var transcribeChunk = transcribe.TranscribeWAV

func main() {
	lang := flag.String("lang", "en-US", "Language code (e.g. en-US, fr, es)")
	voice := flag.String("voice", "en-US-Casual-K", "TTS voice name")
	rate := flag.Float64("rate", 1.0, "TTS speaking rate (0.25-4.0)")
	out := flag.String("o", "output.mp3", "TTS output file (saves instead of playing)")
	debug := flag.Bool("debug", false, "Debug mode - show progress and errors")
	help := flag.Bool("help", false, "Show help")
	flag.Parse()

	// Signal-aware context: Ctrl-C stops new work and aborts in-flight
	// ffmpeg/uploads/sleeps instead of abandoning temp files.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if *help {
		printHelp()
		return
	}

	if !isStdinPiped() {
		// No stdin: plain text means TTS, audio files mean STT.
		if flag.NArg() > 0 && !isSTTInput(flag.Args()) {
			if !explicitFlag("lang") {
				*lang = langFromVoice(*voice)
			}
			runTTS(ctx, strings.Join(flag.Args(), " "), *voice, *lang, *out, *rate, explicitFlag("o"), *debug)
			return
		}
	}

	checkFFmpegAndProbe()

	files := getFilesFromArgsOrStdin()
	if len(files) == 0 {
		printHelp()
		return
	}
	files = uniqueFiles(files)

	for _, f := range files {
		if _, err := os.Stat(f); err != nil {
			if os.IsNotExist(err) {
				fmt.Fprintf(os.Stderr, "Error: file not found: %s\n", f)
			} else {
				fmt.Fprintf(os.Stderr, "Error: cannot access file %s: %v\n", f, err)
			}
			os.Exit(1)
		}
	}

	type fileResult struct {
		key  string
		text *string
		err  error
	}

	fileResultsChan := make(chan fileResult, len(files))
	var wg sync.WaitGroup

	startTotal := time.Now()
	keys := resultKeys(files)

	for i, file := range files {
		wg.Add(1)
		go func(idx int, f string) {
			defer wg.Done()
			select {
			case fileSem <- struct{}{}:
				defer func() { <-fileSem }()
			case <-ctx.Done():
				fileResultsChan <- fileResult{key: keys[idx], err: ctx.Err()}
				return
			}
			if *debug {
				fmt.Fprintf(os.Stderr, "🚀 Starting file: %s\n", f)
			}

			text, err := processFileFast(ctx, f, *lang, *debug)

			fileResultsChan <- fileResult{
				key:  keys[idx],
				text: text,
				err:  err,
			}
		}(i, file)
	}

	wg.Wait()
	close(fileResultsChan)

	if *debug {
		fmt.Fprintf(os.Stderr, "✅ Total time taken: %v\n", time.Since(startTotal))
	}

	results := make(map[string]*string)
	var failed []string
	for res := range fileResultsChan {
		results[res.key] = res.text
		if res.err != nil {
			failed = append(failed, res.key)
			fmt.Fprintf(os.Stderr, "Error: %s: %v\n", res.key, res.err)
		}
	}

	printJSON(results)

	if len(failed) > 0 {
		os.Exit(1)
	}
}

func processFileFast(ctx context.Context, file, lang string, debug bool) (*string, error) {
	tmpDir, err := os.MkdirTemp("", "vox_chunks_*")
	if err != nil {
		return nil, fmt.Errorf("failed to make temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	if debug {
		fmt.Fprintf(os.Stderr, "🔪 Splitting audio %s...\n", file)
	}

	chunks, err := splitChunks(ctx, file, tmpDir)
	if err != nil {
		return nil, err
	}

	type chunkResult struct {
		index int
		res   *transcribe.Result
		err   error
	}

	resultsChan := make(chan chunkResult, len(chunks))
	var chunkWg sync.WaitGroup

	for i, chunk := range chunks {
		chunkWg.Add(1)

		go func(idx int, path string) {
			defer chunkWg.Done()
			var res *transcribe.Result
			var err error
			var waited time.Duration

		retry:
			for attempt := 1; attempt <= maxRetries; attempt++ {
				// Hold an upload slot only for the request, not for backoff,
				// so a rate-limited chunk doesn't block healthy ones.
				select {
				case uploadSem <- struct{}{}:
				case <-ctx.Done():
					err = ctx.Err()
					break retry
				}
				// Chunks are already 16kHz mono: no redundant re-encode.
				res, err = transcribeChunk(ctx, path, lang)
				<-uploadSem
				if err == nil {
					break
				}

				// Permanent failures (bad lang, bad audio) fail fast.
				if !transcribe.IsRetryable(err) {
					if debug {
						fmt.Fprintf(os.Stderr, "❌ Chunk %d failed (not retrying): %v\n", idx, err)
					}
					break
				}

				if attempt == maxRetries {
					break
				}
				wait := chunkRetryWait(attempt, err)
				if waited+wait > maxChunkWait {
					if debug {
						fmt.Fprintf(os.Stderr, "❌ Chunk %d giving up after %v of backoff: %v\n", idx, waited, err)
					}
					break
				}
				if debug {
					fmt.Fprintf(os.Stderr, "🔄 Retry %d/%d for chunk %d in %v: %v\n", attempt+1, maxRetries, idx, wait, err)
				}

				select {
				case <-ctx.Done():
					err = ctx.Err()
					break retry
				case <-time.After(wait):
					waited += wait
				}
			}

			resultsChan <- chunkResult{index: idx, res: res, err: err}
		}(i, chunk.path)
	}

	chunkWg.Wait()
	close(resultsChan)

	ordered := make([]*transcribe.Result, len(chunks))
	var errs []string
	var firstErr error

	for res := range resultsChan {
		if res.err != nil {
			errs = append(errs, fmt.Sprintf("chunk %d", res.index))
			if firstErr == nil {
				firstErr = res.err
			}
			// We just leave this index empty in ordered
		} else {
			ordered[res.index] = res.res
		}
	}

	if len(errs) == len(chunks) {
		return nil, fmt.Errorf("failed to transcribe all %d chunks: %v", len(chunks), firstErr)
	}

	// Partial failures return what succeeded; total failure errors out above.
	if len(errs) > 0 && debug {
		log.Printf("⚠️ Warning: Failed to transcribe chunks: %v (skipping them)", errs)
	}

	fullText := mergeTranscriptsJoin(chunks, ordered, transcriptSeparator(lang))
	return &fullText, nil
}

// chunkRetryWait returns how long to wait before retrying a failed chunk.
// A server-specified Retry-After is honored exactly (capped at 1m); fallback
// waits are jittered so concurrent chunks don't hammer the shared key in lockstep.
func chunkRetryWait(attempt int, err error) time.Duration {
	var apiErr *transcribe.APIError
	if errors.As(err, &apiErr) && apiErr.RetryAfter > 0 {
		return min(apiErr.RetryAfter, time.Minute)
	}
	wait := time.Second * time.Duration(attempt)
	return wait/2 + time.Duration(rand.Int63n(int64(wait/2)+1))
}

func checkFFmpegAndProbe() {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		fmt.Fprintln(os.Stderr, "Error: ffmpeg not found. Install and add to PATH.")
		os.Exit(1)
	}
}

func isStdinPiped() bool {
	stdinInfo, err := os.Stdin.Stat()
	return err == nil && (stdinInfo.Mode()&os.ModeCharDevice) == 0
}

func explicitFlag(name string) bool {
	set := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == name {
			set = true
		}
	})
	return set
}

// langFromVoice derives the language code from a voice name
// (e.g. en-IN-Chirp-HD-D -> en-IN). Falls back to en-US.
func langFromVoice(voice string) string {
	parts := strings.Split(voice, "-")
	if len(parts) >= 2 && parts[0] != "" && parts[1] != "" {
		return parts[0] + "-" + parts[1]
	}
	return "en-US"
}

// isSTTInput reports whether args look like audio files (existing regular
// file or audio extension) rather than text to speak. Directories never
// count: they cannot be transcribed.
func isSTTInput(args []string) bool {
	audioExts := []string{".mp3", ".wav", ".ogg", ".oga", ".m4a", ".aac", ".flac", ".opus", ".wma", ".aiff", ".aif", ".webm", ".mp4"}
	for _, a := range args {
		if strings.TrimSpace(a) == "" {
			continue
		}
		if info, err := os.Stat(a); err == nil {
			if info.IsDir() {
				continue
			}
			if info.Mode().IsRegular() {
				return true
			}
		}
		lower := strings.ToLower(a)
		for _, ext := range audioExts {
			if strings.HasSuffix(lower, ext) {
				return true
			}
		}
	}
	return false
}

func validRate(rate float64) bool {
	return !math.IsNaN(rate) && rate >= 0.25 && rate <= 4.0
}

func runTTS(ctx context.Context, text, voice, lang, out string, rate float64, save, debug bool) {
	if strings.TrimSpace(text) == "" {
		fmt.Fprintln(os.Stderr, "Error: no text supplied.")
		os.Exit(1)
	}
	if !validRate(rate) {
		fmt.Fprintln(os.Stderr, "Error: rate must be between 0.25 and 4.0.")
		os.Exit(1)
	}

	audio, err := tts.Synthesize(ctx, text, voice, lang, rate)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	// Save mode (-o given): write file, no playback.
	if save {
		if err := os.WriteFile(out, audio, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "Error: failed to write %s: %v\n", out, err)
			os.Exit(1)
		}
		fmt.Printf("Voice : %s\nCreated: %s\n", voice, out)
		return
	}

	// Play mode (no -o): temp file, play, clean up.
	tmp, err := os.CreateTemp("", "vox_play_*.mp3")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(audio); err != nil {
		tmp.Close()
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	tmp.Close()

	if debug {
		fmt.Printf("Voice : %s\n", voice)
	}
	playAudio(ctx, tmpName, debug)
}

func playAudio(ctx context.Context, file string, debug bool) {
	var cmd *exec.Cmd
	if _, err := exec.LookPath("ffplay"); err == nil {
		cmd = exec.CommandContext(ctx, "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", file)
	} else if _, err := exec.LookPath("mpv"); err == nil {
		cmd = exec.CommandContext(ctx, "mpv", "--no-video", file)
	} else {
		fmt.Fprintln(os.Stderr, "Warning: ffplay/mpv not found. Audio will not be played.")
		return
	}
	if debug {
		fmt.Println("Playing...")
	}
	if err := cmd.Run(); err != nil && debug {
		fmt.Fprintf(os.Stderr, "Warning: playback failed: %v\n", err)
	}
}

func getFilesFromArgsOrStdin() []string {
	piped := isStdinPiped()
	var files []string

	if flag.NArg() > 0 && piped {
		fmt.Fprintln(os.Stderr, "Warning: stdin is piped; ignoring command-line arguments.")
	}

	if piped {
		scanner := bufio.NewScanner(os.Stdin)
		scanner.Buffer(make([]byte, 64*1024), 1024*1024)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line != "" {
				files = append(files, line)
			}
		}
		if err := scanner.Err(); err != nil {
			fmt.Fprintf(os.Stderr, "Warning: error reading stdin: %v\n", err)
		}
	} else {
		if flag.NArg() == 0 {
			return nil
		}
		for _, a := range flag.Args() {
			if strings.TrimSpace(a) != "" {
				files = append(files, a)
			}
		}
	}
	return files
}

// resultKeys maps each input file to its JSON output key: the basename,
// unless basenames collide, in which case the full path keeps both results.
func resultKeys(files []string) []string {
	counts := make(map[string]int)
	for _, f := range files {
		counts[filepath.Base(f)]++
	}
	keys := make([]string, len(files))
	for i, f := range files {
		if counts[filepath.Base(f)] > 1 {
			keys[i] = f
		} else {
			keys[i] = filepath.Base(f)
		}
	}
	return keys
}

func uniqueFiles(files []string) []string {
	seen := make(map[string]bool)
	var unique []string
	for _, f := range files {
		clean := filepath.Clean(f)
		if !seen[clean] {
			seen[clean] = true
			unique = append(unique, clean)
		}
	}
	return unique
}

func printJSON(data map[string]*string) {
	out, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		log.Fatalf("Failed to marshal results: %v", err)
	}
	fmt.Println(string(out))
}

func printHelp() {
	fmt.Println(`vox - Speech to text, text to speech

Usage:
  vox [options] file1 file2 ...
        Transcribe audio files to JSON
  vox [options] "text to speak"
        Synthesize speech to an audio file

Options:
  -lang string
        Language code (STT default "en-US"; TTS default matches -voice)
  -voice string
        TTS voice name (default "en-US-Casual-K")
        Voices: https://docs.cloud.google.com/text-to-speech/docs/list-voices-and-types
  -rate float
        TTS speaking rate 0.25-4.0 (default 1.0)
  -o string
        TTS output file (saves instead of playing, default "output.mp3")
  -debug
        Show detailed progress
  -help
        Show help`)
}
