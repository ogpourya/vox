package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

const (
	chunkDuration = 15.0
	chunkOverlap  = 2.0
)

const (
	audioSampleRate  = 16000
	bytesPerSecond   = audioSampleRate * 2 // s16le mono
	chunkBytes       = int(chunkDuration) * bytesPerSecond
	strideBytes      = int(chunkDuration-chunkOverlap) * bytesPerSecond
	snapWindowBytes  = bytesPerSecond / 2  // 0.5s lookback for a quiet cut point
	energyFrameBytes = bytesPerSecond / 50 // 20ms energy frames
	// Buffer half a second past a full chunk before cutting it, so a file
	// ending just after a 15s boundary lands in that chunk instead of a tiny
	// extra tail chunk (which would cost a whole API request).
	tailSlackBytes = bytesPerSecond / 2
	// chunkPadSeconds of leading silence stops STT garbling the clipped word
	// a chunk starts on; word timestamps come back relative to the padded file.
	chunkPadSeconds = 0.1
	chunkPadBytes   = int(chunkPadSeconds * bytesPerSecond)
)

// chunkSpan is a time range of the input audio, in seconds.
type chunkSpan struct{ start, end float64 }

// audioChunk is one split WAV segment of the input audio.
type audioChunk struct {
	path  string
	start float64
	end   float64
	pad   float64 // leading silence prepended to the chunk file, seconds
}

// splitChunks decodes file once to 16kHz mono s16le and writes overlapping
// 15s WAV chunks (13s stride, final chunk up to 15.5s), returning them in
// order with source ranges.
func splitChunks(ctx context.Context, file, dir string) ([]audioChunk, error) {
	cmd := exec.CommandContext(ctx, "ffmpeg",
		"-v", "error",
		"-i", file,
		"-vn",
		"-f", "s16le",
		"-c:a", "pcm_s16le",
		"-ar", fmt.Sprint(audioSampleRate),
		"-ac", "1",
		"-",
	)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg pipe error: %w", err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("ffmpeg start failed: %w", err)
	}

	var chunks []audioChunk
	readBuf := make([]byte, 32*1024)
	// One reusable buffer: compacting the overlap after each chunk avoids
	// reallocating a ~0.5MB slice per emitted chunk.
	buf := make([]byte, 0, chunkBytes+tailSlackBytes+len(readBuf))
	chunkStart := 0 // byte offset of buf[0] in the decoded stream
	total := 0
	lastEnd := 0
	nextIdx := 0
	emit := func(pcm []byte) error {
		path := filepath.Join(dir, fmt.Sprintf("chunk_%05d.wav", nextIdx))
		nextIdx++
		start := float64(chunkStart) / bytesPerSecond
		end := float64(chunkStart+len(pcm)) / bytesPerSecond
		if err := writeWAV(path, chunkPadBytes, pcm); err != nil {
			return err
		}
		chunks = append(chunks, audioChunk{path: path, start: start, end: end, pad: chunkPadSeconds})
		return nil
	}

	var readErr error
	for {
		n, rerr := io.ReadFull(stdout, readBuf)
		if n%2 != 0 {
			n--
		}
		if n > 0 {
			buf = append(buf, readBuf[:n]...)
			total += n
			for len(buf) >= chunkBytes+tailSlackBytes {
				if err := emit(buf[:chunkBytes]); err != nil {
					_ = cmd.Process.Kill()
					_ = cmd.Wait()
					return nil, err
				}
				lastEnd = chunkStart + chunkBytes
				drop := quietestStart(buf, strideBytes)
				remaining := len(buf) - drop
				copy(buf, buf[drop:])
				buf = buf[:remaining]
				chunkStart += drop
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			readErr = rerr
			_ = cmd.Process.Kill()
			break
		}
	}
	waitErr := cmd.Wait()
	if readErr != nil {
		return nil, fmt.Errorf("failed to read ffmpeg output: %w", readErr)
	}
	if waitErr != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = waitErr.Error()
		}
		return nil, fmt.Errorf("ffmpeg decoding failed: %s", msg)
	}
	if total > lastEnd {
		if err := emit(buf); err != nil {
			return nil, err
		}
	}
	if len(chunks) == 0 {
		return nil, fmt.Errorf("no audio chunks created")
	}
	return chunks, nil
}

// quietestStart finds the lowest-energy 20ms frame up to snapWindowBytes
// before the planned chunk start, so chunks tend to begin between words
// instead of inside them. It returns planned when the window has no clear
// quiet dip (e.g. constant tone), keeping chunk timing stable.
func quietestStart(buf []byte, planned int) int {
	windowStart := planned - snapWindowBytes
	if windowStart < 0 {
		windowStart = 0
	}
	var total, best int64
	best = -1
	bestPos := planned
	count := 0
	for pos := windowStart; pos+energyFrameBytes <= planned; pos += energyFrameBytes {
		var e int64
		for i := pos; i < pos+energyFrameBytes; i += 2 {
			s := int64(int16(binary.LittleEndian.Uint16(buf[i : i+2])))
			e += s * s
		}
		total += e
		count++
		if best < 0 || e < best {
			best = e
			bestPos = pos
		}
	}
	if count == 0 || total == 0 || best*int64(count)*2 >= total {
		return planned
	}
	return bestPos
}

// writeWAV writes padBytes of silence followed by PCM s16le mono 16kHz
// samples as a standard 44-byte WAV.
func writeWAV(path string, padBytes int, pcm []byte) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	dataSize := padBytes + len(pcm)
	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(36+dataSize))
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1)
	binary.LittleEndian.PutUint16(hdr[22:24], 1)
	binary.LittleEndian.PutUint32(hdr[24:28], audioSampleRate)
	binary.LittleEndian.PutUint32(hdr[28:32], bytesPerSecond)
	binary.LittleEndian.PutUint16(hdr[32:34], 2)
	binary.LittleEndian.PutUint16(hdr[34:36], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(dataSize))
	if _, err := f.Write(hdr[:]); err != nil {
		f.Close()
		return err
	}
	if padBytes > 0 {
		if _, err := f.Write(make([]byte, padBytes)); err != nil {
			f.Close()
			return err
		}
	}
	if _, err := f.Write(pcm); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
