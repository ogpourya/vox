package transcribe

import "testing"

func FuzzParseSpeechResponse(f *testing.F) {
	f.Add([]byte(`{"results":[{"alternatives":[{"transcript":"hello","words":[{"startTime":"0.1s","endTime":"0.4s","word":"hello"}]}]}]}`))
	f.Add([]byte(`{}`))
	f.Add([]byte(`{"results":[{"alternatives":[]}]}`))
	f.Add([]byte(`not json`))
	f.Fuzz(func(t *testing.T, data []byte) {
		res, err := parseSpeechResponse(data)
		if err != nil {
			return
		}
		if res == nil {
			t.Fatal("nil result with nil error")
		}
	})
}
