# How lecturescribe works

## 1. Audio preparation (`audio.py`)

Speech models expect 16 kHz mono audio. `prepare_wav` returns the input file
unchanged when it is already a 16 kHz, mono, 16-bit WAV. Other WAV files are
resampled (with ffmpeg when available, otherwise a linear-interpolation
resampler), and every other format goes through:

```
ffmpeg -nostdin -i INPUT -vn -ac 1 -ar 16000 -c:a pcm_s16le OUTPUT.wav
```

## 2. Silence detection

`stream_energies` reads the WAV in 30 ms frames and computes loudness in dBFS:
`10 * log10(mean(sample^2))`. Frames under -40 dBFS for at least 0.4 s form a
silence. Reading frame by frame keeps memory flat for a one-hour recording.

## 3. Chunk planning and stitching (`chunking.py`)

For each 30 s chunk the planner looks for the latest silence whose midpoint
lies in the last 6 s of the chunk. If it finds one it cuts there (no overlap
needed, because nobody is speaking). If not, it cuts at 30 s and starts the
next chunk 2 s earlier.

When chunks overlap, a word can be heard twice. `stitch` takes the middle of
the overlap as the cut point and keeps each word only from the chunk where the
word's midpoint falls on the correct side, then drops any remaining duplicate
at the seam (same text, overlapping times).

## 4. Backends (`backends.py`)

Every backend implements `transcribe(path, language, offset) -> Transcript`
with times relative to the chunk. Heavy libraries are imported only inside the
backend that needs them, so `import lecturescribe` stays fast and the tests
never download a model.

- **faster-whisper**: `WhisperModel(model, device, compute_type)` and
  `transcribe(..., word_timestamps=True, temperature=0)`. Samples are passed as
  a NumPy array so faster-whisper does not need to decode the file itself.
- **cohere**: follows the Cohere Transcribe 2 model card:
  `processor.apply_transcription_request(audio, language=..., transcript_mode=...)`,
  `model.generate(**inputs, return_alignment_logits=True)` and
  `processor.align_word_timestamps(...)` for word times.
- **transformers**: the `automatic-speech-recognition` pipeline with
  `return_timestamps="word"`.
- **http**: multipart POST to `/v1/audio/transcriptions` with
  `response_format=verbose_json` and `timestamp_granularities[]=word`.

## 5. Segmentation into subtitle cues

Words are grouped into cues of at most 84 characters (two lines of 42) and 7
seconds. A cue also ends at a pause of 0.8 s or more, or after a sentence once
it has 20 characters. If a cue gets too long, it is split at the last comma in
its second half, so a clause is not separated from its last word.

## 6. Word error rate (`wer.py`)

Both texts are normalised, split into words and aligned with the Levenshtein
dynamic programme:

```
cost[i][j] = min(cost[i-1][j-1] + (ref[i] != hyp[j]),   # match / substitution
                 cost[i-1][j] + 1,                      # deletion
                 cost[i][j-1] + 1)                      # insertion
```

The backtrace counts S, D and I. `WER = (S + D + I) / N`. Several files are
combined by adding counts (corpus WER), never by averaging per-file WERs.
CER is the same calculation on characters.

## 7. Real-time factor

`RTF = processing seconds / audio seconds`. RTF 0.1 means a 60-minute lecture
takes about 6 minutes. The pipeline's RTF includes model loading, so the first
run after a download is slower.
