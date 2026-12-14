# Speech to Text in Python: Lecture Transcriber with Timestamps and WER Scoring

[![CI](https://github.com/GetProjectsIdea/Speech-To-Text-Python-Lecture-Transcriber/actions/workflows/ci.yml/badge.svg)](https://github.com/GetProjectsIdea/Speech-To-Text-Python-Lecture-Transcriber/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20to%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

`lecturescribe` is a **speech to text Python** project that turns a recorded lecture into:

- a transcript with **word-level timestamps** (JSON),
- **SRT and WebVTT subtitles** with two-line, 42-character cues,
- **searchable Markdown study notes** with a keyword index and clickable YouTube timestamps,
- a **word error rate (WER)** score against a reference transcript, with an S/D/I alignment.

It runs **open-weight models on your own machine**, so lecture audio never leaves your laptop:

| Backend | Models | Install |
|---|---|---|
| `faster-whisper` | Whisper tiny / base / small / medium / large-v3 (CPU or GPU) | `pip install -e ".[whisper]"` |
| `cohere` | Cohere Transcribe 2 (2B) and Transcribe 2 Nano (450M), Apache 2.0 | `pip install -e ".[cohere]"` (Python 3.11+) |
| `transformers` | any Hugging Face model that works with the ASR pipeline | `pip install -e ".[transformers]"` |
| `http` | any OpenAI-compatible `/v1/audio/transcriptions` server (for example vLLM) | built in |
| `mock` | scripted transcripts for tests and the offline demo | built in |

The core package has **no dependencies**: the WER maths, WAV handling, chunking, subtitle writer and notes generator are plain Python, so you can read and explain every line in a viva.

Full tutorial: https://getprojects.org/speech-to-text-python/

## Quick start (no model download)

```bash
git clone https://github.com/GetProjectsIdea/Speech-To-Text-Python-Lecture-Transcriber.git
cd Speech-To-Text-Python-Lecture-Transcriber
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
lecturescribe demo                                     # synthetic lecture, two simulated models
python -m pytest                                       # 394 tests, all offline
```

Demo output (the two models are **simulated** by a mock backend; their WER is not a measurement of any real model):

```
#  Model                            WER      CER   Sub   Del   Ins      RTF
1  mock:demo-large (simulated)    2.57%    1.55%     4     2     2   0.0006
2  mock:demo-small (simulated)   14.15%    5.59%    26     8    10   0.0007

chunks: 5 (4 cut inside silence)
search 'binary search': 5 hits at 00:04, 00:09, 01:17, 01:29, 02:03
```

## Screenshots

![lecturescribe pipeline: prepare, find silences, plan chunks, transcribe, stitch, segment](docs/screenshots/architecture.webp)

![Offline demo and a real comparison of Whisper and Cohere Transcribe 2 models](docs/screenshots/cli-terminal.webp)

![SRT subtitles, phrase search and WER on real speech](docs/screenshots/subtitles-search-wer.webp)

![Word error rate on real speech for five open-weight models](docs/screenshots/wer-comparison.webp)

## Transcribe a real lecture

```bash
pip install -e ".[whisper]"
lecturescribe transcribe lecture.mp3 -m small.en --device cpu --compute-type int8 -o out
# out/lecture.json  out/lecture.srt  out/lecture.vtt  out/lecture.txt  out/lecture.notes.md
```

MP3, M4A, OGG and video files need [ffmpeg](https://ffmpeg.org/) on your PATH; 16 kHz mono WAV works without it.

With Cohere Transcribe 2 (Python 3.11+, about 1 GB download for Nano):

```bash
pip install -e ".[cohere]"
lecturescribe transcribe lecture.wav -b cohere -m transcribe-2-nano --language en
lecturescribe transcribe lecture.wav -b cohere -m transcribe-2 --mode clean   # drop "uh", repeats
```

Against a local or hosted OpenAI-compatible server (the key is read from an environment variable and never written to disk):

```bash
lecturescribe transcribe lecture.wav -b http --url http://localhost:8000/v1 -m cohere-transcribe-2.0
lecturescribe transcribe lecture.wav -b http --url https://api.example.com/v1 -m some-model --api-key-env STT_API_KEY
```

## Score accuracy with WER

```bash
lecturescribe score examples/reference.txt examples/hypothesis.txt --show-alignment
lecturescribe transcribe lecture.wav --reference lecture-reference.txt     # WER after transcribing
lecturescribe compare lecture.wav --reference ref.txt faster-whisper:tiny.en faster-whisper:small.en cohere:transcribe-2-nano
```

`WER = (S + D + I) / N`: substitutions, deletions and insertions in the minimum-edit alignment, divided by the number of reference words. Text is normalised first (case, punctuation, contractions, digits 0 to 10, "Mr." and fillers such as "um"); pass `--strict` to score raw text. The implementation is cross-checked against [jiwer](https://github.com/jitsi/jiwer) in the tests.

### Sample results on real speech

One run on a CPU-only machine (8 vCPU, no GPU), 2 min 20 s of LibriSpeech speech, 303 reference words. Details and caveats: [docs/sample-results.md](docs/sample-results.md).

| Model | WER | RTF |
|---|---|---|
| Cohere Transcribe 2 (2B) | 3.30% | 0.103 |
| Cohere Transcribe 2 Nano (450M) | 3.63% | 0.043 |
| Whisper small.en (faster-whisper, int8) | 5.61% | 0.087 |
| Whisper tiny.en (faster-whisper, int8) | 9.24% | 0.026 |
| Whisper base.en (faster-whisper, int8) | 11.22% | 0.033 |

Rebuild the sample with `python scripts/make_librispeech_sample.py` (needs `pip install pyarrow soundfile`).

## Search and notes

```bash
lecturescribe search out/lecture.json "binary search"
lecturescribe notes out/lecture.json --title "DSA Lecture 7" --video-url "https://www.youtube.com/watch?v=VIDEO_ID"
lecturescribe convert out/lecture.json --to vtt
```

## How long recordings are handled

1. Convert to 16 kHz mono WAV (ffmpeg) only when needed.
2. Measure loudness in 30 ms frames while streaming the file, and find silences (below -40 dBFS for at least 0.4 s; use `--silence-db -35` in a noisy room).
3. Plan 30 s chunks; snap each cut to the latest silence in the last 6 s, otherwise overlap chunks by 2 s.
4. Transcribe each chunk, shift its word times by the chunk start, and stitch: inside an overlap a word is kept from the chunk where its midpoint falls, and exact seam duplicates are dropped.
5. Regroup words into subtitle cues (at most 84 characters and 7 s, break on pauses, sentence ends, or the last comma).

See [docs/how-it-works.md](docs/how-it-works.md).

## Commands

| Command | What it does |
|---|---|
| `lecturescribe demo` | Offline demo: synthetic lecture audio, two simulated models, all outputs |
| `lecturescribe transcribe AUDIO` | Transcribe and write json, srt, vtt, txt and notes.md (`--reference` adds WER) |
| `lecturescribe compare AUDIO --reference REF MODEL...` | Rank several `backend:model` specs by WER and speed |
| `lecturescribe score REF HYP` | WER, CER, top errors, `--show-alignment`, `--fail-above 0.15` for CI |
| `lecturescribe search JSON QUERY` | Find a word or phrase with timestamps |
| `lecturescribe notes JSON` | Markdown notes with a keyword index |
| `lecturescribe convert JSON --to srt/vtt/txt/md` | Convert a saved transcript |
| `lecturescribe backends` | Show which backends are installed |

## Project structure

```
src/lecturescribe/
  models.py      Word, Segment and Transcript data classes (JSON round trip)
  audio.py       WAV read/write, resampling, ffmpeg conversion, loudness and silence detection
  chunking.py    chunk planning, overlap stitching, subtitle-sized segmentation
  backends.py    mock, faster-whisper, Cohere Transcribe 2, Transformers and HTTP backends
  pipeline.py    prepare -> chunk -> transcribe -> stitch, with real-time factor
  wer.py         normaliser, Levenshtein alignment, WER, CER, MER, alignment printout
  subtitles.py   SRT and WebVTT writer and parser
  notes.py       keyword index, search and Markdown notes
  textio.py      load .txt, .srt, .vtt or .json for scoring
  demo.py        synthetic lecture and simulated models
  cli.py         the lecturescribe command
scripts/make_librispeech_sample.py   real speech sample with a reference transcript
tests/           394 offline tests (no model download, no network)
docs/            how it works, sample results, screenshots
```

## Privacy and responsible use

- Local backends never send audio anywhere. The `http` backend sends audio only to the URL you give it.
- Record and transcribe lectures only with the permission of the speaker and your institution.
- API keys are read from environment variables and are never stored in transcripts or config files.

## License

MIT. See [LICENSE](LICENSE). Model weights have their own licences (Whisper: MIT; Cohere Transcribe 2: Apache 2.0).
