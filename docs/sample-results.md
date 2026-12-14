# Sample results on real speech

These numbers come from one run of `lecturescribe compare` on a CPU-only Linux
machine (8 vCPU Intel Xeon, no GPU). They show how to read the output; run the
command on your own audio before you choose a model.

**Audio:** the first 12 utterances of one speaker from the public LibriSpeech
test sample used by Hugging Face (`hf-internal-testing/librispeech_asr_dummy`),
joined with 0.8 s pauses into one 2 min 20 s WAV (303 reference words). Build it
with `python scripts/make_librispeech_sample.py`. LibriSpeech is CC BY 4.0.

**Settings:** 30 s chunks with silence snapping, default normaliser, faster-whisper
1.2.1 with `int8` on CPU and beam size 5, Cohere models through Transformers
5.27.1 in float32 on CPU. RTF (real-time factor) = processing seconds / audio
seconds and includes loading the model from the local cache.

| # | Model | Params | WER | CER | Sub | Del | Ins | RTF |
|---|---|---|---|---|---|---|---|---|
| 1 | Cohere Transcribe 2 (`cohere:transcribe-2`) | 2B | 3.30% | 0.59% | 6 | 4 | 0 | 0.103 |
| 2 | Cohere Transcribe 2 Nano (`cohere:transcribe-2-nano`) | 450M | 3.63% | 0.94% | 7 | 3 | 1 | 0.043 |
| 3 | Whisper small.en (`faster-whisper:small.en`) | 244M | 5.61% | 2.13% | 13 | 2 | 2 | 0.087 |
| 4 | Whisper tiny.en (`faster-whisper:tiny.en`) | 39M | 9.24% | 3.60% | 21 | 4 | 3 | 0.026 |
| 5 | Whisper base.en (`faster-whisper:base.en`) | 74M | 11.22% | 5.31% | 24 | 6 | 4 | 0.033 |

Notes:

- The Cohere results were identical on repeated runs. The faster-whisper results
  moved by up to about two points between runs on this CPU (tiny.en and base.en
  both landed between roughly 9% and 11%, and swapped places), so treat small
  gaps as noise. Score more audio for a stable ranking.
- Most remaining errors are names and old phrases from a 19th-century text
  ("Michael Angelo" written as "Michelangelo" counts as two errors, "Birket",
  "up guards and at em") plus spelling variants such as "recognising" versus
  "recognizing". WER punishes these even when a human would call the
  transcript correct, so always read the alignment (`score --show-alignment`).
- 140 seconds of audio is far too little for a serious benchmark. Use at least
  30 minutes of your own lectures with careful reference transcripts.

Commands:

```bash
python scripts/make_librispeech_sample.py --out samples --count 12
lecturescribe compare samples/librispeech-sample.wav \
  --reference samples/librispeech-sample.reference.txt \
  faster-whisper:tiny.en faster-whisper:base.en faster-whisper:small.en \
  --compute-type int8 --device cpu --format md
# Python 3.11+ with pip install -e ".[cohere]"
lecturescribe compare samples/librispeech-sample.wav \
  --reference samples/librispeech-sample.reference.txt \
  cohere:transcribe-2 cohere:transcribe-2-nano --format md
```
