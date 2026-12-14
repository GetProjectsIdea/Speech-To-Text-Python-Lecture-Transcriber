"""Build a real speech sample with a reference transcript for WER testing.

Downloads the small public LibriSpeech test file used by Hugging Face for its
own tests (hf-internal-testing/librispeech_asr_dummy, about 9 MB), joins the
first N utterances of one speaker into one WAV with short pauses, and writes
the matching reference transcript.

LibriSpeech (Panayotov et al., 2015) is licensed CC BY 4.0: https://www.openslr.org/12

Usage:
    pip install pyarrow soundfile
    python scripts/make_librispeech_sample.py --out samples --count 12
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lecturescribe.audio import TARGET_RATE, Audio, write_wav  # noqa: E402

URL = ("https://huggingface.co/api/datasets/hf-internal-testing/librispeech_asr_dummy/"
       "parquet/clean/validation/0.parquet")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples")
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--pause", type=float, default=0.8)
    a = ap.parse_args()
    try:
        import pyarrow.parquet as pq
        import soundfile as sf
    except ImportError:
        print("needs: pip install pyarrow soundfile", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "librispeech_dummy.parquet"
    if not cache.exists():
        print(f"downloading {URL}", file=sys.stderr)
        urllib.request.urlretrieve(URL, cache)
    rows = pq.read_table(cache).to_pylist()
    speaker = rows[0]["speaker_id"]
    rows = [r for r in rows if r["speaker_id"] == speaker][: a.count]
    samples: list[float] = []
    texts: list[str] = []
    for r in rows:
        data, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if rate != TARGET_RATE:
            raise SystemExit(f"unexpected sample rate {rate}")
        samples.extend(float(x) for x in data)
        samples.extend([0.0] * int(a.pause * TARGET_RATE))
        texts.append(r["text"].strip().capitalize() + ".")
    wav = write_wav(out / "librispeech-sample.wav", Audio(samples, TARGET_RATE))
    ref = out / "librispeech-sample.reference.txt"
    ref.write_text("\n".join(texts) + "\n", encoding="utf-8")
    print(f"wrote {wav} ({len(samples) / TARGET_RATE:.1f}s, {len(rows)} utterances) and {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
