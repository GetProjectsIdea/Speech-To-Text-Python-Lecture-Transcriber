"""Offline demo: a synthetic lecture recording plus scripted 'models'.

The demo builds a WAV file in which each word is a short tone and sentences
are separated by silence, then runs the real pipeline (silence detection,
chunking, stitching, subtitles, notes and WER) with two mock models that make
different numbers of mistakes. No model is downloaded and nothing is sent
anywhere. The WER numbers are produced by the mock models; they are not
measurements of any real model.
"""
from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

from .audio import TARGET_RATE, Audio, silence, tone, write_wav
from .backends import MockBackend
from .models import Word

# Plausible speech-recognition confusions for the 'small' demo model.
CONFUSIONS = {"binary": "binery", "array": "a ray", "indexes": "indices", "log": "logs", "infinite": "in finite"}


def lecture_text() -> str:
    return resources.files("lecturescribe").joinpath("data/demo_lecture.txt").read_text(encoding="utf-8")


def timed_words(text: str | None = None, wpm_scale: float = 1.0) -> list[Word]:
    """Give every word a deterministic start and end time (about 150 words/min)."""
    text = lecture_text() if text is None else text
    words: list[Word] = []
    t = 0.5
    for p_i, para in enumerate(p for p in text.split("\n\n") if p.strip()):
        if p_i:
            t += 1.2 * wpm_scale                   # paragraph pause
        for tok in para.split():
            dur = (0.16 + 0.035 * len(re.sub(r"\W", "", tok))) * wpm_scale
            words.append(Word(round(t, 3), round(t + dur, 3), tok))
            t += dur + 0.07 * wpm_scale
            if tok.endswith((".", "?", "!")):
                t += 0.55 * wpm_scale              # sentence pause
    return words


def synth_audio(words: list[Word], rate: int = TARGET_RATE) -> Audio:
    """Tone bursts where the words are, silence everywhere else."""
    out: list[float] = []
    for i, w in enumerate(words):
        gap = w.start - len(out) / rate
        if gap > 0:
            out.extend(silence(gap, rate).samples)
        out.extend(tone(w.end - w.start, 180.0 + 40.0 * (i % 5), rate, 0.4).samples)
    out.extend(silence(0.6, rate).samples)
    return Audio(out, rate)


def demo_models(words: list[Word]) -> list[MockBackend]:
    return [MockBackend(words, model="demo-small (simulated)", error_rate=0.08, seed=3, confusions=CONFUSIONS),
            MockBackend(words, model="demo-large (simulated)", error_rate=0.02, seed=6)]


def build_demo(outdir: str | Path) -> tuple[Path, Path, list[Word]]:
    """Write demo audio and its reference transcript; return (wav, ref, words)."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    words = timed_words()
    wav = write_wav(out / "demo-lecture.wav", synth_audio(words))
    ref = out / "demo-lecture.reference.txt"
    ref.write_text(lecture_text(), encoding="utf-8")
    return wav, ref, words
