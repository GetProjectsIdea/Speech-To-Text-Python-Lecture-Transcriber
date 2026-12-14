"""The transcription pipeline: prepare audio, chunk, transcribe, stitch."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Callable

from .audio import copy_wav_range, prepare_wav, silences_from_energies, stream_energies, wav_info
from .backends import Backend
from .chunking import Chunk, plan_chunks, resegment, stitch
from .models import Transcript, Word

Progress = Callable[[Chunk, int, float], None]


def transcribe_file(path: str | Path, backend: Backend, language: str | None = None, chunk_seconds: float = 30.0,
                    overlap: float = 2.0, silence_db: float = -40.0, workdir: str | Path | None = None,
                    progress: Progress | None = None, clock: Callable[[], float] = time.perf_counter,
                    max_chars: int = 84, max_duration: float = 7.0) -> Transcript:
    """Transcribe ``path`` and return a transcript with absolute timestamps.

    The meta block records chunking, wall time and the real-time factor (RTF):
    processing time divided by audio length. RTF 0.1 means one hour of audio
    takes six minutes.
    """
    t0 = clock()
    with tempfile.TemporaryDirectory(prefix="lecturescribe-", dir=workdir) as tmp:
        wav = prepare_wav(path, tmp)
        info = wav_info(wav)
        silences = silences_from_energies(stream_energies(wav), threshold_db=silence_db, duration=info.duration)
        chunks = plan_chunks(info.duration, chunk_seconds, overlap, silences)
        results: list[list[Word]] = []
        detected: str | None = None
        for c in chunks:
            if len(chunks) == 1:
                part = wav
            else:
                part = copy_wav_range(wav, Path(tmp) / f"chunk-{c.index:04d}.wav", c.start, c.end)
            tr = backend.transcribe(part, language, offset=c.start)
            detected = detected or tr.language
            results.append([w.shifted(c.start) for w in tr.words])
            if progress:
                progress(c, len(results[-1]), clock() - t0)
    words = stitch(chunks, results)
    elapsed = clock() - t0
    meta = {"source": Path(path).name, "chunks": len(chunks), "chunk_seconds": chunk_seconds, "overlap": overlap,
            "silence_cuts": sum(c.in_silence for c in chunks), "elapsed_s": round(elapsed, 3),
            "rtf": round(elapsed / info.duration, 4) if info.duration else None}
    return Transcript(resegment(words, max_chars=max_chars, max_duration=max_duration), language or detected,
                      round(info.duration, 3), backend.name, backend.model, meta)
