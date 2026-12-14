"""Split long recordings into chunks, stitch the results back together and
regroup words into caption-sized segments.

Why chunk at all? Many models work on about 30 seconds of audio at a time,
HTTP servers limit upload size and a progress bar needs steps. The tricky part
is the seams: a word cut in half at a boundary is lost or duplicated. We avoid
that in two ways:

1. Prefer to cut inside a silence (found with a simple loudness detector).
2. When no silence is near, overlap the chunks and keep each word from the
   chunk in which its midpoint falls before or after the middle of the overlap.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Segment, Word, join_words


@dataclass(frozen=True)
class Chunk:
    index: int
    start: float
    end: float
    in_silence: bool = False  # True if this chunk's end was snapped to a silence

    @property
    def duration(self) -> float:
        return self.end - self.start


def plan_chunks(duration: float, chunk_seconds: float = 30.0, overlap: float = 2.0,
                silences: list[tuple[float, float]] | None = None, search_window: float = 6.0,
                min_chunk: float = 5.0) -> list[Chunk]:
    """Plan chunk boundaries for a recording of ``duration`` seconds.

    ``chunk_seconds <= 0`` disables chunking (one chunk for the whole file).
    """
    if duration <= 0:
        return []
    if chunk_seconds <= 0 or duration <= chunk_seconds:
        return [Chunk(0, 0.0, round(duration, 3))]
    if overlap < 0 or overlap >= chunk_seconds / 2:
        raise ValueError("overlap must be >= 0 and less than half the chunk length")
    silences = sorted(silences or [])
    chunks: list[Chunk] = []
    start = 0.0
    while start < duration:
        target = start + chunk_seconds
        if target >= duration - min_chunk:
            chunks.append(Chunk(len(chunks), round(start, 3), round(duration, 3)))
            break
        best: float | None = None
        for s, e in silences:
            mid = (s + e) / 2
            if target - search_window <= mid <= target and mid - start >= min_chunk:
                if best is None or mid > best:
                    best = mid
        if best is not None:
            chunks.append(Chunk(len(chunks), round(start, 3), round(best, 3), True))
            start = best
        else:
            end = target
            chunks.append(Chunk(len(chunks), round(start, 3), round(end, 3)))
            start = end - overlap
    return chunks


def _norm(t: str) -> str:
    return re.sub(r"[^\w']", "", t.lower())


def stitch(chunks: list[Chunk], results: list[list[Word]]) -> list[Word]:
    """Merge per-chunk word lists (already shifted to absolute time).

    Words are kept by the midpoint rule inside each overlap, then any exact
    duplicate at a seam (same word, overlapping in time) is dropped.
    """
    if len(chunks) != len(results):
        raise ValueError("need one result per chunk")
    out: list[Word] = []
    for i, (chunk, words) in enumerate(zip(chunks, results)):
        lo = float("-inf")
        hi = float("inf")
        if i > 0:
            prev = chunks[i - 1]
            if prev.end > chunk.start:          # overlap with previous chunk
                lo = (chunk.start + prev.end) / 2
        if i + 1 < len(chunks):
            nxt = chunks[i + 1]
            if chunk.end > nxt.start:           # overlap with next chunk
                hi = (nxt.start + chunk.end) / 2
        for w in sorted(words, key=lambda w: w.start):
            if not (lo <= w.mid < hi):
                continue
            if out and _norm(out[-1].text) == _norm(w.text) and w.start < out[-1].end:
                continue                        # seam duplicate
            out.append(w)
    return out


_SENTENCE_END = (".", "?", "!")


def resegment(words: list[Word], max_chars: int = 84, max_duration: float = 7.0,
              pause: float = 0.8, min_chars: int = 20) -> list[Segment]:
    """Group words into subtitle cues.

    A new cue starts when the current one would be too long (characters or
    seconds), when the speaker pauses, or after a sentence ends once the cue
    already has ``min_chars`` characters. 84 characters is two lines of 42,
    a common subtitle guideline.
    """
    segs: list[Segment] = []
    cur: list[Word] = []
    chars = 0
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if cur:
            gap = w.start - cur[-1].end
            too_long = chars + 1 + len(t) > max_chars or w.end - cur[0].start > max_duration
            sentence_done = cur[-1].text.strip().endswith(_SENTENCE_END) and chars >= min_chars
            if too_long and not (gap >= pause or sentence_done):
                # break at the last comma in the second half of the cue, so a
                # clause stays together instead of leaving an orphan word
                k = next((i for i in range(len(cur) - 2, len(cur) // 2 - 1, -1)
                          if cur[i].text.rstrip().endswith((",", ";", ":"))), None)
                if k is not None:
                    segs.append(Segment.from_words(cur[: k + 1]))
                    cur = cur[k + 1:]
                    chars = len(join_words(cur))
                    if chars + 1 + len(t) <= max_chars and w.end - cur[0].start <= max_duration:
                        cur.append(w)
                        chars += len(t) + 1
                        continue
                segs.append(Segment.from_words(cur))
                cur, chars = [], 0
            elif too_long or gap >= pause or sentence_done:
                segs.append(Segment.from_words(cur))
                cur, chars = [], 0
        cur.append(w)
        chars += len(t) + (1 if chars else 0)
    if cur:
        segs.append(Segment.from_words(cur))
    return segs


def words_from_segments(segments: list[Segment]) -> list[Word]:
    """Fallback for backends without word timestamps: spread each segment's
    duration across its words in proportion to their length."""
    out: list[Word] = []
    for s in segments:
        if s.words:
            out.extend(s.words)
            continue
        toks = s.text.split()
        if not toks:
            continue
        total = sum(len(t) for t in toks)
        t0 = s.start
        for tok in toks:
            d = s.duration * len(tok) / total
            out.append(Word(round(t0, 3), round(t0 + d, 3), tok))
            t0 += d
    return out
