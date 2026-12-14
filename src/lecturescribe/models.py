"""Data classes shared by every backend: words, segments and transcripts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Word:
    """One recognised word with start and end time in seconds."""

    start: float
    end: float
    text: str
    probability: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"word start must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"word end {self.end} is before start {self.start}")

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2

    def shifted(self, offset: float) -> "Word":
        return Word(round(self.start + offset, 3), round(self.end + offset, 3), self.text, self.probability)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}
        if self.probability is not None:
            d["probability"] = round(self.probability, 4)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Word":
        text = d.get("text", d.get("word"))
        if text is None:
            raise ValueError(f"word entry has no text: {d!r}")
        prob = d.get("probability")
        return cls(float(d["start"]), float(d["end"]), str(text).strip(), None if prob is None else float(prob))


@dataclass
class Segment:
    """A caption-sized run of words (one subtitle cue)."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"segment end {self.end} is before start {self.start}")

    @classmethod
    def from_words(cls, words: list[Word]) -> "Segment":
        if not words:
            raise ValueError("a segment needs at least one word")
        return cls(words[0].start, words[-1].end, join_words(words), list(words))

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text,
                "words": [w.to_dict() for w in self.words]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Segment":
        words = [Word.from_dict(w) for w in d.get("words", [])]
        return cls(float(d["start"]), float(d["end"]), str(d.get("text", "")).strip() or join_words(words), words)


@dataclass
class Transcript:
    """A full transcript plus metadata about how it was produced."""

    segments: list[Segment]
    language: str | None = None
    duration: float | None = None
    backend: str = "unknown"
    model: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments if s.text).strip()

    @property
    def end(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"language": self.language, "duration": self.duration, "backend": self.backend,
                "model": self.model, "meta": self.meta, "text": self.text,
                "segments": [s.to_dict() for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transcript":
        if "segments" not in d or not isinstance(d["segments"], list):
            raise ValueError("transcript JSON needs a 'segments' list")
        return cls([Segment.from_dict(s) for s in d["segments"]], d.get("language"), d.get("duration"),
                   d.get("backend", "unknown"), d.get("model"), dict(d.get("meta") or {}))

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Transcript":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_NO_SPACE_BEFORE = (",", ".", "!", "?", ":", ";", "%", ")", "'s", "n't", "'re", "'ll", "'ve", "'m", "'d")


def join_words(words: list[Word]) -> str:
    """Join word tokens into readable text (no space before punctuation)."""
    out = ""
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if out and not t.startswith(_NO_SPACE_BEFORE) and not out.endswith(("(", "-")):
            out += " "
        out += t
    return out
