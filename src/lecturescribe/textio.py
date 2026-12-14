"""Load plain text from .txt, .srt, .vtt or transcript .json files for scoring."""
from __future__ import annotations

import json
from pathlib import Path

from .models import Transcript
from .subtitles import parse_subtitles


def load_text(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p}: file not found")
    raw = p.read_text(encoding="utf-8-sig")
    suffix = p.suffix.lower()
    if suffix in (".srt", ".vtt"):
        return " ".join(s.text for s in parse_subtitles(raw))
    if suffix == ".json":
        data = json.loads(raw)
        if isinstance(data, dict) and "segments" in data:
            return Transcript.from_dict(data).text
        if isinstance(data, dict) and "text" in data:
            return str(data["text"])
        raise ValueError(f"{p}: JSON has neither 'segments' nor 'text'")
    return " ".join(raw.split())
