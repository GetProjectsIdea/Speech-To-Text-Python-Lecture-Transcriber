"""SRT and WebVTT export (and import, so subtitle files can be scored)."""
from __future__ import annotations

import re
import textwrap

from .models import Segment, Transcript


def format_timestamp(seconds: float, sep: str = ",", always_hours: bool = True) -> str:
    """12.5 -> '00:00:12,500' (SRT) or '00:00:12.500' / '00:12.500' (VTT)."""
    if seconds < 0:
        raise ValueError("timestamp cannot be negative")
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    if always_hours or h:
        return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"
    return f"{m:02d}:{s:02d}{sep}{ms:03d}"


def parse_timestamp(ts: str) -> float:
    """Inverse of :func:`format_timestamp`; accepts ',' or '.' and optional hours."""
    m = re.fullmatch(r"\s*(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*", ts)
    if not m:
        raise ValueError(f"bad timestamp: {ts!r}")
    h, mi, s, frac = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(frac.ljust(3, "0")) / 1000


def wrap(text: str, width: int = 42, max_lines: int = 2) -> list[str]:
    """Wrap cue text into at most ``max_lines`` lines, balancing two-line cues."""
    text = " ".join(text.split())
    if len(text) <= width:
        return [text] if text else []
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    if len(lines) == 2 and max_lines >= 2:
        # balance: split near the middle space instead of greedy filling
        mid = len(text) // 2
        spaces = [i for i, c in enumerate(text) if c == " "]
        cut = min(spaces, key=lambda i: abs(i - mid))
        a, b = text[:cut], text[cut + 1:]
        if len(a) <= width and len(b) <= width:
            return [a, b]
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    return lines


def _cues(segments: list[Segment]) -> list[Segment]:
    return [s for s in segments if s.text.strip()]


def to_srt(t: Transcript | list[Segment], width: int = 42) -> str:
    segs = _cues(t.segments if isinstance(t, Transcript) else t)
    blocks = []
    for i, s in enumerate(segs, 1):
        blocks.append(f"{i}\n{format_timestamp(s.start)} --> {format_timestamp(s.end)}\n" + "\n".join(wrap(s.text, width)))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(t: Transcript | list[Segment], width: int = 42) -> str:
    segs = _cues(t.segments if isinstance(t, Transcript) else t)
    out = ["WEBVTT", ""]
    for s in segs:
        out.append(f"{format_timestamp(s.start, '.')} --> {format_timestamp(s.end, '.')}")
        out.extend(wrap(s.text, width))
        out.append("")
    return "\n".join(out)


def to_txt(t: Transcript, timestamps: bool = False) -> str:
    if not timestamps:
        return "\n".join(textwrap.wrap(t.text, 88)) + "\n"
    return "\n".join(f"[{format_timestamp(s.start, '.', False)[:-4]}] {s.text}" for s in _cues(t.segments)) + "\n"


_ARROW = re.compile(r"^\s*(\S+)\s*-->\s*(\S+)")


def parse_subtitles(text: str) -> list[Segment]:
    """Parse SRT or WebVTT text into segments (cue settings and tags ignored)."""
    text = text.replace("\r\n", "\n").replace("\ufeff", "")
    segs: list[Segment] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.split("\n")]
        idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if idx is None:
            continue                       # WEBVTT header, NOTE or STYLE block
        m = _ARROW.match(lines[idx])
        if not m:
            continue
        body = " ".join(re.sub(r"<[^>]+>", "", ln).strip() for ln in lines[idx + 1:]).strip()
        segs.append(Segment(parse_timestamp(m.group(1)), parse_timestamp(m.group(2)), body))
    return segs
