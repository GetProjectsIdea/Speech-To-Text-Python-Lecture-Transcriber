"""Searchable lecture notes: Markdown with timestamps, a keyword index and search."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .models import Transcript, Word
from .subtitles import format_timestamp

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further get got had has
have having he her here hers him his how i if in into is it its itself just know let like me more most
my no nor not now of off on once only or other our ours out over own really right same say see she
should so some such than that the their them then there these they this those through to too under
until up us very was way we well were what when where which while who whom why will with would you
your yours okay ok yeah going gonna want one two three thing things lot make makes made use used
uh um erm er ah hmm mm actually basically
""".split())


def clock(seconds: float) -> str:
    """Short clock for notes: 75 -> '01:15', 3725 -> '01:02:05'."""
    return format_timestamp(seconds, ".", always_hours=False)[:-4]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9'+#-]*", text.lower())


def keywords(t: Transcript, n: int = 15, min_len: int = 4) -> list[tuple[str, int, list[float]]]:
    """Most frequent content words and two-word phrases with their first timestamps."""
    counts: Counter[str] = Counter()
    first: dict[str, list[float]] = {}
    words = t.words
    toks = [(w, _tokens(w.text)) for w in words]
    flat: list[tuple[str, float]] = [(tok, w.start) for w, ts in toks for tok in ts]
    for i, (tok, ts) in enumerate(flat):
        if len(tok) >= min_len and tok not in STOPWORDS:
            counts[tok] += 1
            first.setdefault(tok, []).append(ts)
        if i + 1 < len(flat):
            nxt = flat[i + 1][0]
            if tok not in STOPWORDS and nxt not in STOPWORDS and len(tok) >= 3 and len(nxt) >= 3:
                bg = f"{tok} {nxt}"
                counts[bg] += 1
                first.setdefault(bg, []).append(ts)
    # keep phrases that repeat; a phrase hides its single words if it explains them
    ranked = [(k, c) for k, c in counts.items() if c >= 2]
    ranked.sort(key=lambda kv: (-kv[1] * (1.5 if " " in kv[0] else 1), kv[0]))
    out: list[tuple[str, int, list[float]]] = []
    for k, c in ranked:
        if len(out) >= n:
            break
        out.append((k, c, first[k][:5]))
    return out


@dataclass(frozen=True)
class Hit:
    start: float
    end: float
    context: str


def search(t: Transcript, query: str, context_words: int = 6) -> list[Hit]:
    """Find a word or phrase in the transcript; returns timestamps and context.

    Matching ignores case and punctuation, and a phrase can span segments.
    """
    q = _tokens(query)
    if not q:
        return []
    words: list[Word] = t.words
    norm = [" ".join(_tokens(w.text)) for w in words]
    hits: list[Hit] = []
    i = 0
    while i <= len(words) - len(q):
        if all(norm[i + k] == q[k] or (k == len(q) - 1 and norm[i + k].startswith(q[k]) and len(q[k]) >= 4)
               for k in range(len(q))):
            a = max(0, i - context_words)
            b = min(len(words), i + len(q) + context_words)
            ctx = " ".join(w.text for w in words[a:b])
            hits.append(Hit(words[i].start, words[i + len(q) - 1].end, ctx))
            i += len(q)
        else:
            i += 1
    return hits


def to_markdown(t: Transcript, title: str = "Lecture notes", section_minutes: float = 5.0,
                video_url: str | None = None, n_keywords: int = 12) -> str:
    """Markdown notes: summary table, keyword index and timestamped sections.

    If ``video_url`` is a YouTube link, timestamps become clickable '&t=' links.
    """
    def stamp(sec: float) -> str:
        c = clock(sec)
        if video_url:
            joiner = "&" if "?" in video_url else "?"
            return f"[{c}]({video_url}{joiner}t={int(sec)}s)"
        return f"`{c}`"

    lines = [f"# {title}", ""]
    words = t.words
    dur = t.duration or t.end
    lines += ["| Detail | Value |", "|---|---|",
              f"| Length | {clock(dur)} |", f"| Words | {len(words)} |",
              f"| Speaking rate | {0 if dur == 0 else round(len(words) / (dur / 60))} words/min |",
              f"| Model | {t.model or t.backend} |", ""]
    kws = keywords(t, n_keywords)
    if kws:
        lines += ["## Keyword index", ""]
        for k, c, times in kws:
            lines.append(f"- **{k}** ({c}x): " + ", ".join(stamp(x) for x in times))
        lines.append("")
    lines += ["## Transcript", ""]
    span = max(60.0, section_minutes * 60)
    current = -1
    para: list[str] = []
    for s in t.segments:
        block = int(s.start // span)
        if block != current:
            if para:
                lines += [" ".join(para), ""]
                para = []
            current = block
            lines += [f"### {clock(block * span)} to {clock(min(dur, (block + 1) * span))}", ""]
        para.append(f"{stamp(s.start)} {s.text}")
        if s.text.rstrip().endswith((".", "?", "!")) and len(para) >= 4:
            lines += [" ".join(para), ""]
            para = []
    if para:
        lines += [" ".join(para), ""]
    return "\n".join(lines).rstrip() + "\n"
