"""Word error rate (WER) and character error rate (CER), written from scratch.

WER = (S + D + I) / N, where S, D and I are the substitutions, deletions and
insertions in the minimum-edit alignment of the hypothesis to the reference,
and N is the number of reference words. WER can be above 1.0 when the
hypothesis has many insertions.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}
_CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "n't": " not",
    "it's": "it is", "that's": "that is", "let's": "let us", "i'm": "i am",
    "you're": "you are", "we're": "we are", "they're": "they are", "there's": "there is",
    "what's": "what is", "i've": "i have", "we've": "we have", "you've": "you have",
    "i'll": "i will", "we'll": "we will", "you'll": "you will", "i'd": "i would",
}
_ABBREVIATIONS = {"mr": "mister", "mrs": "missus", "dr": "doctor", "prof": "professor", "vs": "versus",
                  "etc": "et cetera", "e.g": "for example", "i.e": "that is"}
_FILLERS = {"uh", "um", "erm", "er", "ah", "hmm", "mm", "uhm"}


@dataclass(frozen=True)
class Normalizer:
    """Text normalisation applied to both reference and hypothesis before scoring.

    Scoring raw text punishes a model for capital letters and commas, which is
    rarely what you want. Turn options off for a strict, as-written score.
    """

    lowercase: bool = True
    remove_punctuation: bool = True
    expand_contractions: bool = True
    numbers_to_words: bool = True
    remove_fillers: bool = True
    strip_accents: bool = False
    expand_abbreviations: bool = True

    def __call__(self, text: str) -> str:
        t = unicodedata.normalize("NFKC", text)
        t = t.replace("\u2019", "'").replace("\u2018", "'")
        if self.strip_accents:
            t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
        if self.lowercase:
            t = t.lower()
        if self.expand_contractions:
            for k, v in sorted(_CONTRACTIONS.items(), key=lambda kv: -len(kv[0])):
                if k == "n't":
                    t = re.sub(r"(\w)n't\b", r"\1 not", t)
                else:
                    t = re.sub(rf"\b{re.escape(k)}\b", v, t, flags=re.I if not self.lowercase else 0)
        if self.remove_punctuation:
            t = re.sub(r"(?<=\d)[.,](?=\d)", "\x00", t)       # keep 3.5 and 1,000 together
            t = re.sub(r"[-\u2013\u2014/]", " ", t)
            t = "".join(" " if unicodedata.category(c).startswith(("P", "S")) and c != "'" else c for c in t)
            t = re.sub(r"(^|\s)'+|'+(\s|$)", " ", t)
            t = t.replace("\x00", ".")
        tokens = t.split()
        if self.numbers_to_words:
            tokens = [_NUMBER_WORDS.get(tok, tok) for tok in tokens]
        if self.expand_abbreviations:
            tokens = [w for tok in tokens for w in _ABBREVIATIONS.get(tok.lower(), tok).split()]
        if self.remove_fillers:
            tokens = [tok for tok in tokens if tok.lower() not in _FILLERS]
        return " ".join(tokens)


DEFAULT = Normalizer()
STRICT = Normalizer(lowercase=False, remove_punctuation=False, expand_contractions=False, numbers_to_words=False,
                    remove_fillers=False, strip_accents=False, expand_abbreviations=False)


@dataclass(frozen=True)
class AlignOp:
    """One step of the alignment: 'ok', 'sub', 'del' or 'ins'."""

    op: str
    ref: str | None
    hyp: str | None


@dataclass
class WERResult:
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int
    alignment: list[AlignOp] = field(default_factory=list, repr=False)

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.ref_words == 0:
            return 0.0 if self.hyp_words == 0 else float(self.hyp_words)
        return self.errors / self.ref_words

    @property
    def accuracy(self) -> float:
        """Word accuracy = 1 - WER, floored at 0."""
        return max(0.0, 1.0 - self.wer)

    @property
    def mer(self) -> float:
        """Match error rate: errors / (hits + errors); always between 0 and 1."""
        total = self.hits + self.errors
        return 0.0 if total == 0 else self.errors / total

    def to_dict(self) -> dict[str, float | int]:
        return {"wer": round(self.wer, 4), "mer": round(self.mer, 4), "substitutions": self.substitutions,
                "deletions": self.deletions, "insertions": self.insertions, "hits": self.hits,
                "ref_words": self.ref_words, "hyp_words": self.hyp_words}

    def __add__(self, other: "WERResult") -> "WERResult":
        """Corpus-level total: add counts, never average per-file WERs."""
        return WERResult(self.substitutions + other.substitutions, self.deletions + other.deletions,
                         self.insertions + other.insertions, self.hits + other.hits,
                         self.ref_words + other.ref_words, self.hyp_words + other.hyp_words,
                         self.alignment + other.alignment)


def align(ref: list[str], hyp: list[str]) -> list[AlignOp]:
    """Minimum edit distance alignment (Levenshtein) with a backtrace.

    Ties prefer a match/substitution, then deletion, then insertion, which keeps
    the output stable and matches common WER tools on equal-cost paths.
    """
    n, m = len(ref), len(hyp)
    # cost[i][j] = edits to turn ref[:i] into hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = cost[i], cost[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (0 if ri == hyp[j - 1] else 1)
            row[j] = min(diag, prev[j] + 1, row[j - 1] + 1)
    ops: list[AlignOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(AlignOp("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(AlignOp("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(AlignOp("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _count(ops: list[AlignOp], n_ref: int, n_hyp: int) -> WERResult:
    s = sum(o.op == "sub" for o in ops)
    d = sum(o.op == "del" for o in ops)
    ins = sum(o.op == "ins" for o in ops)
    h = sum(o.op == "ok" for o in ops)
    return WERResult(s, d, ins, h, n_ref, n_hyp, ops)


def wer(reference: str, hypothesis: str, normalizer: Normalizer | None = DEFAULT) -> WERResult:
    """Score a hypothesis transcript against a reference transcript."""
    if normalizer is not None:
        reference, hypothesis = normalizer(reference), normalizer(hypothesis)
    ref, hyp = reference.split(), hypothesis.split()
    return _count(align(ref, hyp), len(ref), len(hyp))


def cer(reference: str, hypothesis: str, normalizer: Normalizer | None = DEFAULT) -> float:
    """Character error rate (spaces count as characters, runs of spaces collapse)."""
    if normalizer is not None:
        reference, hypothesis = normalizer(reference), normalizer(hypothesis)
    ref, hyp = list(" ".join(reference.split())), list(" ".join(hypothesis.split()))
    r = _count(align(ref, hyp), len(ref), len(hyp))
    return r.wer


def corpus_wer(pairs: list[tuple[str, str]], normalizer: Normalizer | None = DEFAULT) -> WERResult:
    """Total WER over many (reference, hypothesis) pairs, weighted by length."""
    total = WERResult(0, 0, 0, 0, 0, 0)
    for ref, hyp in pairs:
        total = total + wer(ref, hyp, normalizer)
    return total


def format_alignment(ops: list[AlignOp], width: int = 100) -> str:
    """Three-line visual alignment: REF, HYP and an S/D/I marker row, wrapped."""
    blocks: list[tuple[str, str, str]] = []
    for o in ops:
        r = o.ref if o.ref is not None else "*" * len(o.hyp or "")
        h = o.hyp if o.hyp is not None else "*" * len(o.ref or "")
        w = max(len(r), len(h))
        mark = {"ok": " ", "sub": "S", "del": "D", "ins": "I"}[o.op]
        blocks.append((r.ljust(w), h.ljust(w), mark.ljust(w)))
    lines: list[str] = []
    cur: list[tuple[str, str, str]] = []
    used = 0
    for b in blocks:
        if cur and used + len(b[0]) + 1 > width:
            lines += _emit(cur)
            cur, used = [], 0
        cur.append(b)
        used += len(b[0]) + 1
    if cur:
        lines += _emit(cur)
    return "\n".join(lines).rstrip()


def _emit(cur: list[tuple[str, str, str]]) -> list[str]:
    return ["REF: " + " ".join(b[0] for b in cur).rstrip(),
            "HYP: " + " ".join(b[1] for b in cur).rstrip(),
            "     " + " ".join(b[2] for b in cur).rstrip(), ""]


def top_errors(ops: list[AlignOp], n: int = 10) -> list[tuple[str, int]]:
    """Most frequent mistakes, e.g. 'sub: array -> a ray' style pairs."""
    counts: dict[str, int] = {}
    for o in ops:
        if o.op == "sub":
            key = f"{o.ref} -> {o.hyp}"
        elif o.op == "del":
            key = f"deleted: {o.ref}"
        elif o.op == "ins":
            key = f"inserted: {o.hyp}"
        else:
            continue
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
