"""Command line interface.

lecturescribe demo | transcribe | compare | score | search | notes | convert | backends
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .audio import AudioError
from .backends import (BACKENDS, Backend, BackendError, CohereTranscribeBackend, FasterWhisperBackend, HTTPBackend,
                       TransformersBackend, availability)
from .chunking import Chunk
from .demo import build_demo, demo_models
from .models import Transcript
from .notes import clock, search, to_markdown
from .pipeline import transcribe_file
from .subtitles import to_srt, to_txt, to_vtt
from .textio import load_text
from .wer import DEFAULT, STRICT, WERResult, cer, format_alignment, top_errors, wer

FORMATS = ("json", "srt", "vtt", "txt", "md")
DEFAULT_MODELS = {"faster-whisper": "base.en", "cohere": "transcribe-2-nano", "transformers": "openai/whisper-small",
                  "http": "cohere-transcribe-2.0"}


def make_backend(name: str, model: str | None = None, **opts: Any) -> Backend:
    """Build a backend from CLI options. ``mock`` needs a script file in ``opts['script']``."""
    if name not in BACKENDS:
        raise BackendError(f"unknown backend {name!r}; choose from {', '.join(BACKENDS)}")
    model = model or DEFAULT_MODELS.get(name)
    if name == "faster-whisper":
        return FasterWhisperBackend(model or "base.en", device=opts.get("device") or "auto",
                                    compute_type=opts.get("compute_type") or "default",
                                    beam_size=opts.get("beam_size") or 5, vad_filter=bool(opts.get("vad")))
    if name == "cohere":
        return CohereTranscribeBackend(model or "transcribe-2-nano", transcript_mode=opts.get("mode") or "verbatim")
    if name == "transformers":
        return TransformersBackend(model or "openai/whisper-small", device=opts.get("device"))
    if name == "http":
        return HTTPBackend(opts.get("url") or "http://localhost:8000/v1", model or "cohere-transcribe-2.0",
                           api_key_env=opts.get("api_key_env"))
    script = opts.get("script")
    if not script:
        raise BackendError("the mock backend needs --script WORDS.json (a list of {start, end, text})")
    from .backends import MockBackend
    return MockBackend.from_json(script, model=model or "scripted", error_rate=float(opts.get("error_rate") or 0.0))


def parse_spec(spec: str) -> tuple[str, str | None]:
    """'faster-whisper:tiny.en' -> ('faster-whisper', 'tiny.en'); 'cohere' -> ('cohere', None)."""
    name, _, model = spec.partition(":")
    return name.strip(), (model.strip() or None)


def write_outputs(t: Transcript, out_dir: str | Path, stem: str, formats: list[str], title: str | None = None,
                  video_url: str | None = None) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for f in formats:
        p = out / f"{stem}.{f if f != 'md' else 'notes.md'}"
        if f == "json":
            t.save(p)
        else:
            text = {"srt": to_srt, "vtt": to_vtt, "txt": to_txt}.get(f)
            if f == "md":
                p.write_text(to_markdown(t, title or stem.replace("-", " ").title(), video_url=video_url),
                             encoding="utf-8")
            elif text is not None:
                p.write_text(text(t), encoding="utf-8")
            else:
                raise ValueError(f"unknown format {f!r}")
        written.append(p)
    return written


def _formats(s: str) -> list[str]:
    fs = [f.strip() for f in s.split(",") if f.strip()]
    bad = [f for f in fs if f not in FORMATS]
    if bad:
        raise SystemExit(f"unknown format(s): {', '.join(bad)} (choose from {', '.join(FORMATS)})")
    return fs


def _progress(quiet: bool):
    if quiet:
        return None

    def show(c: Chunk, n_words: int, elapsed: float) -> None:
        print(f"  chunk {c.index + 1:>3}  {clock(c.start)}-{clock(c.end)}  {n_words:>4} words  {elapsed:6.1f}s",
              file=sys.stderr)
    return show


def _score_line(r: WERResult) -> str:
    return (f"WER {r.wer:.2%}  (S={r.substitutions} D={r.deletions} I={r.insertions} "
            f"N={r.ref_words}, word accuracy {r.accuracy:.2%})")


def cmd_transcribe(a: argparse.Namespace) -> int:
    backend = make_backend(a.backend, a.model, device=a.device, compute_type=a.compute_type, beam_size=a.beam_size,
                           vad=a.vad, mode=a.mode, url=a.url, api_key_env=a.api_key_env, script=a.script,
                           error_rate=a.error_rate)
    print(f"transcribing {a.audio} with {backend.describe()}", file=sys.stderr)
    t = transcribe_file(a.audio, backend, a.language, a.chunk, a.overlap, a.silence_db, progress=_progress(a.quiet))
    if a.reference:
        r = wer(load_text(a.reference), t.text)
        t.meta["wer"] = r.to_dict()
    stem = a.stem or Path(a.audio).stem
    for p in write_outputs(t, a.out_dir, stem, _formats(a.formats), a.title, a.video_url):
        print(f"wrote {p}", file=sys.stderr)
    m = t.meta
    print(f"{len(t.words)} words, {len(t.segments)} subtitle cues, {clock(t.duration or 0)} of audio, "
          f"{m['chunks']} chunk(s), {m['elapsed_s']}s, RTF {m['rtf']}")
    if a.reference:
        print(_score_line(r))
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    ref = load_text(a.reference)
    rows = []
    for spec in a.models:
        name, model = parse_spec(spec)
        try:
            b = make_backend(name, model, device=a.device, compute_type=a.compute_type, script=a.script,
                             error_rate=a.error_rate)
            t = transcribe_file(a.audio, b, a.language, a.chunk, a.overlap, a.silence_db, progress=_progress(a.quiet))
        except (BackendError, AudioError) as e:
            print(f"{spec}: {e}", file=sys.stderr)
            rows.append({"model": spec, "error": str(e)})
            continue
        r = wer(ref, t.text)
        rows.append({"model": b.describe(), "wer": r.wer, "cer": cer(ref, t.text), "S": r.substitutions,
                     "D": r.deletions, "I": r.insertions, "N": r.ref_words, "rtf": t.meta["rtf"],
                     "seconds": t.meta["elapsed_s"]})
    print(render_table(rows, a.format))
    return 0 if any("wer" in r for r in rows) else 1


def render_table(rows: list[dict[str, Any]], fmt: str = "text") -> str:
    if fmt == "json":
        return json.dumps(rows, indent=2)
    ok = sorted([r for r in rows if "wer" in r], key=lambda r: r["wer"])
    bad = [r for r in rows if "wer" not in r]
    if fmt == "md":
        lines = ["| # | Model | WER | CER | Sub | Del | Ins | RTF |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {i} | {r['model']} | {r['wer']:.2%} | {r['cer']:.2%} | {r['S']} | {r['D']} | {r['I']} | "
                  f"{r['rtf']} |" for i, r in enumerate(ok, 1)]
        lines += [f"| - | {r['model']} | error | | | | | |" for r in bad]
        return "\n".join(lines)
    w = max([len(r["model"]) for r in rows] + [5])
    lines = [f"{'#':<2} {'Model':<{w}}  {'WER':>7}  {'CER':>7}  {'Sub':>4}  {'Del':>4}  {'Ins':>4}  {'RTF':>7}"]
    lines += [f"{i:<2} {r['model']:<{w}}  {r['wer']:>7.2%}  {r['cer']:>7.2%}  {r['S']:>4}  {r['D']:>4}  {r['I']:>4}  "
              f"{r['rtf']:>7}" for i, r in enumerate(ok, 1)]
    lines += [f"-  {r['model']:<{w}}  error: {r['error']}" for r in bad]
    return "\n".join(lines)


def cmd_score(a: argparse.Namespace) -> int:
    ref, hyp = load_text(a.reference), load_text(a.hypothesis)
    norm = STRICT if a.strict else DEFAULT
    r = wer(ref, hyp, norm)
    if a.json:
        d = r.to_dict()
        d["cer"] = round(cer(ref, hyp, norm), 4)
        print(json.dumps(d, indent=2))
    else:
        print(_score_line(r))
        print(f"CER {cer(ref, hyp, norm):.2%}")
        errs = top_errors(r.alignment, a.top)
        if errs:
            print("most common errors:")
            for k, c in errs:
                print(f"  {c}x  {k}")
        if a.show_alignment:
            print()
            print(format_alignment(r.alignment))
    if a.fail_above is not None and r.wer > a.fail_above:
        print(f"WER {r.wer:.2%} is above the limit {a.fail_above:.2%}", file=sys.stderr)
        return 1
    return 0


def cmd_search(a: argparse.Namespace) -> int:
    t = Transcript.load(a.transcript)
    hits = search(t, a.query)
    if a.json:
        print(json.dumps([{"start": h.start, "end": h.end, "context": h.context} for h in hits], indent=2))
    else:
        for h in hits:
            print(f"{clock(h.start)}  ...{h.context}...")
        print(f"{len(hits)} match(es) for {a.query!r}", file=sys.stderr)
    return 0 if hits else 1


def cmd_notes(a: argparse.Namespace) -> int:
    t = Transcript.load(a.transcript)
    md = to_markdown(t, a.title or Path(a.transcript).stem, a.section_minutes, a.video_url)
    _emit(md, a.out)
    return 0


def cmd_convert(a: argparse.Namespace) -> int:
    t = Transcript.load(a.transcript)
    fn = {"srt": to_srt, "vtt": to_vtt, "txt": to_txt, "md": lambda x: to_markdown(x)}[a.to]
    _emit(fn(t), a.out)
    return 0


def _emit(text: str, out: str | None) -> None:
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p}", file=sys.stderr)
    else:
        sys.stdout.write(text)


def cmd_backends(a: argparse.Namespace) -> int:
    for k, v in availability().items():
        print(f"{k:<15} {v}")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    wav, ref_path, words = build_demo(a.out_dir)
    ref = load_text(ref_path)
    print(f"demo audio: {wav} ({clock(words[-1].end)}, synthetic tones, {len(words)} scripted words)",
          file=sys.stdout if a.format == "text" else sys.stderr)
    rows = []
    best: Transcript | None = None
    best_wer = float("inf")
    for b in demo_models(words):
        t = transcribe_file(wav, b, "en", a.chunk, a.overlap, progress=_progress(a.quiet))
        r = wer(ref, t.text)
        t.meta["wer"] = r.to_dict()
        stem = "demo-" + (b.model or "model").split()[0]
        write_outputs(t, a.out_dir, stem, list(FORMATS), "Binary Search Lecture")
        rows.append({"model": b.describe(), "wer": r.wer, "cer": cer(ref, t.text), "S": r.substitutions,
                     "D": r.deletions, "I": r.insertions, "N": r.ref_words, "rtf": t.meta["rtf"],
                     "chunks": t.meta["chunks"], "silence_cuts": t.meta["silence_cuts"]})
        if r.wer < best_wer:
            best, best_wer = t, r.wer
    print(render_table(rows, a.format))
    if a.format == "text":
        assert best is not None
        print(f"\nchunks: {rows[0]['chunks']} ({rows[0]['silence_cuts']} cut inside silence)")
        hits = search(best, "binary search")
        print(f"search 'binary search': {len(hits)} hits at " + ", ".join(clock(h.start) for h in hits[:6]))
        print("first subtitle cues:")
        print("\n".join(to_srt(best.segments[:2]).splitlines()))
        print(f"outputs written to {a.out_dir}/ (json, srt, vtt, txt, notes.md)")
        print("Note: the demo models are simulated; their WER is not a measurement of any real model.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lecturescribe", description="Speech to text in Python with open-weight models: "
                                 "timestamps, SRT/VTT subtitles, searchable notes and WER scoring.")
    ap.add_argument("--version", action="version", version=f"lecturescribe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def backend_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--language", help="language code such as en, hi, fr (default: auto-detect)")
        p.add_argument("--chunk", type=float, default=30.0, help="chunk length in seconds, 0 = no chunking")
        p.add_argument("--overlap", type=float, default=2.0, help="overlap between chunks when no silence is near")
        p.add_argument("--silence-db", type=float, default=-40.0,
                       help="frames quieter than this (dBFS) count as silence; raise to -35 for noisy rooms")
        p.add_argument("--device", help="faster-whisper: auto, cpu or cuda")
        p.add_argument("--compute-type", help="faster-whisper: int8, float16, default ...")
        p.add_argument("--script", help="mock backend: JSON list of timed words")
        p.add_argument("--error-rate", type=float, default=0.0, help="mock backend: inject errors")
        p.add_argument("-q", "--quiet", action="store_true")

    p = sub.add_parser("transcribe", help="transcribe an audio or video file")
    p.add_argument("audio")
    p.add_argument("-b", "--backend", default="faster-whisper", choices=list(BACKENDS))
    p.add_argument("-m", "--model", help="model name (default depends on the backend)")
    backend_opts(p)
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--vad", action="store_true", help="faster-whisper: skip silence with the Silero VAD filter")
    p.add_argument("--mode", choices=["verbatim", "clean"], help="cohere: verbatim (default) or clean transcript")
    p.add_argument("--url", help="http: base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--api-key-env", help="http: name of the environment variable holding the API key")
    p.add_argument("-o", "--out-dir", default="out")
    p.add_argument("--stem", help="output file name stem (default: audio file name)")
    p.add_argument("-f", "--formats", default="json,srt,vtt,txt,md")
    p.add_argument("--reference", help="reference transcript (.txt/.srt/.vtt/.json) to compute WER")
    p.add_argument("--title", help="title for the Markdown notes")
    p.add_argument("--video-url", help="YouTube URL: makes timestamps in the notes clickable")
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("compare", help="run several models on one file and rank them by WER")
    p.add_argument("audio")
    p.add_argument("--reference", required=True)
    p.add_argument("models", nargs="+", help="backend:model, e.g. faster-whisper:tiny.en cohere:transcribe-2-nano")
    backend_opts(p)
    p.add_argument("--format", choices=["text", "md", "json"], default="text")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("score", help="word error rate of a hypothesis against a reference")
    p.add_argument("reference")
    p.add_argument("hypothesis")
    p.add_argument("--strict", action="store_true", help="no normalisation (case and punctuation count)")
    p.add_argument("--show-alignment", action="store_true")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--json", action="store_true")
    p.add_argument("--fail-above", type=float, help="exit 1 if WER is above this value (e.g. 0.15)")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("search", help="find a word or phrase in a transcript JSON")
    p.add_argument("transcript")
    p.add_argument("query")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("notes", help="Markdown study notes with a keyword index")
    p.add_argument("transcript")
    p.add_argument("--title")
    p.add_argument("--section-minutes", type=float, default=5.0)
    p.add_argument("--video-url")
    p.add_argument("--out")
    p.set_defaults(func=cmd_notes)

    p = sub.add_parser("convert", help="convert a transcript JSON to srt, vtt, txt or md")
    p.add_argument("transcript")
    p.add_argument("--to", choices=["srt", "vtt", "txt", "md"], required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("demo", help="offline demo with a synthetic lecture and simulated models")
    p.add_argument("-o", "--out-dir", default="out/demo")
    p.add_argument("--chunk", type=float, default=30.0)
    p.add_argument("--overlap", type=float, default=2.0)
    p.add_argument("--format", choices=["text", "md", "json"], default="text")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("backends", help="show which backends are installed")
    p.set_defaults(func=cmd_backends)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.func(a))
    except (BackendError, AudioError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
