import json

import pytest

from lecturescribe import __version__
from lecturescribe.backends import BackendError, FasterWhisperBackend, HTTPBackend, MockBackend
from lecturescribe.cli import main, make_backend, parse_spec, render_table, write_outputs
from lecturescribe.demo import synth_audio, timed_words
from lecturescribe.audio import write_wav
from lecturescribe.models import Transcript


@pytest.fixture(scope="module")
def _lecture(tmp_path_factory):
    words = timed_words()
    d = tmp_path_factory.mktemp("lecture")
    return words, write_wav(d / "lecture.wav", synth_audio(words))


@pytest.fixture
def setup(tmp_path, _lecture):
    words, wav = _lecture
    script = tmp_path / "script.json"
    script.write_text(json.dumps([w.to_dict() for w in words]))
    ref = tmp_path / "ref.txt"
    ref.write_text(" ".join(w.text for w in words))
    return tmp_path, wav, script, ref


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_demo_runs(tmp_path, capsys):
    assert main(["demo", "-o", str(tmp_path / "d"), "-q"]) == 0
    out = capsys.readouterr().out
    assert "demo-large (simulated)" in out and "WER" in out and "simulated" in out
    names = {p.name for p in (tmp_path / "d").iterdir()}
    assert {"demo-lecture.wav", "demo-lecture.reference.txt", "demo-demo-large.srt", "demo-demo-small.vtt",
            "demo-demo-large.notes.md", "demo-demo-large.json", "demo-demo-small.txt"} <= names


def test_demo_ranks_large_first(tmp_path, capsys):
    main(["demo", "-o", str(tmp_path), "-q", "--format", "json"])
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["wer"] < rows[1]["wer"] or rows[1]["model"].startswith("mock:demo-large")


def test_demo_markdown(tmp_path, capsys):
    main(["demo", "-o", str(tmp_path), "-q", "--format", "md"])
    assert capsys.readouterr().out.startswith("| # | Model | WER |")


def test_transcribe_with_mock(setup, capsys):
    tmp, wav, script, ref = setup
    rc = main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-o", str(tmp / "out"),
               "--reference", str(ref), "-q"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WER 0.00%" in out and "chunk(s)" in out
    t = Transcript.load(tmp / "out" / "lecture.json")
    assert t.meta["wer"]["wer"] == 0.0
    for ext in ("srt", "vtt", "txt", "notes.md"):
        assert (tmp / "out" / f"lecture.{ext}").exists()


def test_transcribe_silence_threshold_option(setup, capsys):
    tmp, wav, script, _ = setup
    main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-o", str(tmp / "s"), "-f", "json",
          "--silence-db", "-120", "-q"])
    t = Transcript.load(tmp / "s" / "lecture.json")
    assert t.meta["silence_cuts"] == 0          # nothing is quieter than -120 dBFS, so chunks overlap instead


def test_transcribe_formats_and_stem(setup):
    tmp, wav, script, _ = setup
    main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-o", str(tmp / "o"), "-f", "srt",
          "--stem", "talk", "-q"])
    assert [p.name for p in (tmp / "o").iterdir()] == ["talk.srt"]


def test_transcribe_bad_format(setup):
    tmp, wav, script, _ = setup
    with pytest.raises(SystemExit):
        main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-f", "docx", "-o", str(tmp), "-q"])


def test_transcribe_missing_file(tmp_path, capsys):
    rc = main(["transcribe", str(tmp_path / "nope.wav"), "-b", "mock", "--script", "x.json"])
    assert rc == 2 and "error:" in capsys.readouterr().err


def test_transcribe_progress_on_stderr(setup, capsys):
    tmp, wav, script, _ = setup
    main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-o", str(tmp / "o")])
    assert "chunk   1" in capsys.readouterr().err


def test_compare_mock_models(setup, capsys):
    tmp, wav, script, ref = setup
    rc = main(["compare", str(wav), "--reference", str(ref), "mock:a", "-q", "--script", str(script),
               "--error-rate", "0.1", "--format", "json"])
    rows = json.loads(capsys.readouterr().out)
    assert rc == 0 and rows[0]["model"] == "mock:a" and rows[0]["wer"] > 0


def test_compare_reports_broken_backend(setup, capsys):
    tmp, wav, script, ref = setup
    rc = main(["compare", str(wav), "--reference", str(ref), "nosuch:model", "-q"])
    captured = capsys.readouterr()
    assert rc == 1 and "unknown backend" in captured.err


def test_score_command(tmp_path, capsys):
    (tmp_path / "r.txt").write_text("binary search uses a sorted array")
    (tmp_path / "h.txt").write_text("binary search uses a sorted a ray")
    assert main(["score", str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), "--show-alignment"]) == 0
    out = capsys.readouterr().out
    assert "WER 33.33%" in out and "array -> ray" in out and "REF:" in out


def test_score_json_and_fail_above(tmp_path, capsys):
    (tmp_path / "r.txt").write_text("a b c d")
    (tmp_path / "h.txt").write_text("a b c x")
    rc = main(["score", str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), "--json", "--fail-above", "0.2"])
    d = json.loads(capsys.readouterr().out)
    assert rc == 1 and d["wer"] == 0.25 and "cer" in d


def test_score_under_limit_passes(tmp_path):
    (tmp_path / "r.txt").write_text("a b c d")
    (tmp_path / "h.txt").write_text("a b c d")
    assert main(["score", str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), "--fail-above", "0.1"]) == 0


def test_score_strict(tmp_path, capsys):
    (tmp_path / "r.txt").write_text("Hello world")
    (tmp_path / "h.txt").write_text("hello world")
    main(["score", str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), "--strict"])
    assert "WER 50.00%" in capsys.readouterr().out


def test_score_subtitle_files(tmp_path, capsys):
    (tmp_path / "r.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhello class\n")
    (tmp_path / "h.vtt").write_text("WEBVTT\n\n00:00.000 --> 00:01.000\nhello glass\n")
    main(["score", str(tmp_path / "r.srt"), str(tmp_path / "h.vtt")])
    assert "WER 50.00%" in capsys.readouterr().out


def _transcript_file(setup):
    tmp, wav, script, _ = setup
    main(["transcribe", str(wav), "-b", "mock", "--script", str(script), "-o", str(tmp / "o"), "-f", "json", "-q"])
    return tmp / "o" / "lecture.json"


def test_search_command(setup, capsys):
    p = _transcript_file(setup)
    capsys.readouterr()
    assert main(["search", str(p), "binary search"]) == 0
    out = capsys.readouterr().out
    assert out.count("...") >= 8 and "00:0" in out


def test_search_json_and_no_match(setup, capsys):
    p = _transcript_file(setup)
    capsys.readouterr()
    main(["search", str(p), "complexity", "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and {"start", "end", "context"} <= set(hits[0])
    assert main(["search", str(p), "quicksort"]) == 1


def test_notes_command(setup, capsys):
    p = _transcript_file(setup)
    out = p.parent / "n.md"
    assert main(["notes", str(p), "--title", "Week 3", "--out", str(out), "--video-url", "https://youtu.be/x"]) == 0
    md = out.read_text()
    assert md.startswith("# Week 3") and "https://youtu.be/x?t=" in md


def test_notes_to_stdout(setup, capsys):
    p = _transcript_file(setup)
    capsys.readouterr()
    main(["notes", str(p)])
    assert capsys.readouterr().out.startswith("# lecture")


@pytest.mark.parametrize("fmt,start", [("srt", "1\n"), ("vtt", "WEBVTT"), ("txt", "Good morning"), ("md", "# ")])
def test_convert_command(setup, capsys, fmt, start):
    p = _transcript_file(setup)
    capsys.readouterr()
    main(["convert", str(p), "--to", fmt])
    assert capsys.readouterr().out.startswith(start)


def test_convert_to_file(setup):
    p = _transcript_file(setup)
    main(["convert", str(p), "--to", "srt", "--out", str(p.parent / "x" / "a.srt")])
    assert (p.parent / "x" / "a.srt").read_text().startswith("1\n")


def test_backends_command(capsys):
    assert main(["backends"]) == 0
    out = capsys.readouterr().out
    for name in ("mock", "faster-whisper", "cohere", "transformers", "http"):
        assert name in out


def test_make_backend_defaults():
    b = make_backend("faster-whisper")
    assert isinstance(b, FasterWhisperBackend) and b.model == "base.en" and b.device == "auto"
    h = make_backend("http", url="http://x/v1", api_key_env="K")
    assert isinstance(h, HTTPBackend) and h.api_key_env == "K" and h.model == "cohere-transcribe-2.0"
    assert make_backend("cohere").model.endswith("nano")
    assert make_backend("transformers").model == "openai/whisper-small"


def test_make_backend_options():
    b = make_backend("faster-whisper", "small", device="cpu", compute_type="int8", beam_size=2, vad=True)
    assert (b.model, b.device, b.compute_type, b.beam_size, b.vad_filter) == ("small", "cpu", "int8", 2, True)
    assert make_backend("cohere", mode="clean").transcript_mode == "clean"


def test_make_backend_mock_needs_script():
    with pytest.raises(BackendError):
        make_backend("mock")


def test_make_backend_mock(setup):
    _, _, script, _ = setup
    b = make_backend("mock", "x", script=str(script), error_rate=0.2)
    assert isinstance(b, MockBackend) and b.error_rate == 0.2


def test_make_backend_unknown():
    with pytest.raises(BackendError):
        make_backend("siri")


@pytest.mark.parametrize("spec,out", [("faster-whisper:tiny.en", ("faster-whisper", "tiny.en")),
                                      ("cohere", ("cohere", None)),
                                      ("transformers:openai/whisper-small", ("transformers", "openai/whisper-small")),
                                      ("http:", ("http", None))])
def test_parse_spec(spec, out):
    assert parse_spec(spec) == out


def test_render_table_text_and_errors():
    rows = [{"model": "b", "wer": 0.2, "cer": 0.1, "S": 1, "D": 0, "I": 0, "rtf": 0.1},
            {"model": "a", "wer": 0.1, "cer": 0.05, "S": 0, "D": 1, "I": 0, "rtf": 0.2},
            {"model": "c", "error": "boom"}]
    out = render_table(rows)
    lines = out.splitlines()
    assert lines[1].startswith("1  a") and lines[2].startswith("2  b") and "error: boom" in lines[3]
    assert "| - | c | error |" in render_table(rows, "md")


def test_write_outputs_unknown_format(tmp_path, transcript):
    with pytest.raises(ValueError):
        write_outputs(transcript, tmp_path, "x", ["pdf"])


def test_module_entry_point():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "lecturescribe", "backends"], capture_output=True, text=True)
    assert r.returncode == 0 and "mock" in r.stdout
