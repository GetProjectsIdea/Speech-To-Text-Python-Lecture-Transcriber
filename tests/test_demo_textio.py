import json

import pytest

from lecturescribe.audio import find_silences, read_wav
from lecturescribe.demo import CONFUSIONS, build_demo, demo_models, lecture_text, synth_audio, timed_words
from lecturescribe.models import Segment, Transcript
from lecturescribe.textio import load_text


def test_lecture_text_is_bundled():
    t = lecture_text()
    assert t.startswith("Good morning everyone.") and "binary search" in t.lower()
    assert len(t.split()) > 250


def test_timed_words_are_increasing():
    ws = timed_words()
    assert len(ws) == len(lecture_text().split())
    for a, b in zip(ws, ws[1:]):
        assert a.end <= b.start


def test_timed_words_speaking_rate_is_realistic():
    ws = timed_words()
    wpm = len(ws) / (ws[-1].end / 60)
    assert 110 < wpm < 180


def test_timed_words_scale():
    assert timed_words("a b. c", wpm_scale=2.0)[-1].end > timed_words("a b. c")[-1].end


def test_timed_words_paragraph_pause():
    ws = timed_words("one.\n\ntwo.")
    assert ws[1].start - ws[0].end > 1.5


def test_synth_audio_has_silences_at_sentence_breaks():
    ws = timed_words("First sentence here. Second sentence here.")
    a = synth_audio(ws)
    sil = find_silences(a, min_silence=0.4)
    assert any(s <= ws[2].end + 0.1 and e >= ws[3].start - 0.1 for s, e in sil)


def test_build_demo(tmp_path):
    wav, ref, words = build_demo(tmp_path / "d")
    assert read_wav(wav).duration == pytest.approx(words[-1].end + 0.6, abs=0.05)
    assert ref.read_text() == lecture_text()


def test_demo_models_are_labelled_simulated():
    ms = demo_models(timed_words())
    assert len(ms) == 2 and all("simulated" in (m.model or "") for m in ms)
    assert ms[0].confusions == CONFUSIONS


def test_load_text_txt(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("hello\n  world\n")
    assert load_text(p) == "hello world"


def test_load_text_bom(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("\ufeffhello".encode("utf-8"))
    assert load_text(p) == "hello"


def test_load_text_srt(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n\n2\n00:00:01,000 --> 00:00:02,000\nworld\n")
    assert load_text(p) == "hello world"


def test_load_text_transcript_json(tmp_path, transcript):
    p = transcript.save(tmp_path / "t.json")
    assert load_text(p) == transcript.text


def test_load_text_openai_json(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"text": "plain response"}))
    assert load_text(p) == "plain response"


def test_load_text_bad_json(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError):
        load_text(p)


def test_load_text_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_text(tmp_path / "none.txt")


def test_load_text_vtt(tmp_path):
    p = tmp_path / "a.vtt"
    p.write_text(Transcript([Segment(0, 1, "hi there")]).to_json() and "WEBVTT\n\n00:00.000 --> 00:01.000\nhi there\n")
    assert load_text(p) == "hi there"
