import json

import pytest

from lecturescribe.models import Segment, Transcript, Word, join_words
from conftest import make_words


def test_word_basic():
    w = Word(1.0, 1.5, "hello", 0.9)
    assert w.mid == 1.25
    assert w.to_dict() == {"start": 1.0, "end": 1.5, "text": "hello", "probability": 0.9}


def test_word_without_probability_omits_key():
    assert "probability" not in Word(0, 1, "x").to_dict()


@pytest.mark.parametrize("start,end", [(-0.1, 1.0), (2.0, 1.0)])
def test_word_rejects_bad_times(start, end):
    with pytest.raises(ValueError):
        Word(start, end, "x")


def test_word_zero_length_allowed():
    assert Word(1.0, 1.0, "x").mid == 1.0


def test_word_shifted():
    w = Word(1.0, 1.5, "a", 0.5).shifted(10)
    assert (w.start, w.end, w.text, w.probability) == (11.0, 11.5, "a", 0.5)


def test_word_from_dict_accepts_openai_style_key():
    w = Word.from_dict({"word": " hi ", "start": 0, "end": 0.2})
    assert w.text == "hi"


def test_word_from_dict_needs_text():
    with pytest.raises(ValueError):
        Word.from_dict({"start": 0, "end": 1})


def test_word_from_dict_probability():
    assert Word.from_dict({"text": "a", "start": 0, "end": 1, "probability": "0.5"}).probability == 0.5


def test_segment_from_words():
    s = Segment.from_words(make_words("hello there world"))
    assert s.text == "hello there world"
    assert s.start == 0.0 and s.end == pytest.approx(1.1)
    assert s.duration == pytest.approx(1.1)


def test_segment_from_words_empty():
    with pytest.raises(ValueError):
        Segment.from_words([])


def test_segment_bad_times():
    with pytest.raises(ValueError):
        Segment(2.0, 1.0, "x")


def test_segment_from_dict_builds_text_from_words():
    s = Segment.from_dict({"start": 0, "end": 1, "words": [{"start": 0, "end": 0.5, "text": "a"},
                                                           {"start": 0.5, "end": 1, "text": "b"}]})
    assert s.text == "a b"


@pytest.mark.parametrize("tokens,expected", [
    (["Hello", ",", "world", "."], "Hello, world."),
    (["it", "'s", "fine"], "it's fine"),
    (["do", "n't"], "don't"),
    (["(", "note", ")"], "(note)"),
    (["50", "%"], "50%"),
    (["what", "?"], "what?"),
    (["", " ", "x"], "x"),
    (["state-", "of"], "state-of"),
])
def test_join_words(tokens, expected):
    assert join_words([Word(0, 0, t) for t in tokens]) == expected


def test_transcript_properties(transcript):
    assert transcript.text.startswith("Binary search")
    assert len(transcript.words) == 15
    assert transcript.end == transcript.segments[-1].end


def test_transcript_empty():
    t = Transcript([])
    assert t.text == "" and t.words == [] and t.end == 0.0


def test_transcript_roundtrip(tmp_path, transcript):
    transcript.meta["rtf"] = 0.1
    p = transcript.save(tmp_path / "sub" / "t.json")
    back = Transcript.load(p)
    assert back.text == transcript.text
    assert back.language == "en" and back.model == "test" and back.meta == {"rtf": 0.1}
    assert [w.text for w in back.words] == [w.text for w in transcript.words]


def test_transcript_json_is_utf8(tmp_path):
    t = Transcript([Segment(0, 1, "नमस्ते दुनिया")])
    assert "नमस्ते" in t.to_json()
    t.save(tmp_path / "u.json")
    assert Transcript.load(tmp_path / "u.json").text == "नमस्ते दुनिया"


def test_transcript_from_dict_requires_segments():
    with pytest.raises(ValueError):
        Transcript.from_dict({"text": "x"})


def test_transcript_to_dict_has_text(transcript):
    d = json.loads(transcript.to_json())
    assert d["text"] == transcript.text and d["backend"] == "mock"
