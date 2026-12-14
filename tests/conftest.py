import pytest

from lecturescribe.audio import concat, silence, tone, write_wav
from lecturescribe.models import Segment, Transcript, Word


def make_words(text, start=0.0, dur=0.3, gap=0.1):
    out, t = [], start
    for tok in text.split():
        out.append(Word(round(t, 3), round(t + dur, 3), tok))
        t += dur + gap
    return out


@pytest.fixture
def words():
    return make_words("Binary search finds a value in a sorted array. It halves the range every step.")


@pytest.fixture
def transcript(words):
    from lecturescribe.chunking import resegment
    return Transcript(resegment(words), "en", 8.0, "mock", "test")


@pytest.fixture
def speechy_wav(tmp_path):
    """Three 'utterances' (tones) separated by one-second silences: 0-2, 3-5, 6-8 s."""
    a = concat(tone(2.0), silence(1.0), tone(2.0, 330), silence(1.0), tone(2.0, 440))
    return write_wav(tmp_path / "speechy.wav", a)


@pytest.fixture
def seg():
    return Segment.from_words


__all__ = ["make_words"]
