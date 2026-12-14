import pytest

from lecturescribe.audio import concat, silence, tone, write_wav
from lecturescribe.backends import MockBackend
from lecturescribe.demo import synth_audio, timed_words
from lecturescribe.pipeline import transcribe_file
from lecturescribe.wer import wer
from conftest import make_words


@pytest.fixture(scope="module")
def lecture(tmp_path_factory):
    words = timed_words()
    return write_wav(tmp_path_factory.mktemp("p") / "lecture.wav", synth_audio(words)), words


def test_pipeline_perfect_model_reproduces_script(lecture):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words), "en", chunk_seconds=30)
    assert [w.text for w in t.words] == [w.text for w in words]
    assert t.meta["chunks"] > 1


def test_pipeline_times_are_absolute(lecture):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words), chunk_seconds=20)
    for a, b in zip(t.words, words):
        assert a.start == pytest.approx(b.start, abs=0.002)


def test_pipeline_cuts_in_silence(lecture):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words), chunk_seconds=30)
    assert t.meta["silence_cuts"] >= 1


def test_pipeline_no_chunking(lecture):
    wav, words = lecture
    m = MockBackend(words)
    t = transcribe_file(wav, m, chunk_seconds=0)
    assert t.meta["chunks"] == 1 and len(m.calls) == 1
    assert len(t.words) == len(words)


@pytest.mark.parametrize("chunk,overlap", [(10, 1), (15, 2), (25, 3), (45, 2)])
def test_pipeline_any_chunking_keeps_every_word(lecture, chunk, overlap):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words), chunk_seconds=chunk, overlap=overlap)
    assert [w.text for w in t.words] == [w.text for w in words]


def test_pipeline_overlap_without_silence(tmp_path):
    words = make_words(" ".join(f"w{i}" for i in range(100)), dur=0.3, gap=0.1)   # continuous 'speech'
    wav = write_wav(tmp_path / "c.wav", tone(40.0))                              # no silences at all
    t = transcribe_file(wav, MockBackend(words), chunk_seconds=10, overlap=2)
    assert t.meta["silence_cuts"] == 0 and t.meta["chunks"] >= 4
    assert [w.text for w in t.words] == [w.text for w in words]


def test_pipeline_progress_callback(lecture):
    wav, words = lecture
    seen = []
    transcribe_file(wav, MockBackend(words), chunk_seconds=30, progress=lambda c, n, e: seen.append((c.index, n)))
    assert [i for i, _ in seen] == list(range(len(seen))) and sum(n for _, n in seen) >= len(words)


def test_pipeline_meta_and_rtf(lecture):
    wav, words = lecture
    ticks = iter([0.0, 14.0])
    t = transcribe_file(wav, MockBackend(words, model="m"), clock=lambda: next(ticks, 14.0))
    assert t.meta["elapsed_s"] == 14.0
    assert t.meta["rtf"] == pytest.approx(14.0 / t.duration, abs=1e-3)
    assert t.backend == "mock" and t.model == "m" and t.meta["source"] == "lecture.wav"


def test_pipeline_language_from_backend(lecture):
    wav, words = lecture
    assert transcribe_file(wav, MockBackend(words, language="hi")).language == "hi"


def test_pipeline_errors_give_expected_wer(lecture):
    wav, words = lecture
    ref = " ".join(w.text for w in words)
    t = transcribe_file(wav, MockBackend(words, error_rate=0.1, seed=5))
    r = wer(ref, t.text)
    assert 0.03 < r.wer < 0.2


def test_pipeline_segments_are_subtitle_sized(lecture):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words))
    assert all(len(s.text) <= 84 and s.duration <= 7.0 + 1e-6 for s in t.segments)


def test_pipeline_custom_segment_limits(lecture):
    wav, words = lecture
    t = transcribe_file(wav, MockBackend(words), max_chars=42, max_duration=4)
    assert all(len(s.text) <= 42 for s in t.segments)


def test_pipeline_resamples_44k(tmp_path):
    words = make_words("hello world")
    wav = write_wav(tmp_path / "hi.wav", concat(tone(1.0, rate=44100), silence(0.5, 44100)))
    t = transcribe_file(wav, MockBackend(words))
    assert t.duration == pytest.approx(1.5, abs=0.01) and t.text == "hello world"


def test_pipeline_cleans_temp_files(lecture, tmp_path):
    wav, words = lecture
    work = tmp_path / "work"
    work.mkdir()
    transcribe_file(wav, MockBackend(words), workdir=work)
    assert list(work.iterdir()) == []
