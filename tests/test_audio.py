import array
import wave

import pytest

from lecturescribe import audio as A
from lecturescribe.audio import (TARGET_RATE, Audio, AudioError, concat, copy_wav_range, find_silences,
                                 frame_energies, prepare_wav, read_wav, resample, rms_db, silence,
                                 silences_from_energies, stream_energies, tone, wav_info, write_wav)


def _write_raw(path, samples, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        if width == 1:
            w.writeframes(bytes(samples))
        else:
            w.writeframes(array.array("h" if width == 2 else "i", samples).tobytes())
    return path


def test_tone_length_and_amplitude():
    t = tone(0.5, amp=0.5)
    assert len(t.samples) == 8000
    assert max(t.samples) == pytest.approx(0.5, abs=1e-3)
    assert t.duration == 0.5


def test_silence_is_zero():
    s = silence(0.25)
    assert len(s.samples) == 4000 and set(s.samples) == {0.0}


def test_concat():
    c = concat(tone(1.0), silence(0.5))
    assert c.duration == 1.5


def test_concat_empty():
    assert concat().samples == []


def test_concat_rate_mismatch():
    with pytest.raises(AudioError):
        concat(tone(0.1, rate=8000), tone(0.1))


def test_audio_slice():
    a = concat(silence(1.0), tone(1.0))
    s = a.slice(1.0, 1.5)
    assert s.duration == 0.5 and max(s.samples) > 0.1


def test_audio_zero_rate_duration():
    assert Audio([], 0).duration == 0.0


def test_write_read_roundtrip(tmp_path):
    a = tone(0.2)
    p = write_wav(tmp_path / "x" / "t.wav", a)
    b = read_wav(p)
    assert b.rate == 16000 and len(b.samples) == len(a.samples)
    assert max(abs(x - y) for x, y in zip(a.samples, b.samples)) < 1e-3


def test_write_clips_out_of_range(tmp_path):
    p = write_wav(tmp_path / "c.wav", Audio([2.0, -2.0], 16000))
    b = read_wav(p)
    assert b.samples[0] == pytest.approx(1.0, abs=1e-3) and b.samples[1] == pytest.approx(-1.0, abs=1e-3)


def test_read_stereo_mixes_to_mono(tmp_path):
    p = _write_raw(tmp_path / "s.wav", [16384, 0, 16384, 0], channels=2)
    a = read_wav(p)
    assert len(a.samples) == 2 and a.samples[0] == pytest.approx(0.25)


def test_read_8bit(tmp_path):
    p = _write_raw(tmp_path / "e.wav", [128, 255, 0], width=1)
    a = read_wav(p)
    assert a.samples[0] == 0.0 and a.samples[1] > 0.9 and a.samples[2] == -1.0


def test_read_32bit(tmp_path):
    p = _write_raw(tmp_path / "w.wav", [2 ** 30, -(2 ** 30)], width=4)
    a = read_wav(p)
    assert a.samples == [pytest.approx(0.5), pytest.approx(-0.5)]


def test_read_24bit_rejected(tmp_path):
    p = tmp_path / "t.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00\x00" * 4)
    with pytest.raises(AudioError, match="24-bit"):
        read_wav(p)


def test_read_not_a_wav(tmp_path):
    p = tmp_path / "x.wav"
    p.write_bytes(b"not audio at all")
    with pytest.raises(AudioError):
        read_wav(p)


def test_resample_halves_length():
    a = Audio([0.0, 1.0] * 8000, 32000)
    b = resample(a, 16000)
    assert b.rate == 16000 and len(b.samples) == 8000


def test_resample_upsample_interpolates():
    b = resample(Audio([0.0, 1.0], 8000), 16000)
    assert b.samples[:3] == [0.0, 0.5, 1.0]


def test_resample_same_rate_copies():
    a = Audio([0.1], 16000)
    b = resample(a)
    assert b.samples == a.samples and b.samples is not a.samples


def test_resample_preserves_duration():
    a = tone(1.0, rate=44100)
    assert resample(a).duration == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("samples,expected", [([], -100.0), ([0.0] * 10, -100.0), ([1.0, -1.0], 0.0),
                                              ([0.1] * 10, -20.0)])
def test_rms_db(samples, expected):
    assert rms_db(samples) == pytest.approx(expected, abs=0.01)


def test_frame_energies_count():
    assert len(frame_energies(tone(0.3), 30)) == 10


def test_find_silences_between_tones():
    a = concat(tone(1.0), silence(1.0), tone(1.0))
    s = find_silences(a)
    assert len(s) == 1
    start, end = s[0]
    assert start == pytest.approx(1.0, abs=0.05) and end == pytest.approx(2.0, abs=0.05)


def test_find_silences_min_length():
    a = concat(tone(1.0), silence(0.2), tone(1.0))
    assert find_silences(a, min_silence=0.4) == []


def test_find_silences_trailing():
    a = concat(tone(1.0), silence(1.0))
    s = find_silences(a)
    assert s and s[-1][1] == pytest.approx(2.0, abs=0.05)


def test_find_silences_threshold():
    a = concat(tone(1.0), tone(1.0, amp=0.001), tone(1.0))   # -63 dBFS "room noise"
    assert len(find_silences(a, threshold_db=-40)) == 1
    assert find_silences(a, threshold_db=-80) == []


def test_silences_from_energies_without_duration():
    assert silences_from_energies([-90.0] * 20, 30, -40, 0.4) == [(0.0, 0.6)]


def test_wav_info(speechy_wav):
    i = wav_info(speechy_wav)
    assert i.rate == 16000 and i.channels == 1 and i.width == 2
    assert i.duration == pytest.approx(8.0)
    assert i.is_asr_ready


def test_wav_info_not_ready(tmp_path):
    p = write_wav(tmp_path / "a.wav", tone(0.1, rate=44100))
    assert not wav_info(p).is_asr_ready


def test_wav_info_zero_rate_duration():
    assert A.WavInfo(0, 1, 2, 10).duration == 0.0


def test_wav_info_bad_file(tmp_path):
    p = tmp_path / "b.wav"
    p.write_text("x")
    with pytest.raises(AudioError):
        wav_info(p)


def test_stream_energies_matches_in_memory(speechy_wav):
    s = stream_energies(speechy_wav)
    m = frame_energies(read_wav(speechy_wav))
    assert len(s) == len(m)
    assert max(abs(x - y) for x, y in zip(s, m)) < 0.5


def test_stream_energies_stereo_falls_back(tmp_path):
    p = _write_raw(tmp_path / "s.wav", [1000, 1000] * 1600, channels=2)
    assert len(stream_energies(p)) == 4


def test_copy_wav_range(speechy_wav, tmp_path):
    p = copy_wav_range(speechy_wav, tmp_path / "c" / "part.wav", 2.5, 5.5)
    assert wav_info(p).duration == pytest.approx(3.0)


def test_copy_wav_range_clamps_end(speechy_wav, tmp_path):
    p = copy_wav_range(speechy_wav, tmp_path / "p.wav", 7.0, 99.0)
    assert wav_info(p).duration == pytest.approx(1.0)


def test_copy_wav_range_empty(speechy_wav, tmp_path):
    with pytest.raises(AudioError):
        copy_wav_range(speechy_wav, tmp_path / "p.wav", 3.0, 3.0)


def test_prepare_wav_ready_file_is_reused(speechy_wav, tmp_path):
    assert prepare_wav(speechy_wav, tmp_path) == speechy_wav


def test_prepare_wav_resamples_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ffmpeg_available", lambda: False)
    src = write_wav(tmp_path / "hi.wav", tone(0.5, rate=44100))
    (tmp_path / "w").mkdir()
    out = prepare_wav(src, tmp_path / "w")
    assert wav_info(out).is_asr_ready and wav_info(out).duration == pytest.approx(0.5, abs=0.01)


def test_prepare_wav_missing(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        prepare_wav(tmp_path / "nope.mp3", tmp_path)


def test_prepare_wav_mp3_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ffmpeg_available", lambda: False)
    p = tmp_path / "lecture.mp3"
    p.write_bytes(b"ID3")
    with pytest.raises(AudioError, match="ffmpeg"):
        prepare_wav(p, tmp_path)


def test_prepare_wav_uses_ffmpeg_for_other_formats(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "ffmpeg_available", lambda: True)

    def fake_run(cmd, capture_output, text):
        calls.append(cmd)
        write_wav(cmd[-1], tone(0.1))

        class R:
            returncode, stderr = 0, ""
        return R()
    monkeypatch.setattr(A.subprocess, "run", fake_run)
    p = tmp_path / "talk.m4a"
    p.write_bytes(b"....")
    out = prepare_wav(p, tmp_path)
    assert out.name == "talk.16k.wav" and calls[0][0] == "ffmpeg"


def test_to_wav_reports_ffmpeg_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ffmpeg_available", lambda: True)

    class R:
        returncode, stderr = 1, "Invalid data found"
    monkeypatch.setattr(A.subprocess, "run", lambda *a, **k: R())
    with pytest.raises(AudioError, match="Invalid data"):
        A.to_wav(tmp_path / "x.mp3", tmp_path / "x.wav")


def test_ffmpeg_command_shape():
    cmd = A.ffmpeg_command("in.mp4", "out.wav")
    assert cmd[0] == "ffmpeg" and "-ar" in cmd and "16000" in cmd and "-ac" in cmd and cmd[-1] == "out.wav"
    assert "-vn" in cmd                         # video files: drop the picture


def test_load_audio_wav(speechy_wav):
    a = A.load_audio(speechy_wav)
    assert a.rate == TARGET_RATE and a.duration == pytest.approx(8.0)


def test_load_audio_missing(tmp_path):
    with pytest.raises(AudioError):
        A.load_audio(tmp_path / "x.wav")
