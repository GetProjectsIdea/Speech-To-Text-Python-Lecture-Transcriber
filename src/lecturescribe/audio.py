"""Audio helpers using only the standard library.

WAV files are read with the ``wave`` module. Other formats (MP3, M4A, OGG,
video files) are converted to 16 kHz mono WAV with ffmpeg when it is installed.
Samples are plain Python floats in the range -1.0 to 1.0.
"""
from __future__ import annotations

import array
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

TARGET_RATE = 16_000  # what Whisper-family and most ASR models expect


class AudioError(Exception):
    pass


@dataclass
class Audio:
    samples: list[float]
    rate: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.rate if self.rate else 0.0

    def slice(self, start: float, end: float) -> "Audio":
        a = max(0, int(round(start * self.rate)))
        b = min(len(self.samples), int(round(end * self.rate)))
        return Audio(self.samples[a:b], self.rate)


def read_wav(path: str | Path) -> Audio:
    """Read an 8, 16 or 32-bit PCM WAV file and mix it down to mono."""
    try:
        with wave.open(str(path), "rb") as w:
            ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise AudioError(f"{path}: not a PCM WAV file ({e})") from e
    if width == 1:
        vals = [(b - 128) / 128.0 for b in raw]
    elif width in (2, 4):
        code = "h" if width == 2 else "i"
        a = array.array(code)
        a.frombytes(raw[: len(raw) - len(raw) % width])
        if sys.byteorder == "big":
            a.byteswap()
        scale = float(2 ** (8 * width - 1))
        vals = [v / scale for v in a]
    else:
        raise AudioError(f"{path}: {8 * width}-bit WAV is not supported, use 16-bit PCM")
    if ch > 1:
        vals = [sum(vals[i:i + ch]) / ch for i in range(0, len(vals) - ch + 1, ch)]
    return Audio(vals, rate)


def write_wav(path: str | Path, audio: Audio) -> Path:
    """Write mono 16-bit PCM WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = array.array("h", (int(max(-1.0, min(1.0, s)) * 32767) for s in audio.samples))
    if sys.byteorder == "big":
        a.byteswap()
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes(a.tobytes())
    return p


def resample(audio: Audio, rate: int = TARGET_RATE) -> Audio:
    """Linear-interpolation resampler. Good enough for speech; ffmpeg is better."""
    if audio.rate == rate or not audio.samples:
        return Audio(list(audio.samples), rate)
    ratio = audio.rate / rate
    n = int(len(audio.samples) / ratio)
    s = audio.samples
    out = []
    last = len(s) - 1
    for i in range(n):
        x = i * ratio
        j = int(x)
        f = x - j
        out.append(s[j] if j >= last else s[j] * (1 - f) + s[j + 1] * f)
    return Audio(out, rate)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_command(src: str | Path, dst: str | Path, rate: int = TARGET_RATE) -> list[str]:
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)]


def to_wav(src: str | Path, dst: str | Path, rate: int = TARGET_RATE) -> Path:
    """Convert any audio or video file to 16 kHz mono WAV with ffmpeg."""
    if not ffmpeg_available():
        raise AudioError(f"{src}: only .wav is supported without ffmpeg. Install ffmpeg or convert the file first.")
    r = subprocess.run(ffmpeg_command(src, dst, rate), capture_output=True, text=True)
    if r.returncode != 0:
        raise AudioError(f"ffmpeg could not convert {src}: {r.stderr.strip()[:300]}")
    return Path(dst)


def load_audio(path: str | Path, workdir: str | Path | None = None) -> Audio:
    """Load any supported file as 16 kHz mono samples."""
    p = Path(path)
    if not p.exists():
        raise AudioError(f"{p}: file not found")
    if p.suffix.lower() == ".wav":
        try:
            return resample(read_wav(p))
        except AudioError:
            if not ffmpeg_available():
                raise
    tmp = Path(workdir or p.parent) / (p.stem + ".16k.wav")
    return read_wav(to_wav(p, tmp))


def rms_db(samples: list[float]) -> float:
    """Loudness of a block in dBFS (0 = full scale, silence is about -100)."""
    if not samples:
        return -100.0
    ms = sum(x * x for x in samples) / len(samples)
    return -100.0 if ms <= 1e-10 else 10 * math.log10(ms)


def frame_energies(audio: Audio, frame_ms: int = 30) -> list[float]:
    n = max(1, int(audio.rate * frame_ms / 1000))
    return [rms_db(audio.samples[i:i + n]) for i in range(0, len(audio.samples), n)]


def find_silences(audio: Audio, threshold_db: float = -40.0, min_silence: float = 0.4,
                  frame_ms: int = 30) -> list[tuple[float, float]]:
    """Return (start, end) seconds of quiet stretches at least ``min_silence`` long.

    These are good places to cut long recordings, because a cut inside silence
    never splits a word.
    """
    return silences_from_energies(frame_energies(audio, frame_ms), frame_ms, threshold_db, min_silence,
                                  audio.duration)


def silences_from_energies(energies: list[float], frame_ms: int = 30, threshold_db: float = -40.0,
                           min_silence: float = 0.4, duration: float | None = None) -> list[tuple[float, float]]:
    step = frame_ms / 1000
    out: list[tuple[float, float]] = []
    start: float | None = None
    for i, e in enumerate(energies):
        t = i * step
        if e < threshold_db:
            if start is None:
                start = t
        elif start is not None:
            if t - start >= min_silence:
                out.append((round(start, 3), round(t, 3)))
            start = None
    if start is not None:
        end = len(energies) * step if duration is None else min(len(energies) * step, duration)
        if end - start >= min_silence:
            out.append((round(start, 3), round(end, 3)))
    return out


@dataclass(frozen=True)
class WavInfo:
    rate: int
    channels: int
    width: int
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / self.rate if self.rate else 0.0

    @property
    def is_asr_ready(self) -> bool:
        """16 kHz, mono, 16-bit: can be chunked by copying bytes."""
        return self.rate == TARGET_RATE and self.channels == 1 and self.width == 2


def wav_info(path: str | Path) -> WavInfo:
    try:
        with wave.open(str(path), "rb") as w:
            return WavInfo(w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
    except (wave.Error, EOFError) as e:
        raise AudioError(f"{path}: not a PCM WAV file ({e})") from e


def stream_energies(path: str | Path, frame_ms: int = 30) -> list[float]:
    """Frame loudness of a 16-bit mono WAV without loading it all into memory.

    A one-hour lecture is about 115 MB of 16 kHz audio; this reads it in small
    blocks, so memory stays flat however long the recording is.
    """
    info = wav_info(path)
    if info.width != 2 or info.channels != 1:
        return frame_energies(read_wav(path), frame_ms)
    n = max(1, int(info.rate * frame_ms / 1000))
    out: list[float] = []
    with wave.open(str(path), "rb") as w:
        while True:
            raw = w.readframes(n)
            if not raw:
                break
            a = array.array("h")
            a.frombytes(raw[: len(raw) - len(raw) % 2])
            if sys.byteorder == "big":
                a.byteswap()
            ms = sum(v * v for v in a) / (len(a) * 32768.0 * 32768.0) if len(a) else 0.0
            out.append(-100.0 if ms <= 1e-10 else 10 * math.log10(ms))
    return out


def copy_wav_range(src: str | Path, dst: str | Path, start: float, end: float) -> Path:
    """Copy [start, end) seconds of a WAV into a new file (byte copy, no decoding)."""
    if end <= start:
        raise AudioError(f"empty range {start}-{end}")
    p = Path(dst)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src), "rb") as r:
        rate, total = r.getframerate(), r.getnframes()
        a = max(0, int(round(start * rate)))
        b = min(total, int(round(end * rate)))
        r.setpos(a)
        raw = r.readframes(max(0, b - a))
        with wave.open(str(p), "wb") as w:
            w.setnchannels(r.getnchannels())
            w.setsampwidth(r.getsampwidth())
            w.setframerate(rate)
            w.writeframes(raw)
    return p


def prepare_wav(path: str | Path, workdir: str | Path) -> Path:
    """Return a 16 kHz mono 16-bit WAV for ``path``, converting only when needed."""
    p = Path(path)
    if not p.exists():
        raise AudioError(f"{p}: file not found")
    dst = Path(workdir) / (p.stem + ".16k.wav")
    if p.suffix.lower() == ".wav":
        try:
            if wav_info(p).is_asr_ready:
                return p
        except AudioError:
            if not ffmpeg_available():
                raise
        else:
            if not ffmpeg_available():
                return write_wav(dst, resample(read_wav(p)))
    return to_wav(p, dst)


def tone(seconds: float, freq: float = 220.0, rate: int = TARGET_RATE, amp: float = 0.5) -> Audio:
    """A sine tone, used by tests and the demo to stand in for speech."""
    n = int(seconds * rate)
    return Audio([amp * math.sin(2 * math.pi * freq * i / rate) for i in range(n)], rate)


def silence(seconds: float, rate: int = TARGET_RATE) -> Audio:
    return Audio([0.0] * int(seconds * rate), rate)


def concat(*parts: Audio) -> Audio:
    if not parts:
        return Audio([], TARGET_RATE)
    rate = parts[0].rate
    if any(p.rate != rate for p in parts):
        raise AudioError("cannot join audio with different sample rates")
    out: list[float] = []
    for p in parts:
        out.extend(p.samples)
    return Audio(out, rate)
