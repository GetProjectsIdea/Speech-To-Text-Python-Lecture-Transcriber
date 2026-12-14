"""Speech-to-text backends.

Every backend turns one WAV file (16 kHz mono) into a :class:`Transcript`
whose times are relative to the start of that file. Heavy libraries are
imported lazily, so the core package installs with no dependencies and the
tests never download a model.

=============  ===============================================================
Backend        What it runs
=============  ===============================================================
mock           A scripted transcript, optionally with deterministic errors
faster-whisper Open-weight Whisper models on CPU or GPU (CTranslate2)
cohere         Cohere Transcribe 2 / 2 Nano through Hugging Face Transformers
transformers   Any model that works with the Transformers ASR pipeline
http           Any OpenAI-compatible /v1/audio/transcriptions server
=============  ===============================================================
"""
from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .audio import read_wav, wav_info
from .chunking import resegment, words_from_segments
from .models import Segment, Transcript, Word


class BackendError(Exception):
    pass


class Backend:
    name = "base"
    model: str | None = None

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        """Transcribe one WAV. ``offset`` is where this file starts in the full recording."""
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name}:{self.model}" if self.model else self.name


def _transcript(words: list[Word], backend: Backend, language: str | None, duration: float | None,
                segments: list[Segment] | None = None) -> Transcript:
    segs = resegment(words) if words else (segments or [])
    return Transcript(segs, language, duration, backend.name, backend.model)


# ---------------------------------------------------------------- mock

def _misspell(text: str) -> str:
    """A sound-alike style mistake that keeps trailing punctuation: 'search.' -> 'searc.'."""
    core = text.rstrip(".,?!")
    tail = text[len(core):]
    if len(core) > 4:
        core = core[:-1]
    elif core.lower() in ("a", "an", "the"):
        core = "the" if core.lower() != "the" else "a"
    else:
        core = core + "s"
    return core + tail


class MockBackend(Backend):
    """Returns words from a script, so the whole pipeline runs offline.

    ``error_rate`` injects deterministic substitutions, deletions and insertions
    (seeded), which makes WER scoring testable and the demo realistic.
    """

    name = "mock"

    def __init__(self, script: list[Word], model: str = "scripted", error_rate: float = 0.0, seed: int = 7,
                 confusions: dict[str, str] | None = None, language: str = "en") -> None:
        if not 0.0 <= error_rate <= 1.0:
            raise ValueError("error_rate must be between 0 and 1")
        self.script = sorted(script, key=lambda w: w.start)
        self.model = model
        self.error_rate = error_rate
        self.seed = seed
        self.confusions = confusions or {}
        self.language = language
        self.calls: list[tuple[float, float]] = []

    @classmethod
    def from_json(cls, path: str | Path, **kw: Any) -> "MockBackend":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = data["words"] if isinstance(data, dict) else data
        return cls([Word.from_dict(w) for w in items], **kw)

    def _corrupt(self, words: list[Word]) -> list[Word]:
        if self.error_rate == 0 and not self.confusions:
            return words
        out: list[Word] = []
        for w in words:
            key = w.text.strip(".,?!").lower()
            if key in self.confusions:
                tail = w.text[len(w.text.rstrip(".,?!")):]
                out.append(Word(w.start, w.end, self.confusions[key] + tail, w.probability))
                continue
            # a per-word RNG keyed on time keeps errors stable whatever the chunking
            rng = random.Random(f"{self.seed}:{w.start:.3f}")
            r = rng.random()
            if r < self.error_rate * 0.5:
                out.append(Word(w.start, w.end, _misspell(w.text), 0.4))
            elif r < self.error_rate * 0.8:
                continue                                   # deletion
            elif r < self.error_rate:
                out.append(w)
                out.append(Word(w.end, w.end, "and", 0.3))  # insertion
            else:
                out.append(w)
        return out

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        dur = wav_info(path).duration
        self.calls.append((offset, offset + dur))
        picked = [w for w in self.script if offset <= w.mid < offset + dur]
        rel = [Word(round(max(0.0, w.start - offset), 3), round(max(0.0, w.end - offset), 3), w.text, w.probability)
               for w in self._corrupt(picked)]
        return _transcript(rel, self, language or self.language, dur)


# ---------------------------------------------------------------- faster-whisper

class FasterWhisperBackend(Backend):
    """Whisper models through faster-whisper (CTranslate2), with word timestamps.

    Model names: tiny, base, small, medium, large-v3, distil-large-v3, or the
    English-only tiny.en, base.en, small.en, medium.en. ``int8`` on CPU is the
    fastest setting for a laptop without a GPU. ``temperature=0`` (greedy or
    beam search with no random fallback) makes WER runs repeatable; pass a
    tuple such as ``(0.0, 0.2, 0.4)`` to allow faster-whisper's fallback.
    """

    name = "faster-whisper"

    def __init__(self, model: str = "base.en", device: str = "auto", compute_type: str = "default",
                 beam_size: int = 5, vad_filter: bool = False, factory: Callable[..., Any] | None = None,
                 temperature: float | tuple[float, ...] = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._factory = factory
        self._impl: Any = None

    def _load(self) -> Any:
        if self._impl is None:
            factory = self._factory
            if factory is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as e:
                    raise BackendError('faster-whisper is not installed: pip install -e ".[whisper]"') from e
                factory = WhisperModel
            self._impl = factory(self.model, device=self.device, compute_type=self.compute_type)
        return self._impl

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        impl = self._load()
        # Pass decoded samples, not the path: faster-whisper then skips its own
        # PyAV decoding step (faster-whisper 1.2.1 cannot open files with recent PyAV releases).
        audio = read_wav(path)
        try:
            import numpy as np
            source: Any = np.asarray(audio.samples, dtype="float32")
        except ImportError:  # numpy ships with faster-whisper, but stay safe
            source = str(path)
        segments, info = impl.transcribe(source, language=language, beam_size=self.beam_size,
                                         word_timestamps=True, vad_filter=self.vad_filter,
                                         condition_on_previous_text=False, temperature=self.temperature)
        words: list[Word] = []
        segs: list[Segment] = []
        for s in segments:
            sw = [Word(max(0.0, float(w.start)), max(float(w.start), float(w.end)), str(w.word).strip(),
                       float(getattr(w, "probability", 0.0) or 0.0))
                  for w in (getattr(s, "words", None) or []) if str(w.word).strip()]
            words.extend(sw)
            segs.append(Segment(float(s.start), float(s.end), str(s.text).strip(), sw))
        if not words:
            words = words_from_segments(segs)
        return _transcript(words, self, getattr(info, "language", language), getattr(info, "duration", None), segs)


# ---------------------------------------------------------------- Cohere Transcribe 2 (Transformers)

class CohereTranscribeBackend(Backend):
    """Cohere Transcribe 2 or 2 Nano, run locally through Hugging Face Transformers.

    Follows the usage on the model card: ``apply_transcription_request``, then
    ``generate(..., return_alignment_logits=True)`` and ``align_word_timestamps``
    for word times. Needs ``transformers>=5.27`` (Python 3.11+) and PyTorch.
    """

    name = "cohere"
    MODELS = {"transcribe-2": "CohereLabs/cohere-transcribe-2.0",
              "transcribe-2-nano": "CohereLabs/cohere-transcribe-2.0-nano"}

    def __init__(self, model: str = "transcribe-2-nano", transcript_mode: str = "verbatim",
                 device_map: str = "auto", loader: Callable[[str], tuple[Any, Any]] | None = None) -> None:
        if transcript_mode not in ("verbatim", "clean"):
            raise ValueError("transcript_mode must be 'verbatim' or 'clean'")
        self.model = self.MODELS.get(model, model)
        self.transcript_mode = transcript_mode
        self.device_map = device_map
        self._loader = loader
        self._pair: tuple[Any, Any] | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._pair is None:
            if self._loader is not None:
                self._pair = self._loader(self.model or "")
            else:
                try:
                    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
                except ImportError as e:
                    raise BackendError('Transformers is not installed: pip install -e ".[cohere]"') from e
                proc = AutoProcessor.from_pretrained(self.model)
                mdl = AutoModelForSpeechSeq2Seq.from_pretrained(self.model, device_map=self.device_map)
                self._pair = (proc, mdl)
        return self._pair

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        proc, mdl = self._load()
        audio = read_wav(path)
        try:
            import numpy as np
            samples: Any = np.asarray(audio.samples, dtype="float32")
        except ImportError:  # pragma: no cover - numpy always ships with transformers
            samples = audio.samples
        inputs = proc.apply_transcription_request(samples, language=language, transcript_mode=self.transcript_mode)
        if hasattr(inputs, "to"):
            inputs = inputs.to(mdl.device, dtype=mdl.dtype)
        out = mdl.generate(**inputs, return_alignment_logits=True)
        texts = proc.decode(out.sequences, skip_special_tokens=True)
        stamps = proc.align_word_timestamps(texts, out.alignment_logits, inputs["attention_mask"], language=language,
                                            audio_chunk_index=inputs["audio_chunk_index"])
        first = stamps[0] if isinstance(stamps, list) else stamps
        words = [Word(float(c["timestamp"][0]), max(float(c["timestamp"][0]), float(c["timestamp"][1])),
                      str(c["text"]).strip()) for c in first.get("chunks", []) if str(c["text"]).strip()]
        return _transcript(words, self, language, audio.duration)


# ---------------------------------------------------------------- generic Transformers pipeline

class TransformersBackend(Backend):
    """Any model supported by the Transformers ``automatic-speech-recognition``
    pipeline with word timestamps, for example ``openai/whisper-small``."""

    name = "transformers"

    def __init__(self, model: str = "openai/whisper-small", device: str | int | None = None,
                 chunk_length_s: float = 30.0, pipeline_factory: Callable[..., Any] | None = None) -> None:
        self.model = model
        self.device = device
        self.chunk_length_s = chunk_length_s
        self._factory = pipeline_factory
        self._pipe: Any = None

    def _load(self) -> Any:
        if self._pipe is None:
            factory = self._factory
            if factory is None:
                try:
                    from transformers import pipeline
                except ImportError as e:
                    raise BackendError('Transformers is not installed: pip install -e ".[transformers]"') from e
                factory = pipeline
            self._pipe = factory("automatic-speech-recognition", model=self.model, device=self.device,
                                 chunk_length_s=self.chunk_length_s)
        return self._pipe

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        pipe = self._load()
        audio = read_wav(path)
        try:
            import numpy as np
            raw: Any = np.asarray(audio.samples, dtype="float32")
        except ImportError:  # pragma: no cover
            raw = audio.samples
        kwargs: dict[str, Any] = {"return_timestamps": "word"}
        if language:
            kwargs["generate_kwargs"] = {"language": language}
        res = pipe({"raw": raw, "sampling_rate": audio.rate}, **kwargs)
        words: list[Word] = []
        for c in res.get("chunks", []):
            s, e = c.get("timestamp", (None, None))
            if s is None or not str(c.get("text", "")).strip():
                continue
            e = s if e is None else e
            words.append(Word(float(s), max(float(s), float(e)), str(c["text"]).strip()))
        if not words and res.get("text"):
            words = words_from_segments([Segment(0.0, audio.duration, str(res["text"]).strip())])
        return _transcript(words, self, language, audio.duration)


# ---------------------------------------------------------------- OpenAI-compatible HTTP

def _multipart(fields: list[tuple[str, str]], file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----lecturescribe" + uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class HTTPBackend(Backend):
    """Any server with an OpenAI-compatible ``/v1/audio/transcriptions`` endpoint.

    Works with local servers (vLLM serving Cohere Transcribe 2, Speaches /
    faster-whisper-server) and hosted APIs. The API key is read from the
    environment variable named in ``api_key_env``; it is never written to disk.
    """

    name = "http"

    def __init__(self, url: str = "http://localhost:8000/v1", model: str = "cohere-transcribe-2.0",
                 api_key_env: str | None = None, timeout: float = 300.0, word_timestamps: bool = True) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.word_timestamps = word_timestamps

    @property
    def endpoint(self) -> str:
        return self.url if self.url.endswith("/audio/transcriptions") else self.url + "/audio/transcriptions"

    def build_request(self, path: Path, language: str | None) -> urllib.request.Request:
        fields = [("model", self.model or ""), ("response_format", "verbose_json")]
        if self.word_timestamps:
            fields += [("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment")]
        if language:
            fields.append(("language", language))
        body, ctype = _multipart(fields, "file", Path(path).name, Path(path).read_bytes())
        headers = {"Content-Type": ctype, "Accept": "application/json", "User-Agent": "lecturescribe/1.0"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise BackendError(f"environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        return urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")

    def transcribe(self, path: Path, language: str | None = None, offset: float = 0.0) -> Transcript:
        req = self.build_request(path, language)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise BackendError(f"{self.endpoint} returned HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise BackendError(f"cannot reach {self.endpoint}: {e}") from e
        except json.JSONDecodeError as e:
            raise BackendError(f"{self.endpoint} did not return JSON") from e
        return self.parse(data, wav_info(path).duration)

    def parse(self, data: dict[str, Any], duration: float | None = None) -> Transcript:
        words = [Word.from_dict(w) for w in data.get("words") or [] if str(w.get("word", w.get("text", ""))).strip()]
        segs = [Segment(float(s["start"]), float(s["end"]), str(s.get("text", "")).strip())
                for s in data.get("segments") or []]
        if not words:
            if not segs and data.get("text"):
                segs = [Segment(0.0, float(data.get("duration") or duration or 0.0), str(data["text"]).strip())]
            words = words_from_segments(segs)
        return _transcript(words, self, data.get("language"), data.get("duration", duration), segs)


BACKENDS = {"mock": MockBackend, "faster-whisper": FasterWhisperBackend, "cohere": CohereTranscribeBackend,
            "transformers": TransformersBackend, "http": HTTPBackend}


def availability() -> dict[str, str]:
    """Which optional backends can be imported on this machine (nothing is downloaded)."""
    import importlib.util as u
    out = {"mock": "ready (built in)", "http": "ready (built in, needs a server)"}
    out["faster-whisper"] = "ready" if u.find_spec("faster_whisper") else 'missing: pip install -e ".[whisper]"'
    tf = u.find_spec("transformers") is not None
    out["transformers"] = "ready" if tf else 'missing: pip install -e ".[transformers]"'
    out["cohere"] = "ready" if tf else 'missing: pip install -e ".[cohere]" (Python 3.11+)'
    return out
