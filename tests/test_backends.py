import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from lecturescribe.audio import tone, write_wav
from lecturescribe.backends import (BACKENDS, BackendError, CohereTranscribeBackend, FasterWhisperBackend,
                                    HTTPBackend, MockBackend, TransformersBackend, _misspell, _multipart,
                                    availability)
from lecturescribe.models import Word
from conftest import make_words


@pytest.fixture
def wav(tmp_path):
    return write_wav(tmp_path / "a.wav", tone(4.0))


# ------------------------------------------------------------ mock

def test_mock_returns_words_in_window(tmp_path):
    script = make_words("a b c d e f g h i j")           # 0.4 s per word
    p = write_wav(tmp_path / "c.wav", tone(2.0))
    t = MockBackend(script).transcribe(p, offset=1.0)
    # a word belongs to the chunk that contains its midpoint
    assert [w.text for w in t.words] == ["d", "e", "f", "g", "h"]
    assert t.words[0].start == pytest.approx(0.2)                 # relative to the chunk


def test_mock_records_calls(wav):
    m = MockBackend(make_words("a b"))
    m.transcribe(wav, offset=3.0)
    assert m.calls == [(3.0, 7.0)]


def test_mock_language_default_and_override(wav):
    m = MockBackend(make_words("a"), language="hi")
    assert m.transcribe(wav).language == "hi"
    assert m.transcribe(wav, language="en").language == "en"


def test_mock_error_rate_bounds():
    with pytest.raises(ValueError):
        MockBackend([], error_rate=1.5)


def test_mock_no_errors_by_default(wav):
    script = make_words("one two three four five six seven eight")
    assert MockBackend(script).transcribe(wav).text == "one two three four five six seven eight"


def test_mock_errors_are_deterministic(wav):
    script = make_words(" ".join(f"word{i}" for i in range(10)), dur=0.15, gap=0.05)
    a = MockBackend(script, error_rate=0.5, seed=1).transcribe(wav).text
    b = MockBackend(script, error_rate=0.5, seed=1).transcribe(wav).text
    c = MockBackend(script, error_rate=0.5, seed=2).transcribe(wav).text
    assert a == b and a != c


def test_mock_errors_independent_of_chunking(tmp_path):
    script = make_words(" ".join(f"w{i}" for i in range(20)), dur=0.15, gap=0.05)   # 4 s
    whole = MockBackend(script, error_rate=0.4).transcribe(write_wav(tmp_path / "w.wav", tone(4.0)))
    m = MockBackend(script, error_rate=0.4)
    p1 = m.transcribe(write_wav(tmp_path / "1.wav", tone(2.0)), offset=0.0)
    p2 = m.transcribe(write_wav(tmp_path / "2.wav", tone(2.0)), offset=2.0)
    assert whole.text.split() == p1.text.split() + p2.text.split()


def test_mock_confusions(wav):
    m = MockBackend(make_words("binary array."), confusions={"array": "a ray"})
    assert m.transcribe(wav).text == "binary a ray."


def test_mock_full_error_rate_changes_text(wav):
    script = make_words("alpha bravo charlie delta echo foxtrot golf hotel")
    out = MockBackend(script, error_rate=1.0).transcribe(wav).text
    assert out != "alpha bravo charlie delta echo foxtrot golf hotel"


def test_mock_from_json(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"words": [{"start": 0, "end": 0.5, "text": "hi"}]}))
    assert MockBackend.from_json(p).script[0].text == "hi"
    p.write_text(json.dumps([{"start": 0, "end": 0.5, "word": "yo"}]))
    assert MockBackend.from_json(p, model="x").script[0].text == "yo"


@pytest.mark.parametrize("word,out", [("search.", "searc."), ("binary", "binar"), ("a", "the"), ("the", "a"),
                                      ("low,", "lows,"), ("An", "the")])
def test_misspell(word, out):
    assert _misspell(word) == out


def test_describe():
    assert MockBackend([], model="m").describe() == "mock:m"


# ------------------------------------------------------------ faster-whisper (fake model)

class FakeWhisper:
    def __init__(self, model, device, compute_type):
        self.args = (model, device, compute_type)
        self.kwargs = None

    def transcribe(self, source, **kw):
        self.kwargs = kw
        self.source = source
        w = [SimpleNamespace(start=0.0, end=0.4, word=" Hello", probability=0.9),
             SimpleNamespace(start=0.5, end=0.9, word=" class.", probability=0.8)]
        segs = [SimpleNamespace(start=0.0, end=0.9, text=" Hello class.", words=w)]
        return iter(segs), SimpleNamespace(language="en", duration=4.0)


def test_faster_whisper_parses_words(wav):
    b = FasterWhisperBackend("tiny.en", factory=FakeWhisper)
    t = b.transcribe(wav)
    assert t.text == "Hello class." and t.language == "en" and t.backend == "faster-whisper"
    assert t.words[0].probability == 0.9


def test_faster_whisper_options_passed(wav):
    b = FasterWhisperBackend("small", device="cpu", compute_type="int8", beam_size=3, vad_filter=True,
                             factory=FakeWhisper)
    b.transcribe(wav, language="hi")
    assert b._impl.args == ("small", "cpu", "int8")
    kw = b._impl.kwargs
    assert kw["word_timestamps"] is True and kw["beam_size"] == 3 and kw["vad_filter"] is True
    assert kw["language"] == "hi" and kw["temperature"] == 0.0


def test_faster_whisper_gets_samples_not_path(wav):
    pytest.importorskip("numpy")              # numpy is always installed with faster-whisper
    b = FasterWhisperBackend(factory=FakeWhisper)
    b.transcribe(wav)
    src = b._impl.source
    assert not isinstance(src, str) and len(src) == 64000


def test_faster_whisper_without_numpy_passes_path(wav, monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "numpy":
            raise ImportError
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    b = FasterWhisperBackend(factory=FakeWhisper)
    b.transcribe(wav)
    assert b._impl.source == str(wav)


def test_faster_whisper_model_loaded_once(wav):
    made = []

    def factory(*a, **k):
        made.append(1)
        return FakeWhisper(*a, **k)
    b = FasterWhisperBackend(factory=factory)
    b.transcribe(wav)
    b.transcribe(wav)
    assert len(made) == 1


def test_faster_whisper_without_word_timestamps(wav):
    class NoWords(FakeWhisper):
        def transcribe(self, source, **kw):
            return iter([SimpleNamespace(start=0.0, end=2.0, text=" no words here", words=None)]), \
                SimpleNamespace(language="en", duration=2.0)
    t = FasterWhisperBackend(factory=NoWords).transcribe(wav)
    assert t.text == "no words here" and len(t.words) == 3


def test_faster_whisper_missing_package(monkeypatch, wav):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError("nope")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(BackendError, match="pip install"):
        FasterWhisperBackend().transcribe(wav)


# ------------------------------------------------------------ Cohere Transcribe 2 (fake processor/model)

class FakeInputs(dict):
    def to(self, device, dtype=None):
        self["moved"] = (device, dtype)
        return self


class FakeProcessor:
    def __init__(self):
        self.request = None

    def apply_transcription_request(self, audio, language=None, transcript_mode="verbatim"):
        self.request = (len(audio), language, transcript_mode)
        return FakeInputs(input_features=[0], attention_mask=[1], audio_chunk_index=[0])

    def decode(self, seqs, skip_special_tokens=True):
        return ["Hello class."]

    def align_word_timestamps(self, texts, logits, mask, language=None, audio_chunk_index=None):
        return [{"chunks": [{"text": "Hello", "timestamp": (0.1, 0.4)}, {"text": "class.", "timestamp": (0.5, 0.9)},
                            {"text": " ", "timestamp": (1.0, 1.0)}]}]


class FakeModel:
    device, dtype = "cpu", "float32"

    def generate(self, **kw):
        self.kw = kw
        return SimpleNamespace(sequences=[[1, 2]], alignment_logits=[[0.1]])


def _cohere(**kw):
    proc, mdl = FakeProcessor(), FakeModel()
    return CohereTranscribeBackend(loader=lambda name: (proc, mdl), **kw), proc, mdl


def test_cohere_short_names_map_to_hub_ids():
    assert CohereTranscribeBackend("transcribe-2").model == "CohereLabs/cohere-transcribe-2.0"
    assert CohereTranscribeBackend().model == "CohereLabs/cohere-transcribe-2.0-nano"
    assert CohereTranscribeBackend("my/fine-tune").model == "my/fine-tune"


def test_cohere_bad_mode():
    with pytest.raises(ValueError):
        CohereTranscribeBackend(transcript_mode="tidy")


def test_cohere_word_timestamps(wav):
    pytest.importorskip("numpy")
    b, proc, mdl = _cohere(transcript_mode="clean")
    t = b.transcribe(wav, language="en")
    assert [w.text for w in t.words] == ["Hello", "class."]
    assert t.words[1].start == 0.5 and t.backend == "cohere"
    assert proc.request == (64000, "en", "clean")
    assert mdl.kw["return_alignment_logits"] is True


def test_cohere_without_numpy_uses_list(wav, monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "numpy":
            raise ImportError
        return real(name, *a, **k)
    b, proc, _ = _cohere()
    monkeypatch.setattr(builtins, "__import__", fake)
    assert b.transcribe(wav).text == "Hello class."


def test_cohere_missing_transformers(monkeypatch, wav):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "transformers":
            raise ImportError
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(BackendError, match="cohere"):
        CohereTranscribeBackend().transcribe(wav)


# ------------------------------------------------------------ Transformers pipeline (fake)

def _pipe_factory(result, seen):
    def factory(task, model, device, chunk_length_s):
        seen["init"] = (task, model, device, chunk_length_s)

        def pipe(inputs, **kw):
            seen["inputs"], seen["kw"] = inputs, kw
            return result
        return pipe
    return factory


def test_transformers_backend(wav):
    pytest.importorskip("numpy")
    seen = {}
    res = {"text": "hi there", "chunks": [{"text": " hi", "timestamp": (0.0, 0.3)},
                                          {"text": " there", "timestamp": (0.4, None)},
                                          {"text": "x", "timestamp": (None, None)}]}
    t = TransformersBackend("openai/whisper-tiny", pipeline_factory=_pipe_factory(res, seen)).transcribe(wav, "en")
    assert seen["init"][0] == "automatic-speech-recognition"
    assert seen["kw"] == {"return_timestamps": "word", "generate_kwargs": {"language": "en"}}
    assert seen["inputs"]["sampling_rate"] == 16000
    assert [w.text for w in t.words] == ["hi", "there"] and t.words[1].end == 0.4


def test_transformers_text_only_fallback(wav):
    seen = {}
    t = TransformersBackend(pipeline_factory=_pipe_factory({"text": "only text"}, seen)).transcribe(wav)
    assert t.text == "only text" and "generate_kwargs" not in seen["kw"]


# ------------------------------------------------------------ HTTP (local fake server)

class _Handler(BaseHTTPRequestHandler):
    response: dict = {}
    status = 200
    seen: dict = {}

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        body = self.rfile.read(n)
        _Handler.seen = {"path": self.path, "auth": self.headers.get("Authorization"),
                         "ctype": self.headers.get("Content-Type"), "body": body}
        out = json.dumps(_Handler.response).encode() if _Handler.status == 200 else b'{"error":"bad"}'
        self.send_response(_Handler.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _Handler.status = 200
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


VERBOSE = {"text": "Hello class.", "language": "english", "duration": 4.0,
           "segments": [{"start": 0.0, "end": 0.9, "text": " Hello class."}],
           "words": [{"word": "Hello", "start": 0.0, "end": 0.4}, {"word": "class.", "start": 0.5, "end": 0.9}]}


def test_http_backend_roundtrip(server, wav, monkeypatch):
    monkeypatch.setenv("TEST_STT_KEY", "secret-123")
    _Handler.response = VERBOSE
    t = HTTPBackend(server, "cohere-transcribe-2.0", api_key_env="TEST_STT_KEY").transcribe(wav, "en")
    assert t.text == "Hello class." and len(t.words) == 2
    s = _Handler.seen
    assert s["path"] == "/v1/audio/transcriptions"
    assert s["auth"] == "Bearer secret-123"
    assert b'name="timestamp_granularities[]"\r\n\r\nword' in s["body"]
    assert b'name="language"\r\n\r\nen' in s["body"] and b"RIFF" in s["body"]


def test_http_segments_only(server, wav):
    _Handler.response = {"text": "a b", "segments": [{"start": 0, "end": 2, "text": "a b"}]}
    t = HTTPBackend(server, word_timestamps=False).transcribe(wav)
    assert [w.text for w in t.words] == ["a", "b"]
    assert b"timestamp_granularities" not in _Handler.seen["body"]


def test_http_text_only(server, wav):
    _Handler.response = {"text": "just text"}
    assert HTTPBackend(server).transcribe(wav).text == "just text"


def test_http_error_status(server, wav):
    _Handler.status = 500
    with pytest.raises(BackendError, match="HTTP 500"):
        HTTPBackend(server).transcribe(wav)


def test_http_unreachable(wav):
    with pytest.raises(BackendError, match="cannot reach"):
        HTTPBackend("http://127.0.0.1:9/v1", timeout=2).transcribe(wav)


def test_http_missing_key(wav, monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(BackendError, match="NOPE_KEY"):
        HTTPBackend(api_key_env="NOPE_KEY").build_request(wav, None)


def test_http_no_auth_header_without_key(wav):
    req = HTTPBackend().build_request(wav, None)
    assert "Authorization" not in req.headers


def test_http_endpoint_forms():
    assert HTTPBackend("http://x/v1/").endpoint == "http://x/v1/audio/transcriptions"
    assert HTTPBackend("http://x/v1/audio/transcriptions").endpoint == "http://x/v1/audio/transcriptions"


def test_http_parse_skips_blank_words():
    t = HTTPBackend().parse({"words": [{"word": " ", "start": 0, "end": 0}, {"word": "a", "start": 0, "end": 1}]})
    assert [w.text for w in t.words] == ["a"]


def test_multipart_format():
    body, ctype = _multipart([("model", "m")], "file", "a.wav", b"DATA")
    boundary = ctype.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and body.endswith(f"--{boundary}--\r\n".encode())
    assert b'filename="a.wav"' in body and b"DATA" in body


# ------------------------------------------------------------ registry

def test_registry():
    assert set(BACKENDS) == {"mock", "faster-whisper", "cohere", "transformers", "http"}


def test_availability_reports_every_backend():
    a = availability()
    assert set(a) == set(BACKENDS) and a["mock"].startswith("ready")


def test_base_backend_not_implemented(wav):
    from lecturescribe.backends import Backend
    with pytest.raises(NotImplementedError):
        Backend().transcribe(wav)
    assert Backend().describe() == "base"


def test_word_list_type():
    assert isinstance(MockBackend([Word(0, 1, "x")]).script[0], Word)
