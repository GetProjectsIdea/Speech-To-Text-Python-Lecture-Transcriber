"""Privacy and safety checks: keys never leak, tests never touch the network."""
import json
import socket
from pathlib import Path

import pytest

from lecturescribe.audio import tone, write_wav
from lecturescribe.backends import HTTPBackend
from lecturescribe.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_api_key_not_in_transcript_or_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_STT_KEY", "sk-very-secret")
    b = HTTPBackend(api_key_env="MY_STT_KEY")
    t = b.parse({"text": "hi", "segments": [{"start": 0, "end": 1, "text": "hi"}]}, 1.0)
    assert "sk-very-secret" not in t.to_json()
    assert "sk-very-secret" not in json.dumps(vars(b), default=str)


def test_api_key_only_in_header(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_STT_KEY", "sk-very-secret")
    wav = write_wav(tmp_path / "a.wav", tone(0.2))
    req = HTTPBackend(api_key_env="MY_STT_KEY").build_request(wav, None)
    assert b"sk-very-secret" not in req.data
    assert req.headers["Authorization"] == "Bearer sk-very-secret"


def test_demo_does_not_use_network(tmp_path, monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    assert main(["demo", "-o", str(tmp_path), "-q"]) == 0


def test_core_package_has_no_required_dependencies():
    text = (ROOT / "pyproject.toml").read_text()
    assert "dependencies = []" in text


def test_heavy_libraries_are_imported_lazily():
    import subprocess
    import sys
    code = ("import sys, lecturescribe.cli; "
            "print(any(m in sys.modules for m in ('faster_whisper', 'transformers', 'torch')))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.stdout.strip() == "False"


def test_no_secrets_or_audio_committed():
    tracked = [p for p in ROOT.rglob("*") if ".git" not in p.parts and ".venv" not in p.parts and p.is_file()]
    assert not [p for p in tracked if p.suffix in (".env", ".pem", ".key")]
    assert not [p for p in tracked if p.suffix in (".wav", ".mp3", ".m4a") and "out" not in p.parts]


@pytest.mark.parametrize("name", ["README.md", "LICENSE"])
def test_repo_files_exist(name):
    assert (ROOT / name).is_file()
