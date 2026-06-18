import json
import struct
import wave

import pytest


@pytest.fixture
def credentials_file(tmp_path):
    """Fake service account JSON file (does not authenticate; used for path tests)."""
    key_data = {
        "type": "service_account",
        "project_id": "test-project",
        "private_key_id": "abc123",
        "private_key": (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n"
            "-----END RSA PRIVATE KEY-----\n"
        ),
        "client_email": "test@test-project.iam.gserviceaccount.com",
        "client_id": "123456789",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    path = tmp_path / "service_account.json"
    path.write_text(json.dumps(key_data))
    return str(path)


@pytest.fixture
def sample_wav_file(tmp_path):
    """Minimal valid WAV file — 1 second of silence at 16 kHz mono 16-bit."""
    path = tmp_path / "sample.wav"
    sample_rate = 16_000
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * sample_rate)
    return str(path)


@pytest.fixture
def sample_text_file(tmp_path):
    """Plain text file for TTS input-file tests."""
    path = tmp_path / "input.txt"
    path.write_text("Hello from a text file.")
    return str(path)
