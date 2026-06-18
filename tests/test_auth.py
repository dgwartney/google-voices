from unittest.mock import MagicMock, patch

import pytest

from google_voices.auth import load_credentials


def test_load_credentials_from_explicit_path(tmp_path):
    fake_path = str(tmp_path / "key.json")
    mock_creds = MagicMock()
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_file",
        return_value=mock_creds,
    ) as mock_load:
        result = load_credentials(fake_path)
    mock_load.assert_called_once_with(fake_path)
    assert result is mock_creds


def test_load_credentials_from_env_var(tmp_path, monkeypatch):
    env_path = str(tmp_path / "env_key.json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", env_path)
    mock_creds = MagicMock()
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_file",
        return_value=mock_creds,
    ) as mock_load:
        result = load_credentials(None)
    mock_load.assert_called_once_with(env_path)
    assert result is mock_creds


def test_explicit_path_overrides_env_var(tmp_path, monkeypatch):
    env_path = str(tmp_path / "env_key.json")
    arg_path = str(tmp_path / "arg_key.json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", env_path)
    mock_creds = MagicMock()
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_file",
        return_value=mock_creds,
    ) as mock_load:
        result = load_credentials(arg_path)
    # arg_path takes precedence — env_path must NOT be used
    mock_load.assert_called_once_with(arg_path)
    assert result is mock_creds


def test_returns_none_when_no_credentials_configured(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    result = load_credentials(None)
    assert result is None


def test_returns_none_when_credentials_path_is_none_and_env_absent(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    assert load_credentials(None) is None
