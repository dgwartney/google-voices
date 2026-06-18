import os
from unittest.mock import MagicMock, call, patch

import pytest

from google_voices.stt.cli import SpeechTranscriber, _build_parser, main


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(transcripts: list[str]) -> MagicMock:
    """Build a mock SpeechClient.recognize() response."""
    results = []
    for text in transcripts:
        alt = MagicMock()
        alt.transcript = text
        alt.confidence = 0.95
        result = MagicMock()
        result.alternatives = [alt]
        results.append(result)
    response = MagicMock()
    response.results = results
    return response


# ---------------------------------------------------------------------------
# SpeechTranscriber unit tests
# ---------------------------------------------------------------------------


class TestDetectEncoding:
    def test_wav(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.wav")
        open(path, "wb").close()
        from google.cloud import speech_v1

        assert t._detect_encoding(path) == speech_v1.RecognitionConfig.AudioEncoding.LINEAR16

    def test_mp3(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.mp3")
        open(path, "wb").close()
        from google.cloud import speech_v1

        assert t._detect_encoding(path) == speech_v1.RecognitionConfig.AudioEncoding.MP3

    def test_flac(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.flac")
        open(path, "wb").close()
        from google.cloud import speech_v1

        assert t._detect_encoding(path) == speech_v1.RecognitionConfig.AudioEncoding.FLAC

    def test_ogg(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.ogg")
        open(path, "wb").close()
        from google.cloud import speech_v1

        assert t._detect_encoding(path) == speech_v1.RecognitionConfig.AudioEncoding.OGG_OPUS

    def test_opus(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.opus")
        open(path, "wb").close()
        from google.cloud import speech_v1

        assert t._detect_encoding(path) == speech_v1.RecognitionConfig.AudioEncoding.OGG_OPUS

    def test_unsupported_extension_raises(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        path = str(tmp_path / "audio.aac")
        open(path, "wb").close()
        with pytest.raises(ValueError, match="Unsupported audio extension"):
            t._detect_encoding(path)


class TestTranscribe:
    def test_returns_transcripts(self, sample_wav_file):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(
                ["Hello world", "How are you"]
            )
            t = SpeechTranscriber()
            results = t.transcribe(sample_wav_file, language_code="en-US")

        assert results == ["Hello world", "How are you"]

    def test_empty_results_returns_empty_list(self, sample_wav_file):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response([])
            t = SpeechTranscriber()
            results = t.transcribe(sample_wav_file)

        assert results == []

    def test_missing_file_raises(self, tmp_path):
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            t.transcribe(str(tmp_path / "nonexistent.wav"))

    def test_file_too_large_raises(self, tmp_path):
        large_file = tmp_path / "big.wav"
        large_file.write_bytes(b"\x00" * (11 * 1024 * 1024))
        with patch("google.cloud.speech_v1.SpeechClient"):
            t = SpeechTranscriber()
        with pytest.raises(ValueError, match="10 MB"):
            t.transcribe(str(large_file))

    def test_auto_language_uses_alternatives(self, sample_wav_file):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(["Hola"])
            t = SpeechTranscriber()
            t.transcribe(sample_wav_file, language_code="auto")

        call_kwargs = mock_client.recognize.call_args
        config_arg = call_kwargs.kwargs.get("config") or call_kwargs.args[0]
        assert len(config_arg.alternative_language_codes) > 0

    def test_explicit_language_no_alternatives(self, sample_wav_file):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(["Bonjour"])
            t = SpeechTranscriber()
            t.transcribe(sample_wav_file, language_code="fr-FR")

        call_kwargs = mock_client.recognize.call_args
        config_arg = call_kwargs.kwargs.get("config") or call_kwargs.args[0]
        assert config_arg.language_code == "fr-FR"

    def test_uses_provided_credentials(self, sample_wav_file):
        mock_creds = MagicMock()
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls, patch(
            "google_voices.auth.load_credentials", return_value=mock_creds
        ):
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(["test"])
            t = SpeechTranscriber(credentials_path="/fake/key.json")

        mock_cls.assert_called_once_with(credentials=mock_creds)


# ---------------------------------------------------------------------------
# Argument parser tests
# ---------------------------------------------------------------------------


class TestBuildParser:
    def test_positional_audio_file(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav"])
        assert args.audio_file == "audio.wav"

    def test_default_language(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav"])
        assert args.language == "en-US"

    def test_custom_language(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "--language", "es-ES"])
        assert args.language == "es-ES"

    def test_language_short_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "-l", "fr-FR"])
        assert args.language == "fr-FR"

    def test_auto_language(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "--language", "auto"])
        assert args.language == "auto"

    def test_credentials_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "--credentials", "key.json"])
        assert args.credentials == "key.json"

    def test_credentials_short_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "-c", "key.json"])
        assert args.credentials == "key.json"

    def test_verbose_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "--verbose"])
        assert args.verbose is True

    def test_verbose_short_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["audio.wav", "-v"])
        assert args.verbose is True

    def test_missing_audio_file_exits(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])


# ---------------------------------------------------------------------------
# main() integration tests
# ---------------------------------------------------------------------------


class TestMain:
    def test_prints_transcript_to_stdout(self, sample_wav_file, capsys):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(["Hello world"])
            rc = main([sample_wav_file])

        out, _ = capsys.readouterr()
        assert rc == 0
        assert "Hello world" in out

    def test_multi_segment_joined_by_space(self, sample_wav_file, capsys):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.return_value = _make_response(["Hello", "world"])
            rc = main([sample_wav_file])

        out, _ = capsys.readouterr()
        assert rc == 0
        assert out.strip() == "Hello world"

    def test_missing_file_returns_exit_code_1(self, tmp_path, capsys):
        rc = main([str(tmp_path / "missing.wav")])
        assert rc == 1
        _, err = capsys.readouterr()
        assert "Error" in err

    def test_api_exception_returns_exit_code_1(self, sample_wav_file, capsys):
        with patch("google.cloud.speech_v1.SpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.recognize.side_effect = RuntimeError("quota exceeded")
            rc = main([sample_wav_file])

        assert rc == 1
        _, err = capsys.readouterr()
        assert "Error" in err
