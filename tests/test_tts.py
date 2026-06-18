import io
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

from google_voices.tts.cli import SpeechSynthesizer, _build_parser, _read_text, main


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tts_response(audio_bytes: bytes = b"FAKEAUDIO") -> MagicMock:
    response = MagicMock()
    response.audio_content = audio_bytes
    return response


def _patched_synthesizer(audio_bytes: bytes = b"FAKEAUDIO"):
    """Context manager that returns a SpeechSynthesizer with a mocked client."""
    mock_cls = patch("google.cloud.texttospeech_v1.TextToSpeechClient")
    ctx = mock_cls.start()
    mock_client = MagicMock()
    ctx.return_value = mock_client
    mock_client.synthesize_speech.return_value = _make_tts_response(audio_bytes)
    synth = SpeechSynthesizer()
    mock_cls.stop()

    # Re-patch so the instance's client is still the mock
    synth._client = mock_client
    return synth, mock_client


# ---------------------------------------------------------------------------
# SpeechSynthesizer unit tests
# ---------------------------------------------------------------------------


class TestAudioEncoding:
    def setup_method(self):
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient"):
            self.synth = SpeechSynthesizer()

    def test_wav_encoding(self):
        from google.cloud import texttospeech_v1

        assert self.synth._audio_encoding("wav") == texttospeech_v1.AudioEncoding.LINEAR16

    def test_mp3_encoding(self):
        from google.cloud import texttospeech_v1

        assert self.synth._audio_encoding("mp3") == texttospeech_v1.AudioEncoding.MP3

    def test_ogg_encoding(self):
        from google.cloud import texttospeech_v1

        assert self.synth._audio_encoding("ogg") == texttospeech_v1.AudioEncoding.OGG_OPUS

    def test_case_insensitive(self):
        from google.cloud import texttospeech_v1

        assert self.synth._audio_encoding("WAV") == texttospeech_v1.AudioEncoding.LINEAR16

    def test_unsupported_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported audio format"):
            self.synth._audio_encoding("aac")


class TestSsmlGender:
    def setup_method(self):
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient"):
            self.synth = SpeechSynthesizer()

    def test_male(self):
        from google.cloud import texttospeech_v1

        assert self.synth._ssml_gender("MALE") == texttospeech_v1.SsmlVoiceGender.MALE

    def test_female(self):
        from google.cloud import texttospeech_v1

        assert self.synth._ssml_gender("FEMALE") == texttospeech_v1.SsmlVoiceGender.FEMALE

    def test_neutral(self):
        from google.cloud import texttospeech_v1

        assert self.synth._ssml_gender("NEUTRAL") == texttospeech_v1.SsmlVoiceGender.NEUTRAL

    def test_case_insensitive(self):
        from google.cloud import texttospeech_v1

        assert self.synth._ssml_gender("male") == texttospeech_v1.SsmlVoiceGender.MALE

    def test_invalid_gender_raises(self):
        with pytest.raises(ValueError, match="Invalid gender"):
            self.synth._ssml_gender("UNKNOWN")


class TestSynthesize:
    def test_returns_audio_bytes(self, tmp_path):
        synth, mock_client = _patched_synthesizer(b"AUDIO_DATA")
        mock_client.synthesize_speech.return_value = _make_tts_response(b"AUDIO_DATA")
        output = tmp_path / "out.wav"
        result = synth.synthesize("Hello", output_path=str(output))
        assert result == b"AUDIO_DATA"

    def test_writes_output_file(self, tmp_path):
        synth, mock_client = _patched_synthesizer()
        output = tmp_path / "out.wav"
        synth.synthesize("Hello", output_path=str(output))
        assert output.read_bytes() == b"FAKEAUDIO"

    def test_no_output_path_does_not_write_file(self, tmp_path):
        synth, _ = _patched_synthesizer()
        # Should not raise; no file should be created
        synth.synthesize("Hello", output_path=None, play=False)

    def test_empty_text_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="empty"):
            synth.synthesize("", output_path=str(tmp_path / "out.wav"))

    def test_whitespace_only_text_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="empty"):
            synth.synthesize("   ", output_path=str(tmp_path / "out.wav"))

    def test_rate_too_low_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="Speaking rate"):
            synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), speaking_rate=0.1)

    def test_rate_too_high_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="Speaking rate"):
            synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), speaking_rate=5.0)

    def test_pitch_too_low_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="Pitch"):
            synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), pitch=-25.0)

    def test_pitch_too_high_raises(self, tmp_path):
        synth, _ = _patched_synthesizer()
        with pytest.raises(ValueError, match="Pitch"):
            synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), pitch=25.0)

    def test_play_calls_playsound(self, tmp_path):
        synth, _ = _patched_synthesizer()
        output = tmp_path / "out.wav"
        with patch("google_voices.tts.cli._play_audio") as mock_play:
            synth.synthesize("Hello", output_path=str(output), play=True)
        mock_play.assert_called_once()

    def test_no_play_does_not_call_playsound(self, tmp_path):
        synth, _ = _patched_synthesizer()
        output = tmp_path / "out.wav"
        with patch("google_voices.tts.cli._play_audio") as mock_play:
            synth.synthesize("Hello", output_path=str(output), play=False)
        mock_play.assert_not_called()

    def test_voice_name_passed_to_api(self, tmp_path):
        synth, mock_client = _patched_synthesizer()
        synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), voice_name="en-US-Neural2-A")
        call_kwargs = mock_client.synthesize_speech.call_args.kwargs
        assert call_kwargs["voice"].name == "en-US-Neural2-A"

    def test_short_voice_name_sets_model_name(self, tmp_path):
        from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL

        synth, mock_client = _patched_synthesizer()
        synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), voice_name="Aoede")
        call_kwargs = mock_client.synthesize_speech.call_args.kwargs
        assert call_kwargs["voice"].model_name == GEMINI_TTS_DEFAULT_MODEL

    def test_named_voice_sets_inferred_model_name(self, tmp_path):
        synth, mock_client = _patched_synthesizer()
        synth.synthesize("Hi", output_path=str(tmp_path / "out.wav"), voice_name="en-US-Journey-D")
        call_kwargs = mock_client.synthesize_speech.call_args.kwargs
        assert call_kwargs["voice"].model_name == "journey"

    def test_uses_provided_credentials(self):
        mock_creds = MagicMock()
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls, patch(
            "google_voices.auth.load_credentials", return_value=mock_creds
        ):
            SpeechSynthesizer(credentials_path="/fake/key.json")
        mock_cls.assert_called_once_with(credentials=mock_creds)


# ---------------------------------------------------------------------------
# _read_text tests
# ---------------------------------------------------------------------------


class TestReadText:
    def _make_args(self, text=None, input_file=None):
        import argparse

        args = argparse.Namespace(text=text, input_file=input_file)
        return args

    def test_positional_text(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
        # isatty returns True so stdin branch is skipped
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        args = self._make_args(text="Hello positional")
        assert _read_text(args) == "Hello positional"

    def test_input_file(self, sample_text_file, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        args = self._make_args(input_file=sample_text_file)
        result = _read_text(args)
        assert result == "Hello from a text file."

    def test_input_file_not_found_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        args = self._make_args(input_file=str(tmp_path / "missing.txt"))
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            _read_text(args)

    def test_stdin_piped(self, monkeypatch):
        monkeypatch.setattr(sys, "stdin", io.StringIO("piped text"))
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        args = self._make_args()
        assert _read_text(args) == "piped text"

    def test_input_file_takes_priority_over_stdin(self, sample_text_file, monkeypatch):
        monkeypatch.setattr(sys, "stdin", io.StringIO("should be ignored"))
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        args = self._make_args(input_file=sample_text_file)
        assert _read_text(args) == "Hello from a text file."

    def test_no_input_raises(self, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        args = self._make_args()
        with pytest.raises(ValueError, match="No text provided"):
            _read_text(args)


# ---------------------------------------------------------------------------
# Argument parser tests
# ---------------------------------------------------------------------------


class TestBuildParser:
    def test_positional_text(self):
        parser = _build_parser()
        args = parser.parse_args(["Hello world", "--output", "out.wav"])
        assert args.text == "Hello world"

    def test_default_format(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav"])
        assert args.format == "wav"

    def test_mp3_format(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.mp3", "--format", "mp3"])
        assert args.format == "mp3"

    def test_ogg_format(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.ogg", "-f", "ogg"])
        assert args.format == "ogg"

    def test_default_language(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav"])
        assert args.language == "en-US"

    def test_custom_language(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "--language", "de-DE"])
        assert args.language == "de-DE"

    def test_default_rate_and_pitch(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav"])
        assert args.rate == 1.0
        assert args.pitch == 0.0

    def test_rate_and_pitch_flags(self):
        parser = _build_parser()
        args = parser.parse_args(
            ["Hi", "--output", "out.wav", "--rate", "1.5", "--pitch", "-2.5"]
        )
        assert args.rate == 1.5
        assert args.pitch == -2.5

    def test_gender_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "--gender", "FEMALE"])
        assert args.gender == "FEMALE"

    def test_invalid_gender_exits(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["Hi", "--output", "out.wav", "--gender", "ROBOT"])

    def test_play_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "--play"])
        assert args.play is True

    def test_voice_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "--voice", "en-US-Neural2-A"])
        assert args.voice == "en-US-Neural2-A"

    def test_credentials_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "--credentials", "key.json"])
        assert args.credentials == "key.json"

    def test_verbose_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["Hi", "--output", "out.wav", "-v"])
        assert args.verbose is True


# ---------------------------------------------------------------------------
# main() integration tests
# ---------------------------------------------------------------------------


class TestMain:
    def test_writes_output_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        output = str(tmp_path / "out.wav")
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.synthesize_speech.return_value = _make_tts_response(b"WAV")
            rc = main(["Hello world", "--output", output])
        assert rc == 0
        assert os.path.exists(output)

    def test_no_output_no_play_exits_with_error(self, capsys, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        with pytest.raises(SystemExit) as exc_info:
            main(["Hello world"])
        assert exc_info.value.code != 0

    def test_missing_text_returns_exit_code_1(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        rc = main(["--output", str(tmp_path / "out.wav")])
        assert rc == 1
        _, err = capsys.readouterr()
        assert "Error" in err

    def test_input_file_flag(self, tmp_path, sample_text_file, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        output = str(tmp_path / "out.wav")
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.synthesize_speech.return_value = _make_tts_response(b"WAV")
            rc = main(["--input-file", sample_text_file, "--output", output])
        assert rc == 0

    def test_api_exception_returns_exit_code_1(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.synthesize_speech.side_effect = RuntimeError("quota exceeded")
            rc = main(["Hello", "--output", str(tmp_path / "out.wav")])
        assert rc == 1
        _, err = capsys.readouterr()
        assert "Error" in err
