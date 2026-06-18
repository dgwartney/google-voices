import os
import sys
from unittest.mock import MagicMock, patch

import pytest

from google_voices.tts_voices.cli import VoiceSampler, _build_parser, main
from google_voices.voices import infer_model_name as _infer_model_name


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_voice(name: str, language_codes: list[str] | None = None) -> MagicMock:
    voice = MagicMock()
    voice.name = name
    voice.language_codes = language_codes or ["en-US"]
    return voice


def _make_list_response(voices: list[MagicMock]) -> MagicMock:
    response = MagicMock()
    response.voices = voices
    return response


def _make_synth_response(audio_bytes: bytes = b"FAKEAUDIO") -> MagicMock:
    response = MagicMock()
    response.audio_content = audio_bytes
    return response


def _patched_sampler():
    """Return a (VoiceSampler, mock_client) pair with a mocked TextToSpeechClient."""
    with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        sampler = VoiceSampler()
    sampler._client = mock_client
    return sampler, mock_client


# ---------------------------------------------------------------------------
# TestInferModelName
# ---------------------------------------------------------------------------


class TestInferModelName:
    def test_short_name_returns_gemini_tts_model(self):
        from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL

        assert _infer_model_name("Aoede") == GEMINI_TTS_DEFAULT_MODEL
        assert _infer_model_name("Kore") == GEMINI_TTS_DEFAULT_MODEL
        assert _infer_model_name("Achernar") == GEMINI_TTS_DEFAULT_MODEL
        assert _infer_model_name("Zephyr") == GEMINI_TTS_DEFAULT_MODEL

    def test_neural2_keyword(self):
        assert _infer_model_name("en-US-Neural2-A") == "neural2"

    def test_wavenet_keyword(self):
        assert _infer_model_name("en-US-Wavenet-A") == "wavenet"

    def test_standard_keyword(self):
        assert _infer_model_name("en-US-Standard-A") == "standard"

    def test_studio_keyword(self):
        assert _infer_model_name("en-US-Studio-M") == "studio"

    def test_journey_keyword(self):
        assert _infer_model_name("en-US-Journey-D") == "journey"

    def test_chirp3_hd_keyword(self):
        assert _infer_model_name("en-US-Chirp3-HD-Aoede") == "chirp3-hd"

    def test_chirp_keyword(self):
        assert _infer_model_name("en-US-Chirp-A") == "chirp"

    def test_hyphenated_unknown_returns_none(self):
        # Hypothetical future voice type with hyphens but no known keyword
        assert _infer_model_name("en-US-Unknown-X") is None


# ---------------------------------------------------------------------------
# TestListVoices
# ---------------------------------------------------------------------------


class TestListVoices:
    def setup_method(self):
        self.sampler, self.mock_client = _patched_sampler()

    def test_returns_voices_sorted_by_name(self):
        voices = [_make_voice("en-US-Wavenet-B"), _make_voice("en-US-Neural2-A")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)

        result = self.sampler.list_voices("en-US")

        assert [v.name for v in result] == ["en-US-Neural2-A", "en-US-Wavenet-B"]

    def test_passes_language_code_to_api(self):
        self.mock_client.list_voices.return_value = _make_list_response([])

        self.sampler.list_voices("en-GB")

        self.mock_client.list_voices.assert_called_once_with(language_code="en-GB")

    def test_empty_language_code_omits_parameter(self):
        self.mock_client.list_voices.return_value = _make_list_response([])

        self.sampler.list_voices("")

        self.mock_client.list_voices.assert_called_once_with()

    def test_returns_empty_list_when_no_voices(self):
        self.mock_client.list_voices.return_value = _make_list_response([])

        result = self.sampler.list_voices("en-US")

        assert result == []


# ---------------------------------------------------------------------------
# TestGenerateSamples
# ---------------------------------------------------------------------------


class TestGenerateSamples:
    def setup_method(self):
        self.sampler, self.mock_client = _patched_sampler()

    def test_writes_wav_files_named_after_voices(self, tmp_path):
        voices = [_make_voice("en-US-Neural2-A"), _make_voice("en-US-Neural2-B")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response(b"DATA")

        success, fail = self.sampler.generate_samples(str(tmp_path), "en-US")

        assert success == 2
        assert fail == 0
        assert (tmp_path / "en-US-Neural2-A.wav").exists()
        assert (tmp_path / "en-US-Neural2-B.wav").exists()

    def test_wav_file_contains_audio_bytes(self, tmp_path):
        voices = [_make_voice("en-US-Neural2-A")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response(b"AUDIOCONTENT")

        self.sampler.generate_samples(str(tmp_path), "en-US")

        written = (tmp_path / "en-US-Neural2-A.wav").read_bytes()
        assert written == b"AUDIOCONTENT"

    def test_synthesize_called_with_voice_name_in_text(self, tmp_path):
        from google.cloud import texttospeech_v1

        voices = [_make_voice("en-US-Neural2-A")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response()

        self.sampler.generate_samples(str(tmp_path), "en-US")

        call_kwargs = self.mock_client.synthesize_speech.call_args
        synthesis_input = call_kwargs.kwargs["input"]
        assert "en-US-Neural2-A" in synthesis_input.text

    def test_failed_voice_increments_fail_count(self, tmp_path):
        voices = [_make_voice("en-US-Neural2-A"), _make_voice("en-US-Neural2-B")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.side_effect = [
            RuntimeError("API error"),
            _make_synth_response(),
        ]

        success, fail = self.sampler.generate_samples(str(tmp_path), "en-US")

        assert success == 1
        assert fail == 1

    def test_continues_after_single_voice_failure(self, tmp_path):
        voices = [_make_voice("en-US-Neural2-A"), _make_voice("en-US-Neural2-B")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.side_effect = [
            RuntimeError("API error"),
            _make_synth_response(b"OK"),
        ]

        self.sampler.generate_samples(str(tmp_path), "en-US")

        assert not (tmp_path / "en-US-Neural2-A.wav").exists()
        assert (tmp_path / "en-US-Neural2-B.wav").exists()

    def test_model_name_set_for_short_name_voice(self, tmp_path):
        from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL

        voices = [_make_voice("Aoede")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response()

        self.sampler.generate_samples(str(tmp_path), "en-US")

        call_kwargs = self.mock_client.synthesize_speech.call_args.kwargs
        voice_params = call_kwargs["voice"]
        assert voice_params.model_name == GEMINI_TTS_DEFAULT_MODEL

    def test_gemini_model_override_used_for_short_name_voice(self, tmp_path):
        voices = [_make_voice("Aoede")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response()

        self.sampler.generate_samples(str(tmp_path), "en-US", gemini_model="gemini-2.5-flash-tts")

        call_kwargs = self.mock_client.synthesize_speech.call_args.kwargs
        assert call_kwargs["voice"].model_name == "gemini-2.5-flash-tts"

    def test_no_model_name_for_standard_named_voice(self, tmp_path):
        from google.cloud import texttospeech_v1

        voices = [_make_voice("en-US-Standard-A")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response()

        self.sampler.generate_samples(str(tmp_path), "en-US")

        call_kwargs = self.mock_client.synthesize_speech.call_args.kwargs
        voice_params = call_kwargs["voice"]
        # model_name should be "standard" (inferred from keyword), not unset
        assert voice_params.model_name == "standard"

    def test_speaking_rate_and_pitch_passed_to_api(self, tmp_path):
        from google.cloud import texttospeech_v1

        voices = [_make_voice("en-US-Neural2-A")]
        self.mock_client.list_voices.return_value = _make_list_response(voices)
        self.mock_client.synthesize_speech.return_value = _make_synth_response()

        self.sampler.generate_samples(str(tmp_path), "en-US", speaking_rate=1.5, pitch=2.0)

        call_kwargs = self.mock_client.synthesize_speech.call_args.kwargs
        audio_config = call_kwargs["audio_config"]
        assert audio_config.speaking_rate == 1.5
        assert audio_config.pitch == 2.0

    def test_returns_zero_zero_when_no_voices(self, tmp_path):
        self.mock_client.list_voices.return_value = _make_list_response([])

        success, fail = self.sampler.generate_samples(str(tmp_path), "en-US")

        assert success == 0
        assert fail == 0


# ---------------------------------------------------------------------------
# TestBuildParser
# ---------------------------------------------------------------------------


class TestBuildParser:
    def setup_method(self):
        self.parser = _build_parser()

    def test_defaults(self):
        from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL

        args = self.parser.parse_args([])
        assert args.language == "en-US"
        assert args.output_dir == "."
        assert args.rate == 1.0
        assert args.pitch == 0.0
        assert args.model == GEMINI_TTS_DEFAULT_MODEL
        assert args.credentials is None
        assert args.verbose is False

    def test_language_flag(self):
        args = self.parser.parse_args(["--language", "en-GB"])
        assert args.language == "en-GB"

    def test_language_short_flag(self):
        args = self.parser.parse_args(["-l", "fr-FR"])
        assert args.language == "fr-FR"

    def test_output_dir_flag(self):
        args = self.parser.parse_args(["--output-dir", "/tmp/samples"])
        assert args.output_dir == "/tmp/samples"

    def test_output_dir_short_flag(self):
        args = self.parser.parse_args(["-o", "/tmp/samples"])
        assert args.output_dir == "/tmp/samples"

    def test_rate_and_pitch(self):
        args = self.parser.parse_args(["--rate", "1.5", "--pitch", "-3.0"])
        assert args.rate == 1.5
        assert args.pitch == -3.0

    def test_verbose_flag(self):
        args = self.parser.parse_args(["--verbose"])
        assert args.verbose is True

    def test_model_flag(self):
        args = self.parser.parse_args(["--model", "gemini-2.5-flash-tts"])
        assert args.model == "gemini-2.5-flash-tts"

    def test_model_short_flag(self):
        args = self.parser.parse_args(["-m", "gemini-2.5-pro-tts"])
        assert args.model == "gemini-2.5-pro-tts"

    def test_credentials_flag(self):
        args = self.parser.parse_args(["--credentials", "/path/to/key.json"])
        assert args.credentials == "/path/to/key.json"


# ---------------------------------------------------------------------------
# TestMain
# ---------------------------------------------------------------------------


class TestMain:
    def test_generates_files_and_prints_summary(self, tmp_path, capsys):
        voices = [_make_voice("en-US-Neural2-A"), _make_voice("en-US-Neural2-B")]

        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.list_voices.return_value = _make_list_response(voices)
            mock_client.synthesize_speech.return_value = _make_synth_response()

            rc = main(["--output-dir", str(tmp_path)])

        assert rc == 0
        captured = capsys.readouterr()
        assert "Generated 2 file(s)" in captured.out
        assert "0 failed" in captured.out

    def test_returns_1_when_some_voices_fail(self, tmp_path, capsys):
        voices = [_make_voice("en-US-Neural2-A")]

        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.list_voices.return_value = _make_list_response(voices)
            mock_client.synthesize_speech.side_effect = RuntimeError("oops")

            rc = main(["--output-dir", str(tmp_path)])

        assert rc == 1
        captured = capsys.readouterr()
        assert "1 failed" in captured.out

    def test_creates_output_dir_if_missing(self, tmp_path):
        new_dir = tmp_path / "new_subdir"

        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.list_voices.return_value = _make_list_response([])
            mock_client.synthesize_speech.return_value = _make_synth_response()

            main(["--output-dir", str(new_dir)])

        assert new_dir.is_dir()

    def test_returns_1_on_api_error(self, tmp_path, capsys):
        with patch("google.cloud.texttospeech_v1.TextToSpeechClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.list_voices.side_effect = RuntimeError("network error")

            rc = main(["--output-dir", str(tmp_path)])

        assert rc == 1
        captured = capsys.readouterr()
        assert "Error:" in captured.err
