import argparse
import logging
import os

# Suppress gRPC C-core INFO/DEBUG chatter (e.g. fork FD warnings after subprocess calls)
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

import platform
import subprocess
import sys
import tempfile
from typing import Optional

from google_voices.voices import GEMINI_TTS_MODELS

logger = logging.getLogger(__name__)


class SpeechSynthesizer:
    """Synthesizes speech from text using the Google Cloud Text-to-Speech API."""

    def __init__(self, credentials_path: Optional[str] = None) -> None:
        from google.cloud import texttospeech_v1

        from google_voices.auth import load_credentials

        credentials = load_credentials(credentials_path)
        if credentials is not None:
            self._client = texttospeech_v1.TextToSpeechClient(credentials=credentials)
        else:
            self._client = texttospeech_v1.TextToSpeechClient()
        logger.debug("TextToSpeechClient initialized")

    def _audio_encoding(self, fmt: str):
        from google.cloud import texttospeech_v1

        fmt_map = {
            "wav": texttospeech_v1.AudioEncoding.LINEAR16,
            "mp3": texttospeech_v1.AudioEncoding.MP3,
            "ogg": texttospeech_v1.AudioEncoding.OGG_OPUS,
        }
        encoding = fmt_map.get(fmt.lower())
        if encoding is None:
            raise ValueError(f"Unsupported audio format '{fmt}'. Choose: wav, mp3, ogg")
        return encoding

    def _ssml_gender(self, gender: str):
        from google.cloud import texttospeech_v1

        gender_map = {
            "MALE": texttospeech_v1.SsmlVoiceGender.MALE,
            "FEMALE": texttospeech_v1.SsmlVoiceGender.FEMALE,
            "NEUTRAL": texttospeech_v1.SsmlVoiceGender.NEUTRAL,
        }
        g = gender_map.get(gender.upper())
        if g is None:
            raise ValueError(
                f"Invalid gender '{gender}'. Choose: MALE, FEMALE, NEUTRAL"
            )
        return g

    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        audio_format: str = "wav",
        language_code: str = "en-US",
        voice_name: Optional[str] = None,
        gender: str = "NEUTRAL",
        speaking_rate: float = 1.0,
        pitch: float = 0.0,
        play: bool = False,
        gemini_model: Optional[str] = None,
    ) -> bytes:
        """Synthesize speech from text and optionally save/play the result.

        Args:
            text: The text to synthesize.
            output_path: File path to write the audio to (optional).
            audio_format: One of ``"wav"``, ``"mp3"``, or ``"ogg"``.
            language_code: BCP-47 language code (e.g. ``"en-US"``).
            voice_name: Specific Google Cloud voice name (e.g. ``"en-US-Neural2-A"``).
            gender: Voice gender — ``"MALE"``, ``"FEMALE"``, or ``"NEUTRAL"``.
            speaking_rate: Playback speed, 0.25–4.0 (1.0 = normal).
            pitch: Pitch adjustment in semitones, -20.0–20.0.
            play: Whether to play the audio immediately after synthesis.

        Returns:
            Raw audio bytes returned by the API.

        Raises:
            ValueError: For empty text, out-of-range rate/pitch, or bad format/gender.
        """
        from google.cloud import texttospeech_v1

        if not text or not text.strip():
            raise ValueError("Text input must not be empty")
        if not (0.25 <= speaking_rate <= 4.0):
            raise ValueError(
                f"Speaking rate {speaking_rate} is out of range [0.25, 4.0]"
            )
        if not (-20.0 <= pitch <= 20.0):
            raise ValueError(f"Pitch {pitch} is out of range [-20.0, 20.0]")

        synthesis_input = texttospeech_v1.SynthesisInput(text=text)

        from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL, infer_model_name

        voice_params = texttospeech_v1.VoiceSelectionParams(
            language_code=language_code,
            ssml_gender=self._ssml_gender(gender),
        )
        if voice_name:
            voice_params = texttospeech_v1.VoiceSelectionParams(
                language_code=language_code,
                name=voice_name,
                ssml_gender=self._ssml_gender(gender),
            )
            effective_gemini = gemini_model or GEMINI_TTS_DEFAULT_MODEL
            model_name = infer_model_name(voice_name, gemini_model=effective_gemini)
            if model_name:
                voice_params.model_name = model_name

        audio_config = texttospeech_v1.AudioConfig(
            audio_encoding=self._audio_encoding(audio_format),
            speaking_rate=speaking_rate,
            pitch=pitch,
        )

        logger.debug(
            "Synthesizing: language=%s voice=%s format=%s rate=%.2f pitch=%.1f",
            language_code,
            voice_name or "(default)",
            audio_format,
            speaking_rate,
            pitch,
        )

        response = self._client.synthesize_speech(
            input=synthesis_input,
            voice=voice_params,
            audio_config=audio_config,
        )
        audio_bytes: bytes = response.audio_content
        logger.debug("Received %d bytes of audio", len(audio_bytes))

        if output_path:
            output_path = os.path.expanduser(output_path)
            with open(output_path, "wb") as fh:
                fh.write(audio_bytes)
            logger.debug("Audio written to %s", output_path)

        if play:
            _play_audio(audio_bytes, audio_format, output_path)

        return audio_bytes


def _play_audio(
    audio_bytes: bytes,
    audio_format: str,
    existing_path: Optional[str],
) -> None:
    system = platform.system()
    if system == "Darwin":
        player = ["afplay"]
    elif system == "Linux":
        player = ["aplay"]
    elif system == "Windows":
        player = ["cmd", "/c", "start", "/wait", ""]
    else:
        logger.warning("Audio playback not supported on %s", system)
        return

    if existing_path and os.path.isfile(existing_path):
        logger.debug("Playing %s via %s", existing_path, player[0])
        subprocess.run(player + [existing_path], check=True)
        return

    # No persisted file — write to a temp file, play, then remove it
    suffix = f".{audio_format}"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    logger.debug("Playing temporary file %s via %s", tmp_path, player[0])
    try:
        subprocess.run(player + [tmp_path], check=True)
    finally:
        os.unlink(tmp_path)


def _read_text(args: argparse.Namespace) -> str:
    """Resolve text from --input-file, stdin, or the positional argument."""
    if args.input_file:
        path = os.path.expanduser(args.input_file)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Input file not found: {path}")
        logger.debug("Reading text from file %s", path)
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    if not sys.stdin.isatty():
        logger.debug("Reading text from stdin")
        return sys.stdin.read()

    if args.text:
        return args.text

    raise ValueError(
        "No text provided. Supply text as a positional argument, "
        "via --input-file, or pipe text via stdin."
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts",
        description="Synthesize speech from text using Google Cloud Text-to-Speech.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  tts 'Hello world' --output hello.wav\n"
            "  tts 'Hello world' --output hello.mp3 --format mp3 --play\n"
            "  echo 'Hello' | tts --output hello.wav --language en-GB\n"
            "  tts --input-file script.txt --output narration.wav --voice en-US-Neural2-A\n"
        ),
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Text to synthesize (can also use --input-file or stdin)",
    )
    parser.add_argument(
        "--input-file",
        "-i",
        default=None,
        metavar="PATH",
        help="Read text from a file instead of using the positional argument or stdin",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="PATH",
        help="Output audio file path",
    )
    parser.add_argument(
        "--format",
        "-f",
        default="wav",
        choices=["wav", "mp3", "ogg"],
        metavar="FORMAT",
        help="Output audio format: wav, mp3, ogg (default: wav)",
    )
    parser.add_argument(
        "--language",
        "-l",
        default="en-US",
        metavar="LANG",
        help="BCP-47 language code (default: en-US)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        metavar="NAME",
        help="Specific voice name, e.g. en-US-Neural2-A or Aoede (overrides --language defaults)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        choices=GEMINI_TTS_MODELS,
        help="Gemini TTS model for short-name voices like Aoede, Kore, etc. (default: gemini-2.5-pro-tts)",
    )
    parser.add_argument(
        "--gender",
        "-g",
        default="NEUTRAL",
        choices=["MALE", "FEMALE", "NEUTRAL"],
        help="Voice gender (default: NEUTRAL)",
    )
    parser.add_argument(
        "--rate",
        "-r",
        type=float,
        default=1.0,
        metavar="RATE",
        help="Speaking rate 0.25–4.0, where 1.0 is normal speed (default: 1.0)",
    )
    parser.add_argument(
        "--pitch",
        "-p",
        type=float,
        default=0.0,
        metavar="PITCH",
        help="Pitch adjustment in semitones, -20.0 to 20.0 (default: 0.0)",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play audio immediately after synthesis (requires playsound)",
    )
    parser.add_argument(
        "--credentials",
        "-c",
        default=None,
        metavar="PATH",
        help=(
            "Path to a Google service account JSON key file. "
            "Overrides GOOGLE_APPLICATION_CREDENTIALS env var."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.output is None and not args.play:
        parser.error("At least one of --output/-o or --play must be specified.")

    try:
        text = _read_text(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        synthesizer = SpeechSynthesizer(credentials_path=args.credentials)
        synthesizer.synthesize(
            text=text,
            output_path=args.output,
            audio_format=args.format,
            language_code=args.language,
            voice_name=args.voice,
            gender=args.gender,
            speaking_rate=args.rate,
            pitch=args.pitch,
            play=args.play,
            gemini_model=args.model,
        )
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected error", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
