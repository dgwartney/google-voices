import argparse
import logging
import os

# Suppress gRPC C-core INFO/DEBUG chatter
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Sync recognize() hard limits imposed by the Google Cloud STT API
_MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


class SpeechTranscriber:
    """Transcribes audio files using the Google Cloud Speech-to-Text API."""

    def __init__(self, credentials_path: Optional[str] = None) -> None:
        from google.cloud import speech_v1

        from google_voices.auth import load_credentials

        credentials = load_credentials(credentials_path)
        if credentials is not None:
            self._client = speech_v1.SpeechClient(credentials=credentials)
        else:
            self._client = speech_v1.SpeechClient()
        logger.debug("SpeechClient initialized")

    def _detect_encoding(self, audio_path: str):
        from google.cloud import speech_v1

        ext = Path(audio_path).suffix.lower()
        encoding_map = {
            ".wav": speech_v1.RecognitionConfig.AudioEncoding.LINEAR16,
            ".mp3": speech_v1.RecognitionConfig.AudioEncoding.MP3,
            ".flac": speech_v1.RecognitionConfig.AudioEncoding.FLAC,
            ".ogg": speech_v1.RecognitionConfig.AudioEncoding.OGG_OPUS,
            ".opus": speech_v1.RecognitionConfig.AudioEncoding.OGG_OPUS,
        }
        encoding = encoding_map.get(ext)
        if encoding is None:
            raise ValueError(
                f"Unsupported audio extension '{ext}'. "
                "Supported: .wav, .mp3, .flac, .ogg, .opus"
            )
        logger.debug("Detected encoding %s for extension '%s'", encoding, ext)
        return encoding

    def transcribe(
        self,
        audio_path: str,
        language_code: str = "en-US",
    ) -> list[str]:
        """Transcribe an audio file and return a list of transcript strings.

        Args:
            audio_path: Path to the audio file on disk.
            language_code: BCP-47 language code or ``"auto"`` for detection.

        Returns:
            List of transcript strings (one per recognition result segment).

        Raises:
            FileNotFoundError: If the audio file does not exist.
            ValueError: If the file is too large or the format is unsupported.
        """
        from google.cloud import speech_v1

        audio_path = os.path.expanduser(audio_path)
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        file_size = os.path.getsize(audio_path)
        if file_size > _MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"Audio file ({file_size / 1024 / 1024:.1f} MB) exceeds the 10 MB "
                "limit for synchronous transcription. Use a GCS URI with async "
                "recognition for longer audio files."
            )

        logger.debug("Reading audio file %s (%d bytes)", audio_path, file_size)
        with open(audio_path, "rb") as fh:
            audio_bytes = fh.read()

        encoding = self._detect_encoding(audio_path)
        audio = speech_v1.RecognitionAudio(content=audio_bytes)

        if language_code == "auto":
            logger.debug("Auto language detection: using en-US primary with alternatives")
            config = speech_v1.RecognitionConfig(
                encoding=encoding,
                language_code="en-US",
                alternative_language_codes=[
                    "es-ES",
                    "fr-FR",
                    "de-DE",
                    "it-IT",
                    "pt-BR",
                    "ja-JP",
                    "ko-KR",
                    "zh-CN",
                ],
                enable_automatic_punctuation=True,
            )
        else:
            config = speech_v1.RecognitionConfig(
                encoding=encoding,
                language_code=language_code,
                enable_automatic_punctuation=True,
            )

        logger.debug("Sending recognition request (language=%s)", language_code)
        response = self._client.recognize(config=config, audio=audio)

        transcripts: list[str] = []
        for result in response.results:
            if result.alternatives:
                best = result.alternatives[0]
                logger.debug(
                    "Segment: confidence=%.3f transcript=%r",
                    best.confidence,
                    best.transcript,
                )
                transcripts.append(best.transcript)

        return transcripts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stt",
        description="Transcribe audio files using Google Cloud Speech-to-Text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  stt recording.wav\n"
            "  stt interview.mp3 --language es-ES\n"
            "  stt speech.flac --language auto --credentials key.json\n"
        ),
    )
    parser.add_argument(
        "audio_file",
        help="Path to the audio file to transcribe (.wav, .mp3, .flac, .ogg)",
    )
    parser.add_argument(
        "--language",
        "-l",
        default="en-US",
        metavar="LANG",
        help=(
            "BCP-47 language code (e.g. en-US, es-ES, fr-FR) or 'auto' for "
            "multi-language detection (default: en-US)"
        ),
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

    try:
        transcriber = SpeechTranscriber(credentials_path=args.credentials)
        transcripts = transcriber.transcribe(
            audio_path=args.audio_file,
            language_code=args.language,
        )
        if transcripts:
            print(" ".join(transcripts))
        else:
            logger.warning("No transcription results returned for %s", args.audio_file)
        return 0
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected error", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
