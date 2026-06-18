import argparse
import logging
import os

# Suppress gRPC C-core INFO/DEBUG chatter
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

import sys
from typing import Optional

from google_voices.voices import GEMINI_TTS_DEFAULT_MODEL, GEMINI_TTS_MODELS, infer_model_name as _infer_model_name

logger = logging.getLogger(__name__)


class VoiceSampler:
    """Lists available Google Cloud TTS voices and generates a sample WAV for each."""

    def __init__(self, credentials_path: Optional[str] = None) -> None:
        from google.cloud import texttospeech_v1

        from google_voices.auth import load_credentials

        credentials = load_credentials(credentials_path)
        if credentials is not None:
            self._client = texttospeech_v1.TextToSpeechClient(credentials=credentials)
        else:
            self._client = texttospeech_v1.TextToSpeechClient()
        logger.debug("TextToSpeechClient initialized")

    def list_voices(self, language_code: str) -> list:
        """Return voices available for *language_code*, sorted by name.

        Pass an empty string to retrieve all voices regardless of language.
        """
        request_kwargs = {}
        if language_code:
            request_kwargs["language_code"] = language_code

        response = self._client.list_voices(**request_kwargs)
        voices = sorted(response.voices, key=lambda v: v.name)
        logger.debug("Found %d voices for language_code=%r", len(voices), language_code or "(all)")
        return voices

    def generate_samples(
        self,
        output_dir: str,
        language_code: str,
        speaking_rate: float = 1.0,
        pitch: float = 0.0,
        gemini_model: str = GEMINI_TTS_DEFAULT_MODEL,
    ) -> tuple[int, int]:
        """Synthesize a sample WAV for each available voice and write to *output_dir*.

        *gemini_model* selects which Gemini TTS model to use for short-name voices
        (Aoede, Kore, Achernar, etc.). Has no effect on traditional named voices.

        Returns (success_count, fail_count).
        """
        from google.cloud import texttospeech_v1

        voices = self.list_voices(language_code)
        success = 0
        fail = 0

        for voice in voices:
            name = voice.name
            text = f"Hello, my name is {name}"
            out_path = os.path.join(output_dir, f"{name}.wav")

            try:
                model_name = _infer_model_name(name, gemini_model=gemini_model)
                voice_params = texttospeech_v1.VoiceSelectionParams(
                    language_code=voice.language_codes[0],
                    name=name,
                )
                if model_name:
                    voice_params.model_name = model_name
                response = self._client.synthesize_speech(
                    input=texttospeech_v1.SynthesisInput(text=text),
                    voice=voice_params,
                    audio_config=texttospeech_v1.AudioConfig(
                        audio_encoding=texttospeech_v1.AudioEncoding.LINEAR16,
                        speaking_rate=speaking_rate,
                        pitch=pitch,
                    ),
                )
                with open(out_path, "wb") as fh:
                    fh.write(response.audio_content)
                logger.debug("Wrote %s (%d bytes)", out_path, len(response.audio_content))
                success += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to generate sample for %s: %s", name, exc)
                fail += 1

        return success, fail


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts-voices",
        description="Generate a sample WAV file for every available Google Cloud TTS voice.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  tts-voices                                      # en-US voices → current directory\n"
            "  tts-voices --output-dir ./samples               # write to ./samples/\n"
            "  tts-voices --language en-GB                     # British English voices only\n"
            "  tts-voices --language ''                        # all languages\n"
            "  tts-voices --model gemini-2.5-flash-tts         # faster/cheaper Gemini model\n"
        ),
    )
    parser.add_argument(
        "--language",
        "-l",
        default="en-US",
        metavar="LANG",
        help="BCP-47 language code to filter voices (default: en-US). Pass '' for all languages.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=".",
        metavar="DIR",
        help="Directory to write WAV files into (default: current directory)",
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
        "--model",
        "-m",
        default=GEMINI_TTS_DEFAULT_MODEL,
        choices=GEMINI_TTS_MODELS,
        help=f"Gemini TTS model for short-name voices (Aoede, Kore, etc.) (default: {GEMINI_TTS_DEFAULT_MODEL})",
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

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    try:
        sampler = VoiceSampler(credentials_path=args.credentials)
        success, fail = sampler.generate_samples(
            output_dir=output_dir,
            language_code=args.language,
            speaking_rate=args.rate,
            pitch=args.pitch,
            gemini_model=args.model,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected error", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Generated {success} file(s), {fail} failed.")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
