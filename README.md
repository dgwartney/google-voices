# google-voices

Three command-line tools powered by Google Cloud:

| Tool | Purpose |
|------|---------|
| `stt` | Transcribe audio files to text (Speech-to-Text) |
| `tts` | Synthesize speech from text (Text-to-Speech) |
| `tts-voices` | Generate a sample WAV for every available TTS voice |

All tools are managed as a single `uv` package with service-account JSON authentication.

---

## Prerequisites

1. A Google Cloud project with the following APIs enabled:
   - [Cloud Speech-to-Text API](https://console.cloud.google.com/apis/library/speech.googleapis.com)
   - [Cloud Text-to-Speech API](https://console.cloud.google.com/apis/library/texttospeech.googleapis.com)

2. A service account with the following roles:
   - **Speech-to-Text**: `roles/speech.serviceAgent` or `roles/speech.editor`
   - **Text-to-Speech**: `roles/cloudtexttospeech.serviceAgent`
   - **Gemini TTS voices** (Aoede, Kore, etc.) additionally require: `roles/aiplatform.user`

3. A JSON key file downloaded for the service account.

> **Security:** Never commit the JSON key file to version control. The `.gitignore` in this project excludes all `*.json` and `.env` files.

4. [uv](https://docs.astral.sh/uv/) installed.

---

## Installation

```bash
# Install directly from the project directory
cd google-voices
uv tool install .

# Or run without installing
uv run stt --help
uv run tts --help
uv run tts-voices --help
```

---

## Authentication

The tools resolve credentials in this order:

1. `--credentials /path/to/key.json` (highest priority — per-invocation override)
2. `GOOGLE_APPLICATION_CREDENTIALS` environment variable
3. Application Default Credentials (gcloud ADC fallback)

**Recommended — set once via environment variable:**

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-key.json"
```

**Or pass per-command:**

```bash
stt audio.wav --credentials /path/to/key.json
tts "Hello" --output hello.wav --credentials /path/to/key.json
tts-voices --output-dir ./samples --credentials /path/to/key.json
```

---

## `stt` — Speech-to-Text

Transcribes a local audio file and prints the transcript to stdout.

### Usage

```
stt <audio_file> [--language LANG] [--credentials PATH] [--verbose]
```

### Arguments

| Argument | Short | Default | Description |
|----------|-------|---------|-------------|
| `audio_file` | — | required | Path to audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`) |
| `--language` | `-l` | `en-US` | BCP-47 language code or `auto` for multi-language detection |
| `--credentials` | `-c` | — | Path to service account JSON key file |
| `--verbose` | `-v` | — | Enable DEBUG logging |

### Supported audio formats

| Extension | Encoding |
|-----------|----------|
| `.wav` | LINEAR16 (PCM) |
| `.mp3` | MP3 |
| `.flac` | FLAC |
| `.ogg`, `.opus` | OGG Opus |

> **Limit:** Synchronous recognition supports files up to **10 MB / ~60 seconds**. Longer files require GCS + asynchronous recognition (not yet supported by this tool).

### Examples

```bash
# Transcribe English audio
stt recording.wav

# Specify a language
stt interview.mp3 --language es-ES

# Auto-detect from several languages
stt speech.flac --language auto

# Use a specific credentials file and enable debug output
stt lecture.wav --language en-GB --credentials key.json --verbose

# Pipe transcript to a file
stt meeting.wav > transcript.txt
```

---

## `tts` — Text-to-Speech

Synthesizes speech from text and saves it to a file and/or plays it.

### Usage

```
tts [text] [--input-file PATH] [--output PATH] [--format FORMAT]
    [--language LANG] [--voice NAME] [--gender GENDER]
    [--rate RATE] [--pitch PITCH] [--play]
    [--credentials PATH] [--verbose]
```

At least one of `--output` or `--play` is required.

### Arguments

| Argument | Short | Default | Description |
|----------|-------|---------|-------------|
| `text` | — | — | Text to synthesize (positional, optional) |
| `--input-file` | `-i` | — | Read text from a file |
| `--output` | `-o` | — | Output audio file path |
| `--format` | `-f` | `wav` | Audio format: `wav`, `mp3`, `ogg` |
| `--language` | `-l` | `en-US` | BCP-47 language code |
| `--voice` | — | — | Specific voice name, e.g. `en-US-Neural2-A` or `Aoede` |
| `--model` | `-m` | — | Gemini TTS model when using a short-name voice (see [Gemini TTS models](#gemini-tts-models)) |
| `--gender` | `-g` | `NEUTRAL` | Voice gender: `MALE`, `FEMALE`, `NEUTRAL` |
| `--rate` | `-r` | `1.0` | Speaking rate — 0.25 (slow) to 4.0 (fast) |
| `--pitch` | `-p` | `0.0` | Pitch in semitones — -20.0 to +20.0 |
| `--play` | — | — | Play audio immediately after synthesis |
| `--credentials` | `-c` | — | Path to service account JSON key file |
| `--verbose` | `-v` | — | Enable DEBUG logging |

### Text input precedence

When multiple text sources are provided, the priority is:

1. `--input-file` (highest)
2. stdin (when piped)
3. positional `text` argument

### Examples

```bash
# Basic synthesis to a WAV file
tts "Hello, world!" --output hello.wav

# Save as MP3 and play immediately
tts "Hello, world!" --output hello.mp3 --format mp3 --play

# Play only (no saved file)
tts "This will be spoken aloud." --play

# Read text from a file
tts --input-file script.txt --output narration.wav

# Pipe text via stdin
echo "Good morning" | tts --output morning.wav

# Use a specific neural voice at a slower rate
tts "Welcome to the meeting." \
    --output welcome.wav \
    --voice en-US-Neural2-A \
    --rate 0.85

# Gemini TTS voice (requires roles/aiplatform.user on the service account)
tts "Hello, I am Aoede." --output aoede.wav --voice Aoede
tts "Hello, I am Kore." --output kore.wav --voice Kore --model gemini-2.5-flash-tts

# Female voice in British English with raised pitch
tts "Lovely day, isn't it?" \
    --output british.wav \
    --language en-GB \
    --gender FEMALE \
    --pitch 3.5

# Spanish synthesis
tts "Buenos días" --output buenos.wav --language es-ES

# Verbose debug output
tts "Debug me" --output debug.wav --verbose
```

---

## `tts-voices` — Voice Sampler

Lists every available Google Cloud TTS voice and synthesizes a sample WAV file for each one. Each voice speaks `"Hello, my name is {voice_name}"` so you can audition all voices side-by-side.

### Usage

```
tts-voices [--language LANG] [--output-dir DIR] [--model MODEL]
           [--rate RATE] [--pitch PITCH]
           [--credentials PATH] [--verbose]
```

### Arguments

| Argument | Short | Default | Description |
|----------|-------|---------|-------------|
| `--language` | `-l` | `en-US` | BCP-47 language code to filter voices. Pass `''` for all languages. |
| `--output-dir` | `-o` | `.` | Directory to write WAV files into (created if it doesn't exist) |
| `--model` | `-m` | `gemini-2.5-flash-tts` | Gemini TTS model for short-name voices (see [Gemini TTS models](#gemini-tts-models)) |
| `--rate` | `-r` | `1.0` | Speaking rate — 0.25 (slow) to 4.0 (fast) |
| `--pitch` | `-p` | `0.0` | Pitch in semitones — -20.0 to +20.0 |
| `--credentials` | `-c` | — | Path to service account JSON key file |
| `--verbose` | `-v` | — | Enable DEBUG logging |

### Output file naming

Each WAV file is named after the voice: `{voice_name}.wav`

```
en-US-Neural2-A.wav
en-US-Neural2-B.wav
en-US-Wavenet-A.wav
...
```

### Examples

```bash
# Generate samples for all en-US voices into the current directory
tts-voices

# Write to a dedicated folder
tts-voices --output-dir ./voice-samples

# British English voices only
tts-voices --language en-GB --output-dir ./en-gb

# All available voices across every language
tts-voices --language '' --output-dir ./all-voices

# Slower rate with raised pitch
tts-voices --rate 0.85 --pitch 2.0 --output-dir ./samples

# Use the higher-quality Gemini pro model (requires roles/aiplatform.user)
tts-voices --model gemini-2.5-pro-tts --output-dir ./samples
```

If a voice fails (e.g. a transient API error), it is skipped with a warning and the remaining voices continue. The command exits with code `1` if any voice failed, `0` if all succeeded.

---

## Gemini TTS models

Short-name voices (Aoede, Kore, Achernar, Zephyr, etc.) are Google's Gemini TTS voices and require a model to be specified. The available models are:

| Model | Notes |
|-------|-------|
| `gemini-2.5-flash-tts` | Default — works with standard `roles/cloudtexttospeech.serviceAgent` |
| `gemini-2.5-pro-tts` | Higher quality — requires `roles/aiplatform.user` on the service account |
| `gemini-2.5-flash-lite-preview-tts` | Lightweight preview |
| `gemini-3.1-flash-tts-preview` | Newest preview |

Traditional named voices (`en-US-Neural2-A`, `en-US-Wavenet-A`, etc.) ignore `--model` — their type is inferred from the voice name automatically.

---

## Running Tests

Tests are unit tests only — no Google Cloud credentials are required.

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run a specific test file
uv run pytest tests/test_stt.py
uv run pytest tests/test_tts.py
uv run pytest tests/test_tts_voices.py
uv run pytest tests/test_auth.py
```

---

## Project Structure

```
google-voices/
├── pyproject.toml
├── README.md
├── src/
│   └── google_voices/
│       ├── __init__.py
│       ├── auth.py              # Shared credential loading
│       ├── voices.py            # Shared voice/model name utilities
│       ├── stt/
│       │   └── cli.py           # SpeechTranscriber class + stt entry point
│       ├── tts/
│       │   └── cli.py           # SpeechSynthesizer class + tts entry point
│       └── tts_voices/
│           └── cli.py           # VoiceSampler class + tts-voices entry point
└── tests/
    ├── conftest.py              # Shared fixtures
    ├── test_auth.py
    ├── test_stt.py
    ├── test_tts.py
    └── test_tts_voices.py
```
