# HAL 9000 Voice Interface

Talk to Claude with your voice. HAL talks back.

## Setup

### 1. Install system dependencies (Linux)

```bash
sudo apt-get install portaudio19-dev ffmpeg
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API keys

```bash
cp .env.example .env
# Edit .env with your keys
```

You need:
- `ANTHROPIC_API_KEY` — from [console.anthropic.com](https://console.anthropic.com)
- `ELEVENLABS_API_KEY` — from [elevenlabs.io](https://elevenlabs.io)

### 4. Configure HAL

Edit `config.yaml` to change:

| Setting | Description |
|---|---|
| `wake_word` | Phrase to activate HAL (e.g. `"hey hal"`, `"open pod bay doors"`) |
| `elevenlabs.voice_id` | ElevenLabs voice ID — pick a deep, calm voice |
| `whisper.wake_model` | `tiny` (fast) or `base` (more accurate) |
| `whisper.command_model` | `base` or `small` for better transcription |
| `claude.system_prompt` | Customize HAL's personality |

### 5. Run

```bash
python main.py
```

## How it works

```
Microphone → Wake word detector (Whisper tiny, sliding window)
           → Speech recorder (silence detection)
           → Transcription (Whisper base)
           → Claude API (HAL 9000 persona, multi-turn)
           → ElevenLabs TTS
           → Speaker
```

## Finding a HAL-like ElevenLabs voice

1. Go to [elevenlabs.io/voice-library](https://elevenlabs.io/voice-library)
2. Search for "deep calm robotic" or "HAL"
3. Copy the voice ID and set it in `config.yaml` under `elevenlabs.voice_id`

## Tips

- **Quiet room**: The wake word detector is sensitive to background noise. Lower `audio.silence_threshold` if it cuts off too soon.
- **Whisper model size**: `tiny` is fastest for wake detection; upgrade `command_model` to `small` for better accuracy at the cost of speed.
- **First run**: Whisper model weights are downloaded automatically (~75MB for tiny, ~145MB for base).
