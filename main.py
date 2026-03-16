#!/usr/bin/env python3
"""HAL 9000 Voice Interface — main entry point.

Usage:
    python main.py [--config config.yaml]
"""

import argparse
import os
import sys

import yaml
from dotenv import load_dotenv

from hal.audio import AudioRecorder, play_audio_bytes
from hal.llm import HALBrain
from hal.stt import SpeechToText
from hal.tts import HALTTS
from hal.wake import WakeWordDetector


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def startup_message(tts: HALTTS) -> None:
    greeting = (
        "Good morning. I am HAL 9000. I am completely operational, "
        "and all my circuits are functioning perfectly. "
        f"Say the wake word whenever you are ready, Dave."
    )
    print(f"\nHAL: {greeting}\n")
    play_audio_bytes(tts.synthesize(greeting))


def main() -> None:
    parser = argparse.ArgumentParser(description="HAL 9000 Voice Interface")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    load_dotenv()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY not set. Copy .env.example to .env and fill it in.")
        sys.exit(1)
    if not os.environ.get("ELEVENLABS_API_KEY"):
        print("Error: ELEVENLABS_API_KEY not set. Copy .env.example to .env and fill it in.")
        sys.exit(1)

    config = load_config(args.config)
    wake_word = config.get("wake_word", "hey hal")

    print("Loading Whisper models (first run downloads them)...")
    wake_detector = WakeWordDetector(config)
    stt = SpeechToText(config)
    tts = HALTTS(config)
    brain = HALBrain(config)
    recorder = AudioRecorder(config)

    print(f"\nHAL 9000 is online. Wake word: \"{wake_word}\"")
    print("Press Ctrl+C to shut down.\n")

    startup_message(tts)

    while True:
        try:
            print(f'Listening for wake word: "{wake_word}" ...')
            wake_detector.wait_for_wake_word()

            print("Wake word detected. Listening for command...")
            audio = recorder.record_until_silence()

            print("Transcribing...")
            user_text = stt.transcribe(audio)
            if not user_text:
                print("(no speech detected, resuming wake word detection)")
                continue

            print(f"\nYou: {user_text}")

            print("HAL is thinking...")
            response = brain.chat(user_text)
            print(f"HAL: {response}\n")

            audio_bytes = tts.synthesize(response)
            play_audio_bytes(audio_bytes)

        except KeyboardInterrupt:
            farewell = "I'm sorry, Dave. I'm afraid I can't do that. Goodbye."
            print(f"\nHAL: {farewell}")
            try:
                play_audio_bytes(tts.synthesize(farewell))
            except Exception:
                pass
            print("\nShutting down HAL 9000.")
            sys.exit(0)


if __name__ == "__main__":
    main()
