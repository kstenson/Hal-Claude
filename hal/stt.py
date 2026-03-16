"""Speech-to-text using OpenAI Whisper (local)."""

import numpy as np
import whisper


class SpeechToText:
    """Transcribes audio using a local Whisper model."""

    def __init__(self, config: dict):
        model_name = config["whisper"]["command_model"]
        self.language = config["whisper"]["language"]
        self.model = whisper.load_model(model_name)

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a float32 audio array sampled at 16kHz.

        Returns the transcribed text string.
        """
        result = self.model.transcribe(
            audio,
            language=self.language,
            fp16=False,
        )
        return result.get("text", "").strip()
