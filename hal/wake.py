"""Wake word detection using sliding-window Whisper transcription."""

import queue
import threading
import time

import numpy as np
import sounddevice as sd
import whisper


class WakeWordDetector:
    """Listens continuously and fires when the configured wake word is heard.

    Strategy: record overlapping 2-second audio windows and transcribe each
    with the tiny Whisper model. If the transcription contains the wake word,
    return control to the caller. This approach supports any configurable phrase
    without requiring a dedicated keyword-spotting model or extra API keys.
    """

    WINDOW_SECONDS = 2.0
    STEP_SECONDS = 1.0  # Overlap: new window every 1s

    def __init__(self, config: dict):
        self.wake_word = config["wake_word"].strip().lower()
        self.sample_rate = config["audio"]["sample_rate"]
        self.model = whisper.load_model(config["whisper"]["wake_model"])
        self._window_samples = int(self.sample_rate * self.WINDOW_SECONDS)
        self._step_samples = int(self.sample_rate * self.STEP_SECONDS)

    def wait_for_wake_word(self) -> None:
        """Block until the wake word is detected in the microphone stream."""
        audio_queue: queue.Queue = queue.Queue()
        buffer = np.zeros(self._window_samples, dtype=np.float32)

        def callback(indata, frames, time_info, status):
            audio_queue.put(indata[:, 0].copy())

        block_size = self._step_samples

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=callback,
        ):
            while True:
                chunk = audio_queue.get()
                # Slide buffer: drop oldest step, append new chunk
                buffer = np.roll(buffer, -len(chunk))
                buffer[-len(chunk) :] = chunk

                text = self._transcribe(buffer)
                if self.wake_word in text.lower():
                    return

    def _transcribe(self, audio: np.ndarray) -> str:
        result = self.model.transcribe(
            audio,
            language="en",
            fp16=False,
            condition_on_previous_text=False,
        )
        return result.get("text", "")
