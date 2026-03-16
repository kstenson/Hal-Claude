"""Audio capture and playback utilities."""

import io
import queue
import threading
import tempfile
import os

import numpy as np
import sounddevice as sd
import soundfile as sf


class AudioRecorder:
    """Records audio from the microphone with silence detection."""

    def __init__(self, config: dict):
        self.sample_rate = config["audio"]["sample_rate"]
        self.channels = config["audio"]["channels"]
        self.silence_threshold = config["audio"]["silence_threshold"]
        self.silence_duration = config["audio"]["silence_duration"]
        self.max_duration = config["audio"]["max_recording_duration"]

    def record_until_silence(self) -> np.ndarray:
        """Record audio until silence is detected or max duration reached.

        Returns audio as a float32 numpy array at the configured sample rate.
        """
        q: queue.Queue = queue.Queue()

        def callback(indata, frames, time, status):
            q.put(indata.copy())

        chunks = []
        silent_chunks = 0
        chunk_size = int(self.sample_rate * 0.1)  # 100ms chunks
        max_chunks = int(self.max_duration / 0.1)
        silence_chunks_needed = int(self.silence_duration / 0.1)

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=chunk_size,
            callback=callback,
        ):
            while len(chunks) < max_chunks:
                chunk = q.get()
                chunks.append(chunk)
                rms = np.sqrt(np.mean(chunk.astype(np.float32) ** 2))
                if rms < self.silence_threshold:
                    silent_chunks += 1
                    if silent_chunks >= silence_chunks_needed and len(chunks) > silence_chunks_needed:
                        break
                else:
                    silent_chunks = 0

        audio = np.concatenate(chunks, axis=0).flatten().astype(np.float32) / 32768.0
        return audio

    def record_chunk(self, duration: float) -> np.ndarray:
        """Record a fixed-duration chunk of audio.

        Returns audio as a float32 numpy array.
        """
        samples = int(self.sample_rate * duration)
        audio = sd.rec(samples, samplerate=self.sample_rate, channels=self.channels, dtype="int16")
        sd.wait()
        return audio.flatten().astype(np.float32) / 32768.0

    def save_to_wav(self, audio: np.ndarray) -> str:
        """Save audio array to a temporary WAV file. Caller must delete it."""
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, audio, self.sample_rate)
        return tmp.name


def play_audio_bytes(audio_bytes: bytes) -> None:
    """Play raw audio bytes (MP3 or WAV) returned from ElevenLabs."""
    # Write to a temp file and play via soundfile + sounddevice
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        data, samplerate = sf.read(tmp_path, dtype="float32")
        sd.play(data, samplerate)
        sd.wait()
    finally:
        os.unlink(tmp_path)
