"""ElevenLabs text-to-speech for HAL 9000's voice."""

import os

from elevenlabs import ElevenLabs, VoiceSettings


class HALTTS:
    """Converts text to HAL 9000-style speech via ElevenLabs."""

    def __init__(self, config: dict):
        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise EnvironmentError("ELEVENLABS_API_KEY is not set.")
        self._client = ElevenLabs(api_key=api_key)
        el_cfg = config["elevenlabs"]
        self._voice_id = el_cfg["voice_id"]
        self._model_id = el_cfg["model_id"]
        vs = el_cfg["voice_settings"]
        self._voice_settings = VoiceSettings(
            stability=vs["stability"],
            similarity_boost=vs["similarity_boost"],
            style=vs.get("style", 0.0),
            use_speaker_boost=vs.get("use_speaker_boost", False),
        )

    def synthesize(self, text: str) -> bytes:
        """Return MP3 audio bytes for the given text."""
        audio_iter = self._client.text_to_speech.convert(
            voice_id=self._voice_id,
            model_id=self._model_id,
            text=text,
            voice_settings=self._voice_settings,
        )
        return b"".join(audio_iter)
