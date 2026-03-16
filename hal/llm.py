"""Claude API integration with HAL 9000 persona."""

import anthropic


class HALBrain:
    """Multi-turn conversation manager backed by the Claude API."""

    def __init__(self, config: dict):
        self._client = anthropic.Anthropic()
        self._cfg = config["claude"]
        self._history: list[dict] = []

    def chat(self, user_text: str) -> str:
        """Send a user message and return HAL's spoken response."""
        self._history.append({"role": "user", "content": user_text})

        with self._client.messages.stream(
            model=self._cfg["model"],
            max_tokens=self._cfg["max_tokens"],
            system=self._cfg["system_prompt"].strip(),
            thinking={"type": "adaptive"},
            messages=self._history,
        ) as stream:
            response_text = ""
            for text in stream.text_stream:
                response_text += text

        self._history.append({"role": "assistant", "content": response_text})
        return response_text

    def reset(self) -> None:
        """Clear conversation history."""
        self._history.clear()
