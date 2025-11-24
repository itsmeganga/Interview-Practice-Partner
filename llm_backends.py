# llm_backends.py
import os
from typing import List, Dict
import requests


class LLMBackendError(Exception):
    """Raised when the local LLM (Ollama) cannot be reached or returns an error."""
    pass


class OllamaClient:
    """
    Thin wrapper around a local Ollama server.

    Uses /api/chat with messages:
    - system prompt
    - user / assistant messages
    """

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        # default timeout in seconds (per request)
        timeout_str = os.getenv("OLLAMA_TIMEOUT", "")
        if timeout is not None:
            self.timeout = float(timeout)
        elif timeout_str:
            self.timeout = float(timeout_str)
        else:
            self.timeout = 60.0  # sensible default

    def chat(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        """
        Call Ollama /api/chat with a system prompt and a list of messages:
        messages = [{"role": "user"|"assistant", "content": "..."}]
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "stream": False,
        }

        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise LLMBackendError(
                f"Could not reach Ollama at {self.base_url}. Is the server running?\n"
                f"Original error: {e}"
            )

        try:
            data = resp.json()
        except Exception as e:
            raise LLMBackendError(f"Invalid JSON from Ollama: {e}")

        # Typical Ollama /api/chat response:
        # { "message": { "role": "assistant", "content": "..." }, ... }
        if isinstance(data, dict) and "message" in data and isinstance(data["message"], dict):
            msg = data["message"]
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            # Sometimes content can be list of segments; join them
            if isinstance(content, list):
                return "".join(str(part) for part in content)

        # Fallback for unexpected responses
        raise LLMBackendError(f"Unexpected response from Ollama: {data}")
