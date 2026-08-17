from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from .base import LLMError

log = logging.getLogger(__name__)


class OllamaClient:
    """Local LLM over the Ollama HTTP API."""

    def __init__(self, *, model: str, vision_model: Optional[str], host: str, timeout: float):
        self.model = model
        self.vision_model = vision_model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"
        self.supports_vision = bool(vision_model)
        self._client = httpx.Client(timeout=timeout)

    def _generate(self, payload: dict[str, Any]) -> str:
        try:
            resp = self._client.post(f"{self.host}/api/generate", json={**payload, "stream": False})
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"ollama returned {exc.response.status_code}: {exc.response.text[:200]}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"cannot reach ollama at {self.host}: {exc}") from exc
        return resp.json().get("response", "")

    def complete(self, prompt: str, *, system: str = "", json_mode: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "options": {"temperature": 0.2, "num_ctx": 8192},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"
        return self._generate(payload)

    def describe_images(self, images: list[Path], prompt: str) -> str:
        if not self.vision_model:
            return ""
        encoded = [base64.b64encode(p.read_bytes()).decode() for p in images if p.exists()]
        if not encoded:
            return ""
        return self._generate(
            {
                "model": self.vision_model,
                "prompt": prompt,
                "images": encoded,
                "options": {"temperature": 0.1},
            }
        )

    def unload(self, model: str) -> None:
        """Ask Ollama to evict a model now instead of after its 5-minute idle timeout.

        The text and vision models do not fit in 8 GB together; leaving the vision model
        resident risks the text model being partly offloaded to CPU.
        """
        try:
            self._client.post(
                f"{self.host}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30.0
            )
        except httpx.HTTPError as exc:
            log.debug("could not unload %s: %s", model, exc)

    def health_check(self) -> None:
        try:
            resp = self._client.get(f"{self.host}/api/tags", timeout=5.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(
                f"ollama is not reachable at {self.host}. Start it with `ollama serve`, "
                f"or run with --provider extractive. ({exc})"
            ) from exc
        available = {m["name"].split(":")[0] for m in resp.json().get("models", [])}
        wanted = {self.model.split(":")[0]}
        if self.vision_model:
            wanted.add(self.vision_model.split(":")[0])
        missing = wanted - available
        if missing:
            raise LLMError(f"ollama is missing model(s) {sorted(missing)}. Pull them with `ollama pull <model>`.")
