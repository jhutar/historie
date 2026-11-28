"""Pluggable LLM providers: AI Router (OpenAI-compatible) and Gemini.

SDKs are imported lazily inside each provider so only the selected
backend needs its package working. New backend = one class + one
registry entry in PROVIDERS.
"""

from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod

from .logsetup import get_logger

log = get_logger("historie.providers")

RETRIES = 3
BACKOFF_BASE = 1.0  # seconds; 1, 2, 4


class ProviderError(RuntimeError):
    """Raised when an API call fails after all retries."""


class BaseProvider(ABC):
    """Common interface for chat-completion providers with vision."""

    name: str = "base"
    #: Provider name passed to imaging.estimate_tokens().
    token_scheme: str = "qwen"
    #: Whether the backend accepts the media_resolution kwarg (Gemini 3+).
    supports_media_resolution: bool = False

    @abstractmethod
    def _call(self, messages: list[dict], *, temperature: float,
              max_tokens: int | None, **kwargs) -> str:
        """Send messages (OpenAI format) and return assistant text."""

    def chat(self, messages: list[dict], *, temperature: float = 0.2,
             max_tokens: int | None = None, **kwargs) -> str:
        """Chat completion with retry on transient API errors."""
        last_err: Exception | None = None
        for attempt in range(1, RETRIES + 1):
            try:
                t0 = time.monotonic()
                text = self._call(messages, temperature=temperature,
                                  max_tokens=max_tokens, **kwargs)
                log.info("%s: response %d chars in %.1fs", self.name,
                         len(text), time.monotonic() - t0)
                return text
            except Exception as e:  # noqa: BLE001 - retry any transport/API error
                last_err = e
                if attempt < RETRIES:
                    delay = BACKOFF_BASE * 2 ** (attempt - 1)
                    log.warning("%s: attempt %d/%d failed (%s), retrying in %.0fs",
                                self.name, attempt, RETRIES, e, delay)
                    time.sleep(delay)
        raise ProviderError(f"{self.name}: failed after {RETRIES} attempts") from last_err

    def transcribe_image(self, image_bytes: bytes, mime: str, prompt: str,
                         system: str, **kwargs) -> str:
        """Send one image + text prompt; text part first, image second (OpenAI format)."""
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ]
        return self.chat(messages, **kwargs)


class AIRouterProvider(BaseProvider):
    """AI Router (https://airouter.ch) — OpenAI-compatible endpoint."""

    name = "airouter"
    BASE_URL = "https://api.airouter.ch/v1"
    ENV_KEY = "AIROUTER_API_KEY"

    def __init__(self, api_key: str | None = None):
        import os

        import openai  # lazy

        key = api_key or os.environ.get(self.ENV_KEY)
        if not key:
            raise ProviderError(f"missing API key: set {self.ENV_KEY} env variable")
        self._client = openai.OpenAI(api_key=key, base_url=self.BASE_URL)

    def _call(self, messages, *, temperature, max_tokens, **kwargs):
        model = kwargs.pop("model")
        return self._client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            max_tokens=max_tokens,
        ).choices[0].message.content


class GeminiProvider(BaseProvider):
    """Google Gemini via google-genai SDK.

    Accepts OpenAI-format messages; converts to Gemini contents. Text
    parts are placed before image parts (official best practice).
    Supports `media_resolution` kwarg (Gemini 3+).
    """

    name = "gemini"
    token_scheme = "gemini"
    supports_media_resolution = True
    ENV_KEY = "GEMINI_API_KEY"

    def __init__(self, api_key: str | None = None):
        import os

        from google import genai  # lazy

        key = api_key or os.environ.get(self.ENV_KEY)
        if not key:
            raise ProviderError(f"missing API key: set {self.ENV_KEY} env variable")
        self._client = genai.Client(api_key=key)

    def _call(self, messages, *, temperature, max_tokens, **kwargs):
        model = kwargs.pop("model")
        media_resolution = kwargs.pop("media_resolution", None)

        contents, system_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                system_parts.append(msg["content"])
                continue
            role = "model" if msg["role"] == "assistant" else "user"
            parts = [_to_gemini_part(item) for item in _content_items(msg)]
            parts.sort(key=lambda p: 0 if "text" in p else 1)  # text before image
            contents.append({"role": role, "parts": parts})

        config = {"temperature": temperature}
        if max_tokens:
            config["max_output_tokens"] = max_tokens
        if media_resolution:
            config["media_resolution"] = media_resolution
        if system_parts:
            config["system_instruction"] = "\n".join(system_parts)

        resp = self._client.models.generate_content(
            model=model, contents=contents, config=config)
        return resp.text or ""


def _content_items(msg: dict) -> list[dict]:
    """Normalize an OpenAI-format content field to a list of content parts."""
    content = msg["content"]
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content}]


def _to_gemini_part(item: dict) -> dict:
    """Convert one OpenAI content part to a Gemini part."""
    if item["type"] == "text":
        return {"text": item["text"]}
    url = item["image_url"]["url"]
    prefix, b64 = url.split(",", 1)
    mime = prefix[len("data:"):].split(";", 1)[0]
    return {"inline_data": {"mime_type": mime, "data": b64}}


PROVIDERS: dict[str, type[BaseProvider]] = {
    "airouter": AIRouterProvider,
    "gemini": GeminiProvider,
}


def get_provider(name: str) -> BaseProvider:
    """Instantiate a provider by registry name."""
    try:
        cls = PROVIDERS[name]
    except KeyError:
        raise ProviderError(f"unknown provider '{name}', options: {sorted(PROVIDERS)}") from None
    return cls()
