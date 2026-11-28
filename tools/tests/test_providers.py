"""Unit tests for historie.providers (no network: fake _call)."""

import base64

import pytest

from historie.providers import (
    PROVIDERS,
    BaseProvider,
    ProviderError,
    _to_gemini_part,
    get_provider,
)


class FakeProvider(BaseProvider):
    """Records calls; fails `fail_times` times before succeeding."""

    name = "fake"

    def __init__(self, fail_times=0):
        self.fail_times = fail_times
        self.calls = []

    def _call(self, messages, *, temperature, max_tokens, **kwargs):
        self.calls.append(messages)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError("boom")
        return "odpověď"


def test_chat_success():
    p = FakeProvider()
    assert p.chat([{"role": "user", "content": "hi"}]) == "odpověď"
    assert len(p.calls) == 1


def test_chat_retries_then_succeeds(monkeypatch):
    import historie.providers as prov
    monkeypatch.setattr(prov, "BACKOFF_BASE", 0.0)
    p = FakeProvider(fail_times=2)
    assert p.chat([{"role": "user", "content": "hi"}]) == "odpověď"
    assert len(p.calls) == 3


def test_chat_raises_after_retries(monkeypatch):
    import historie.providers as prov
    monkeypatch.setattr(prov, "BACKOFF_BASE", 0.0)
    p = FakeProvider(fail_times=99)
    with pytest.raises(ProviderError, match="failed after 3 attempts"):
        p.chat([{"role": "user", "content": "hi"}])
    assert len(p.calls) == 3


def test_transcribe_image_builds_data_url():
    p = FakeProvider()
    p.transcribe_image(b"imgbytes", "image/jpeg", "prompt", "system")
    msg = p.calls[0][1]
    assert msg["role"] == "user"
    parts = msg["content"]
    assert parts[0] == {"type": "text", "text": "prompt"}
    expected = "data:image/jpeg;base64," + base64.b64encode(b"imgbytes").decode()
    assert parts[1]["image_url"]["url"] == expected
    assert p.calls[0][0] == {"role": "system", "content": "system"}


def test_to_gemini_part_image_keeps_base64_payload():
    b64 = base64.b64encode(b"imgbytes").decode()
    url = f"data:image/jpeg;base64,{b64}"
    part = _to_gemini_part({"type": "image_url", "image_url": {"url": url}})
    assert part == {"inline_data": {"mime_type": "image/jpeg", "data": b64}}


def test_to_gemini_part_text():
    assert _to_gemini_part({"type": "text", "text": "ahoj"}) == {"text": "ahoj"}


def test_get_provider_unknown():
    with pytest.raises(ProviderError, match="unknown provider"):
        get_provider("nope")


def test_registry_has_both_backends():
    assert set(PROVIDERS) == {"airouter", "gemini"}


def test_airouter_missing_key():
    import os
    os.environ.pop("AIROUTER_API_KEY", None)
    with pytest.raises(ProviderError, match="AIROUTER_API_KEY"):
        get_provider("airouter")


def test_gemini_missing_key():
    import os
    os.environ.pop("GEMINI_API_KEY", None)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        get_provider("gemini")
