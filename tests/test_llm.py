import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm


class MockResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": '{"events": []}'}}]}


def test_ollama_chat_uses_chat_endpoint(monkeypatch):
    calls = []

    class OllamaResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "ok"}}

    def mock_post(url, **kwargs):
        calls.append(url)
        return OllamaResponse()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    messages = [{"role": "user", "content": "hi"}]

    assert llm.chat(messages) == "ok"
    assert calls[-1].endswith("/api/chat")

    ollama_chat = llm.create_chat_fn("ollama", "llama3.1")
    assert ollama_chat(messages) == "ok"
    assert calls[-1].endswith("/api/chat")


def test_external_openai_compatible_request(monkeypatch):
    calls = []

    def mock_post(url, **kwargs):
        calls.append((url, kwargs))
        return MockResponse()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    chat_fn = llm.create_chat_fn(
        "openai-compatible",
        model="example-model",
        base_url="https://api.example.test/v1/",
        api_key="secret",
    )
    messages = [{"role": "user", "content": "synthetic example"}]

    assert chat_fn(messages, schema={"type": "object"}) == '{"events": []}'
    assert calls == [(
        "https://api.example.test/v1/chat/completions",
        {
            "headers": {"Authorization": "Bearer secret"},
            "json": {
                "model": "example-model",
                "messages": messages,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
            "timeout": 600,
        },
    )]


def test_anthropic_request_converts_system_messages(monkeypatch):
    calls = []

    def mock_post(url, **kwargs):
        calls.append((url, kwargs))

        class Response(MockResponse):
            def json(self):
                return {"content": [{"type": "text", "text": "Claude response"}]}

        return Response()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    chat_fn = llm.create_chat_fn(
        "anthropic",
        model="claude-model",
        api_key="secret",
    )

    result = chat_fn(
        [
            {"role": "system", "content": "Follow these rules."},
            {"role": "user", "content": "Synthetic test."},
        ],
        schema={"type": "object"},
    )

    assert result == "Claude response"
    assert calls == [(
        "https://api.anthropic.com/v1/messages",
        {
            "headers": {
                "x-api-key": "secret",
                "anthropic-version": "2023-06-01",
            },
            "json": {
                "model": "claude-model",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": "Synthetic test."}],
                "system": (
                    'Follow these rules.\n\nReturn a JSON response matching this schema:\n'
                    '{"type": "object"}'
                ),
            },
            "timeout": 600,
        },
    )]


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.example.test/v1",
        "https://user:password@api.example.test/v1",
        "https://api.example.test/v1?token=secret",
    ],
)
def test_external_request_rejects_unsafe_base_urls(monkeypatch, base_url):
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: pytest.fail("Unsafe URL must not be requested"),
    )

    with pytest.raises(ValueError, match="HTTPS"):
        llm.openai_compatible_chat(
            [{"role": "user", "content": "synthetic"}],
            model="example-model",
            base_url=base_url,
        )
