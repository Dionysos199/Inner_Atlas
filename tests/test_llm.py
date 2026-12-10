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


def test_ollama_tool_messages_use_native_wire_format(monkeypatch):
    calls = []

    class ToolResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": "search_journal",
                            "arguments": {"query": "headache"},
                        },
                    }],
                }
            }

    def mock_post(url, **kwargs):
        calls.append(kwargs)
        return ToolResponse()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    ollama_chat = llm.create_chat_fn("ollama", "llama3.1")
    response = ollama_chat(
        [{"role": "user", "content": "When was my headache?"}],
        tools=[{"type": "function", "function": {"name": "search_journal"}}],
        tool_choice="auto",
        return_response=True,
    )

    assert response["tool_calls"][0]["function"]["name"] == "search_journal"
    assert calls[0]["json"]["tools"][0]["function"]["name"] == "search_journal"

    ollama_chat(
        [
            {"role": "user", "content": "When was my headache?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"headache"}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "name": "search_journal",
                "content": '{"results":[]}',
            },
        ],
        tools=[{"type": "function", "function": {"name": "search_journal"}}],
    )
    assert calls[1]["json"]["messages"][1]["tool_calls"][0]["function"] == {
        "name": "search_journal",
        "arguments": {"query": "headache"},
    }
    assert calls[1]["json"]["messages"][2] == {
        "role": "tool",
        "tool_name": "search_journal",
        "content": '{"results":[]}',
    }


def test_native_tool_capability_is_provider_specific():
    assert llm.create_chat_fn("ollama", "llama3.1").supports_native_tools is True
    assert llm.create_chat_fn(
        "gemini-openai-compatible",
        "gemini-model",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    ).supports_native_tools is True
    assert llm.create_chat_fn(
        "openai-compatible",
        "external-model",
        base_url="https://api.example.test/v1",
    ).supports_native_tools is False
    assert llm.create_chat_fn(
        "anthropic",
        "claude-model",
        api_key="synthetic",
    ).supports_native_tools is False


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


def test_external_openai_compatible_sends_and_returns_native_tool_calls(monkeypatch):
    calls = []

    class ToolResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "search_journal",
                                "arguments": '{"query":"headache","method":"keyword","k":3}',
                            },
                        }],
                    }
                }]
            }

    def mock_post(url, **kwargs):
        calls.append((url, kwargs))
        return ToolResponse()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    tools = [{
        "type": "function",
        "function": {
            "name": "search_journal",
            "parameters": {"type": "object"},
        },
    }]

    response = llm.openai_compatible_chat(
        [{"role": "user", "content": "When did my headache start?"}],
        model="example-model",
        base_url="https://api.example.test/v1/",
        api_key="secret",
        tools=tools,
        tool_choice="auto",
        return_response=True,
    )

    assert response["tool_calls"][0]["id"] == "call-1"
    assert calls[0][1]["json"]["tools"] == tools
    assert calls[0][1]["json"]["tool_choice"] == "auto"


def test_gemini_connection_test_uses_configured_model_and_redacts_key(monkeypatch):
    calls = []

    def mock_post(url, **kwargs):
        calls.append((url, kwargs))
        return MockResponse()

    monkeypatch.setattr(llm.requests, "post", mock_post)
    llm.test_openai_compatible_connection(
        model="gemini-4-hydrogen",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="synthetic-secret",
    )

    assert calls == [(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        {
            "headers": {"Authorization": "Bearer synthetic-secret"},
            "json": {
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "temperature": 0.0,
            },
            "timeout": 30,
        },
    )]


def test_gemini_connection_error_reports_provider_detail_without_key(monkeypatch):
    secret = "synthetic-secret"

    class ErrorResponse:
        status_code = 401
        headers = {}
        text = f"Invalid credential {secret}"

        def raise_for_status(self):
            raise llm.requests.HTTPError(
                f"401 response containing {secret}", response=self
            )

    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: ErrorResponse())

    with pytest.raises(RuntimeError) as error:
        llm.test_openai_compatible_connection(
            model="gemini-4-hydrogen",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=secret,
        )

    assert "HTTP 401" in str(error.value)
    assert "Invalid credential [REDACTED]" in str(error.value)
    assert secret not in str(error.value)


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
