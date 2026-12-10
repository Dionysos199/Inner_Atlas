"""Clients for local Ollama, OpenAI-compatible APIs, and Anthropic Claude."""
from functools import partial
import json
from urllib.parse import urlparse

import requests
from config import OLLAMA_URL, LLM_MODEL


def chat(
    messages,
    schema=None,
    model=None,
    tools=None,
    tool_choice=None,
    return_response=False,
    temperature=0.0,
    timeout=600,
):
    """messages: [{"role": "system"|"user"|"assistant", "content": str}].
    schema: optional JSON schema; Ollama then forces valid JSON in that shape."""
    payload = {
        "model": model or LLM_MODEL,
        "messages": _ollama_messages(messages),
        "stream": False,
        "options": {"temperature": temperature},
    }
    if schema:
        payload["format"] = schema
    if tools is not None:
        payload["tools"] = tools
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    message = r.json()["message"]
    if return_response:
        return message
    return message["content"]


def _ollama_messages(messages):
    """Translate canonical tool-message history to Ollama's native wire format."""
    tool_names_by_id = {
        call.get("id"): call.get("function", {}).get("name")
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
        if isinstance(call, dict)
    }
    converted = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            ollama_calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                arguments = function.get("arguments", "{}")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                ollama_calls.append(
                    {
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": arguments,
                        },
                    }
                )
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": ollama_calls,
                }
            )
        elif message.get("role") == "tool":
            tool_name = message.get("name") or tool_names_by_id.get(
                message.get("tool_call_id")
            )
            if not isinstance(tool_name, str) or not tool_name:
                raise ValueError("Ollama tool results require a tool name.")
            converted.append(
                {
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": message["content"],
                }
            )
        else:
            converted.append(
                {
                    "role": message["role"],
                    "content": message.get("content") or "",
                }
            )
    return converted


def openai_compatible_chat(
    messages,
    model,
    base_url,
    api_key="",
    schema=None,
    tools=None,
    tool_choice=None,
    return_response=False,
    temperature=0.0,
    timeout=600,
):
    """Call an external OpenAI-compatible chat-completions API over HTTPS."""
    parsed_url = urlparse(base_url)
    if (
        parsed_url.scheme != "https"
        or not parsed_url.netloc
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(
            "The external API base URL must be an HTTPS URL without embedded credentials, "
            "query parameters, or a fragment."
        )
    if not model.strip():
        raise ValueError("An external model name is required.")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if schema:
        payload["response_format"] = {"type": "json_object"}
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    try:
        response_data = response.json()
        message = response_data["choices"][0]["message"]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            "The external API response did not contain a chat completion."
        ) from exc
    if return_response:
        return message
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("The external API response did not contain text content.")
    return content


def test_openai_compatible_connection(model, base_url, api_key, timeout=30):
    """Make a minimal test request and sanitize provider errors before surfacing them."""
    messages = [{"role": "user", "content": "Reply with OK."}]
    try:
        response_text = openai_compatible_chat(
            messages,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=0.0,
            timeout=timeout,
        )
    except requests.HTTPError as exc:
        response = exc.response
        status_code = response.status_code if response is not None else None
        detail = getattr(response, "text", "").strip() if response is not None else ""
        message = (
            f"HTTP {status_code}: {detail}"
            if status_code is not None and detail
            else str(exc)
        )
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        raise RuntimeError(message) from None
    except Exception as exc:
        message = str(exc)
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        raise RuntimeError(message) from None

    if not response_text.strip():
        raise RuntimeError("The provider returned an empty chat response.")


def anthropic_chat(messages, model, api_key, schema=None, temperature=0.0, timeout=600):
    """Call Anthropic's Messages API, converting system messages to its system field."""
    if not model.strip():
        raise ValueError("A Claude model name is required.")
    if not api_key.strip():
        raise ValueError("An Anthropic API key is required.")

    system_messages = [message["content"] for message in messages if message["role"] == "system"]
    conversation = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message["role"] in ("user", "assistant")
    ]
    if not conversation:
        raise ValueError("The Claude request must include at least one user or assistant message.")
    if schema:
        system_messages.append(
            "Return a JSON response matching this schema:\n" + json.dumps(schema)
        )

    payload = {
        "model": model,
        "max_tokens": 4096,
        "messages": conversation,
    }
    if system_messages:
        payload["system"] = "\n\n".join(system_messages)

    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    try:
        content = response.json()["content"]
        text_blocks = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
    except (KeyError, TypeError) as exc:
        raise ValueError("The Claude API response did not contain message content.") from exc
    if not text_blocks:
        raise ValueError("The Claude API response did not contain a text response.")
    return "".join(text_blocks)


def create_chat_fn(provider, model, base_url=None, api_key=""):
    """Create a chat callable for the selected provider and model."""
    if provider == "ollama":
        chat_fn = partial(chat, model=model)
        chat_fn.supports_native_tools = True
        return chat_fn
    if provider in {"openai-compatible", "gemini-openai-compatible"}:
        chat_fn = partial(
            openai_compatible_chat,
            model=model,
            base_url=base_url or "",
            api_key=api_key,
        )
        chat_fn.supports_native_tools = provider == "gemini-openai-compatible"
        return chat_fn
    if provider == "anthropic":
        chat_fn = partial(anthropic_chat, model=model, api_key=api_key)
        chat_fn.supports_native_tools = False
        return chat_fn
    raise ValueError(f"Unsupported LLM provider: {provider}")


def check_ollama():
    """Returns the list of installed model names, or raises if Ollama is down."""
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]
