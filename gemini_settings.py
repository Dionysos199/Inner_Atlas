"""Persistence helpers for Gemini's OpenAI-compatible settings."""
import json
import os
import re
from pathlib import Path
import tomllib

import config


DEFAULT_GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
GEMINI_MODELS = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_SECRETS_PATH = config.ROOT / ".streamlit" / "secrets.toml"
GEMINI_SETTINGS_PATH = config.ROOT / ".streamlit" / "gemini.toml"


def load_gemini_settings(path=None):
    settings_path = Path(path) if path is not None else GEMINI_SETTINGS_PATH
    try:
        settings = tomllib.loads(settings_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "base_url": DEFAULT_GEMINI_BASE_URL,
            "model_id": DEFAULT_GEMINI_MODEL,
        }
    except tomllib.TOMLDecodeError as exc:
        raise ValueError("The local Gemini settings file is not valid TOML.") from exc

    if "gemini" not in settings:
        raise ValueError("The local Gemini settings file has no [gemini] section.")
    section = settings["gemini"]
    if not isinstance(section, dict):
        raise ValueError("The [gemini] settings section must be a table.")
    base_url = section.get("base_url", DEFAULT_GEMINI_BASE_URL)
    model_id = section.get("model_id", DEFAULT_GEMINI_MODEL)
    if not isinstance(base_url, str) or not isinstance(model_id, str):
        raise ValueError("Gemini Base URL and model ID settings must be strings.")
    if not base_url.strip() or not model_id.strip():
        raise ValueError("Gemini Base URL and model ID settings cannot be empty.")
    return {"base_url": base_url, "model_id": model_id}


def save_gemini_settings(base_url, model_id, path=None):
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Enter a Gemini Base URL.")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Enter a Gemini model ID.")

    settings_path = Path(path) if path is not None else GEMINI_SETTINGS_PATH
    contents = (
        "[gemini]\n"
        f"base_url = {json.dumps(base_url.strip())}\n"
        f"model_id = {json.dumps(model_id.strip())}\n"
    )
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = settings_path.with_name(settings_path.name + ".tmp")
    temporary_path.write_text(contents, encoding="utf-8")
    temporary_path.replace(settings_path)


def _read_local_api_key(path):
    if not path.is_file():
        return None

    section = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            continue
        if section == "gemini":
            match = re.match(r"api_key\s*=\s*(.*?)\s*(?:#.*)?$", stripped)
            if match:
                try:
                    value = json.loads(match.group(1))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "The local Gemini API key setting is not a valid string."
                    ) from exc
                if not isinstance(value, str):
                    raise ValueError("The local Gemini API key must be a string.")
                return value
    return None


def _secret_value(secrets, key):
    if secrets is None:
        return None
    try:
        value = secrets.get(key)
    except FileNotFoundError:
        return None
    if value is not None and not isinstance(value, str):
        raise TypeError(f"Streamlit secret {key!r} must be a string.")
    return value


def get_gemini_api_key(secrets=None, environ=None, path=None):
    """Load the project key first, then Streamlit secrets and the environment."""
    secrets_path = Path(path) if path is not None else GEMINI_SECRETS_PATH
    local_key = _read_local_api_key(secrets_path)
    if local_key:
        return local_key

    try:
        section = secrets.get("gemini") if secrets is not None else None
    except FileNotFoundError:
        section = None
    if section is not None:
        if not hasattr(section, "get"):
            raise TypeError("The Streamlit 'gemini' secret must be a table.")
        section_key = _secret_value(section, "api_key")
        if section_key:
            return section_key

    for key in ("GEMINI_API_KEY", "gemini_api_key"):
        value = _secret_value(secrets, key)
        if value:
            return value

    environment = os.environ if environ is None else environ
    return environment.get("GEMINI_API_KEY", "")


def save_gemini_api_key(api_key, path=None):
    """Create or replace only the [gemini].api_key value in a local secrets file."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("Enter a non-empty Gemini API key.")
    if "\n" in api_key or "\r" in api_key:
        raise ValueError("Gemini API keys must be entered on one line.")

    secrets_path = Path(path) if path is not None else GEMINI_SECRETS_PATH
    contents = secrets_path.read_text(encoding="utf-8") if secrets_path.exists() else ""
    lines = contents.splitlines()
    table_pattern = re.compile(r"^\s*\[gemini\]\s*(?:#.*)?$")
    table_starts = [
        index for index, line in enumerate(lines) if table_pattern.match(line)
    ]

    if len(table_starts) > 1:
        raise ValueError("The local secrets file has multiple [gemini] tables.")
    encoded_key = f"api_key = {json.dumps(api_key.strip())}"
    if table_starts:
        table_start = table_starts[0]
        table_end = next(
            (
                index
                for index in range(table_start + 1, len(lines))
                if re.match(r"^\s*\[", lines[index])
            ),
            len(lines),
        )
        key_lines = [
            index
            for index in range(table_start + 1, table_end)
            if re.match(r"^\s*api_key\s*=", lines[index])
        ]
        if len(key_lines) > 1:
            raise ValueError("The local [gemini] table has multiple api_key values.")
        if key_lines:
            lines[key_lines[0]] = encoded_key
        else:
            lines.insert(table_start + 1, encoded_key)
    else:
        if any(
            re.match(r"^\s*(?:\[+\s*gemini\.|gemini(?:\.[\w-]+)?\s*=)", line)
            for line in lines
        ):
            raise ValueError(
                "The local secrets file defines Gemini in another format; "
                "update its [gemini].api_key value manually."
            )
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(["[gemini]", encoded_key])

    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = secrets_path.with_name(secrets_path.name + ".tmp")
    temporary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary_path.replace(secrets_path)
