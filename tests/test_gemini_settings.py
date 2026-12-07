import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemini_settings


def test_gemini_api_key_persists_and_can_be_replaced(tmp_path):
    secrets_path = tmp_path / ".streamlit" / "secrets.toml"

    gemini_settings.save_gemini_api_key("first-secret", path=secrets_path)
    assert gemini_settings.get_gemini_api_key(
        path=secrets_path, secrets={}, environ={}
    ) == "first-secret"

    gemini_settings.save_gemini_api_key("replacement-secret", path=secrets_path)
    assert gemini_settings.get_gemini_api_key(
        path=secrets_path, secrets={}, environ={}
    ) == "replacement-secret"
    assert "first-secret" not in secrets_path.read_text(encoding="utf-8")


def test_gemini_settings_persist_base_url_and_custom_model(tmp_path):
    settings_path = tmp_path / ".streamlit" / "gemini.toml"
    base_url = "https://gemini.example.test/v1beta/openai/"
    model_id = 'custom "gemini" model'

    gemini_settings.save_gemini_settings(
        base_url, model_id, path=settings_path
    )

    assert gemini_settings.load_gemini_settings(path=settings_path) == {
        "base_url": base_url,
        "model_id": model_id,
    }


def test_missing_gemini_settings_use_defaults(tmp_path):
    assert gemini_settings.load_gemini_settings(
        path=tmp_path / "missing.toml"
    ) == {
        "base_url": gemini_settings.DEFAULT_GEMINI_BASE_URL,
        "model_id": gemini_settings.DEFAULT_GEMINI_MODEL,
    }


def test_invalid_gemini_settings_are_reported(tmp_path):
    settings_path = tmp_path / "gemini.toml"
    settings_path.write_text("[gemini\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid TOML"):
        gemini_settings.load_gemini_settings(path=settings_path)


def test_gemini_key_loading_prefers_local_then_streamlit_then_environment(tmp_path):
    secrets_path = tmp_path / "secrets.toml"
    streamlit_secrets = {"gemini": {"api_key": "streamlit-secret"}}

    assert gemini_settings.get_gemini_api_key(
        path=secrets_path,
        secrets=streamlit_secrets,
        environ={"GEMINI_API_KEY": "environment-secret"},
    ) == "streamlit-secret"

    gemini_settings.save_gemini_api_key("local-secret", path=secrets_path)
    assert gemini_settings.get_gemini_api_key(
        path=secrets_path,
        secrets=streamlit_secrets,
        environ={"GEMINI_API_KEY": "environment-secret"},
    ) == "local-secret"

    assert gemini_settings.get_gemini_api_key(
        path=tmp_path / "missing.toml",
        secrets={},
        environ={"GEMINI_API_KEY": "environment-secret"},
    ) == "environment-secret"


def test_saving_gemini_key_preserves_other_local_secrets(tmp_path):
    secrets_path = tmp_path / "secrets.toml"
    secrets_path.write_text(
        '[other]\nvalue = "keep"\n\n[gemini]\napi_key = "old-secret"\n',
        encoding="utf-8",
    )

    gemini_settings.save_gemini_api_key("new-secret", path=secrets_path)

    assert '[other]\nvalue = "keep"' in secrets_path.read_text(encoding="utf-8")
    assert gemini_settings.get_gemini_api_key(
        path=secrets_path, secrets={}, environ={}
    ) == "new-secret"


@pytest.mark.parametrize("api_key", ["", "  ", "key\nwith-newline"])
def test_save_gemini_api_key_rejects_empty_or_multiline_values(tmp_path, api_key):
    with pytest.raises(ValueError):
        gemini_settings.save_gemini_api_key(
            api_key, path=tmp_path / "secrets.toml"
        )

