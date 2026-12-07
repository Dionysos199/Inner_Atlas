import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
import conversation_store
import gemini_settings
import journal_store
import llm
import retrieve
import timeline_cache


def _configure_app_paths(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sample_entries.csv").write_text(
        "date,text\n2026-01-01,Synthetic sample entry\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "OUT", tmp_path / "output")
    monkeypatch.setattr(config, "DATA", data_dir)
    monkeypatch.setattr(
        gemini_settings,
        "GEMINI_SETTINGS_PATH",
        tmp_path / ".streamlit" / "gemini.toml",
    )


def _select_gemini_provider(app):
    provider = next(
        widget for widget in app.selectbox if widget.label == "LLM provider"
    )
    provider.select("Google Gemini API").run()


def test_app_seeds_sample_journal_once_and_restores_it_on_rerun(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert app.session_state["entries"]["text"].tolist() == [
        "Synthetic sample entry"
    ]
    assert app.session_state["entries_source"] == "Sample data"
    store = journal_store.JournalStore()
    assert len(store.list_journals()) == 1

    app.run()

    assert not app.exception
    assert len(store.list_journals()) == 1
    assert len(store.load_entries(store.list_journals()[0]["journal_id"])) == 1


def test_selecting_another_journal_loads_its_entries_and_clears_derived_state(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    store.append_entry(first["journal_id"], "2026-01-01", "First entry")
    store.append_entry(second["journal_id"], "2026-02-01", "Second entry")
    conversation = conversation_store.create_conversation(first["journal_id"])

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert app.session_state["entries"]["text"].tolist() == ["First entry"]
    app.session_state["timeline_df"] = pd.DataFrame([{"derived": True}])
    app.session_state["retriever"] = "cached retriever"
    app.session_state["journal_chat"] = "cached chat"
    app.session_state["active_archive_id"] = "old-archive"
    selector = next(
        widget for widget in app.selectbox if widget.label == "Select journal"
    )
    assert len(selector.options) == 2

    selector.select(second["journal_id"]).run()

    assert not app.exception
    assert app.session_state["active_journal_id"] == second["journal_id"]
    assert app.session_state["entries"]["text"].tolist() == ["Second entry"]
    assert app.session_state["timeline_df"] is None
    assert app.session_state["retriever"] is None
    assert app.session_state["journal_chat"] is None
    assert "active_archive_id" not in app.session_state
    assert "active_conversation_id" not in app.session_state
    assert conversation_store.list_conversations(
        journal_id=first["journal_id"]
    )[0]["id"] == conversation["id"]
    assert conversation_store.list_conversations(
        journal_id=second["journal_id"]
    ) == []
    assert store.get_setting("active_journal_id") == second["journal_id"]

    restarted_app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not restarted_app.exception
    assert restarted_app.session_state["active_journal_id"] == second["journal_id"]
    assert restarted_app.session_state["entries"]["text"].tolist() == ["Second entry"]


def test_gemini_settings_persist_custom_model_and_base_url_across_restart(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gemini_settings,
        "GEMINI_SECRETS_PATH",
        tmp_path / ".streamlit" / "secrets.toml",
    )
    store = journal_store.JournalStore()

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _select_gemini_provider(app)
    app.text_input(key="gemini_base_url_input").set_value(
        "https://gemini.example.test/v1beta/openai/"
    ).run()
    model_selector = next(
        widget for widget in app.selectbox if widget.label == "Gemini model"
    )
    model_selector.select("Custom").run()
    app.text_input(key="gemini_custom_model_id").set_value(
        "custom-gemini-model"
    ).run()
    app.button(key="save_gemini_settings").click().run()

    assert not app.exception
    assert gemini_settings.load_gemini_settings() == {
        "base_url": "https://gemini.example.test/v1beta/openai/",
        "model_id": "custom-gemini-model",
    }
    assert store.get_setting("gemini_base_url") is None
    assert store.get_setting("gemini_model_id") is None
    assert gemini_settings.GEMINI_SETTINGS_PATH.is_file()

    restarted_app = AppTest.from_file(str(ROOT / "app.py")).run()
    _select_gemini_provider(restarted_app)

    restarted_model = next(
        widget for widget in restarted_app.selectbox
        if widget.label == "Gemini model"
    )
    assert restarted_model.value == "Custom"
    assert restarted_app.text_input(key="gemini_custom_model_id").value == (
        "custom-gemini-model"
    )
    assert restarted_app.text_input(key="gemini_base_url_input").value == (
        "https://gemini.example.test/v1beta/openai/"
    )
    assert not restarted_app.exception


def test_gemini_api_key_can_be_saved_and_replaced_without_sqlite_storage(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    secrets_path = tmp_path / ".streamlit" / "secrets.toml"
    monkeypatch.setattr(gemini_settings, "GEMINI_SECRETS_PATH", secrets_path)
    store = journal_store.JournalStore()

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _select_gemini_provider(app)
    app.text_input(key="gemini_api_key_replacement").set_value(
        "first-synthetic-secret"
    ).run()
    app.button(key="save_gemini_settings").click().run()

    assert not app.exception
    assert app.session_state["gemini_api_key_replacement"] == ""
    assert gemini_settings.get_gemini_api_key(secrets={}, environ={}) == (
        "first-synthetic-secret"
    )
    assert store.get_setting("gemini_api_key") is None
    restarted_app = AppTest.from_file(str(ROOT / "app.py")).run()
    _select_gemini_provider(restarted_app)
    assert "A Gemini API key is configured." in [
        element.value for element in restarted_app.caption
    ]

    restarted_app.text_input(key="gemini_api_key_replacement").set_value(
        "replacement-synthetic-secret"
    ).run()
    restarted_app.button(key="save_gemini_settings").click().run()
    assert gemini_settings.get_gemini_api_key(secrets={}, environ={}) == (
        "replacement-synthetic-secret"
    )
    assert "first-synthetic-secret" not in secrets_path.read_text(encoding="utf-8")
    assert store.get_setting("gemini_api_key") is None


def test_gemini_test_connection_uses_current_config_and_sanitizes_errors(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gemini_settings,
        "GEMINI_SECRETS_PATH",
        tmp_path / ".streamlit" / "secrets.toml",
    )
    monkeypatch.setattr(
        gemini_settings,
        "get_gemini_api_key",
        lambda secrets=None: "synthetic-connection-secret",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-connection-secret")
    calls = []

    def mock_connection(**kwargs):
        calls.append(kwargs)
        raise RuntimeError(f"Provider rejected key {kwargs['api_key']}")

    monkeypatch.setattr(llm, "test_openai_compatible_connection", mock_connection)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _select_gemini_provider(app)
    privacy_checkbox = next(
        widget for widget in app.checkbox
        if widget.label.startswith("I understand and accept")
    )
    privacy_checkbox.check().run()
    app.button(key="test_gemini_connection").click().run()

    assert not app.exception
    assert calls == [{
        "model": gemini_settings.DEFAULT_GEMINI_MODEL,
        "base_url": gemini_settings.DEFAULT_GEMINI_BASE_URL,
        "api_key": "synthetic-connection-secret",
    }]
    error_message = next(
        element.value for element in app.error
        if "Gemini connection failed" in element.value
    )
    assert "Provider rejected key [REDACTED]" in error_message
    assert "synthetic-connection-secret" not in error_message


def test_new_app_conversation_is_bound_to_the_selected_journal(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    app.button(key="new_conversation").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    assert conversation_store.get_conversation(conversation_id)["journal_id"] == first[
        "journal_id"
    ]

    selector = next(
        widget for widget in app.selectbox if widget.label == "Select journal"
    )
    selector.select(second["journal_id"]).run()

    assert not app.exception
    assert "active_conversation_id" not in app.session_state
    assert conversation_store.list_conversations(
        journal_id=first["journal_id"]
    )[0]["id"] == conversation_id
    assert conversation_store.list_conversations(
        journal_id=second["journal_id"]
    ) == []


def test_archive_deletion_requires_dialog_confirmation(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    snapshot_id = "archive-to-delete"
    deleted = []
    monkeypatch.setattr(
        timeline_cache,
        "list_snapshots",
        lambda journal_id=None: [{
            "snapshot_id": snapshot_id,
            "model_id": "test-model",
            "prompt_version": "v1",
            "completed_entries": 1,
            "expected_entries": 1,
            "snapshot_date": pd.Timestamp("2026-01-01").date(),
            "event_count": 1,
            "unassigned": False,
            "csv_path": str(tmp_path / "archive.csv"),
            "status": "complete",
        }],
    )
    monkeypatch.setattr(
        timeline_cache,
        "delete_snapshot",
        lambda selected_id: deleted.append(selected_id),
    )

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key=f"open_archive_delete_{snapshot_id}").click().run()
    assert not app.exception
    app.button(key=f"cancel_archive_delete_{snapshot_id}").click().run()
    assert not app.exception
    assert deleted == []

    app.button(key=f"open_archive_delete_{snapshot_id}").click().run()
    app.button(key=f"confirm_archive_delete_{snapshot_id}").click().run()

    assert not app.exception
    assert deleted == [snapshot_id]


def test_conversation_deletion_requires_dialog_confirmation(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key="new_conversation").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    app.button(
        key=f"open_conversation_delete_{conversation_id}"
    ).click().run()
    assert not app.exception
    app.button(
        key=f"cancel_conversation_delete_{conversation_id}"
    ).click().run()
    assert conversation_store.get_conversation(conversation_id) is not None

    app.button(
        key=f"open_conversation_delete_{conversation_id}"
    ).click().run()
    app.button(
        key=f"confirm_conversation_delete_{conversation_id}"
    ).click().run()

    assert not app.exception
    assert conversation_id not in [
        item["id"] for item in conversation_store.list_conversations()
    ]


def test_chat_input_is_only_shown_on_the_conversation_tab(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(retrieve, "index_status", lambda *args, **kwargs: "ready")

    class ReadyRetriever:
        def __init__(self, docs, cache_dir=None, journal_id=None):
            self.emb = SimpleNamespace(
                cache_path=retrieve.index_cache_path(
                    docs,
                    journal_id=journal_id,
                    cache_dir=cache_dir,
                )
            )

        def search(self, query, method, k):
            return []

    monkeypatch.setattr(retrieve, "Retriever", ReadyRetriever)

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key="new_conversation").click().run()

    assert not app.exception
    assert len(app.chat_input) == 1
    assert "Index status: ready" in [item.value for item in app.success]
    assert all(button.key != "build_search_index" for button in app.button)
    app.session_state["main_tabs"] = "Timeline"
    app.run()

    assert not app.exception
    assert len(app.chat_input) == 0
