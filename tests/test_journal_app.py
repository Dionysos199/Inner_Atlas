from concurrent.futures import Future
from datetime import date
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
import chat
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
    app.radio(key="main_navigation").set_value("Settings").run()
    provider = next(
        widget for widget in app.selectbox if widget.label == "LLM provider"
    )
    provider.select("Google Gemini API").run()


def _navigate_to(app, section):
    app.radio(key="main_navigation").set_value(section).run()


def test_app_seeds_sample_journal_once_and_restores_it_on_rerun(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    navigation = app.radio(key="main_navigation")
    assert navigation.value == "Search & Chat / Conversations"
    assert navigation.options == [
        "Search & Chat / Conversations",
        "Timeline",
        "Appointment Brief",
        "Journal",
        "Settings",
    ]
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
    _navigate_to(app, "Journal")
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
    _navigate_to(app, "Search & Chat / Conversations")
    _navigate_to(app, "Settings")
    assert next(
        widget for widget in app.selectbox if widget.label == "LLM provider"
    ).value == "Google Gemini API"
    assert app.text_input(key="gemini_base_url_input").value == (
        "https://gemini.example.test/v1beta/openai/"
    )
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

    _navigate_to(app, "Journal")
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
    _navigate_to(app, "Timeline")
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


def test_chat_input_is_only_shown_in_the_selected_conversation_section(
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
    _navigate_to(app, "Journal")
    assert "Index status: ready" in [item.value for item in app.success]
    assert all(button.key != "build_search_index" for button in app.button)
    _navigate_to(app, "Search & Chat / Conversations")
    assert len(app.chat_input) == 1
    _navigate_to(app, "Timeline")

    assert not app.exception
    assert len(app.chat_input) == 0
    assert "Extraction archives" in [item.value for item in app.subheader]


def _chat_enabled_app(tmp_path, monkeypatch, index_status=None):
    _configure_app_paths(tmp_path, monkeypatch)
    if index_status is None:
        index_status = lambda *args, **kwargs: "ready"
    monkeypatch.setattr(retrieve, "index_status", index_status)
    retriever_calls = []

    class ReadyRetriever:
        def __init__(self, docs, cache_dir=None, journal_id=None):
            retriever_calls.append(docs)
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
    monkeypatch.setattr(
        chat.JournalChat,
        "ask",
        lambda self, question: ("Synthetic answer", []),
    )
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key="new_conversation").click().run()
    assert not app.exception
    return app, retriever_calls


def _conversation_messages(conversation_id):
    return conversation_store.get_conversation(conversation_id)["messages"]


def test_chat_response_is_preserved_when_classification_fails(
    tmp_path, monkeypatch
):
    future = Future()
    submitted = []
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: submitted.append(text) or future,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    original_text = "I had a severe headache this morning."
    app.chat_input[0].set_value(original_text).run()
    conversation_id = app.session_state["active_conversation_id"]
    messages = _conversation_messages(conversation_id)
    assert [message["content"] for message in messages] == [
        original_text,
        "Synthetic answer",
    ]
    assert submitted == [original_text]
    assert app.session_state["pending_journal_entry"]["status"] == "classifying"

    future.set_exception(RuntimeError("synthetic classifier failure"))
    app.run()

    assert not app.exception
    assert "pending_journal_entry" not in app.session_state
    assert [message["content"] for message in _conversation_messages(conversation_id)] == [
        original_text,
        "Synthetic answer",
    ]
    assert any(
        "Your chat response is unaffected" in element.value
        for element in app.info
    )


def test_ordinary_chat_does_not_schedule_journal_classification(
    tmp_path, monkeypatch
):
    def unexpected_classifier(*args, **kwargs):
        raise AssertionError("ordinary messages must not be classified")

    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        unexpected_classifier,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    question = "Can headaches be caused by stress?"
    app.chat_input[0].set_value(question).run()

    conversation_id = app.session_state["active_conversation_id"]
    assert [message["content"] for message in _conversation_messages(conversation_id)] == [
        question,
        "Synthetic answer",
    ]
    assert "pending_journal_entry" not in app.session_state


def test_pending_proposal_is_not_overwritten_and_new_message_is_kept(
    tmp_path, monkeypatch
):
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": "this morning",
    })
    submitted = []
    prefilter_calls = []
    monkeypatch.setattr(
        chat,
        "might_be_personal_health_experience",
        lambda text: prefilter_calls.append(text) or True,
    )
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: submitted.append(text) or future,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    first_text = "I had a severe headache this morning."
    app.chat_input[0].set_value(first_text).run()
    pending = app.session_state["pending_journal_entry"]
    assert pending["status"] == "proposal"
    original_token = pending["token"]
    date_key = f"journal_entry_date_{original_token}"
    edited_date = date(2026, 12, 1)
    app.date_input(key=date_key).set_value(edited_date).run()
    _navigate_to(app, "Timeline")
    assert app.session_state["pending_journal_entry"]["token"] == original_token
    _navigate_to(app, "Search & Chat / Conversations")
    assert app.date_input(key=date_key).value == edited_date

    second_text = "I've been sleeping badly this week."
    app.chat_input[0].set_value(second_text).run()

    conversation_id = app.session_state["active_conversation_id"]
    messages = _conversation_messages(conversation_id)
    assert [message["content"] for message in messages] == [
        first_text,
        "Synthetic answer",
        second_text,
        "Synthetic answer",
    ]
    assert submitted == [first_text]
    assert prefilter_calls == [first_text]
    assert app.session_state["pending_journal_entry"]["token"] == original_token
    assert any(
        "detection was skipped" in element.value
        for element in app.info
    )


def test_journal_entry_save_automatically_rebuilds_index_and_preserves_chat(
    tmp_path, monkeypatch
):
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": "this morning",
    })
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: future,
    )
    timeline_calls = []
    monkeypatch.setattr(
        timeline_cache,
        "extract_or_load",
        lambda *args, **kwargs: timeline_calls.append(args),
    )

    def index_status(docs, *args, **kwargs):
        return "ready" if len(docs) == 1 else "outdated"

    app, retriever_calls = _chat_enabled_app(
        tmp_path,
        monkeypatch,
        index_status=index_status,
    )
    original_text = "I had a severe headache this morning."
    app.chat_input[0].set_value(original_text).run()
    pending = app.session_state["pending_journal_entry"]
    assert pending["status"] == "proposal"
    journal_id = pending["journal_id"]
    conversation_id = pending["conversation_id"]
    store = journal_store.JournalStore()
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]

    corrected_date = date(2026, 12, 6)
    date_key = f"journal_entry_date_{pending['token']}"
    app.date_input(key=date_key).set_value(corrected_date).run()
    app.button(key=f"save_journal_entry_{pending['token']}").click().run()

    assert not app.exception
    entries = store.load_entries(journal_id)
    saved = entries[entries["text"] == original_text].iloc[0]
    assert saved["date"] == corrected_date
    assert [message["content"] for message in _conversation_messages(conversation_id)] == [
        original_text,
        "Synthetic answer",
    ]
    assert app.session_state["active_conversation_id"] == conversation_id
    assert app.session_state["retriever"] is not None
    assert app.session_state["journal_chat"] is not None
    assert len(retriever_calls) == 2
    assert len(app.chat_input) == 1
    assert timeline_calls == []
    assert any("Search index refreshed" in element.value for element in app.success)


def test_failed_automatic_index_refresh_keeps_save_and_allows_retry(
    tmp_path, monkeypatch
):
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": None,
    })
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: future,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)
    build_attempts = []

    class RetryRetriever:
        def __init__(self, docs, cache_dir=None, journal_id=None):
            build_attempts.append(docs)
            if len(build_attempts) == 1:
                raise RuntimeError("synthetic embedding failure")
            self.emb = SimpleNamespace(
                cache_path=retrieve.index_cache_path(
                    docs,
                    journal_id=journal_id,
                    cache_dir=cache_dir,
                )
            )

        def search(self, query, method, k):
            return []

    monkeypatch.setattr(retrieve, "Retriever", RetryRetriever)
    original_text = "I had a headache yesterday."
    app.chat_input[0].set_value(original_text).run()
    pending = app.session_state["pending_journal_entry"]
    journal_id = pending["journal_id"]
    conversation_id = pending["conversation_id"]
    app.button(key=f"save_journal_entry_{pending['token']}").click().run()

    assert not app.exception
    assert journal_store.JournalStore().load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry",
        original_text,
    ]
    assert app.session_state["active_conversation_id"] == conversation_id
    assert app.session_state["retriever"] is None
    assert app.session_state["journal_chat"] is None
    assert len(app.chat_input) == 0
    assert any(
        "entry was saved, but the search index could not be refreshed"
        in element.value.lower()
        for element in app.warning
    )

    app.button(key=f"retry_search_index_{journal_id}").click().run()

    assert not app.exception
    assert len(build_attempts) == 2
    assert app.session_state["active_conversation_id"] == conversation_id
    assert app.session_state["retriever"] is not None
    assert app.session_state["journal_chat"] is not None
    assert len(app.chat_input) == 1
    assert [message["content"] for message in _conversation_messages(conversation_id)] == [
        original_text,
        "Synthetic answer",
    ]


def test_cancelled_journal_entry_is_not_saved(tmp_path, monkeypatch):
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": None,
    })
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: future,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    app.chat_input[0].set_value("I have been feeling nauseous.").run()
    pending = app.session_state["pending_journal_entry"]
    journal_id = pending["journal_id"]

    app.button(key=f"cancel_journal_entry_{pending['token']}").click().run()

    assert not app.exception
    assert "pending_journal_entry" not in app.session_state
    assert journal_store.JournalStore().load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]


def test_context_change_blocks_pending_journal_entry_save(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    store.create_journal("First journal")
    second_journal = store.create_journal("Second journal")
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": None,
    })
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
    monkeypatch.setattr(
        chat.JournalChat,
        "ask",
        lambda self, question: ("Synthetic answer", []),
    )
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: future,
    )
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key="new_conversation").click().run()
    app.chat_input[0].set_value("I had a headache.").run()
    pending = app.session_state["pending_journal_entry"]
    assert pending["status"] == "proposal"
    assert store.load_entries(second_journal["journal_id"]).empty

    _navigate_to(app, "Journal")
    selector = next(
        widget for widget in app.selectbox if widget.label == "Select journal"
    )
    selector.select(second_journal["journal_id"]).run()
    _navigate_to(app, "Search & Chat / Conversations")

    assert not app.exception
    assert store.load_entries(second_journal["journal_id"]).empty
    assert app.button(key=f"save_journal_entry_{pending['token']}").disabled
    assert any(
        "cannot be saved" in element.value
        for element in app.warning
    )


def test_conversation_change_blocks_pending_journal_entry_save(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": None,
    })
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
    monkeypatch.setattr(
        chat.JournalChat,
        "ask",
        lambda self, question: ("Synthetic answer", []),
    )
    monkeypatch.setattr(chat, "might_be_personal_health_experience", lambda text: True)
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn: future,
    )
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.button(key="new_conversation").click().run()
    app.chat_input[0].set_value("I had a headache.").run()
    pending = app.session_state["pending_journal_entry"]
    first_conversation_id = pending["conversation_id"]
    journal_id = pending["journal_id"]

    app.button(key="new_conversation").click().run()

    assert not app.exception
    assert app.session_state["active_conversation_id"] != first_conversation_id
    assert journal_store.JournalStore().load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]
    assert app.button(key=f"save_journal_entry_{pending['token']}").disabled
    assert any("conversation changed" in element.value for element in app.warning)
