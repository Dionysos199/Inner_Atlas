from concurrent.futures import Future
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
import chat
import conversation_store
import evidence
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


class _UploadedCsv(BytesIO):
    def __init__(self, filename, content):
        super().__init__(content)
        self.name = filename


def _mock_file_uploads(monkeypatch):
    uploads = {}
    monkeypatch.setattr(
        streamlit,
        "file_uploader",
        lambda label, **kwargs: uploads.get(kwargs.get("key")),
    )
    return uploads


def test_app_seeds_sample_journal_once_and_restores_it_on_rerun(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    navigation = app.radio(key="main_navigation")
    assert navigation.value == "Search & Chat / Conversations"
    assert navigation.options == [
        "Search & Chat / Conversations",
        "Timeline",
        "Journal",
        "Settings",
    ]
    assert "Appointment Brief" not in navigation.options
    assert app.session_state["entries"]["text"].tolist() == [
        "Synthetic sample entry"
    ]
    assert app.session_state["entries_source"] == "Sample data"
    store = journal_store.JournalStore()
    assert len(store.list_journals()) == 1

    legacy_app = AppTest.from_file(str(ROOT / "app.py"))
    legacy_app.session_state["main_navigation"] = "Appointment Brief"
    legacy_app.run()

    assert not legacy_app.exception
    assert legacy_app.radio(key="main_navigation").value == "Timeline"
    assert len(store.list_journals()) == 1
    assert len(store.load_entries(store.list_journals()[0]["journal_id"])) == 1


def test_appointment_brief_uses_timeline_filters_citations_and_persists(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    store.append_entry(first["journal_id"], "2026-01-01", "First entry")
    store.append_entry(second["journal_id"], "2026-02-01", "Second entry")
    citation_mode = {"value": "valid"}
    llm_requests = []

    def create_chat_fn(*args, **kwargs):
        def fake_chat(messages):
            event_prompt = messages[-1]["content"]
            llm_requests.append(event_prompt)
            event_id = next(
                line[1:].split("]", 1)[0]
                for line in event_prompt.splitlines()
                if line.startswith("[")
            )
            citation = (
                "Z999.1"
                if citation_mode["value"] == "unknown"
                else event_id
            )
            return (
                f"Event {event_id} should be discussed at the appointment "
                f"[{citation}]."
            )

        return fake_chat

    monkeypatch.setattr(llm, "create_chat_fn", create_chat_fn)
    app = AppTest.from_file(str(ROOT / "app.py")).run()

    first_timeline = pd.DataFrame([
        {
            "event_id": "A001.1",
            "entry_id": "first-entry-1",
            "date": "2026-01-01",
            "date_method": "entry_date",
            "event_type": "symptom",
            "name": "headache",
            "details": "mild headache",
            "severity": "mild",
            "direction": "none",
            "evidence_label": "journal entry",
            "source_quote": "I had a mild headache.",
            "quote_ok": True,
            "prompt": "v1",
        },
        {
            "event_id": "A002.1",
            "entry_id": "first-entry-2",
            "date": "2026-01-05",
            "date_method": "entry_date",
            "event_type": "symptom",
            "name": "fatigue",
            "details": "fatigue after lunch",
            "severity": "moderate",
            "direction": "worsening",
            "evidence_label": "journal entry",
            "source_quote": "I felt fatigued after lunch.",
            "quote_ok": True,
            "prompt": "v1",
        },
    ])
    second_timeline = pd.DataFrame([
        {
            "event_id": "B001.1",
            "entry_id": "second-entry-1",
            "date": "2026-02-01",
            "date_method": "entry_date",
            "event_type": "symptom",
            "name": "nausea",
            "details": "brief nausea",
            "severity": "mild",
            "direction": "none",
            "evidence_label": "journal entry",
            "source_quote": "I had brief nausea.",
            "quote_ok": True,
            "prompt": "v1",
        },
    ])
    app.selectbox(key="journal_selector").select(first["journal_id"]).run()
    app.session_state["timeline_df"] = first_timeline
    app.session_state["active_archive_id"] = "first-archive"
    app.run()
    _navigate_to(app, "Timeline")

    start_key = f"appointment_brief_start_{first['journal_id']}"
    end_key = f"appointment_brief_end_{first['journal_id']}"
    app.date_input(key=start_key).set_value(date(2026, 1, 5)).run()
    app.date_input(key=end_key).set_value(date(2026, 1, 5)).run()
    app.button(
        key=f"generate_appointment_brief_{first['journal_id']}"
    ).click().run()

    first_brief = (
        "Event A002.1 should be discussed at the appointment [A002.1]."
    )
    assert not app.exception
    assert "Appointment Brief" not in app.radio(key="main_navigation").options
    assert any(first_brief in item.value for item in app.markdown)
    assert "A002.1" in llm_requests[-1]
    assert "A001.1" not in llm_requests[-1]
    assert any(
        "Citation check: 100% of sentences cited; unknown event IDs: none."
        in item.value
        for item in app.caption
    )

    citation_mode["value"] = "unknown"
    app.button(
        key=f"generate_appointment_brief_{first['journal_id']}"
    ).click().run()
    first_invalid_brief = (
        "Event A002.1 should be discussed at the appointment [Z999.1]."
    )
    assert not app.exception
    assert any(first_invalid_brief in item.value for item in app.markdown)
    assert any("unknown event IDs: Z999.1" in item.value for item in app.caption)

    app.date_input(key=start_key).set_value(date(2026, 1, 1)).run()
    _navigate_to(app, "Journal")
    _navigate_to(app, "Timeline")
    assert app.date_input(key=start_key).value == date(2026, 1, 1)
    assert app.date_input(key=end_key).value == date(2026, 1, 5)
    assert any(
        "unknown event IDs: Z999.1" in item.value for item in app.caption
    )

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()
    assert app.session_state["timeline_df"] is None
    assert not any(first_brief in item.value for item in app.markdown)

    app.session_state["timeline_df"] = second_timeline
    app.session_state["active_archive_id"] = "second-archive"
    app.run()
    assert not app.exception
    assert not any(first_brief in item.value for item in app.markdown)
    citation_mode["value"] = "valid"
    app.button(
        key=f"generate_appointment_brief_{second['journal_id']}"
    ).click().run()
    second_brief = (
        "Event B001.1 should be discussed at the appointment [B001.1]."
    )
    assert not app.exception
    assert any(second_brief in item.value for item in app.markdown)
    assert "B001.1" in llm_requests[-1]
    assert "A002.1" not in llm_requests[-1]

    app.selectbox(key="journal_selector").select(first["journal_id"]).run()
    app.session_state["timeline_df"] = first_timeline
    app.session_state["active_archive_id"] = "first-archive"
    app.run()
    assert not app.exception
    assert any(first_invalid_brief in item.value for item in app.markdown)
    assert any("unknown event IDs: Z999.1" in item.value for item in app.caption)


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


def test_selected_journal_persists_across_all_navigation_sections(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    store = journal_store.JournalStore()
    personal_journal = store.create_journal("Personal journal")
    store.append_entry(
        personal_journal["journal_id"],
        "2026-03-01",
        "Personal journal entry",
    )
    app.run()

    app.selectbox(key="journal_selector").select(
        personal_journal["journal_id"]
    ).run()
    navigation_sections = list(app.radio(key="main_navigation").options)

    for section in navigation_sections:
        _navigate_to(app, section)

        assert not app.exception
        assert app.session_state["active_journal_id"] == personal_journal[
            "journal_id"
        ]
        assert (
            app.selectbox(key="journal_selector").value
            == personal_journal["journal_id"]
        )
        assert app.session_state["entries"]["text"].tolist() == [
            "Personal journal entry"
        ]


def test_new_journal_popover_creates_and_selects_journal(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    app = AppTest.from_file(str(ROOT / "app.py")).run()

    app.text_input(key="new_journal_name").set_value("New journal").run()
    app.button(key="create_journal").click().run()

    created = next(
        journal
        for journal in journal_store.JournalStore().list_journals()
        if journal["name"] == "New journal"
    )
    assert not app.exception
    assert app.session_state["active_journal_id"] == created["journal_id"]
    assert app.selectbox(key="journal_selector").value == created["journal_id"]
    assert app.session_state["entries"].empty
    assert any("Created journal 'New journal'." in item.value for item in app.success)


def test_sample_data_button_explicitly_selects_sample_journal(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    store = journal_store.JournalStore()
    personal_journal = store.create_journal("Personal journal")
    app.run()
    app.selectbox(key="journal_selector").select(
        personal_journal["journal_id"]
    ).run()

    app.button(key="open_sample_journal").click().run()

    sample_journal = next(
        journal for journal in store.list_journals()
        if journal["name"] == "Sample data"
    )
    assert not app.exception
    assert app.session_state["active_journal_id"] == sample_journal["journal_id"]
    assert app.selectbox(key="journal_selector").value is None
    assert sample_journal["journal_id"] not in app.selectbox(
        key="journal_selector"
    ).options
    assert app.session_state["entries_source"] == "Sample data"


def test_user_journal_is_default_when_sample_and_user_journals_exist(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    sample_journal = store.create_journal("Sample data")
    store.import_source(
        sample_journal["journal_id"],
        config.DATA / "sample_entries.csv",
    )
    personal_journal = store.create_journal("Personal journal")

    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert app.session_state["active_journal_id"] == personal_journal["journal_id"]
    assert app.selectbox(key="journal_selector").value == personal_journal["journal_id"]
    assert sample_journal["journal_id"] not in app.selectbox(
        key="journal_selector"
    ).options


def test_conversation_button_opens_conversations_for_selected_journal(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    store = journal_store.JournalStore()
    personal_journal = store.create_journal("Personal journal")
    app.run()
    conversation = conversation_store.create_conversation(
        personal_journal["journal_id"]
    )
    app.selectbox(key="journal_selector").select(
        personal_journal["journal_id"]
    ).run()
    _navigate_to(app, "Journal")

    app.button(key="open_conversation_view").click().run()

    assert not app.exception
    assert app.radio(key="main_navigation").value == (
        "Search & Chat / Conversations"
    )
    assert app.session_state["active_journal_id"] == personal_journal["journal_id"]
    assert app.session_state["active_conversation_id"] == conversation["id"]
    assert any(
        "Current journal: Personal journal" in item.value for item in app.caption
    )


def test_medical_record_upload_displays_only_the_selected_journal(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    first_csv = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"2025-01-22,First clinic,First reason,First finding,First plan,First limit\n"
    )
    second_csv = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"2025-02-22,Second clinic,Second reason,Second finding,Second plan,"
        b"Second limit\n"
    )
    uploads = _mock_file_uploads(monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    first_upload_key = f"medical_records_upload_{first['journal_id']}"
    first_button_key = f"import_medical_records_{first['journal_id']}"
    uploads[first_upload_key] = _UploadedCsv("first_records.csv", first_csv)
    app.button(key=first_button_key).click().run()

    assert not app.exception
    assert any("Imported 1 medical records" in item.value for item in app.success)
    first_table = app.dataframe[0].value
    assert list(first_table.columns) == [
        "Test name",
        "Date",
        "Result / value",
        "Unit",
        "Reference range",
        "Notes",
        "Record details",
    ]
    assert first_table["Test name"].tolist() == [""]
    assert "Source: First clinic" in first_table["Record details"].iloc[0]
    assert "Findings: First finding" in first_table["Record details"].iloc[0]

    selector = next(
        widget for widget in app.selectbox if widget.label == "Select journal"
    )
    selector.select(second["journal_id"]).run()
    assert not app.exception
    assert not app.dataframe

    second_upload_key = f"medical_records_upload_{second['journal_id']}"
    second_button_key = f"import_medical_records_{second['journal_id']}"
    uploads[second_upload_key] = _UploadedCsv("second_records.csv", second_csv)
    app.button(key=second_button_key).click().run()

    assert not app.exception
    second_table = app.dataframe[0].value
    assert second_table["Test name"].tolist() == [""]

    selector = next(
        widget for widget in app.selectbox if widget.label == "Select journal"
    )
    app.selectbox(key="journal_selector").select(first["journal_id"]).run()

    assert not app.exception
    assert app.dataframe[0].value["Test name"].tolist() == [""]


def test_medical_records_display_all_fields_and_isolate_journals(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    store.add_medical_test_record(
        first["journal_id"],
        "2026-03-14",
        "Hemoglobin",
        result="13.8",
        unit="g/dL",
        reference_range="12.0-16.0",
        notes="First journal lab note.",
    )
    store.import_medical_records(
        first["journal_id"],
        _UploadedCsv(
            "first_results.csv",
            b"date,source,reason,findings,plan_or_recommendation,"
            b"limitations_or_uncertainty,test_name,result,unit,reference_range,notes\n"
            b"2026-03-15,First clinic,Ferritin panel,First finding,Review,"
            b"First limitation,Ferritin,42,ng/mL,15-150,First imported note\n",
        ),
    )

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    first_table = app.dataframe[0].value

    assert not app.exception
    assert first_table["Test name"].tolist() == ["Hemoglobin", "Ferritin"]
    assert first_table["Date"].tolist() == ["2026-03-14", "2026-03-15"]
    assert first_table["Result / value"].tolist() == ["13.8", "42"]
    assert first_table["Unit"].tolist() == ["g/dL", "ng/mL"]
    assert first_table["Reference range"].tolist() == ["12.0-16.0", "15-150"]
    assert first_table["Notes"].tolist() == [
        "First journal lab note.",
        "First imported note",
    ]

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()

    assert not app.exception
    assert not app.dataframe
    assert any(
        "No medical records for this journal yet." in item.value
        for item in app.info
    )

    store.add_medical_test_record(
        second["journal_id"],
        "2026-04-02",
        "Knee MRI",
        notes="Second journal imaging note.",
    )
    app.run()

    assert not app.exception
    second_table = app.dataframe[0].value
    assert second_table["Test name"].tolist() == ["Knee MRI"]
    assert second_table["Notes"].tolist() == ["Second journal imaging note."]

    app.selectbox(key="journal_selector").select(first["journal_id"]).run()

    assert not app.exception
    assert app.dataframe[0].value["Test name"].tolist() == [
        "Hemoglobin",
        "Ferritin",
    ]


def test_medical_record_upload_displays_duplicate_statuses(tmp_path, monkeypatch):
    _configure_app_paths(tmp_path, monkeypatch)
    uploads = _mock_file_uploads(monkeypatch)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    journal_id = app.session_state["active_journal_id"]
    upload_key = f"medical_records_upload_{journal_id}"
    button_key = f"import_medical_records_{journal_id}"
    original = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"2025-01-22,Clinic,Reason,Finding,Plan,Limitations\n"
    )

    uploads[upload_key] = _UploadedCsv("records.csv", original)
    app.button(key=button_key).click().run()
    assert not app.exception
    assert any("Imported 1 medical records" in item.value for item in app.success)

    uploads[upload_key] = _UploadedCsv("records.csv", original)
    app.button(key=button_key).click().run()
    assert not app.exception
    assert any("was already imported" in item.value for item in app.info)

    uploads[upload_key] = _UploadedCsv("renamed.csv", original)
    app.button(key=button_key).click().run()
    assert not app.exception
    assert any("same content as records.csv" in item.value for item in app.info)

    changed = original.replace(b"Finding", b"Changed")
    uploads[upload_key] = _UploadedCsv("records.csv", changed)
    app.button(key=button_key).click().run()
    assert not app.exception
    assert any("has changed since it was imported" in item.value for item in app.warning)


def test_manual_medical_test_record_can_be_created_viewed_and_removed(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")

    app.text_input(key=f"medical_test_name_{first['journal_id']}").set_value(
        "Hemoglobin"
    )
    app.date_input(key=f"medical_test_date_{first['journal_id']}").set_value(
        date(2026, 3, 14)
    )
    app.text_input(key=f"medical_test_result_{first['journal_id']}").set_value(
        "13.8"
    )
    app.text_input(key=f"medical_test_unit_{first['journal_id']}").set_value(
        "g/dL"
    )
    app.text_input(key=f"medical_test_range_{first['journal_id']}").set_value(
        "12.0-16.0"
    )
    app.text_area(key=f"medical_test_notes_{first['journal_id']}").set_value(
        "Routine blood test."
    )
    next(
        button
        for button in app.button
        if button.label == "Add test record"
    ).click().run()

    assert not app.exception
    records = store.list_medical_records(first["journal_id"])
    assert len(records) == 1
    assert records[0]["test_name"] == "Hemoglobin"
    assert records[0]["result"] == "13.8"
    assert records[0]["unit"] == "g/dL"
    assert records[0]["reference_range"] == "12.0-16.0"
    assert records[0]["notes"] == "Routine blood test."
    assert records[0]["record_origin"] == "manual"
    assert any("Added Hemoglobin" in item.value for item in app.success)
    assert app.dataframe[0].value["Test name"].tolist() == ["Hemoglobin"]

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()
    assert not app.exception
    assert store.list_medical_records(second["journal_id"]) == []
    assert not app.dataframe
    assert any(
        "No medical records for this journal yet." in item.value
        for item in app.info
    )

    app.selectbox(key="journal_selector").select(first["journal_id"]).run()
    assert not app.exception
    assert app.dataframe[0].value["Test name"].tolist() == ["Hemoglobin"]
    app.selectbox(
        key=f"medical_record_to_remove_{first['journal_id']}"
    ).select(records[0]["record_id"])
    app.button(key=f"remove_medical_record_{first['journal_id']}").click().run()

    assert not app.exception
    assert store.list_medical_records(first["journal_id"]) == []
    assert any("Medical record removed." in item.value for item in app.success)


def test_medical_records_are_included_only_for_the_selected_journal_retrieval(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    first_manual = store.add_medical_test_record(
        first["journal_id"],
        "2026-03-14",
        "Hemoglobin",
        result="13.8",
        unit="g/dL",
        notes="First private lab note.",
    )
    first_medication = store.add_medication_record(
        first["journal_id"],
        "2026-03-16",
        "Vitamin D",
        dose="1,000 IU",
        frequency="daily",
    )
    store.import_medical_records(
        first["journal_id"],
        _UploadedCsv(
            "first_results.csv",
            b"date,source,reason,findings,plan_or_recommendation,"
            b"limitations_or_uncertainty\n"
            b"2026-03-15,First clinic,Ferritin test,First private finding,Review,",
        ),
    )
    second_record = store.add_medical_test_record(
        second["journal_id"],
        "2026-04-02",
        "Knee MRI",
        notes="Second private imaging impression.",
    )

    retriever_calls = []

    class CapturingRetriever:
        def __init__(self, docs, cache_dir=None, journal_id=None):
            self.docs = {document["id"]: document for document in docs}
            self.emb = SimpleNamespace(
                cache_path=retrieve.index_cache_path(
                    docs,
                    journal_id=journal_id,
                    cache_dir=cache_dir,
                )
            )
            retriever_calls.append(list(self.docs.values()))

    monkeypatch.setattr(retrieve, "Retriever", CapturingRetriever)
    monkeypatch.setattr(retrieve, "index_status", lambda *args, **kwargs: "missing")

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    app.button(key="build_search_index").click().run()

    assert not app.exception
    first_context = [document["text"] for document in retriever_calls[-1]]
    assert any("Hemoglobin" in text for text in first_context)
    assert any("First private lab note." in text for text in first_context)
    assert any("First private finding" in text for text in first_context)
    assert any("first_results.csv" in text for text in first_context)
    assert not any("Second private" in text for text in first_context)
    medical_document = next(
        document
        for document in retriever_calls[-1]
        if document["id"] == f"M{first_manual['record_id']}"
    )
    medication_document = next(
        document
        for document in retriever_calls[-1]
        if document["id"] == f"MED{first_medication['medication_id']}"
    )
    assert medical_document["evidence_item"].record_type == "medical_record"
    assert medical_document["evidence_item"].record_id == first_manual["record_id"]
    assert medical_document["evidence_item"].journal_id == first["journal_id"]
    assert medication_document["evidence_item"].record_type == "medication"
    assert medication_document["evidence_item"].record_id == first_medication[
        "medication_id"
    ]
    assert medication_document["evidence_item"].journal_id == first["journal_id"]

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()
    app.button(key="build_search_index").click().run()

    assert not app.exception
    second_context = [document["text"] for document in retriever_calls[-1]]
    assert any("Knee MRI" in text for text in second_context)
    assert any("Second private imaging impression." in text for text in second_context)
    assert not any("First private" in text for text in second_context)
    assert second_record["record_origin"] == "manual"
    assert first_manual["record_origin"] == "manual"


def test_research_material_upload_listing_removal_and_journal_isolation(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    uploads = _mock_file_uploads(monkeypatch)

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    first_upload_key = f"research_material_upload_{first['journal_id']}"
    first_button_key = f"add_research_material_{first['journal_id']}"
    uploads[first_upload_key] = _UploadedCsv(
        "first_reference.md", b"# First private research material."
    )
    app.button(key=first_button_key).click().run()

    assert not app.exception
    assert any("Added first_reference.md" in item.value for item in app.success)
    first_documents = store.list_research_documents(first["journal_id"])
    assert len(first_documents) == 1
    assert first_documents[0]["original_filename"] == "first_reference.md"
    assert any(
        "first_reference.md" in item.value
        for item in app.markdown
    )

    selector = app.selectbox(key="journal_selector")
    selector.select(second["journal_id"]).run()
    assert not app.exception
    assert store.list_research_documents(second["journal_id"]) == []
    assert not any(
        "first_reference.md" in item.value
        for item in app.markdown
    )

    app.selectbox(key="journal_selector").select(first["journal_id"]).run()
    app.button(
        key=f"remove_research_material_{first_documents[0]['document_id']}"
    ).click().run()

    assert not app.exception
    assert store.list_research_documents(first["journal_id"]) == []
    assert any("Removed first_reference.md" in item.value for item in app.success)
    assert not any(
        "first_reference.md" in item.value
        for item in app.markdown
    )


def test_retrieval_receives_only_selected_journal_research_materials(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")
    store.append_entry(first["journal_id"], "2026-01-01", "First private entry.")
    store.append_entry(second["journal_id"], "2026-02-01", "Second private entry.")
    store.add_research_document(
        first["journal_id"],
        _UploadedCsv("first.txt", b"First private research phrase."),
    )
    store.add_research_document(
        second["journal_id"],
        _UploadedCsv("second.txt", b"Second private research phrase."),
    )

    retriever_calls = []

    class CapturingRetriever:
        def __init__(self, docs, cache_dir=None, journal_id=None):
            self.docs = {document["id"]: document for document in docs}
            self.emb = SimpleNamespace(
                cache_path=retrieve.index_cache_path(
                    docs,
                    journal_id=journal_id,
                    cache_dir=cache_dir,
                )
            )
            retriever_calls.append(list(self.docs.values()))

    monkeypatch.setattr(retrieve, "Retriever", CapturingRetriever)
    monkeypatch.setattr(retrieve, "index_status", lambda *args, **kwargs: "missing")

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    _navigate_to(app, "Journal")
    app.button(key="build_search_index").click().run()

    assert not app.exception
    first_documents = retriever_calls[-1]
    first_doc_texts = [document["text"] for document in first_documents]
    assert any("First private entry." in text for text in first_doc_texts)
    assert any("First private research phrase." in text for text in first_doc_texts)
    assert not any("Second private" in text for text in first_doc_texts)
    first_entry = next(document for document in first_documents if document["id"] == "N001")
    first_research = next(
        document
        for document in first_documents
        if document["source"].startswith("research:")
    )
    assert isinstance(first_entry["evidence_item"], evidence.EvidenceItem)
    assert first_entry["evidence_item"].record_id == "N001"
    assert first_entry["evidence_item"].journal_id == first["journal_id"]
    assert first_entry["evidence_item"].source_text == "First private entry."
    assert isinstance(first_research["evidence_item"], evidence.EvidenceItem)
    assert first_research["evidence_item"].record_type == "research_document"
    assert first_research["evidence_item"].journal_id == first["journal_id"]
    assert first_research["evidence_item"].event_date is None

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()
    app.button(key="build_search_index").click().run()

    assert not app.exception
    second_doc_texts = [document["text"] for document in retriever_calls[-1]]
    assert any("Second private entry." in text for text in second_doc_texts)
    assert any("Second private research phrase." in text for text in second_doc_texts)
    assert not any("First private" in text for text in second_doc_texts)
    second_entry = next(
        document
        for document in retriever_calls[-1]
        if document["id"] == "N001"
    )
    assert second_entry["evidence_item"].journal_id == second["journal_id"]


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
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: (
            submitted.append(text) or future
        ),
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


def test_ordinary_chat_is_rejected_by_contextual_journal_classification(
    tmp_path, monkeypatch
):
    future = Future()
    future.set_result({
        "is_personal_health_report": False,
        "record_type": "none",
        "date_phrase": None,
        "entry_text": None,
        "fields": None,
    })
    submitted = []

    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: (
            submitted.append(text) or future
        ),
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    question = "Can headaches be caused by stress?"
    app.chat_input[0].set_value(question).run()

    conversation_id = app.session_state["active_conversation_id"]
    assert [message["content"] for message in _conversation_messages(conversation_id)] == [
        question,
        "Synthetic answer",
    ]
    assert submitted == [question]
    assert "pending_journal_entry" not in app.session_state


def test_entry_followup_uses_prior_report_and_waits_for_confirmation(
    tmp_path, monkeypatch
):
    report = "I had a headache on 6 December 2026."
    first_result = Future()
    first_result.set_result({
        "is_personal_health_report": False,
        "record_type": "none",
        "date_phrase": None,
        "entry_text": None,
        "fields": None,
    })
    followup_result = Future()
    followup_result.set_result({
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": "6 December 2026",
        "entry_text": report,
        "fields": None,
    })
    results = [first_result, followup_result]
    submitted = []

    def submit(text, llm_fn, conversation_history=None):
        submitted.append((text, conversation_history))
        return results.pop(0)

    monkeypatch.setattr(chat, "submit_personal_health_classification", submit)
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    app.chat_input[0].set_value(report).run()
    assert "pending_journal_entry" not in app.session_state

    app.chat_input[0].set_value("Make this as an entry.").run()
    pending = app.session_state["pending_journal_entry"]
    conversation_id = pending["conversation_id"]
    journal_id = pending["journal_id"]
    store = journal_store.JournalStore()

    assert pending["status"] == "proposal"
    assert pending["record_type"] == "journal_entry"
    assert pending["original_text"] == report
    assert submitted[1][0] == "Make this as an entry."
    assert [message["content"] for message in submitted[1][1]] == [
        report,
        "Synthetic answer",
    ]
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]

    date_key = f"journal_entry_date_{pending['token']}"
    app.date_input(key=date_key).set_value(date(2026, 12, 6)).run()
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]
    app.button(key=f"save_journal_entry_{pending['token']}").click().run()

    entries = store.load_entries(journal_id)
    saved = entries[entries["text"] == report].iloc[0]
    assert saved["date"] == date(2026, 12, 6)
    assert app.session_state["active_conversation_id"] == conversation_id


def test_retrospective_question_does_not_create_an_entry_proposal(
    tmp_path, monkeypatch
):
    report = "I had a headache on 6 December 2026."
    future = Future()
    future.set_result({
        "is_personal_health_report": False,
        "record_type": "none",
        "date_phrase": None,
        "entry_text": None,
        "fields": None,
    })
    submitted = []
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: (
            submitted.append(text) or future
        ),
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)

    app.chat_input[0].set_value(report).run()
    app.chat_input[0].set_value(
        "When did I have a headache last time?"
    ).run()

    assert submitted == [
        report,
        "When did I have a headache last time?",
    ]
    assert "pending_journal_entry" not in app.session_state
    journal_id = app.session_state["active_journal_id"]
    assert journal_store.JournalStore().load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]


def test_pending_proposal_is_not_overwritten_and_new_message_is_kept(
    tmp_path, monkeypatch
):
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": "this morning",
        "entry_text": "I had a severe headache this morning.",
        "fields": None,
    })
    submitted = []
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: (
            submitted.append(text) or future
        ),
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
        "record_type": "journal_entry",
        "date_phrase": "this morning",
        "entry_text": "I had a severe headache this morning.",
        "fields": None,
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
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
    original_text = "I had a headache yesterday."
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "date_phrase": None,
        "entry_text": original_text,
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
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
        "entry_text": "I have been feeling nauseous.",
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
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
        "entry_text": "I had a headache.",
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
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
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
        "entry_text": "I had a headache.",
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
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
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


def test_appointment_proposal_confirms_edits_saves_to_medical_records_and_indexes(
    tmp_path, monkeypatch
):
    message = "I saw Dr. Patel at City Clinic on 2026-04-10 for fatigue."
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "record_type": "appointment",
        "date_phrase": "2026-04-10",
        "entry_text": message,
        "fields": {
            "source": "City Clinic",
            "reason": "Fatigue",
            "findings": "",
            "plan_or_recommendation": "",
            "limitations_or_uncertainty": "",
            "notes": "",
        },
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
    )
    app, retriever_calls = _chat_enabled_app(tmp_path, monkeypatch)

    app.chat_input[0].set_value(message).run()
    pending = app.session_state["pending_journal_entry"]
    token = pending["token"]
    assert pending["status"] == "proposal"
    assert pending["record_type"] == "appointment"
    assert any(
        "Potential appointment / consultation" in item.value
        for item in app.markdown
    )

    app.text_input(key=f"journal_entry_field_{token}_source").set_value(
        "Dr. Patel, City Clinic"
    ).run()
    app.text_area(key=f"journal_entry_field_{token}_findings").set_value(
        "Normal physical exam."
    ).run()
    app.text_area(
        key=f"journal_entry_field_{token}_plan_or_recommendation"
    ).set_value("Repeat blood work in 6 weeks.").run()
    _navigate_to(app, "Timeline")
    _navigate_to(app, "Search & Chat / Conversations")
    assert (
        app.text_input(key=f"journal_entry_field_{token}_source").value
        == "Dr. Patel, City Clinic"
    )

    app.button(key=f"save_journal_entry_{token}").click().run()

    assert not app.exception
    assert "pending_journal_entry" not in app.session_state
    store = journal_store.JournalStore()
    journal_id = pending["journal_id"]
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]
    records = store.list_medical_records(journal_id)
    assert len(records) == 1
    assert records[0]["date"] == "2026-04-10"
    assert records[0]["source"] == "Dr. Patel, City Clinic"
    assert records[0]["reason"] == "Fatigue"
    assert records[0]["findings"] == "Normal physical exam."
    assert records[0]["plan_or_recommendation"] == "Repeat blood work in 6 weeks."
    assert records[0]["record_origin"] == "manual"
    indexed_docs = {doc["id"]: doc["text"] for doc in retriever_calls[-1]}
    indexed_text = indexed_docs[f"M{records[0]['record_id']}"]
    assert "Dr. Patel, City Clinic" in indexed_text
    assert "Normal physical exam." in indexed_text


def test_lab_result_proposal_confirms_edits_validates_and_indexes(
    tmp_path, monkeypatch
):
    message = "My ferritin came back at 42 ng/mL on 2026-04-08."
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "record_type": "lab_result",
        "date_phrase": "2026-04-08",
        "entry_text": message,
        "fields": {
            "test_name": "Ferritin",
            "result": "42",
            "unit": "ng/mL",
            "reference_range": "15-150",
            "notes": "",
        },
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
    )
    app, retriever_calls = _chat_enabled_app(tmp_path, monkeypatch)

    app.chat_input[0].set_value(message).run()
    pending = app.session_state["pending_journal_entry"]
    token = pending["token"]
    assert pending["record_type"] == "lab_result"
    assert any("Potential lab result" in item.value for item in app.markdown)

    # Clearing required test_name keeps the proposal open with an error.
    app.text_input(key=f"journal_entry_field_{token}_test_name").set_value(
        "   "
    ).run()
    app.button(key=f"save_journal_entry_{token}").click().run()
    assert not app.exception
    assert "pending_journal_entry" in app.session_state
    assert any("Test name must not be empty" in item.value for item in app.error)

    app.text_input(key=f"journal_entry_field_{token}_test_name").set_value(
        "Serum Ferritin"
    ).run()
    app.text_area(key=f"journal_entry_field_{token}_notes").set_value(
        "Fasting morning draw."
    ).run()
    app.button(key=f"save_journal_entry_{token}").click().run()

    assert not app.exception
    assert "pending_journal_entry" not in app.session_state
    store = journal_store.JournalStore()
    journal_id = pending["journal_id"]
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]
    records = store.list_medical_records(journal_id)
    assert len(records) == 1
    assert records[0]["date"] == "2026-04-08"
    assert records[0]["test_name"] == "Serum Ferritin"
    assert records[0]["result"] == "42"
    assert records[0]["unit"] == "ng/mL"
    assert records[0]["reference_range"] == "15-150"
    assert records[0]["notes"] == "Fasting morning draw."
    indexed_docs = {doc["id"]: doc["text"] for doc in retriever_calls[-1]}
    indexed_text = indexed_docs[f"M{records[0]['record_id']}"]
    assert "Serum Ferritin" in indexed_text
    assert "Fasting morning draw." in indexed_text


def test_medication_proposal_confirms_edits_validates_isolates_and_indexes(
    tmp_path, monkeypatch
):
    message = "I started magnesium 200 mg nightly on 2026-04-09."
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "record_type": "medication",
        "date_phrase": "2026-04-09",
        "entry_text": message,
        "fields": {
            "medication_name": "Magnesium",
            "dose": "200 mg",
            "frequency": "nightly",
            "status": "started",
            "notes": "",
        },
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
    )
    app, retriever_calls = _chat_enabled_app(tmp_path, monkeypatch)
    other_journal = journal_store.JournalStore().create_journal("Other journal")

    app.chat_input[0].set_value(message).run()
    pending = app.session_state["pending_journal_entry"]
    token = pending["token"]
    assert pending["record_type"] == "medication"
    assert any(
        "Potential medication history" in item.value for item in app.markdown
    )

    app.text_input(
        key=f"journal_entry_field_{token}_medication_name"
    ).set_value("").run()
    app.button(key=f"save_journal_entry_{token}").click().run()
    assert "pending_journal_entry" in app.session_state
    assert any(
        "Medication name must not be empty" in item.value for item in app.error
    )

    app.text_input(
        key=f"journal_entry_field_{token}_medication_name"
    ).set_value("Magnesium glycinate").run()
    app.text_area(key=f"journal_entry_field_{token}_notes").set_value(
        "Taken before sleep."
    ).run()
    app.button(key=f"save_journal_entry_{token}").click().run()

    assert not app.exception
    assert "pending_journal_entry" not in app.session_state
    store = journal_store.JournalStore()
    journal_id = pending["journal_id"]
    assert store.load_entries(journal_id)["text"].tolist() == [
        "Synthetic sample entry"
    ]
    meds = store.list_medications(journal_id)
    assert len(meds) == 1
    assert meds[0]["date"] == "2026-04-09"
    assert meds[0]["medication_name"] == "Magnesium glycinate"
    assert meds[0]["dose"] == "200 mg"
    assert meds[0]["frequency"] == "nightly"
    assert meds[0]["status"] == "started"
    assert meds[0]["notes"] == "Taken before sleep."
    assert store.list_medications(other_journal["journal_id"]) == []

    indexed_docs = {doc["id"]: doc["text"] for doc in retriever_calls[-1]}
    indexed_text = indexed_docs[f"MED{meds[0]['medication_id']}"]
    assert "Magnesium glycinate" in indexed_text
    assert "Taken before sleep." in indexed_text

    other_med = store.add_medication_record(
        other_journal["journal_id"],
        "2026-04-10",
        "Vitamin D3",
        dose="1000 IU",
    )

    # Switching to the other journal must not include the first journal's medication.
    _navigate_to(app, "Journal")
    calls_before_switch = len(retriever_calls)
    app.selectbox(key="journal_selector").select(
        other_journal["journal_id"]
    ).run()
    assert len(retriever_calls) > calls_before_switch
    other_indexed_ids = {doc["id"] for doc in retriever_calls[-1]}
    assert f"MED{other_med['medication_id']}" in other_indexed_ids
    assert f"MED{meds[0]['medication_id']}" not in other_indexed_ids


def test_structured_proposal_respects_cancel_and_context_lock(
    tmp_path, monkeypatch
):
    message = "I started vitamin D 1000 IU today."
    future = Future()
    future.set_result({
        "is_personal_health_report": True,
        "record_type": "medication",
        "date_phrase": "today",
        "entry_text": message,
        "fields": {
            "medication_name": "Vitamin D",
            "dose": "1000 IU",
            "frequency": "daily",
            "status": "started",
            "notes": "",
        },
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
    )
    app, _ = _chat_enabled_app(tmp_path, monkeypatch)
    app.chat_input[0].set_value(message).run()
    pending = app.session_state["pending_journal_entry"]
    token = pending["token"]
    journal_id = pending["journal_id"]

    app.button(key="new_conversation").click().run()
    assert app.button(key=f"save_journal_entry_{token}").disabled

    app.button(key=f"cancel_journal_entry_{token}").click().run()
    assert "pending_journal_entry" not in app.session_state
    assert journal_store.JournalStore().list_medications(journal_id) == []


def test_conversation_messages_group_into_daily_expanders_with_today_expanded(
    tmp_path, monkeypatch
):
    _configure_app_paths(tmp_path, monkeypatch)
    store = journal_store.JournalStore()
    first = store.create_journal("First journal")
    second = store.create_journal("Second journal")

    first_convo = conversation_store.create_conversation(first["journal_id"])
    second_convo = conversation_store.create_conversation(second["journal_id"])
    conversation_store.append_message(
        second_convo["id"],
        "user",
        "Private second-journal message",
    )

    today = date.today()
    older_day = today - timedelta(days=2)
    older_noon_utc = (
        datetime(older_day.year, older_day.month, older_day.day, 12, 0)
        .astimezone()
        .astimezone(timezone.utc)
        .isoformat()
    )

    with store._connection() as connection:
        connection.executemany(
            """
            INSERT INTO conversation_messages (
                conversation_id, position, role, content, source_ids_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    first_convo["id"],
                    0,
                    "user",
                    "Historical untimestamped note",
                    "[]",
                    None,
                ),
                (
                    first_convo["id"],
                    1,
                    "user",
                    "Older question",
                    "[]",
                    older_noon_utc,
                ),
                (
                    first_convo["id"],
                    2,
                    "assistant",
                    "Older answer",
                    '["N001"]',
                    older_noon_utc,
                ),
            ],
        )

    conversation_store.append_message(
        first_convo["id"],
        "user",
        "Today question",
    )
    conversation_store.append_message(
        first_convo["id"],
        "assistant",
        "Today answer",
        source_ids=["N002"],
    )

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
        lambda self, question: ("New today answer", ["N003"]),
    )
    future = Future()
    future.set_result({
        "is_personal_health_report": False,
        "record_type": "none",
        "date_phrase": None,
        "entry_text": None,
        "fields": None,
    })
    monkeypatch.setattr(
        chat,
        "submit_personal_health_classification",
        lambda text, llm_fn, conversation_history=None: future,
    )

    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.selectbox(key="journal_selector").select(first["journal_id"]).run()

    expanders_by_label = {item.label: item for item in app.expander}
    earlier_label = "Earlier messages (1 message)"
    older_label = f"{older_day.isoformat()} (2 messages)"
    today_label = f"{today.isoformat()} · Today (2 messages)"
    assert list(expanders_by_label) == [
        earlier_label,
        older_label,
        today_label,
    ]
    assert expanders_by_label[earlier_label].proto.expanded is False
    assert expanders_by_label[older_label].proto.expanded is False
    assert expanders_by_label[today_label].proto.expanded is True

    rendered_chat = [
        item.markdown[0].value
        for item in app.chat_message
        if item.markdown
    ]
    assert rendered_chat == [
        "Historical untimestamped note",
        "Older question",
        "Older answer",
        "Today question",
        "Today answer",
    ]
    assert any("Sources: N001" in item.value for item in app.caption)
    assert any("Sources: N002" in item.value for item in app.caption)
    assert not any(
        "Private second-journal message" in text for text in rendered_chat
    )

    app.chat_input[0].set_value("Another question today").run()
    updated_expanders = {item.label: item for item in app.expander}
    updated_today_label = f"{today.isoformat()} · Today (4 messages)"
    assert updated_today_label in updated_expanders
    assert updated_expanders[updated_today_label].proto.expanded is True
    assert any("Sources: N003" in item.value for item in app.caption)

    app.selectbox(key="journal_selector").select(second["journal_id"]).run()
    second_rendered = [
        item.markdown[0].value
        for item in app.chat_message
        if item.markdown
    ]
    assert second_rendered == ["Private second-journal message"]
