import io
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import journal_store


class UploadedFile(io.BytesIO):
    def __init__(self, content, name):
        super().__init__(content)
        self.name = name


def _store(tmp_path):
    return journal_store.JournalStore(tmp_path / "journals.sqlite3")


def test_journals_are_independent_and_entry_ids_are_journal_scoped(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")

    store.append_entry(first["journal_id"], date(2026, 1, 1), "First entry")
    store.append_entry(second["journal_id"], date(2026, 1, 2), "Second entry")

    assert store.load_entries(first["journal_id"])["id"].tolist() == ["N001"]
    assert store.load_entries(second["journal_id"])["id"].tolist() == ["N001"]
    assert [journal["entry_count"] for journal in store.list_journals()] == [1, 1]


def test_import_without_id_column_generates_ids_above_existing_suffix(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    store.append_entry(journal["journal_id"], "2026-01-01", "Existing")
    upload = UploadedFile(
        b"date,text\n2026-01-02,Imported\n2026-01-03,Also imported\n",
        "entries.csv",
    )

    result = store.import_source(journal["journal_id"], upload)

    assert result["status"] == "imported"
    assert store.load_entries(journal["journal_id"])["id"].tolist() == [
        "N001",
        "N002",
        "N003",
    ]
    assert store.list_sources(journal["journal_id"])[0]["original_filename"] == "entries.csv"


def test_missing_ids_are_generated_while_supplied_ids_are_preserved(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b'id,date,text\n"custom-ID",2026-01-01,Manual\n,2026-01-02,Generated\n'
        b'"N020",2026-01-03,Numeric suffix\n',
        "entries.csv",
    )

    store.import_source(journal["journal_id"], upload)

    rows = store.load_entries(journal["journal_id"])
    assert rows["id"].tolist() == ["custom-ID", "N021", "N020"]


def test_csv_import_preserves_numeric_and_na_like_ids_exactly(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"id,date,text\n"
        b"001,2026-01-01,Leading zero\n"
        b"NA,2026-01-02,NA token\n"
        b"N/A,2026-01-03,N slash A token\n",
        "ids.csv",
    )

    result = store.import_source(journal["journal_id"], upload)

    assert result["status"] == "imported"
    assert store.load_entries(journal["journal_id"])["id"].tolist() == [
        "001",
        "NA",
        "N/A",
    ]


@pytest.mark.parametrize(
    ("source_ids", "expected_status", "expected_key"),
    [
        ("N001,N001", "invalid_ids", "duplicate_ids"),
        ("N001", "invalid_ids", "colliding_ids"),
    ],
)
def test_import_rejects_duplicate_or_existing_ids_atomically(
    tmp_path, source_ids, expected_status, expected_key
):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    store.append_entry(journal["journal_id"], "2026-01-01", "Existing")
    upload = UploadedFile(
        f"id,date,text\n{source_ids.split(',')[0]},2026-01-02,One\n".encode()
        + (
            b"N001,2026-01-03,Two\n"
            if "," in source_ids
            else b""
        ),
        "bad.csv",
    )

    result = store.import_source(journal["journal_id"], upload)

    assert result["status"] == expected_status
    assert result[expected_key] == ["N001"]
    assert store.list_sources(journal["journal_id"]) == []
    assert store.load_entries(journal["journal_id"])["id"].tolist() == ["N001"]


def test_import_source_identity_reports_repeat_change_and_identical_content(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    original = b"date,text\n2026-01-01,Entry\n"

    first = store.import_source(
        journal["journal_id"], UploadedFile(original, "journal.csv")
    )
    repeated = store.import_source(
        journal["journal_id"], UploadedFile(original, "journal.csv")
    )
    changed = store.import_source(
        journal["journal_id"],
        UploadedFile(b"date,text\n2026-01-01,Changed\n", "journal.csv"),
    )
    renamed = store.import_source(
        journal["journal_id"], UploadedFile(original, "renamed.csv")
    )

    assert first["status"] == "imported"
    assert repeated["status"] == "already_imported"
    assert changed["status"] == "source_changed"
    assert renamed["status"] == "identical_content"
    assert len(store.list_sources(journal["journal_id"])) == 1
    assert len(store.list_entries(journal["journal_id"])) == 1


def test_changed_malformed_source_is_reported_before_parsing(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    original = UploadedFile(
        b"date,text\n2026-01-01,Valid entry\n",
        "journal.csv",
    )
    store.import_source(journal["journal_id"], original)
    malformed_changed = UploadedFile(b"not a journal schema\n", "journal.csv")

    result = store.import_source(journal["journal_id"], malformed_changed)

    assert result["status"] == "source_changed"
    assert result["new_checksum"] != result["existing"]["checksum"]
    assert len(store.list_sources(journal["journal_id"])) == 1
    assert store.load_entries(journal["journal_id"])["text"].tolist() == [
        "Valid entry"
    ]


def test_imported_ids_are_unique_per_journal_not_globally(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")
    content = b"id,date,text\nN001,2026-01-01,Entry\n"

    first_result = store.import_source(
        first["journal_id"], UploadedFile(content, "one.csv")
    )
    second_result = store.import_source(
        second["journal_id"], UploadedFile(content, "one.csv")
    )

    assert first_result["status"] == second_result["status"] == "imported"
    assert store.load_entries(first["journal_id"])["id"].tolist() == ["N001"]
    assert store.load_entries(second["journal_id"])["id"].tolist() == ["N001"]


def test_append_id_generation_matches_only_exact_N_digits_pattern(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"id,date,text\n"
        b"N004,2026-01-01,First\n"
        b"N006x,2026-01-02,Not a sequence ID\n"
        b"n900,2026-01-03,Lowercase prefix\n"
        b"N100,2026-01-04,Highest numeric ID\n",
        "ids.csv",
    )
    store.import_source(journal["journal_id"], upload)

    appended = store.append_entry(journal["journal_id"], "2026-01-05", "New")

    assert appended["entry_id"] == "N101"


def test_folder_checksum_includes_all_txt_files_and_rejects_unsupported_items(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    folder = tmp_path / "source"
    folder.mkdir()
    (folder / "2026-01-01.txt").write_text("First entry", encoding="utf-8")
    (folder / "2026-01-02.txt").write_text("Second entry", encoding="utf-8")

    imported = store.import_source(journal["journal_id"], folder)
    (folder / "2026-01-02.txt").write_text("Changed entry", encoding="utf-8")
    changed = store.import_source(journal["journal_id"], folder)
    (folder / "notes.md").write_text("Not silently ignored", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported items"):
        store.import_source(journal["journal_id"], folder)

    assert imported["source_format"] == "txt-folder"
    assert imported["entry_count"] == 2
    assert changed["status"] == "source_changed"
    assert len(store.list_sources(journal["journal_id"])) == 1


def test_failed_import_rolls_back_source_and_entries(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"date,text,source\n2026-01-01,Entry, \n",
        "invalid-source.csv",
    )

    with pytest.raises(sqlite3.IntegrityError):
        store.import_source(journal["journal_id"], upload)

    assert store.list_sources(journal["journal_id"]) == []
    assert store.load_entries(journal["journal_id"]).empty


def test_source_foreign_key_cannot_cross_journal_boundaries(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")
    imported = store.import_source(
        first["journal_id"],
        UploadedFile(b"date,text\n2026-01-01,Entry\n", "first.csv"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        with store._connection() as connection:
            connection.execute(
                """
                INSERT INTO entries (
                    journal_id, entry_id, source_id, date, text, source,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    second["journal_id"],
                    "N001",
                    imported["source_id"],
                    "2026-01-02",
                    "Cross journal",
                    "journal",
                    "now",
                    "now",
                ),
            )

    assert store.load_entries(second["journal_id"]).empty


def test_load_entries_keeps_existing_dataframe_contract(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    store.import_source(
        journal["journal_id"],
        UploadedFile(b"date,text\n2026-01-02,Entry\n", "entries.csv"),
    )

    entries = store.load_entries(journal["journal_id"])

    assert list(entries.columns) == ["id", "date", "text", "source"]
    assert entries.iloc[0].to_dict() == {
        "id": "N001",
        "date": date(2026, 1, 2),
        "text": "Entry",
        "source": "journal",
    }
    assert isinstance(entries, pd.DataFrame)


def test_import_medical_records_preserves_fields_and_source_provenance(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    content = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b'2025-01-22,Primary care,"Fatigue and headache",'
        b'"CBC, ferritin, TSH","Review results","No formal diagnosis"\n'
    )
    upload = UploadedFile(content, "appointments_and_tests.csv")

    result = store.import_medical_records(journal["journal_id"], upload)

    assert result["status"] == "imported"
    assert result["record_count"] == 1
    records = store.list_medical_records(journal["journal_id"])
    assert len(records) == 1
    record = records[0]
    assert {
        column: record[column]
        for column in (
            "date",
            "source",
            "reason",
            "findings",
            "plan_or_recommendation",
            "limitations_or_uncertainty",
        )
    } == {
        "date": "2025-01-22",
        "source": "Primary care",
        "reason": "Fatigue and headache",
        "findings": "CBC, ferritin, TSH",
        "plan_or_recommendation": "Review results",
        "limitations_or_uncertainty": "No formal diagnosis",
    }
    assert record["source_id"] == result["source_id"]
    assert store.list_entries(journal["journal_id"]) == []
    assert store.list_sources(journal["journal_id"])[0]["original_filename"] == (
        "appointments_and_tests.csv"
    )


def test_import_medical_records_preserves_additional_columns(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty,record_reference\n"
        b"2025-01-22,Primary care,Review,Normal,Follow up,None,REF-001\n",
        "records.csv",
    )

    store.import_medical_records(journal["journal_id"], upload)

    assert store.list_medical_records(journal["journal_id"])[0][
        "additional_fields"
    ] == {"record_reference": "REF-001"}


def test_medical_records_are_isolated_by_journal(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")
    content = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"2025-01-22,Primary care,Review,Finding,Plan,Limitations\n"
    )

    first_result = store.import_medical_records(
        first["journal_id"], UploadedFile(content, "records.csv")
    )
    second_result = store.import_medical_records(
        second["journal_id"], UploadedFile(content, "records.csv")
    )

    first_records = store.list_medical_records(first["journal_id"])
    second_records = store.list_medical_records(second["journal_id"])
    assert len(first_records) == len(second_records) == 1
    assert first_records[0]["journal_id"] == first["journal_id"]
    assert second_records[0]["journal_id"] == second["journal_id"]
    assert first_result["source_id"] != second_result["source_id"]


def test_medical_record_import_rejects_missing_columns_without_writes(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"date,source,reason\n2025-01-22,Primary care,Review\n",
        "incomplete.csv",
    )

    with pytest.raises(ValueError, match="Missing columns"):
        store.import_medical_records(journal["journal_id"], upload)

    assert store.list_medical_records(journal["journal_id"]) == []
    assert store.list_sources(journal["journal_id"]) == []
    assert store.list_entries(journal["journal_id"]) == []


def test_medical_record_import_validates_dates_without_writes(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    upload = UploadedFile(
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"not-a-date,Primary care,Review,Finding,Plan,Limitations\n",
        "invalid-date.csv",
    )

    with pytest.raises(ValueError, match="Invalid date"):
        store.import_medical_records(journal["journal_id"], upload)

    assert store.list_medical_records(journal["journal_id"]) == []
    assert store.list_sources(journal["journal_id"]) == []


def test_medical_record_import_uses_source_duplicate_conventions(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Diary")
    original = (
        b"date,source,reason,findings,plan_or_recommendation,"
        b"limitations_or_uncertainty\n"
        b"2025-01-22,Primary care,Review,Finding,Plan,Limitations\n"
    )

    first = store.import_medical_records(
        journal["journal_id"], UploadedFile(original, "records.csv")
    )
    repeated = store.import_medical_records(
        journal["journal_id"], UploadedFile(original, "records.csv")
    )
    changed = store.import_medical_records(
        journal["journal_id"],
        UploadedFile(
            original.replace(b"Finding", b"Changed"),
            "records.csv",
        ),
    )
    renamed = store.import_medical_records(
        journal["journal_id"], UploadedFile(original, "renamed.csv")
    )

    assert first["status"] == "imported"
    assert repeated["status"] == "already_imported"
    assert changed["status"] == "source_changed"
    assert renamed["status"] == "identical_content"
    assert repeated["source_id"] == first["source_id"]
    assert len(store.list_sources(journal["journal_id"])) == 1
    assert len(store.list_medical_records(journal["journal_id"])) == 1


def test_existing_database_gets_medical_record_schema_without_losing_data(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Existing journal")
    store.append_entry(journal["journal_id"], "2025-01-01", "Existing entry")
    store.import_source(
        journal["journal_id"],
        UploadedFile(b"date,text\n2025-01-02,Imported entry\n", "entries.csv"),
    )
    with store._connection() as connection:
        connection.execute("DROP TABLE medical_records")

    migrated_store = journal_store.JournalStore(store.store_path)

    assert migrated_store.get_journal(journal["journal_id"]) is not None
    assert len(migrated_store.list_entries(journal["journal_id"])) == 2
    assert len(migrated_store.list_sources(journal["journal_id"])) == 1
    assert migrated_store.list_medical_records(journal["journal_id"]) == []
    with migrated_store._connection() as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(medical_records)")
        }
    assert {
        "date",
        "source",
        "reason",
        "findings",
        "plan_or_recommendation",
        "limitations_or_uncertainty",
    } <= columns


@pytest.mark.parametrize(
    ("filename", "expected_format"),
    [
        ("paper.pdf", "pdf"),
        ("notes.txt", "txt"),
        ("guide.MD", "md"),
    ],
)
def test_research_documents_preserve_originals_and_metadata(
    tmp_path, filename, expected_format
):
    store = _store(tmp_path)
    journal = store.create_journal("Research journal")
    content = b"Original research material."

    result = store.add_research_document(
        journal["journal_id"],
        UploadedFile(content, filename),
    )
    metadata = store.list_research_documents(journal["journal_id"])
    originals = store.load_research_documents(journal["journal_id"])

    assert result["status"] == "uploaded"
    assert result["journal_id"] == journal["journal_id"]
    assert result["original_filename"] == filename
    assert result["file_format"] == expected_format
    assert len(metadata) == 1
    assert metadata[0]["document_id"] == result["document_id"]
    assert metadata[0]["uploaded_at"] == result["uploaded_at"]
    assert originals[0]["content"] == content


def test_research_document_duplicate_is_not_stored_twice(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Research journal")
    content = b"Same original bytes."

    first = store.add_research_document(
        journal["journal_id"], UploadedFile(content, "reference.txt")
    )
    duplicate = store.add_research_document(
        journal["journal_id"], UploadedFile(content, "renamed.md")
    )

    assert duplicate["status"] == "already_exists"
    assert duplicate["document_id"] == first["document_id"]
    assert duplicate["original_filename"] == "reference.txt"
    assert len(store.list_research_documents(journal["journal_id"])) == 1


def test_research_documents_are_isolated_and_removal_is_journal_scoped(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")
    first_doc = store.add_research_document(
        first["journal_id"], UploadedFile(b"First private text.", "first.txt")
    )
    second_doc = store.add_research_document(
        second["journal_id"], UploadedFile(b"Second private text.", "second.md")
    )

    assert [
        item["document_id"]
        for item in store.list_research_documents(first["journal_id"])
    ] == [first_doc["document_id"]]
    assert [
        item["document_id"]
        for item in store.list_research_documents(second["journal_id"])
    ] == [second_doc["document_id"]]
    assert store.remove_research_document(
        second["journal_id"], first_doc["document_id"]
    ) is False
    assert store.remove_research_document(
        first["journal_id"], first_doc["document_id"]
    ) is True
    assert store.list_research_documents(first["journal_id"]) == []
    assert len(store.list_research_documents(second["journal_id"])) == 1


def test_research_documents_reject_unsupported_and_empty_uploads(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Research journal")

    with pytest.raises(ValueError, match="PDF, TXT, or Markdown"):
        store.add_research_document(
            journal["journal_id"], UploadedFile(b"data", "records.csv")
        )
    with pytest.raises(ValueError, match="must not be empty"):
        store.add_research_document(
            journal["journal_id"], UploadedFile(b"", "empty.txt")
        )

    assert store.list_research_documents(journal["journal_id"]) == []


def test_existing_database_gets_research_document_schema_without_losing_data(
    tmp_path,
):
    store = _store(tmp_path)
    journal = store.create_journal("Existing journal")
    store.append_entry(journal["journal_id"], "2025-01-01", "Existing entry")
    with store._connection() as connection:
        connection.execute("DROP TABLE research_documents")

    migrated_store = journal_store.JournalStore(store.store_path)

    assert migrated_store.load_entries(journal["journal_id"])["text"].tolist() == [
        "Existing entry"
    ]
    assert migrated_store.list_research_documents(journal["journal_id"]) == []
    with migrated_store._connection() as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(research_documents)")
        }
    assert {
        "document_id",
        "journal_id",
        "original_filename",
        "file_format",
        "checksum",
        "content",
        "uploaded_at",
    } <= columns


def test_manual_medical_test_record_persists_all_lab_fields(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Lab journal")

    created = store.add_medical_test_record(
        journal["journal_id"],
        "2026-03-14",
        "Hemoglobin",
        result="13.8",
        unit="g/dL",
        reference_range="12.0-16.0",
        notes="Routine blood test.",
    )
    reopened_store = journal_store.JournalStore(store.store_path)
    records = reopened_store.list_medical_records(journal["journal_id"])

    assert created["record_origin"] == "manual"
    assert len(records) == 1
    assert {
        key: records[0][key]
        for key in (
            "date",
            "test_name",
            "result",
            "unit",
            "reference_range",
            "notes",
            "source_id",
            "source_row",
            "original_filename",
            "record_origin",
        )
    } == {
        "date": "2026-03-14",
        "test_name": "Hemoglobin",
        "result": "13.8",
        "unit": "g/dL",
        "reference_range": "12.0-16.0",
        "notes": "Routine blood test.",
        "source_id": None,
        "source_row": None,
        "original_filename": None,
        "record_origin": "manual",
    }


def test_manual_diagnostic_test_does_not_require_numeric_result(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Imaging journal")

    record = store.add_medical_test_record(
        journal["journal_id"],
        date(2026, 4, 2),
        "Knee MRI",
        notes="Impression: mild joint effusion.",
    )

    assert record["result"] == ""
    assert record["unit"] == ""
    assert record["reference_range"] == ""
    assert record["notes"] == "Impression: mild joint effusion."


def test_medical_record_removal_is_scoped_to_journal(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")
    first_record = store.add_medical_test_record(
        first["journal_id"], "2026-01-01", "First test", notes="First notes."
    )
    second_record = store.add_medical_test_record(
        second["journal_id"], "2026-02-01", "Second test"
    )

    assert store.remove_medical_record(
        second["journal_id"], first_record["record_id"]
    ) is False
    assert store.remove_medical_record(
        first["journal_id"], first_record["record_id"]
    ) is True
    assert store.list_medical_records(first["journal_id"]) == []
    assert [
        record["record_id"]
        for record in store.list_medical_records(second["journal_id"])
    ] == [second_record["record_id"]]


def test_existing_medical_records_migrate_for_manual_record_fields(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Existing journal")
    imported = store.import_medical_records(
        journal["journal_id"],
        UploadedFile(
            b"date,source,reason,findings,plan_or_recommendation,"
            b"limitations_or_uncertainty\n"
            b"2025-01-22,Clinic,Review,Finding,Plan,Limitations\n",
            "records.csv",
        ),
    )
    with store._connection() as connection:
        old_record = connection.execute(
            "SELECT * FROM medical_records WHERE source_id = ?",
            (imported["source_id"],),
        ).fetchone()
        connection.execute("DROP TABLE medical_records")
        connection.execute(
            """
            CREATE TABLE medical_records (
                record_id TEXT PRIMARY KEY CHECK (length(record_id) > 0),
                journal_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source_row INTEGER NOT NULL CHECK (source_row > 0),
                date TEXT NOT NULL CHECK (date(date) IS NOT NULL),
                source TEXT NOT NULL,
                reason TEXT NOT NULL,
                findings TEXT NOT NULL,
                plan_or_recommendation TEXT NOT NULL,
                limitations_or_uncertainty TEXT NOT NULL,
                additional_fields_json TEXT NOT NULL DEFAULT '{}',
                imported_at TEXT NOT NULL,
                UNIQUE (source_id, source_row),
                FOREIGN KEY (journal_id)
                    REFERENCES journals(journal_id)
                    ON UPDATE CASCADE ON DELETE RESTRICT,
                FOREIGN KEY (source_id, journal_id)
                    REFERENCES sources(source_id, journal_id)
                    ON UPDATE CASCADE ON DELETE RESTRICT
            )
            """
        )
        connection.execute(
            """
            INSERT INTO medical_records (
                record_id, journal_id, source_id, source_row, date, source,
                reason, findings, plan_or_recommendation,
                limitations_or_uncertainty, additional_fields_json, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tuple(old_record[key] for key in (
                "record_id",
                "journal_id",
                "source_id",
                "source_row",
                "date",
                "source",
                "reason",
                "findings",
                "plan_or_recommendation",
                "limitations_or_uncertainty",
                "additional_fields_json",
                "imported_at",
            )),
        )

    migrated_store = journal_store.JournalStore(store.store_path)
    record = migrated_store.list_medical_records(journal["journal_id"])[0]

    assert record["source_id"] == imported["source_id"]
    assert record["source_row"] == 1
    assert record["original_filename"] == "records.csv"
    assert record["record_origin"] == "imported"
    assert record["test_name"] == ""
    assert record["result"] == ""


def test_appointment_record_persists_in_medical_records_and_isolates_journals(
    tmp_path,
):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")

    with pytest.raises(ValueError, match="Appointment details must not be empty"):
        store.add_appointment_record(first["journal_id"], "2026-04-10")

    created = store.add_appointment_record(
        first["journal_id"],
        "2026-04-10",
        source="Dr. Patel, Endocrinology",
        reason="Fatigue follow-up",
        findings="Thyroid exam unremarkable.",
        plan_or_recommendation="Repeat TSH in 6 weeks.",
        limitations_or_uncertainty="Pending lab panel.",
        notes="Asked about morning dizziness.",
    )
    reopened = journal_store.JournalStore(store.store_path)

    first_records = reopened.list_medical_records(first["journal_id"])
    assert len(first_records) == 1
    assert first_records[0]["record_id"] == created["record_id"]
    assert first_records[0]["record_origin"] == "manual"
    assert first_records[0]["source"] == "Dr. Patel, Endocrinology"
    assert first_records[0]["reason"] == "Fatigue follow-up"
    assert first_records[0]["findings"] == "Thyroid exam unremarkable."
    assert first_records[0]["plan_or_recommendation"] == "Repeat TSH in 6 weeks."
    assert first_records[0]["limitations_or_uncertainty"] == "Pending lab panel."
    assert first_records[0]["notes"] == "Asked about morning dizziness."
    assert reopened.list_medical_records(second["journal_id"]) == []


def test_medication_record_crud_and_journal_isolation(tmp_path):
    store = _store(tmp_path)
    first = store.create_journal("First")
    second = store.create_journal("Second")

    with pytest.raises(ValueError, match="Medication name must not be empty"):
        store.add_medication_record(first["journal_id"], "2026-04-11", "   ")

    first_med = store.add_medication_record(
        first["journal_id"],
        date(2026, 4, 11),
        "Magnesium glycinate",
        dose="200 mg",
        frequency="once nightly",
        status="started",
        notes="For sleep quality.",
    )
    second_med = store.add_medication_record(
        second["journal_id"],
        "2026-04-12",
        "Vitamin D3",
        dose="1000 IU",
    )

    reopened = journal_store.JournalStore(store.store_path)
    assert reopened.list_medications(first["journal_id"]) == [first_med]
    assert reopened.list_medications(second["journal_id"]) == [second_med]
    assert reopened.remove_medication_record(
        second["journal_id"], first_med["medication_id"]
    ) is False
    assert reopened.remove_medication_record(
        first["journal_id"], first_med["medication_id"]
    ) is True
    assert reopened.list_medications(first["journal_id"]) == []
    assert reopened.list_medications(second["journal_id"]) == [second_med]


def test_existing_database_adds_medications_table_without_losing_data(tmp_path):
    store = _store(tmp_path)
    journal = store.create_journal("Existing")
    store.append_entry(journal["journal_id"], "2026-01-05", "Sample entry")
    with store._connection() as connection:
        connection.execute("DROP TABLE medications")

    migrated = journal_store.JournalStore(store.store_path)
    assert migrated.load_entries(journal["journal_id"])["text"].tolist() == [
        "Sample entry"
    ]
    created = migrated.add_medication_record(
        journal["journal_id"], "2026-01-06", "Ibuprofen", dose="400 mg"
    )
    assert migrated.list_medications(journal["journal_id"]) == [created]
