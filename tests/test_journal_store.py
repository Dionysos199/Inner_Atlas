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
