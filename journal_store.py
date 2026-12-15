"""SQLite persistence for independent working journals and their source imports."""
from contextlib import contextmanager
from datetime import date as Date, datetime, timezone
import hashlib
import io
import json
import re
import sqlite3
import uuid
from pathlib import Path

import pandas as pd

import config
import ingest


_ENTRY_ID_PATTERN = re.compile(r"N([0-9]+)\Z")
_SUPPORTED_SUFFIXES = {".csv", ".json", ".jsonl"}
_ENTRY_COLUMNS = ["id", "date", "text", "source"]
_MEDICAL_RECORD_COLUMNS = (
    "date",
    "source",
    "reason",
    "findings",
    "plan_or_recommendation",
    "limitations_or_uncertainty",
)
_RESEARCH_DOCUMENT_FORMATS = {".pdf", ".txt", ".md"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS journals (
    journal_id TEXT PRIMARY KEY CHECK (length(journal_id) > 0),
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY CHECK (length(source_id) > 0),
    journal_id TEXT NOT NULL,
    original_filename TEXT NOT NULL CHECK (length(trim(original_filename)) > 0),
    checksum TEXT NOT NULL CHECK (length(checksum) = 64),
    source_format TEXT NOT NULL
        CHECK (source_format IN ('csv', 'json', 'jsonl', 'txt-folder')),
    imported_at TEXT NOT NULL,
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    UNIQUE (journal_id, original_filename),
    UNIQUE (journal_id, checksum),
    UNIQUE (source_id, journal_id)
);

CREATE TABLE IF NOT EXISTS entries (
    journal_id TEXT NOT NULL,
    entry_id TEXT NOT NULL CHECK (length(trim(entry_id)) > 0),
    source_id TEXT,
    date TEXT NOT NULL CHECK (date(date) IS NOT NULL),
    text TEXT NOT NULL CHECK (length(trim(text)) > 0),
    source TEXT NOT NULL CHECK (length(trim(source)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (journal_id, entry_id),
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY (source_id, journal_id)
        REFERENCES sources(source_id, journal_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS medical_records (
    record_id TEXT PRIMARY KEY CHECK (length(record_id) > 0),
    journal_id TEXT NOT NULL,
    source_id TEXT,
    source_row INTEGER CHECK (source_row IS NULL OR source_row > 0),
    date TEXT NOT NULL CHECK (date(date) IS NOT NULL),
    source TEXT NOT NULL,
    reason TEXT NOT NULL,
    findings TEXT NOT NULL,
    plan_or_recommendation TEXT NOT NULL,
    limitations_or_uncertainty TEXT NOT NULL,
    additional_fields_json TEXT NOT NULL DEFAULT '{}',
    imported_at TEXT NOT NULL,
    test_name TEXT NOT NULL DEFAULT '',
    result TEXT NOT NULL DEFAULT '',
    unit TEXT NOT NULL DEFAULT '',
    reference_range TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (source_id, source_row),
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY (source_id, journal_id)
        REFERENCES sources(source_id, journal_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS research_documents (
    document_id TEXT PRIMARY KEY CHECK (length(document_id) > 0),
    journal_id TEXT NOT NULL,
    original_filename TEXT NOT NULL CHECK (length(trim(original_filename)) > 0),
    file_format TEXT NOT NULL CHECK (file_format IN ('pdf', 'txt', 'md')),
    checksum TEXT NOT NULL CHECK (length(checksum) = 64),
    content BLOB NOT NULL,
    uploaded_at TEXT NOT NULL,
    UNIQUE (journal_id, checksum),
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_entries_journal_date
    ON entries(journal_id, date);
CREATE INDEX IF NOT EXISTS idx_entries_source
    ON entries(source_id, journal_id);
CREATE INDEX IF NOT EXISTS idx_medical_records_journal_date
    ON medical_records(journal_id, date);
CREATE INDEX IF NOT EXISTS idx_research_documents_journal_uploaded
    ON research_documents(journal_id, uploaded_at);
CREATE INDEX IF NOT EXISTS idx_sources_journal_filename
    ON sources(journal_id, original_filename);
CREATE INDEX IF NOT EXISTS idx_sources_journal_checksum
    ON sources(journal_id, checksum);

CREATE TABLE IF NOT EXISTS medications (
    medication_id TEXT PRIMARY KEY CHECK (length(medication_id) > 0),
    journal_id TEXT NOT NULL,
    date TEXT NOT NULL CHECK (date(date) IS NOT NULL),
    medication_name TEXT NOT NULL CHECK (length(trim(medication_name)) > 0),
    dose TEXT NOT NULL DEFAULT '',
    frequency TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_medications_journal_date
    ON medications(journal_id, date);

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY CHECK (length(conversation_id) > 0),
    journal_id TEXT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (journal_id)
        REFERENCES journals(journal_id) ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_conversations_journal_updated
    ON conversations(journal_id, updated_at);

CREATE TABLE IF NOT EXISTS conversation_messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    source_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT,
    UNIQUE (conversation_id, position),
    FOREIGN KEY (conversation_id)
        REFERENCES conversations(conversation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS store_migrations (
    migration_id TEXT PRIMARY KEY,
    completed_at TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean_id(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    return str(value)


def _file_bytes(file_obj):
    if not hasattr(file_obj, "read"):
        raise TypeError("Expected a readable file object.")
    original_position = None
    if hasattr(file_obj, "tell"):
        try:
            original_position = file_obj.tell()
        except (OSError, ValueError):
            pass
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    content = file_obj.read()
    if original_position is not None and hasattr(file_obj, "seek"):
        file_obj.seek(original_position)
    if isinstance(content, str):
        return content.encode("utf-8")
    if not isinstance(content, bytes):
        raise TypeError("Source file must return text or bytes.")
    return content


def _folder_files(folder):
    path = Path(folder)
    if not path.is_dir():
        raise ValueError(f"Source folder does not exist: {path}")
    children = sorted(path.iterdir(), key=lambda item: item.name)
    unsupported = [
        child.name
        for child in children
        if not child.is_file() or child.suffix.lower() != ".txt"
    ]
    if unsupported:
        raise ValueError(
            "Folder imports accept only regular .txt files; unsupported items: "
            + ", ".join(unsupported)
        )
    if not children:
        raise ValueError("Source folder contains no .txt files.")
    return [(child.name, child.read_bytes()) for child in children]


def _folder_checksum(files):
    digest = hashlib.sha256()
    for filename, content in files:
        name_bytes = filename.encode("utf-8")
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


class _NamedBytesIO(io.BytesIO):
    def __init__(self, content, name):
        super().__init__(content)
        self.name = name


def _has_id_column(content, suffix):
    stream = io.BytesIO(content)
    if suffix == ".csv":
        columns = pd.read_csv(stream, nrows=0).columns
    elif suffix == ".jsonl":
        columns = pd.read_json(stream, lines=True).columns
    else:
        columns = pd.read_json(stream).columns
    return "id" in columns


def _load_csv_entries(content, filename):
    source_frame = pd.read_csv(
        io.BytesIO(content),
        dtype={"id": str},
        keep_default_na=False,
    )
    has_id_column = "id" in source_frame.columns
    marker = None
    if has_id_column:
        marker = f"__JOURNAL_STORE_ID_{uuid.uuid4().hex}__"
        source_frame["id"] = source_frame["id"].map(
            lambda value: value + marker if value else value
        )
        content = source_frame.to_csv(index=False).encode("utf-8")

    entries = ingest.load_entries(_NamedBytesIO(content, filename))
    if marker is not None:
        entries["id"] = entries["id"].map(
            lambda value: (
                value[:-len(marker)]
                if isinstance(value, str) and value.endswith(marker)
                else value
            )
        )
    return entries, has_id_column


def _normalize_imported_ids(entries, has_id_column):
    normalized = entries.copy()
    if not has_id_column:
        normalized["id"] = None
    else:
        normalized["id"] = normalized["id"].map(_clean_id)
    return normalized


def _id_conflicts(entries, existing_ids):
    supplied = entries["id"].dropna().tolist()
    seen = set()
    duplicates = set()
    for entry_id in supplied:
        if entry_id in seen:
            duplicates.add(entry_id)
        seen.add(entry_id)
    collisions = set(supplied).intersection(existing_ids)
    return sorted(duplicates), sorted(collisions)


def _next_entry_id(used_ids):
    highest = 0
    for entry_id in used_ids:
        match = _ENTRY_ID_PATTERN.fullmatch(entry_id)
        if match:
            highest = max(highest, int(match.group(1)))
    candidate_number = highest + 1
    while True:
        candidate = f"N{candidate_number:03d}"
        if candidate not in used_ids:
            return candidate
        candidate_number += 1


def _assign_missing_ids(entries, existing_ids):
    used_ids = set(existing_ids)
    used_ids.update(entry_id for entry_id in entries["id"] if entry_id is not None)
    generated = []
    for entry_id in entries["id"]:
        if entry_id is None:
            entry_id = _next_entry_id(used_ids)
            used_ids.add(entry_id)
            generated.append(entry_id)
        else:
            generated.append(entry_id)
    entries = entries.copy()
    entries["id"] = generated
    return entries


def _load_medical_records_csv(content):
    try:
        frame = pd.read_csv(
            io.BytesIO(content),
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Medical-record CSV is empty.") from exc

    missing = set(_MEDICAL_RECORD_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame.empty:
        raise ValueError("Medical-record CSV contains no records.")

    extra_columns = [
        column for column in frame.columns if column not in _MEDICAL_RECORD_COLUMNS
    ]
    records = []
    for row_number, row in enumerate(frame.to_dict(orient="records"), start=1):
        record_date = row["date"]
        try:
            Date.fromisoformat(record_date)
        except ValueError as exc:
            raise ValueError(
                f"Invalid date in medical-record CSV row {row_number + 1}: "
                f"{record_date!r}"
            ) from exc
        records.append({
            **{column: row[column] for column in _MEDICAL_RECORD_COLUMNS},
            "source_row": row_number,
            "additional_fields_json": json.dumps(
                {column: row[column] for column in extra_columns},
                ensure_ascii=False,
            ),
        })
    return records


class JournalStore:
    """Create and manage local working journals in a SQLite database."""

    def __init__(self, store_path=None):
        if store_path is None:
            store_path = config.OUT / "journal" / "journals.sqlite3"
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(_SCHEMA)
        self._ensure_manual_medical_record_schema()
        self._ensure_conversation_messages_schema()

    def _connect(self):
        connection = sqlite3.connect(self.store_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _ensure_conversation_messages_schema(self):
        with self._connection() as connection:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(conversation_messages)"
                )
            }
            if "created_at" in columns:
                return
            connection.execute(
                "ALTER TABLE conversation_messages ADD COLUMN created_at TEXT"
            )

    def _ensure_manual_medical_record_schema(self):
        required_columns = {
            "test_name",
            "result",
            "unit",
            "reference_range",
            "notes",
        }
        with self._connection() as connection:
            columns = {
                row["name"]: row
                for row in connection.execute(
                    "PRAGMA table_info(medical_records)"
                )
            }
            if (
                required_columns <= columns.keys()
                and not columns["source_id"]["notnull"]
                and not columns["source_row"]["notnull"]
            ):
                return

            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """
                    CREATE TABLE medical_records_manual (
                        record_id TEXT PRIMARY KEY
                            CHECK (length(record_id) > 0),
                        journal_id TEXT NOT NULL,
                        source_id TEXT,
                        source_row INTEGER
                            CHECK (source_row IS NULL OR source_row > 0),
                        date TEXT NOT NULL CHECK (date(date) IS NOT NULL),
                        source TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        findings TEXT NOT NULL,
                        plan_or_recommendation TEXT NOT NULL,
                        limitations_or_uncertainty TEXT NOT NULL,
                        additional_fields_json TEXT NOT NULL DEFAULT '{}',
                        imported_at TEXT NOT NULL,
                        test_name TEXT NOT NULL DEFAULT '',
                        result TEXT NOT NULL DEFAULT '',
                        unit TEXT NOT NULL DEFAULT '',
                        reference_range TEXT NOT NULL DEFAULT '',
                        notes TEXT NOT NULL DEFAULT '',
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
                    INSERT INTO medical_records_manual (
                        record_id, journal_id, source_id, source_row, date,
                        source, reason, findings, plan_or_recommendation,
                        limitations_or_uncertainty, additional_fields_json,
                        imported_at, test_name, result, unit, reference_range,
                        notes
                    )
                    SELECT record_id, journal_id, source_id, source_row, date,
                           source, reason, findings, plan_or_recommendation,
                           limitations_or_uncertainty, additional_fields_json,
                           imported_at, '', '', '', '', ''
                    FROM medical_records
                    """
                )
                connection.execute("DROP TABLE medical_records")
                connection.execute(
                    "ALTER TABLE medical_records_manual "
                    "RENAME TO medical_records"
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_medical_records_journal_date
                    ON medical_records(journal_id, date)
                    """
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def create_journal(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Journal name must not be empty.")
        timestamp = _now()
        journal = {
            "journal_id": uuid.uuid4().hex,
            "name": name,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO journals (journal_id, name, created_at, updated_at)
                VALUES (:journal_id, :name, :created_at, :updated_at)
                """,
                journal,
            )
        return journal

    def list_journals(self):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT j.journal_id, j.name, j.created_at, j.updated_at,
                       COUNT(DISTINCT e.entry_id) AS entry_count,
                       COUNT(DISTINCT s.source_id) AS source_count
                FROM journals AS j
                LEFT JOIN entries AS e ON e.journal_id = j.journal_id
                LEFT JOIN sources AS s ON s.journal_id = j.journal_id
                GROUP BY j.journal_id
                ORDER BY j.created_at, j.journal_id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_journal(self, journal_id):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def get_setting(self, key, default=None):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT setting_value FROM app_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
        return row["setting_value"] if row is not None else default

    def set_setting(self, key, value):
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Setting key must not be empty.")
        if not isinstance(value, str):
            raise TypeError("Setting value must be a string.")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO app_settings (setting_key, setting_value)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value
                """,
                (key, value),
            )

    def import_source(self, journal_id, file_or_path, original_filename=None):
        """Import once, preserving supplied IDs and recording source provenance."""
        is_folder = isinstance(file_or_path, (str, Path)) and Path(file_or_path).is_dir()
        if is_folder:
            files = _folder_files(file_or_path)
            filename = original_filename or Path(file_or_path).name
            checksum = _folder_checksum(files)
            source_format = "txt-folder"
        else:
            path = Path(file_or_path) if isinstance(file_or_path, (str, Path)) else None
            if path is not None:
                filename = original_filename or path.name
                suffix = path.suffix.lower()
                content = path.read_bytes()
            else:
                filename = (
                    original_filename
                    or getattr(file_or_path, "name", None)
                )
                if not isinstance(filename, str) or not filename:
                    raise ValueError("original_filename is required for uploaded files.")
                suffix = Path(filename).suffix.lower()
                content = _file_bytes(file_or_path)
            if suffix not in _SUPPORTED_SUFFIXES:
                raise ValueError(
                    "Use a .csv, .json, .jsonl file or a folder of dated .txt files."
                )
            checksum = hashlib.sha256(content).hexdigest()
            source_format = suffix[1:]

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")

                same_name = connection.execute(
                    """
                    SELECT * FROM sources
                    WHERE journal_id = ? AND original_filename = ?
                    """,
                    (journal_id, filename),
                ).fetchone()
                if same_name is not None:
                    if same_name["checksum"] == checksum:
                        connection.rollback()
                        return {
                            "status": "already_imported",
                            "journal_id": journal_id,
                            "source_id": same_name["source_id"],
                            "original_filename": filename,
                            "checksum": checksum,
                            "source_format": same_name["source_format"],
                            "entry_count": connection.execute(
                                "SELECT COUNT(*) FROM entries WHERE source_id = ?",
                                (same_name["source_id"],),
                            ).fetchone()[0],
                        }
                    connection.rollback()
                    return {
                        "status": "source_changed",
                        "journal_id": journal_id,
                        "original_filename": filename,
                        "existing": {
                            "source_id": same_name["source_id"],
                            "checksum": same_name["checksum"],
                            "imported_at": same_name["imported_at"],
                        },
                        "new_checksum": checksum,
                    }

                same_content = connection.execute(
                    """
                    SELECT * FROM sources
                    WHERE journal_id = ? AND checksum = ?
                    """,
                    (journal_id, checksum),
                ).fetchone()
                if same_content is not None:
                    connection.rollback()
                    return {
                        "status": "identical_content",
                        "journal_id": journal_id,
                        "original_filename": filename,
                        "existing_filename": same_content["original_filename"],
                        "source_id": same_content["source_id"],
                        "checksum": checksum,
                    }

                if is_folder:
                    entries = ingest.load_entries(file_or_path)
                    has_id_column = False
                elif suffix == ".csv":
                    entries, has_id_column = _load_csv_entries(content, filename)
                else:
                    has_id_column = _has_id_column(content, suffix)
                    entries = ingest.load_entries(_NamedBytesIO(content, filename))
                entries = _normalize_imported_ids(entries, has_id_column)

                existing_ids = {
                    row[0]
                    for row in connection.execute(
                        "SELECT entry_id FROM entries WHERE journal_id = ?",
                        (journal_id,),
                    )
                }
                duplicates, collisions = _id_conflicts(entries, existing_ids)
                if duplicates or collisions:
                    connection.rollback()
                    return {
                        "status": "invalid_ids",
                        "journal_id": journal_id,
                        "duplicate_ids": duplicates,
                        "colliding_ids": collisions,
                    }

                entries = _assign_missing_ids(entries, existing_ids)
                source_id = uuid.uuid4().hex
                imported_at = _now()
                connection.execute(
                    """
                    INSERT INTO sources (
                        source_id, journal_id, original_filename, checksum,
                        source_format, imported_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source_id,
                        journal_id,
                        filename,
                        checksum,
                        source_format,
                        imported_at,
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO entries (
                        journal_id, entry_id, source_id, date, text, source,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            journal_id,
                            str(row.id),
                            source_id,
                            row.date.isoformat(),
                            row.text,
                            row.source,
                            imported_at,
                            imported_at,
                        )
                        for row in entries.itertuples(index=False)
                    ],
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (imported_at, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise

        return {
            "status": "imported",
            "journal_id": journal_id,
            "source_id": source_id,
            "original_filename": filename,
            "checksum": checksum,
            "source_format": source_format,
            "entry_count": len(entries),
            "imported_at": imported_at,
        }

    def import_medical_records(
        self, journal_id, file_or_path, original_filename=None
    ):
        """Import structured medical-record CSV rows without creating journal entries."""
        path = Path(file_or_path) if isinstance(file_or_path, (str, Path)) else None
        if path is not None:
            filename = original_filename or path.name
            suffix = path.suffix.lower()
            content = path.read_bytes()
        else:
            filename = original_filename or getattr(file_or_path, "name", None)
            if not isinstance(filename, str) or not filename:
                raise ValueError("original_filename is required for uploaded files.")
            suffix = Path(filename).suffix.lower()
            content = _file_bytes(file_or_path)
        if suffix != ".csv":
            raise ValueError("Use a .csv file for structured medical records.")

        records = _load_medical_records_csv(content)
        checksum = hashlib.sha256(content).hexdigest()

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")

                same_name = connection.execute(
                    """
                    SELECT * FROM sources
                    WHERE journal_id = ? AND original_filename = ?
                    """,
                    (journal_id, filename),
                ).fetchone()
                if same_name is not None and same_name["checksum"] != checksum:
                    connection.rollback()
                    return {
                        "status": "source_changed",
                        "journal_id": journal_id,
                        "original_filename": filename,
                        "existing": {
                            "source_id": same_name["source_id"],
                            "checksum": same_name["checksum"],
                            "imported_at": same_name["imported_at"],
                        },
                        "new_checksum": checksum,
                    }

                same_content = connection.execute(
                    """
                    SELECT * FROM sources
                    WHERE journal_id = ? AND checksum = ?
                    """,
                    (journal_id, checksum),
                ).fetchone()
                existing_source = same_name or same_content
                if existing_source is not None:
                    existing_record_count = connection.execute(
                        """
                        SELECT COUNT(*) FROM medical_records
                        WHERE journal_id = ? AND source_id = ?
                        """,
                        (journal_id, existing_source["source_id"]),
                    ).fetchone()[0]
                    if existing_record_count:
                        connection.rollback()
                        return {
                            "status": (
                                "already_imported"
                                if same_name is not None
                                else "identical_content"
                            ),
                            "journal_id": journal_id,
                            "source_id": existing_source["source_id"],
                            "original_filename": filename,
                            "existing_filename": existing_source["original_filename"],
                            "checksum": checksum,
                            "source_format": existing_source["source_format"],
                            "record_count": existing_record_count,
                        }
                    source_id = existing_source["source_id"]
                else:
                    source_id = uuid.uuid4().hex
                    imported_at = _now()
                    connection.execute(
                        """
                        INSERT INTO sources (
                            source_id, journal_id, original_filename, checksum,
                            source_format, imported_at
                        ) VALUES (?, ?, ?, ?, 'csv', ?)
                        """,
                        (
                            source_id,
                            journal_id,
                            filename,
                            checksum,
                            imported_at,
                        ),
                    )

                imported_at = _now()
                connection.executemany(
                    """
                    INSERT INTO medical_records (
                        record_id, journal_id, source_id, source_row, date, source,
                        reason, findings, plan_or_recommendation,
                        limitations_or_uncertainty, additional_fields_json,
                        imported_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            uuid.uuid4().hex,
                            journal_id,
                            source_id,
                            record["source_row"],
                            record["date"],
                            record["source"],
                            record["reason"],
                            record["findings"],
                            record["plan_or_recommendation"],
                            record["limitations_or_uncertainty"],
                            record["additional_fields_json"],
                            imported_at,
                        )
                        for record in records
                    ],
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (imported_at, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise

        result = {
            "status": "imported",
            "journal_id": journal_id,
            "source_id": source_id,
            "original_filename": filename,
            "checksum": checksum,
            "source_format": "csv",
            "record_count": len(records),
            "imported_at": imported_at,
        }
        if existing_source is not None:
            result["existing_filename"] = existing_source["original_filename"]
        return result

    def list_medical_records(self, journal_id):
        """Return structured medical records belonging to one journal."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT m.record_id, m.journal_id, m.source_id, m.source_row,
                       m.date, m.source, m.reason, m.findings,
                       m.plan_or_recommendation, m.limitations_or_uncertainty,
                       m.additional_fields_json, m.imported_at, m.test_name,
                       m.result, m.unit, m.reference_range, m.notes,
                       s.original_filename
                FROM medical_records AS m
                LEFT JOIN sources AS s
                    ON s.source_id = m.source_id AND s.journal_id = m.journal_id
                WHERE m.journal_id = ?
                ORDER BY m.date, m.source_row, m.record_id
                """,
                (journal_id,),
            ).fetchall()
        records = [dict(row) for row in rows]
        for record in records:
            record["record_origin"] = (
                "imported" if record["source_id"] is not None else "manual"
            )
            record["additional_fields"] = json.loads(
                record.pop("additional_fields_json")
            )
        return records

    @staticmethod
    def _normalize_iso_date(record_date, label):
        if isinstance(record_date, datetime):
            record_date = record_date.date()
        elif isinstance(record_date, str):
            try:
                record_date = Date.fromisoformat(record_date)
            except ValueError as exc:
                raise ValueError(f"{label} must be an ISO date.") from exc
        if not isinstance(record_date, Date):
            raise ValueError(f"{label} must be a date or ISO date string.")
        return record_date

    @staticmethod
    def _normalize_optional_strings(fields):
        normalized = {}
        for field_name, value in fields:
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string.")
            normalized[field_name] = value.strip()
        return normalized

    def _insert_manual_medical_record(self, journal_id, record_date, fields):
        timestamp = _now()
        record = {
            "record_id": uuid.uuid4().hex,
            "journal_id": journal_id,
            "source_id": None,
            "source_row": None,
            "date": record_date.isoformat(),
            "source": fields.get("source", ""),
            "reason": fields.get("reason", ""),
            "findings": fields.get("findings", ""),
            "plan_or_recommendation": fields.get("plan_or_recommendation", ""),
            "limitations_or_uncertainty": fields.get(
                "limitations_or_uncertainty", ""
            ),
            "imported_at": timestamp,
            "test_name": fields.get("test_name", ""),
            "result": fields.get("result", ""),
            "unit": fields.get("unit", ""),
            "reference_range": fields.get("reference_range", ""),
            "notes": fields.get("notes", ""),
            "original_filename": None,
            "record_origin": "manual",
            "additional_fields": {},
        }
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                connection.execute(
                    """
                    INSERT INTO medical_records (
                        record_id, journal_id, source_id, source_row, date, source,
                        reason, findings, plan_or_recommendation,
                        limitations_or_uncertainty, additional_fields_json,
                        imported_at, test_name, result, unit, reference_range, notes
                    ) VALUES (?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["record_id"],
                        journal_id,
                        record["date"],
                        record["source"],
                        record["reason"],
                        record["findings"],
                        record["plan_or_recommendation"],
                        record["limitations_or_uncertainty"],
                        timestamp,
                        record["test_name"],
                        record["result"],
                        record["unit"],
                        record["reference_range"],
                        record["notes"],
                    ),
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (timestamp, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return record

    def add_medical_test_record(
        self,
        journal_id,
        record_date,
        test_name,
        result="",
        unit="",
        reference_range="",
        notes="",
    ):
        """Create a manual lab result or diagnostic-test record."""
        normalized_date = self._normalize_iso_date(record_date, "Medical test date")
        if not isinstance(test_name, str) or not test_name.strip():
            raise ValueError("Test name must not be empty.")
        values = self._normalize_optional_strings(
            (
                ("result", result),
                ("unit", unit),
                ("reference_range", reference_range),
                ("notes", notes),
            )
        )
        values["test_name"] = test_name.strip()
        return self._insert_manual_medical_record(
            journal_id, normalized_date, values
        )

    def add_appointment_record(
        self,
        journal_id,
        record_date,
        source="",
        reason="",
        findings="",
        plan_or_recommendation="",
        limitations_or_uncertainty="",
        notes="",
    ):
        """Create a manual appointment or consultation record in medical_records."""
        normalized_date = self._normalize_iso_date(record_date, "Appointment date")
        values = self._normalize_optional_strings(
            (
                ("source", source),
                ("reason", reason),
                ("findings", findings),
                ("plan_or_recommendation", plan_or_recommendation),
                ("limitations_or_uncertainty", limitations_or_uncertainty),
                ("notes", notes),
            )
        )
        if not any(values.values()):
            raise ValueError("Appointment details must not be empty.")
        return self._insert_manual_medical_record(
            journal_id, normalized_date, values
        )

    def add_medication_record(
        self,
        journal_id,
        record_date,
        medication_name,
        dose="",
        frequency="",
        status="",
        notes="",
    ):
        """Create a medication history record for one journal."""
        normalized_date = self._normalize_iso_date(record_date, "Medication date")
        if not isinstance(medication_name, str) or not medication_name.strip():
            raise ValueError("Medication name must not be empty.")
        values = self._normalize_optional_strings(
            (
                ("dose", dose),
                ("frequency", frequency),
                ("status", status),
                ("notes", notes),
            )
        )
        timestamp = _now()
        record = {
            "medication_id": uuid.uuid4().hex,
            "journal_id": journal_id,
            "date": normalized_date.isoformat(),
            "medication_name": medication_name.strip(),
            **values,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                connection.execute(
                    """
                    INSERT INTO medications (
                        medication_id, journal_id, date, medication_name,
                        dose, frequency, status, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["medication_id"],
                        journal_id,
                        record["date"],
                        record["medication_name"],
                        record["dose"],
                        record["frequency"],
                        record["status"],
                        record["notes"],
                        timestamp,
                        timestamp,
                    ),
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (timestamp, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return record

    def list_medications(self, journal_id):
        """Return medication history records belonging to one journal."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT medication_id, journal_id, date, medication_name,
                       dose, frequency, status, notes, created_at, updated_at
                FROM medications
                WHERE journal_id = ?
                ORDER BY date, created_at, medication_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def remove_medication_record(self, journal_id, medication_id):
        """Remove one medication record without affecting its journal's other records."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                cursor = connection.execute(
                    """
                    DELETE FROM medications
                    WHERE journal_id = ? AND medication_id = ?
                    """,
                    (journal_id, medication_id),
                )
                if cursor.rowcount:
                    connection.execute(
                        "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                        (_now(), journal_id),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return cursor.rowcount > 0

    def remove_medical_record(self, journal_id, record_id):
        """Remove one medical record without affecting its journal's other records."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                cursor = connection.execute(
                    """
                    DELETE FROM medical_records
                    WHERE journal_id = ? AND record_id = ?
                    """,
                    (journal_id, record_id),
                )
                if cursor.rowcount:
                    connection.execute(
                        "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                        (_now(), journal_id),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return cursor.rowcount > 0

    def add_research_document(
        self, journal_id, file_obj, original_filename=None
    ):
        """Store an original research document for one journal."""
        filename = original_filename or getattr(file_obj, "name", None)
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Research document filename must not be empty.")
        file_format = Path(filename).suffix.lower().lstrip(".")
        if f".{file_format}" not in _RESEARCH_DOCUMENT_FORMATS:
            raise ValueError("Research documents must be PDF, TXT, or Markdown.")

        content = _file_bytes(file_obj)
        if not content:
            raise ValueError("Research document must not be empty.")

        checksum = hashlib.sha256(content).hexdigest()
        uploaded_at = _now()
        document_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                existing = connection.execute(
                    """
                    SELECT document_id, journal_id, original_filename,
                           file_format, checksum, uploaded_at
                    FROM research_documents
                    WHERE journal_id = ? AND checksum = ?
                    """,
                    (journal_id, checksum),
                ).fetchone()
                if existing is not None:
                    connection.commit()
                    return {"status": "already_exists", **dict(existing)}

                connection.execute(
                    """
                    INSERT INTO research_documents (
                        document_id, journal_id, original_filename, file_format,
                        checksum, content, uploaded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        journal_id,
                        filename,
                        file_format,
                        checksum,
                        content,
                        uploaded_at,
                    ),
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (uploaded_at, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise

        return {
            "status": "uploaded",
            "document_id": document_id,
            "journal_id": journal_id,
            "original_filename": filename,
            "file_format": file_format,
            "checksum": checksum,
            "uploaded_at": uploaded_at,
        }

    def list_research_documents(self, journal_id):
        """Return upload metadata for documents belonging to one journal."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT document_id, journal_id, original_filename, file_format,
                       checksum, uploaded_at
                FROM research_documents
                WHERE journal_id = ?
                ORDER BY uploaded_at, original_filename, document_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def load_research_documents(self, journal_id):
        """Load stored document bytes for retrieval in one journal only."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT document_id, journal_id, original_filename, file_format,
                       checksum, content, uploaded_at
                FROM research_documents
                WHERE journal_id = ?
                ORDER BY uploaded_at, original_filename, document_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def remove_research_document(self, journal_id, document_id):
        """Remove one document only when it belongs to the supplied journal."""
        removed_at = _now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                cursor = connection.execute(
                    """
                    DELETE FROM research_documents
                    WHERE document_id = ? AND journal_id = ?
                    """,
                    (document_id, journal_id),
                )
                if cursor.rowcount:
                    connection.execute(
                        "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                        (removed_at, journal_id),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return cursor.rowcount > 0

    def append_entry(self, journal_id, date, text, source="journal"):
        if isinstance(date, datetime):
            date = date.date()
        elif isinstance(date, str):
            try:
                date = Date.fromisoformat(date)
            except ValueError as exc:
                raise ValueError("Entry date must be an ISO date.") from exc
        if not isinstance(date, Date):
            raise ValueError("Entry date must be a date or ISO date string.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Entry text must not be empty.")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Entry source must not be empty.")

        timestamp = _now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                existing = connection.execute(
                    "SELECT entry_id FROM entries WHERE journal_id = ?",
                    (journal_id,),
                ).fetchall()
                if connection.execute(
                    "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
                ).fetchone() is None:
                    raise ValueError(f"Journal not found: {journal_id}")
                used_ids = {row["entry_id"] for row in existing}
                entry_id = _next_entry_id(used_ids)
                connection.execute(
                    """
                    INSERT INTO entries (
                        journal_id, entry_id, source_id, date, text, source,
                        created_at, updated_at
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        journal_id,
                        entry_id,
                        date.isoformat(),
                        text.strip(),
                        source,
                        timestamp,
                        timestamp,
                    ),
                )
                connection.execute(
                    "UPDATE journals SET updated_at = ? WHERE journal_id = ?",
                    (timestamp, journal_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return {
            "status": "appended",
            "journal_id": journal_id,
            "entry_id": entry_id,
            "source_id": None,
            "date": date.isoformat(),
            "text": text.strip(),
            "source": source,
            "created_at": timestamp,
            "updated_at": timestamp,
        }

    def load_entries(self, journal_id):
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT entry_id AS id, date, text, source
                FROM entries
                WHERE journal_id = ?
                ORDER BY date, entry_id
                """,
                (journal_id,),
            ).fetchall()
        result = pd.DataFrame([dict(row) for row in rows], columns=_ENTRY_COLUMNS)
        if result.empty:
            result["date"] = pd.Series(dtype=object)
        else:
            result["date"] = pd.to_datetime(result["date"]).dt.date
        return result

    def list_entries(self, journal_id):
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT entry_id, journal_id, source_id, date, text, source,
                       created_at, updated_at
                FROM entries
                WHERE journal_id = ?
                ORDER BY date, entry_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_sources(self, journal_id):
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM journals WHERE journal_id = ?", (journal_id,)
            ).fetchone() is None:
                raise ValueError(f"Journal not found: {journal_id}")
            rows = connection.execute(
                """
                SELECT source_id, journal_id, original_filename, checksum,
                       source_format, imported_at
                FROM sources WHERE journal_id = ?
                ORDER BY imported_at, source_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]
