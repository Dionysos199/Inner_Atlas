"""SQLite persistence for conversations associated with individual journals."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

import config
import journal_store


_LEGACY_MIGRATION_ID = "conversations-json-v1"


def _database_path(store_dir=None):
    if store_dir is None:
        return config.OUT / "journal" / "journals.sqlite3"
    path = Path(store_dir)
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        return path
    return path / "journals.sqlite3"


def _legacy_path(store_dir=None):
    if store_dir is None:
        return config.OUT / "conversations" / "conversations.json"
    return Path(store_dir) / "conversations.json"


def _connect(store_dir=None):
    path = _database_path(store_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _read_legacy(path):
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    conversations = data.get("conversations") if isinstance(data, dict) else None
    if not isinstance(conversations, list):
        raise ValueError(f"Invalid conversation store: {path}")

    seen_ids = set()
    for conversation in conversations:
        if not isinstance(conversation, dict):
            raise ValueError(f"Invalid conversation record in {path}")
        conversation_id = conversation.get("id")
        messages = conversation.get("messages")
        if (
            not isinstance(conversation_id, str)
            or not conversation_id
            or conversation_id in seen_ids
            or not isinstance(conversation.get("title"), str)
            or not isinstance(messages, list)
            or not isinstance(conversation.get("created_at"), str)
            or not isinstance(conversation.get("updated_at"), str)
        ):
            raise ValueError(f"Invalid conversation record in {path}")
        seen_ids.add(conversation_id)
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not isinstance(message.get("source_ids", []), list)
                or not all(
                    isinstance(item, str)
                    for item in message.get("source_ids", [])
                )
            ):
                raise ValueError(f"Invalid message in conversation {conversation_id}")
    return conversations


def _ensure_store(store_dir=None):
    database_path = _database_path(store_dir)
    journal_store.JournalStore(store_path=database_path)
    legacy_path = _legacy_path(store_dir)
    connection = _connect(store_dir)
    try:
        migrated = connection.execute(
            "SELECT 1 FROM store_migrations WHERE migration_id = ?",
            (_LEGACY_MIGRATION_ID,),
        ).fetchone()
        if migrated is not None:
            return

        legacy_conversations = _read_legacy(legacy_path)
        connection.execute("BEGIN IMMEDIATE")
        for conversation in legacy_conversations:
            inserted = connection.execute(
                """
                INSERT OR IGNORE INTO conversations (
                    conversation_id, journal_id, title, created_at, updated_at
                ) VALUES (?, NULL, ?, ?, ?)
                """,
                (
                    conversation["id"],
                    conversation["title"],
                    conversation["created_at"],
                    conversation["updated_at"],
                ),
            )
            if inserted.rowcount:
                connection.executemany(
                    """
                    INSERT INTO conversation_messages (
                        conversation_id, position, role, content,
                        source_ids_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            conversation["id"],
                            position,
                            message["role"],
                            message["content"],
                            json.dumps(message.get("source_ids", [])),
                            (
                                message.get("created_at")
                                if isinstance(message.get("created_at"), str)
                                else None
                            ),
                        )
                        for position, message in enumerate(conversation["messages"])
                    ],
                )
        connection.execute(
            "INSERT INTO store_migrations (migration_id, completed_at) VALUES (?, ?)",
            (_LEGACY_MIGRATION_ID, datetime.now(timezone.utc).isoformat()),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def list_conversations(journal_id=None, include_unassigned=False, store_dir=None):
    """List conversations for one journal, optionally including legacy records."""
    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        if journal_id is None:
            rows = connection.execute(
                """
                SELECT conversation_id AS id, journal_id, title, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC, conversation_id
                """
            ).fetchall()
        elif include_unassigned:
            rows = connection.execute(
                """
                SELECT conversation_id AS id, journal_id, title, created_at, updated_at
                FROM conversations
                WHERE journal_id = ? OR journal_id IS NULL
                ORDER BY updated_at DESC, conversation_id
                """,
                (journal_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT conversation_id AS id, journal_id, title, created_at, updated_at
                FROM conversations
                WHERE journal_id = ?
                ORDER BY updated_at DESC, conversation_id
                """,
                (journal_id,),
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_conversation(conversation_id, store_dir=None):
    """Return one conversation and its ordered messages."""
    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        row = connection.execute(
            """
            SELECT conversation_id AS id, journal_id, title, created_at, updated_at
            FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conversation not found: {conversation_id}")
        conversation = dict(row)
        conversation["messages"] = [
            {
                "role": message["role"],
                "content": message["content"],
                "source_ids": json.loads(message["source_ids_json"]),
                "created_at": message["created_at"],
            }
            for message in connection.execute(
                """
                SELECT role, content, source_ids_json, created_at
                FROM conversation_messages
                WHERE conversation_id = ?
                ORDER BY position
                """,
                (conversation_id,),
            )
        ]
        return conversation
    finally:
        connection.close()


def create_conversation(journal_id, store_dir=None):
    """Create and persist a new conversation bound to an existing journal."""
    _ensure_store(store_dir)
    timestamp = datetime.now(timezone.utc).isoformat()
    conversation = {
        "id": uuid.uuid4().hex,
        "journal_id": journal_id,
        "title": "New conversation",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
    }
    connection = _connect(store_dir)
    try:
        connection.execute(
            """
            INSERT INTO conversations (
                conversation_id, journal_id, title, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                conversation["id"],
                journal_id,
                conversation["title"],
                timestamp,
                timestamp,
            ),
        )
        connection.commit()
        return conversation
    except sqlite3.IntegrityError as exc:
        connection.rollback()
        raise ValueError(f"Could not create conversation for journal {journal_id}.") from exc
    finally:
        connection.close()


def append_message(conversation_id, role, content, source_ids=None, store_dir=None):
    """Append one message and persist the full conversation history."""
    if role not in {"user", "assistant"}:
        raise ValueError("Message role must be 'user' or 'assistant'.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must not be empty.")
    if source_ids is not None and (
        not isinstance(source_ids, list)
        or not all(isinstance(source_id, str) for source_id in source_ids)
    ):
        raise ValueError("Source IDs must be a list of strings.")

    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        connection.execute("BEGIN IMMEDIATE")
        conversation = connection.execute(
            """
            SELECT title FROM conversations WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()
        if conversation is None:
            raise ValueError(f"Conversation not found: {conversation_id}")
        position = connection.execute(
            """
            SELECT COALESCE(MAX(position), -1) + 1
            FROM conversation_messages WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()[0]
        timestamp = datetime.now(timezone.utc).isoformat()
        connection.execute(
            """
            INSERT INTO conversation_messages (
                conversation_id, position, role, content, source_ids_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                position,
                role,
                content,
                json.dumps(source_ids or []),
                timestamp,
            ),
        )
        title = conversation["title"]
        if role == "user" and title == "New conversation":
            normalized = " ".join(content.split())
            title = normalized if len(normalized) <= 60 else normalized[:57] + "..."
        connection.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (title, timestamp, conversation_id),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return get_conversation(conversation_id, store_dir)


def rename_conversation(conversation_id, title, store_dir=None):
    """Update a conversation title without changing its journal association."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Conversation title must not be empty.")
    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        cursor = connection.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (
                title.strip(),
                datetime.now(timezone.utc).isoformat(),
                conversation_id,
            ),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Conversation not found: {conversation_id}")
        connection.commit()
    finally:
        connection.close()


def assign_conversation(conversation_id, journal_id, store_dir=None):
    """Associate an unassigned legacy conversation; never transfer an assigned one."""
    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        cursor = connection.execute(
            """
            UPDATE conversations
            SET journal_id = ?, updated_at = ?
            WHERE conversation_id = ? AND journal_id IS NULL
            """,
            (
                journal_id,
                datetime.now(timezone.utc).isoformat(),
                conversation_id,
            ),
        )
        if cursor.rowcount == 0:
            row = connection.execute(
                "SELECT journal_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Conversation not found: {conversation_id}")
            raise ValueError("Conversation is already assigned to a journal.")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_conversation(conversation_id, store_dir=None):
    """Delete exactly one SQLite conversation and its messages."""
    _ensure_store(store_dir)
    connection = _connect(store_dir)
    try:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Conversation not found: {conversation_id}")
        connection.commit()
    finally:
        connection.close()
