from datetime import datetime, timezone
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import conversation_store
import journal_store


def _journal(tmp_path, name="Test journal"):
    store = journal_store.JournalStore(store_path=tmp_path / "journals.sqlite3")
    return store.create_journal(name)


def test_conversation_history_persists_in_order_and_is_journal_scoped(tmp_path):
    first = _journal(tmp_path, "First journal")
    second = _journal(tmp_path, "Second journal")
    conversation = conversation_store.create_conversation(
        first["journal_id"], store_dir=tmp_path
    )
    conversation_store.append_message(
        conversation["id"],
        "user",
        "When did this start?",
        store_dir=tmp_path,
    )
    conversation_store.append_message(
        conversation["id"],
        "assistant",
        "The journal mentions it in February.",
        source_ids=["N012"],
        store_dir=tmp_path,
    )

    restored = conversation_store.get_conversation(
        conversation["id"], store_dir=tmp_path
    )

    assert restored["journal_id"] == first["journal_id"]
    assert restored["title"] == "When did this start?"
    assert [(message["role"], message["content"]) for message in restored["messages"]] == [
        ("user", "When did this start?"),
        ("assistant", "The journal mentions it in February."),
    ]
    assert restored["messages"][1]["source_ids"] == ["N012"]
    for message in restored["messages"]:
        parsed_timestamp = datetime.fromisoformat(message["created_at"])
        assert parsed_timestamp.tzinfo is not None
        assert parsed_timestamp.utcoffset() == timezone.utc.utcoffset(None)
    assert [item["id"] for item in conversation_store.list_conversations(
        journal_id=first["journal_id"], store_dir=tmp_path
    )] == [conversation["id"]]
    assert conversation_store.list_conversations(
        journal_id=second["journal_id"], store_dir=tmp_path
    ) == []


def test_legacy_conversations_migrate_unassigned_and_require_explicit_assignment(
    tmp_path,
):
    first = _journal(tmp_path, "First journal")
    legacy = {
        "conversations": [
            {
                "id": "legacy-1",
                "title": "Old discussion",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "messages": [
                    {
                        "role": "user",
                        "content": "Old question",
                        "source_ids": [],
                    }
                ],
            }
        ]
    }
    legacy_path = tmp_path / "conversations.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")

    assert conversation_store.list_conversations(
        journal_id=first["journal_id"], store_dir=tmp_path
    ) == []
    unassigned = conversation_store.list_conversations(store_dir=tmp_path)
    assert [(item["id"], item["journal_id"]) for item in unassigned] == [
        ("legacy-1", None)
    ]
    legacy_restored = conversation_store.get_conversation(
        "legacy-1", store_dir=tmp_path
    )
    assert legacy_restored["messages"][0]["content"] == "Old question"
    assert legacy_restored["messages"][0]["created_at"] is None

    conversation_store.assign_conversation(
        "legacy-1", first["journal_id"], store_dir=tmp_path
    )

    assert [item["id"] for item in conversation_store.list_conversations(
        journal_id=first["journal_id"], store_dir=tmp_path
    )] == ["legacy-1"]
    assert legacy_path.is_file()
    with pytest.raises(ValueError, match="already assigned"):
        conversation_store.assign_conversation(
            "legacy-1", first["journal_id"], store_dir=tmp_path
        )
    conversation_store.delete_conversation("legacy-1", store_dir=tmp_path)
    assert conversation_store.list_conversations(store_dir=tmp_path) == []
    assert legacy_path.is_file()


def test_conversation_rename_and_deletion_only_affect_selected_record(tmp_path):
    journal = _journal(tmp_path)
    first = conversation_store.create_conversation(
        journal["journal_id"], store_dir=tmp_path
    )
    second = conversation_store.create_conversation(
        journal["journal_id"], store_dir=tmp_path
    )

    conversation_store.rename_conversation(
        first["id"], "Updated title", store_dir=tmp_path
    )
    conversation_store.delete_conversation(first["id"], store_dir=tmp_path)

    assert [item["id"] for item in conversation_store.list_conversations(
        journal_id=journal["journal_id"], store_dir=tmp_path
    )] == [second["id"]]
    with pytest.raises(ValueError, match="not found"):
        conversation_store.get_conversation(first["id"], store_dir=tmp_path)


def test_conversation_store_rejects_invalid_messages(tmp_path):
    journal = _journal(tmp_path)
    conversation = conversation_store.create_conversation(
        journal["journal_id"], store_dir=tmp_path
    )

    with pytest.raises(ValueError, match="Message role"):
        conversation_store.append_message(
            conversation["id"], "system", "prompt", store_dir=tmp_path
        )
    with pytest.raises(ValueError, match="not be empty"):
        conversation_store.append_message(
            conversation["id"], "user", "  ", store_dir=tmp_path
        )


def test_existing_conversation_messages_table_migrates_without_losing_messages(
    tmp_path,
):
    journal = _journal(tmp_path)
    conversation = conversation_store.create_conversation(
        journal["journal_id"], store_dir=tmp_path
    )
    db_path = tmp_path / "journals.sqlite3"
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DROP TABLE conversation_messages")
        connection.execute(
            """
            CREATE TABLE conversation_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                position INTEGER NOT NULL CHECK (position >= 0),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                source_ids_json TEXT NOT NULL DEFAULT '[]',
                UNIQUE (conversation_id, position),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            INSERT INTO conversation_messages (
                conversation_id, position, role, content, source_ids_json
            ) VALUES (?, 0, 'user', 'Historical message', '[]')
            """,
            (conversation["id"],),
        )
        connection.commit()
    finally:
        connection.close()

    migrated = conversation_store.get_conversation(
        conversation["id"], store_dir=tmp_path
    )
    assert migrated["messages"] == [
        {
            "role": "user",
            "content": "Historical message",
            "source_ids": [],
            "created_at": None,
        }
    ]

    updated = conversation_store.append_message(
        conversation["id"],
        "assistant",
        "Follow-up answer",
        source_ids=["N001"],
        store_dir=tmp_path,
    )
    assert [message["content"] for message in updated["messages"]] == [
        "Historical message",
        "Follow-up answer",
    ]
    assert updated["messages"][0]["created_at"] is None
    assert datetime.fromisoformat(updated["messages"][1]["created_at"]).tzinfo is not None
