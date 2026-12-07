import json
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
    assert conversation_store.get_conversation(
        "legacy-1", store_dir=tmp_path
    )["messages"][0]["content"] == "Old question"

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
