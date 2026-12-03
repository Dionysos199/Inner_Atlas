import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import conversation_store


def test_conversation_history_persists_in_order(tmp_path):
    conversation = conversation_store.create_conversation(store_dir=tmp_path)
    conversation_store.append_message(
        conversation["id"], "user", "When did this start?", store_dir=tmp_path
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

    assert restored["title"] == "When did this start?"
    assert [(message["role"], message["content"]) for message in restored["messages"]] == [
        ("user", "When did this start?"),
        ("assistant", "The journal mentions it in February."),
    ]
    assert restored["messages"][1]["source_ids"] == ["N012"]
    assert (tmp_path / "conversations.json").is_file()
    assert "snapshots" not in {path.name for path in tmp_path.iterdir()}


def test_conversation_deletion_removes_only_selected_record(tmp_path):
    first = conversation_store.create_conversation(store_dir=tmp_path)
    second = conversation_store.create_conversation(store_dir=tmp_path)

    conversation_store.delete_conversation(first["id"], store_dir=tmp_path)

    assert [item["id"] for item in conversation_store.list_conversations(tmp_path)] == [
        second["id"]
    ]


def test_conversation_store_rejects_invalid_messages(tmp_path):
    conversation = conversation_store.create_conversation(store_dir=tmp_path)

    with pytest.raises(ValueError, match="Message role"):
        conversation_store.append_message(
            conversation["id"], "system", "prompt", store_dir=tmp_path
        )
    with pytest.raises(ValueError, match="not be empty"):
        conversation_store.append_message(
            conversation["id"], "user", "  ", store_dir=tmp_path
        )
