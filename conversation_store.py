"""Local persistence for chat conversations, separate from extraction archives."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import config


def _store_path(store_dir=None):
    directory = Path(store_dir) if store_dir is not None else config.OUT / "conversations"
    return directory / "conversations.json"


def _read_conversations(store_dir=None):
    path = _store_path(store_dir)
    if not path.exists():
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
                or not all(isinstance(item, str) for item in message.get("source_ids", []))
            ):
                raise ValueError(f"Invalid message in conversation {conversation_id}")
    return conversations


def _write_conversations(conversations, store_dir=None):
    path = _store_path(store_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps({"conversations": conversations}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def list_conversations(store_dir=None):
    """Return conversations ordered by their most recent update."""
    conversations = _read_conversations(store_dir)
    return sorted(
        conversations,
        key=lambda conversation: conversation["updated_at"],
        reverse=True,
    )


def get_conversation(conversation_id, store_dir=None):
    """Return the selected conversation or raise when it no longer exists."""
    for conversation in _read_conversations(store_dir):
        if conversation["id"] == conversation_id:
            return conversation
    raise ValueError(f"Conversation not found: {conversation_id}")


def create_conversation(store_dir=None):
    """Create and persist a new empty conversation."""
    timestamp = datetime.now(timezone.utc).isoformat()
    conversation = {
        "id": uuid.uuid4().hex,
        "title": "New conversation",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
    }
    conversations = _read_conversations(store_dir)
    conversations.append(conversation)
    _write_conversations(conversations, store_dir)
    return conversation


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

    conversations = _read_conversations(store_dir)
    for conversation in conversations:
        if conversation["id"] != conversation_id:
            continue
        conversation["messages"].append({
            "role": role,
            "content": content,
            "source_ids": source_ids or [],
        })
        if role == "user" and conversation["title"] == "New conversation":
            title = " ".join(content.split())
            conversation["title"] = title if len(title) <= 60 else title[:57] + "..."
        conversation["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_conversations(conversations, store_dir)
        return conversation
    raise ValueError(f"Conversation not found: {conversation_id}")


def delete_conversation(conversation_id, store_dir=None):
    """Delete exactly one conversation record."""
    conversations = _read_conversations(store_dir)
    remaining = [
        conversation
        for conversation in conversations
        if conversation["id"] != conversation_id
    ]
    if len(remaining) == len(conversations):
        raise ValueError(f"Conversation not found: {conversation_id}")
    _write_conversations(remaining, store_dir)
