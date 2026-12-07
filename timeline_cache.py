"""Local persistence and incremental extraction for journal timelines."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import time
import uuid

import config
import extract
import timeline


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_json(path, value):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _persist_snapshot(snapshot_csv, snapshot_metadata, timeline_df, metadata):
    temporary_csv = snapshot_csv.with_suffix(".csv.tmp")
    timeline.save_timeline(timeline_df, temporary_csv)
    temporary_csv.replace(snapshot_csv)
    _write_json(snapshot_metadata, metadata)


def _snapshot_paths(snapshot_id, snapshots_dir):
    if not isinstance(snapshot_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", snapshot_id):
        raise ValueError("Invalid snapshot ID.")
    return (
        snapshots_dir / f"{snapshot_id}.csv",
        snapshots_dir / f"{snapshot_id}.json",
    )


def _new_snapshot_id(journal_hash, snapshots_dir):
    csv_path, metadata_path = _snapshot_paths(journal_hash, snapshots_dir)
    if not csv_path.exists() and not metadata_path.exists():
        return journal_hash
    while True:
        candidate = f"{journal_hash}-{uuid.uuid4().hex[:8]}"
        csv_path, metadata_path = _snapshot_paths(candidate, snapshots_dir)
        if not csv_path.exists() and not metadata_path.exists():
            return candidate


def _metadata_compatibility(metadata, prompt, model, journal_id=None):
    stored_prompt = metadata.get("prompt_version", metadata.get("prompt"))
    stored_model = metadata.get("model_id", metadata.get("model"))
    completed = metadata.get("completed")
    fingerprints = metadata.get("input_fingerprints")
    expected_ids = metadata.get("expected_entry_ids")
    expected_count = metadata.get("expected_entries")
    if (
        metadata.get("schema_version") != 2
        or not isinstance(stored_prompt, str)
        or not isinstance(stored_model, str)
        or not isinstance(completed, dict)
        or not isinstance(fingerprints, dict)
        or not isinstance(expected_ids, list)
        or not isinstance(expected_count, int)
        or len(expected_ids) != expected_count
        or set(expected_ids) != set(fingerprints)
        or not set(completed).issubset(fingerprints)
    ):
        return "unknown"
    if stored_prompt != prompt or stored_model != model:
        return "incompatible"
    if journal_id is not None:
        stored_journal_id = metadata.get("journal_id")
        if stored_journal_id is None:
            return "unknown"
        if stored_journal_id != journal_id:
            return "incompatible"
    return "compatible"


def _archive_status(metadata):
    if metadata.get("schema_version") != 2:
        return "unknown"
    status = metadata.get("status")
    completed = metadata.get("completed")
    expected = metadata.get("expected_entries")
    completed_count = len(completed) if isinstance(completed, dict) else None
    if status == "completed":
        if isinstance(expected, int) and completed_count == expected:
            return "completed"
        return "incomplete"
    if status in {"in_progress", "interrupted"}:
        return "interrupted"
    if status == "incomplete":
        return "incomplete"
    return "unknown"


def _snapshot_identity(entries_df, prompt, model, journal_id=None):
    records = []
    fingerprints = {}
    entry_ids = []
    for _, row in entries_df.iterrows():
        entry_id = str(row["id"])
        fingerprint = _digest({
            "id": entry_id,
            "date": str(row["date"]),
            "text": str(row["text"]),
            "source": str(row["source"]),
            "prompt": prompt,
            "model": model,
        })
        records.append((entry_id, fingerprint))
        fingerprints[entry_id] = fingerprint
        entry_ids.append(entry_id)

    identity = (
        _digest({"journal_id": journal_id, "entries": records})
        if journal_id is not None
        else _digest(records)
    )
    return fingerprints, len(entry_ids) == len(set(entry_ids)), identity


def load_cached_timeline(
    entries_df,
    prompt="v1",
    cache_dir=None,
    model_id=None,
    snapshot_id=None,
    journal_id=None,
):
    """Load an exact cached timeline only from an explicitly selected archive."""
    cache_dir = Path(cache_dir) if cache_dir is not None else config.OUT / "timeline_cache"
    snapshots_dir = cache_dir / "snapshots"
    if snapshot_id is None:
        return None
    model = model_id or config.LLM_MODEL
    fingerprints, unique_ids, _ = _snapshot_identity(
        entries_df, prompt, model, journal_id
    )

    snapshot_csv, snapshot_metadata = _snapshot_paths(snapshot_id, snapshots_dir)
    if not unique_ids or not snapshot_csv.exists() or not snapshot_metadata.exists():
        return None

    metadata = json.loads(snapshot_metadata.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or _metadata_compatibility(metadata, prompt, model, journal_id)
        != "compatible"
        or metadata.get("completed") != fingerprints
    ):
        return None
    return timeline.load_timeline(snapshot_csv)


def list_snapshots(cache_dir=None, journal_id=None):
    """Return metadata for complete snapshot CSV/JSON pairs without changing them."""
    cache_dir = Path(cache_dir) if cache_dir is not None else config.OUT / "timeline_cache"
    snapshots_dir = cache_dir / "snapshots"
    if not snapshots_dir.exists():
        return []

    snapshots = []
    for snapshot_csv in snapshots_dir.glob("*.csv"):
        snapshot_metadata = snapshot_csv.with_suffix(".json")
        if not snapshot_metadata.is_file():
            continue

        metadata = json.loads(snapshot_metadata.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid snapshot metadata: {snapshot_metadata}")
        snapshot_journal_id = metadata.get("journal_id")
        if (
            journal_id is not None
            and snapshot_journal_id not in {None, journal_id}
        ):
            continue
        completed = metadata.get("completed")
        modified_at = datetime.fromtimestamp(
            snapshot_csv.stat().st_mtime, tz=timezone.utc
        )
        snapshots.append({
            "snapshot_id": snapshot_csv.stem,
            "journal_id": snapshot_journal_id,
            "unassigned": snapshot_journal_id is None,
            "csv_path": snapshot_csv,
            "event_count": len(timeline.load_timeline(snapshot_csv)),
            "completed_entries": len(completed) if isinstance(completed, dict) else None,
            "expected_entries": metadata.get("expected_entries"),
            "prompt_version": metadata.get("prompt_version", metadata.get("prompt")),
            "model_id": metadata.get("model_id", metadata.get("model")),
            "status": _archive_status(metadata),
            "snapshot_date": modified_at,
        })

    return sorted(
        snapshots,
        key=lambda snapshot: snapshot["snapshot_date"],
        reverse=True,
    )


def find_cached_snapshot(
    entries_df,
    prompt="v1",
    model_id=None,
    journal_id=None,
    cache_dir=None,
):
    """Find a completed exact snapshot without invoking extraction."""
    model = model_id or config.LLM_MODEL
    fingerprints, unique_ids, _ = _snapshot_identity(
        entries_df, prompt, model, journal_id
    )
    if not unique_ids or journal_id is None:
        return None

    snapshots_dir = (
        Path(cache_dir) if cache_dir is not None else config.OUT / "timeline_cache"
    ) / "snapshots"
    for snapshot in list_snapshots(cache_dir, journal_id=journal_id):
        if snapshot["unassigned"]:
            continue
        _, metadata_path = _snapshot_paths(snapshot["snapshot_id"], snapshots_dir)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        csv_path, _ = _snapshot_paths(snapshot["snapshot_id"], snapshots_dir)
        if (
            isinstance(metadata, dict)
            and _metadata_compatibility(metadata, prompt, model, journal_id)
            == "compatible"
            and metadata.get("status") == "completed"
            and metadata.get("input_fingerprints") == fingerprints
            and metadata.get("completed") == fingerprints
            and csv_path.is_file()
        ):
            return snapshot
    return None


def load_snapshot(snapshot_csv):
    """Load the selected snapshot CSV without invoking extraction."""
    return timeline.load_timeline(snapshot_csv)


def delete_snapshot(snapshot_id, cache_dir=None):
    """Delete only the selected archive's CSV and JSON files."""
    cache_dir = Path(cache_dir) if cache_dir is not None else config.OUT / "timeline_cache"
    snapshots_dir = cache_dir / "snapshots"
    snapshot_csv, snapshot_metadata = _snapshot_paths(snapshot_id, snapshots_dir)
    existing_files = [path for path in (snapshot_csv, snapshot_metadata) if path.is_file()]
    if not existing_files:
        raise ValueError(f"Snapshot not found: {snapshot_id}")
    for path in existing_files:
        path.unlink()


def extract_or_load(
    entries_df,
    prompt="v1",
    cache_dir=None,
    extract_fn=None,
    model_id=None,
    snapshot_id=None,
    journal_id=None,
    force_rebuild=False,
):
    """Extract into a new archive or resume from the explicitly selected archive."""
    cache_dir = Path(cache_dir) if cache_dir is not None else config.OUT / "timeline_cache"
    snapshots_dir = cache_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    model = model_id or config.LLM_MODEL
    fingerprints, unique_ids, journal_hash = _snapshot_identity(
        entries_df, prompt, model, journal_id
    )
    if snapshot_id is None and not force_rebuild and journal_id is not None:
        candidates = list_snapshots(cache_dir, journal_id=journal_id)
        for candidate in candidates:
            if candidate["unassigned"]:
                continue
            _, candidate_metadata_path = _snapshot_paths(
                candidate["snapshot_id"], snapshots_dir
            )
            candidate_metadata = json.loads(
                candidate_metadata_path.read_text(encoding="utf-8")
            )
            if (
                not isinstance(candidate_metadata, dict)
                or _metadata_compatibility(
                    candidate_metadata, prompt, model, journal_id
                )
                != "compatible"
                or candidate_metadata.get("input_fingerprints") != fingerprints
            ):
                continue
            candidate_csv, _ = _snapshot_paths(
                candidate["snapshot_id"], snapshots_dir
            )
            if not candidate_csv.is_file():
                continue
            if (
                candidate_metadata.get("status") == "completed"
                and candidate_metadata.get("completed") == fingerprints
            ):
                return {
                    "timeline": timeline.load_timeline(candidate_csv),
                    "action": "loaded",
                    "reused_entries": len(fingerprints),
                    "processed_entries": 0,
                    "statuses": {},
                    "snapshot_id": candidate["snapshot_id"],
                    "compatibility": "compatible",
                }
            snapshot_id = candidate["snapshot_id"]
            break
    previous_metadata = None
    previous_timeline = None
    source_snapshot_id = None
    compatibility = "not_selected"
    if snapshot_id is not None:
        source_csv, source_metadata_path = _snapshot_paths(snapshot_id, snapshots_dir)
        if not source_csv.is_file() or not source_metadata_path.is_file():
            raise ValueError(f"Snapshot not found or incomplete: {snapshot_id}")
        candidate_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(candidate_metadata, dict):
            raise ValueError(f"Invalid snapshot metadata: {source_metadata_path}")
        compatibility = _metadata_compatibility(
            candidate_metadata, prompt, model, journal_id
        )
        if compatibility == "compatible":
            previous_metadata = candidate_metadata
            previous_timeline = timeline.load_timeline(source_csv)
            source_snapshot_id = snapshot_id

    previous_completed = (
        previous_metadata.get("completed", {})
        if previous_metadata and isinstance(previous_metadata.get("completed"), dict)
        else {}
    )
    reusable_ids = {
        entry_id
        for entry_id, fingerprint in fingerprints.items()
        if unique_ids and previous_completed.get(entry_id) == fingerprint
    }

    if previous_timeline is not None and reusable_ids:
        reused_events = previous_timeline[
            previous_timeline["entry_id"].astype(str).isin(reusable_ids)
        ].to_dict(orient="records")
    else:
        reused_events = []

    same_input = bool(
        previous_metadata
        and previous_metadata.get("input_fingerprints") == fingerprints
    )
    if source_snapshot_id is not None and same_input:
        target_snapshot_id = source_snapshot_id
    else:
        target_snapshot_id = _new_snapshot_id(journal_hash, snapshots_dir)
    snapshot_csv, snapshot_metadata_path = _snapshot_paths(
        target_snapshot_id, snapshots_dir
    )

    changed_entries = entries_df[
        ~entries_df["id"].astype(str).isin(reusable_ids)
    ]
    extractor = extract_fn or extract.extract_all
    completed = {
        entry_id: fingerprints[entry_id]
        for entry_id in reusable_ids
    }
    statuses = {}
    metadata_statuses = {}
    if previous_metadata:
        old_statuses = previous_metadata.get("statuses")
        if isinstance(old_statuses, dict):
            metadata_statuses = {
                entry_id: status
                for entry_id, status in old_statuses.items()
                if entry_id in fingerprints and entry_id not in reusable_ids
            }
    metadata = {
        "schema_version": 2,
        "journal_id": journal_id,
        "prompt_version": prompt,
        "model_id": model,
        "expected_entries": len(fingerprints),
        "expected_entry_ids": list(fingerprints),
        "input_fingerprints": fingerprints,
        "completed": completed,
        "statuses": metadata_statuses,
        "status": "in_progress",
        "created_at": (
            previous_metadata.get("created_at")
            if same_input and previous_metadata
            else datetime.now(timezone.utc).isoformat()
        ),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source_snapshot_id": source_snapshot_id,
        "source_compatibility": compatibility,
    }
    new_events = []
    processed_entries = 0

    if not same_input:
        existing_ids = {snapshot_csv.stem for snapshot_csv in snapshots_dir.glob("*.csv")}
        if target_snapshot_id not in existing_ids:
            _persist_snapshot(
                snapshot_csv,
                snapshot_metadata_path,
                timeline.to_timeline(reused_events),
                metadata,
            )
    else:
        metadata["status"] = "in_progress"
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(snapshot_metadata_path, metadata)

    try:
        for position in range(len(changed_entries)):
            batch = changed_entries.iloc[[position]]
            batch_events, batch_statuses = extractor(batch, prompt=prompt)
            new_events.extend(batch_events)
            normalized_statuses = {
                str(entry_id): status
                for entry_id, status in batch_statuses.items()
            }
            processed_entries += len(batch)
            statuses.update(normalized_statuses)
            metadata_statuses.update(normalized_statuses)
            for entry_id, status in normalized_statuses.items():
                if status == "ok" and entry_id in fingerprints:
                    completed[entry_id] = fingerprints[entry_id]

            metadata["completed"] = completed
            metadata["statuses"] = metadata_statuses
            metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
            timeline_df = timeline.to_timeline(reused_events + new_events)
            _persist_snapshot(
                snapshot_csv, snapshot_metadata_path, timeline_df, metadata
            )

            rate_limited = any(
                isinstance(status, str) and status.startswith("error: HTTP 429")
                for status in normalized_statuses.values()
            )
            if rate_limited:
                entry_id = str(batch.iloc[0]["id"])
                pause_status = (
                    f"paused: not attempted after repeated HTTP 429 on {entry_id}"
                )
                for _, pending_row in changed_entries.iloc[position + 1:].iterrows():
                    pending_id = str(pending_row["id"])
                    statuses[pending_id] = pause_status
                    metadata_statuses[pending_id] = pause_status
                break

            if (
                position + 1 < len(changed_entries)
                and config.EXTRACTION_REQUEST_DELAY_SECONDS > 0
            ):
                time.sleep(config.EXTRACTION_REQUEST_DELAY_SECONDS)
    except Exception:
        metadata["completed"] = completed
        metadata["statuses"] = metadata_statuses
        metadata["status"] = "interrupted"
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(snapshot_metadata_path, metadata)
        raise

    if changed_entries.empty:
        timeline_df = timeline.to_timeline(reused_events)
        _persist_snapshot(
            snapshot_csv, snapshot_metadata_path, timeline_df, metadata
        )

    metadata["status"] = (
        "completed"
        if unique_ids and len(completed) == len(fingerprints)
        else "incomplete"
    )
    metadata["completed"] = completed
    metadata["statuses"] = metadata_statuses
    metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(snapshot_metadata_path, metadata)

    return {
        "timeline": timeline_df,
        "action": (
            "loaded"
            if same_input and changed_entries.empty
            else "updated" if reusable_ids else "extracted"
        ),
        "reused_entries": len(reusable_ids),
        "processed_entries": processed_entries,
        "statuses": statuses,
        "snapshot_id": target_snapshot_id,
        "compatibility": compatibility,
    }
