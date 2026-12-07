import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import timeline_cache


@pytest.fixture(autouse=True)
def disable_extraction_delay(monkeypatch):
    monkeypatch.setattr(
        timeline_cache.config, "EXTRACTION_REQUEST_DELAY_SECONDS", 0.0
    )


def _entries():
    return pd.DataFrame([
        {
            "id": "N001",
            "date": date(2026, 2, 10),
            "text": "Synthetic entry one",
            "source": "journal",
        },
        {
            "id": "N002",
            "date": date(2026, 2, 11),
            "text": "Synthetic entry two",
            "source": "journal",
        },
    ])


def _extractor(calls):
    def run(entries_df, prompt="v1"):
        ids = entries_df["id"].astype(str).tolist()
        calls.append(ids)
        events = [{
            "event_id": f"{row.id}.1",
            "entry_id": str(row.id),
            "date": row.date.isoformat(),
            "event_type": "symptom",
            "name": row.text,
            "source_quote": row.text,
            "prompt": prompt,
        } for row in entries_df.itertuples()]
        return events, {entry_id: "ok" for entry_id in ids}

    return run


def test_resume_requires_selected_archive_and_matching_configuration(tmp_path):
    entries = _entries()
    calls = []
    original = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        extract_fn=_extractor(calls),
    )
    original_paths = [
        tmp_path / "snapshots" / f"{original['snapshot_id']}{suffix}"
        for suffix in (".csv", ".json")
    ]
    original_contents = [path.read_bytes() for path in original_paths]

    unselected = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        extract_fn=_extractor(calls),
    )
    incompatible = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-b",
        snapshot_id=original["snapshot_id"],
        extract_fn=_extractor(calls),
    )

    assert unselected["reused_entries"] == 0
    assert incompatible["compatibility"] == "incompatible"
    assert incompatible["reused_entries"] == 0
    assert calls == [["N001"], ["N002"]] * 3
    assert [path.read_bytes() for path in original_paths] == original_contents


def test_selected_compatible_archive_reuses_unchanged_entries_without_overwrite(tmp_path):
    entries = _entries()
    calls = []
    original = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        extract_fn=_extractor(calls),
    )
    original_csv = tmp_path / "snapshots" / f"{original['snapshot_id']}.csv"
    original_contents = original_csv.read_bytes()

    changed = entries.copy()
    changed.loc[changed["id"] == "N002", "text"] = "Changed synthetic entry"
    resumed = timeline_cache.extract_or_load(
        changed,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        snapshot_id=original["snapshot_id"],
        extract_fn=_extractor(calls),
    )

    assert resumed["compatibility"] == "compatible"
    assert resumed["reused_entries"] == 1
    assert resumed["processed_entries"] == 1
    assert calls == [["N001"], ["N002"], ["N002"]]
    assert resumed["snapshot_id"] != original["snapshot_id"]
    assert original_csv.read_bytes() == original_contents
    assert set(resumed["timeline"]["source_quote"]) == {
        "Synthetic entry one",
        "Changed synthetic entry",
    }


def test_legacy_archive_configuration_is_unknown_and_not_reused(tmp_path):
    snapshots_dir = tmp_path / "snapshots"
    snapshots_dir.mkdir()
    timeline_cache._write_json(
        snapshots_dir / "legacy.json",
        {
            "completed": {"N001": "old fingerprint"},
            "prompt_version": "v1",
            "model_id": "provider:model-a",
        },
    )
    (snapshots_dir / "legacy.csv").write_text("", encoding="utf-8")
    calls = []

    result = timeline_cache.extract_or_load(
        _entries(),
        cache_dir=tmp_path,
        prompt="v1",
        model_id="provider:model-a",
        snapshot_id="legacy",
        extract_fn=_extractor(calls),
    )

    assert result["compatibility"] == "unknown"
    assert result["reused_entries"] == 0
    assert calls == [["N001"], ["N002"]]
    assert (snapshots_dir / "legacy.json").read_text(encoding="utf-8") == (
        '{"completed": {"N001": "old fingerprint"}, "model_id": "provider:model-a", '
        '"prompt_version": "v1"}'
    )


def test_delete_snapshot_removes_only_selected_archive_pair(tmp_path):
    calls = []
    first = timeline_cache.extract_or_load(
        _entries(), cache_dir=tmp_path, extract_fn=_extractor(calls)
    )
    second = timeline_cache.extract_or_load(
        _entries(), cache_dir=tmp_path, extract_fn=_extractor(calls)
    )
    snapshots_dir = tmp_path / "snapshots"
    unrelated = snapshots_dir / "unrelated.txt"
    unrelated.write_text("keep", encoding="utf-8")

    timeline_cache.delete_snapshot(first["snapshot_id"], cache_dir=tmp_path)

    assert not (snapshots_dir / f"{first['snapshot_id']}.csv").exists()
    assert not (snapshots_dir / f"{first['snapshot_id']}.json").exists()
    assert (snapshots_dir / f"{second['snapshot_id']}.csv").is_file()
    assert (snapshots_dir / f"{second['snapshot_id']}.json").is_file()
    assert unrelated.read_text(encoding="utf-8") == "keep"
    with pytest.raises(ValueError, match="Invalid snapshot ID"):
        timeline_cache.delete_snapshot("..\\unrelated", cache_dir=tmp_path)


def test_timeline_cache_reuses_exact_journal_snapshot_and_isolates_journals(tmp_path):
    entries = _entries()
    calls = []

    first = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        journal_id="journal-one",
        extract_fn=_extractor(calls),
    )
    reopened = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        journal_id="journal-one",
        extract_fn=_extractor(calls),
    )
    second_journal = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        journal_id="journal-two",
        extract_fn=_extractor(calls),
    )
    rebuilt = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        journal_id="journal-one",
        force_rebuild=True,
        extract_fn=_extractor(calls),
    )

    assert reopened["action"] == "loaded"
    assert reopened["snapshot_id"] == first["snapshot_id"]
    assert reopened["processed_entries"] == 0
    assert second_journal["snapshot_id"] != first["snapshot_id"]
    assert rebuilt["snapshot_id"] not in {
        first["snapshot_id"],
        second_journal["snapshot_id"],
    }
    assert calls == [["N001"], ["N002"]] * 3
    assert {
        snapshot["snapshot_id"]
        for snapshot in timeline_cache.list_snapshots(
            cache_dir=tmp_path, journal_id="journal-one"
        )
    } == {rebuilt["snapshot_id"], first["snapshot_id"]}
