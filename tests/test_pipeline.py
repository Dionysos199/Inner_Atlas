import json
import sys
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from mock_llm import mock_chat
import ingest, extract, timeline, timeline_cache, retrieve, chat, brief, patterns, evaluate


@pytest.fixture(autouse=True)
def disable_extraction_delay(monkeypatch):
    monkeypatch.setattr(
        timeline_cache.config, "EXTRACTION_REQUEST_DELAY_SECONDS", 0.0
    )


def fake_encoder(texts):
    """Character-trigram hashing: only to exercise the code path, not real semantics."""
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for r, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for i in range(len(t) - 2):
            out[r, hash(t[i:i + 3]) % 512] += 1
    return out


def setup():
    entries = ingest.load_entries(ROOT / "data" / "sample_entries.csv")
    events, status = extract.extract_all(entries, llm_fn=mock_chat, progress=False)
    return entries, timeline.to_timeline(events), status


def test_ingest():
    e = ingest.load_entries(ROOT / "data" / "sample_entries.csv")
    assert len(e) == 16 and e.id.iloc[0] == "N001"
    assert list(e.date) == sorted(e.date)
    dev, test = ingest.split_dev_test(e)
    assert len(dev) + len(test) == 16 and not set(dev.id) & set(test.id)


def test_ingest_uploaded_csv():
    uploaded = StringIO("date,text\n2026-02-10,Headache today\n")
    e = ingest.load_entries(uploaded)
    assert list(e.columns) == ["id", "date", "text", "source"]
    assert e.iloc[0].id == "N001" and e.iloc[0].source == "journal"


def test_ingest_uploaded_json_formats():
    class UploadedText(StringIO):
        def __init__(self, text, name):
            super().__init__(text)
            self.name = name

    content = '[{"date":"2026-02-10","text":"Headache today"}]'
    json_entries = ingest.load_entries(UploadedText(content, "entries.json"))
    jsonl_entries = ingest.load_entries(
        UploadedText('{"date":"2026-02-10","text":"Headache today"}\n', "entries.jsonl")
    )
    assert json_entries.equals(jsonl_entries)
    assert json_entries.iloc[0].id == "N001"


def cache_test_entries():
    return pd.DataFrame([
        {"id": "N001", "date": date(2026, 2, 10), "text": "Headache today", "source": "journal"},
        {"id": "N002", "date": date(2026, 2, 11), "text": "Fatigue yesterday", "source": "journal"},
    ])


def cache_test_entries_of_size(count):
    start_date = date(2026, 2, 10)
    return pd.DataFrame([
        {
            "id": f"N{index:03}",
            "date": start_date + timedelta(days=index),
            "text": f"Entry {index}",
            "source": "journal",
        }
        for index in range(count)
    ])


def fake_cache_extractor(calls):
    def run(entries_df, prompt="v1"):
        calls.append(entries_df["id"].astype(str).tolist())
        events = []
        statuses = {}
        for row in entries_df.itertuples():
            statuses[str(row.id)] = "ok"
            events.append({
                "event_id": f"{row.id}.1",
                "entry_id": str(row.id),
                "date": row.date.isoformat(),
                "date_method": "entry_date",
                "event_type": "symptom",
                "name": row.text,
                "details": "",
                "severity": "none",
                "direction": "none",
                "evidence_label": "observed_fact",
                "source_quote": row.text,
                "quote_ok": True,
                "prompt": prompt,
            })
        return events, statuses

    return run


def test_timeline_cache_separates_selected_models(tmp_path):
    entries = pd.DataFrame([{
        "id": "N001",
        "date": date(2026, 2, 10),
        "text": "Synthetic journal entry",
        "source": "journal",
    }])
    calls = []

    def extractor(entries_df, prompt="v1"):
        calls.append(entries_df["id"].tolist())
        return [], {"N001": "ok"}

    first = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=extractor, model_id="provider:model-a"
    )
    second = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=extractor, model_id="provider:model-b"
    )
    cached = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        extract_fn=extractor,
        model_id="provider:model-b",
        snapshot_id=second["snapshot_id"],
    )

    assert calls == [["N001"], ["N001"]]
    assert cached["action"] == "loaded"
    assert first["snapshot_id"] != second["snapshot_id"]


def test_load_cached_timeline_is_read_only_and_requires_exact_match(tmp_path, monkeypatch):
    entries = pd.DataFrame([{
        "id": "N001",
        "date": date(2026, 2, 10),
        "text": "Synthetic journal entry",
        "source": "journal",
    }])
    model_id = "provider:model-a"
    assert timeline_cache.load_cached_timeline(
        entries, cache_dir=tmp_path, prompt="v2", model_id=model_id
    ) is None
    assert not (tmp_path / "snapshots").exists()

    created = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id=model_id,
        extract_fn=lambda *args, **kwargs: ([], {"N001": "ok"}),
    )
    snapshots = tmp_path / "snapshots"
    before = {
        path.name: path.read_bytes()
        for path in snapshots.iterdir()
    }

    def unexpected_extraction(*args, **kwargs):
        pytest.fail("Loading a cached timeline must not extract")

    monkeypatch.setattr(timeline_cache.extract, "extract_all", unexpected_extraction)
    loaded = timeline_cache.load_cached_timeline(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id=model_id,
        snapshot_id=created["snapshot_id"],
    )
    assert loaded is not None and loaded.empty
    assert timeline_cache.load_cached_timeline(
        entries, cache_dir=tmp_path, prompt="v1", model_id=model_id
    ) is None
    assert timeline_cache.load_cached_timeline(
        entries, cache_dir=tmp_path, prompt="v2", model_id="provider:model-b"
    ) is None
    assert {
        path.name: path.read_bytes()
        for path in snapshots.iterdir()
    } == before


def _test_timeline_cache_persists_and_loads_unchanged_journal(tmp_path):
    entries = cache_test_entries()
    calls = []
    extractor = fake_cache_extractor(calls)

    first = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=extractor
    )
    assert first["action"] == "extracted"
    assert calls == [["N001"], ["N002"]]
    assert list((tmp_path / "snapshots").glob("*.csv"))

    second = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=extractor
    )
    assert second["action"] == "extracted"
    assert second["snapshot_id"] != first["snapshot_id"]
    assert calls == [["N001"], ["N002"], ["N001"], ["N002"]]

    resumed = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        extract_fn=extractor,
        snapshot_id=first["snapshot_id"],
    )
    assert resumed["action"] == "loaded"
    assert resumed["timeline"]["event_id"].tolist() == ["N001.1", "N002.1"]
    assert calls == [["N001"], ["N002"], ["N001"], ["N002"]]


def test_timeline_cache_persists_and_loads_unchanged_journal():
    with TemporaryDirectory() as directory:
        _test_timeline_cache_persists_and_loads_unchanged_journal(Path(directory))


def _test_timeline_cache_reextracts_only_modified_entries(tmp_path):
    calls = []
    extractor = fake_cache_extractor(calls)
    entries = cache_test_entries()
    first = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=extractor
    )

    changed = entries.copy()
    changed.loc[changed["id"] == "N002", "text"] = "Fatigue improved"
    changed = pd.concat([
        changed,
        pd.DataFrame([{
            "id": "N003",
            "date": date(2026, 2, 12),
            "text": "Appointment tomorrow",
            "source": "journal",
        }]),
    ], ignore_index=True)
    result = timeline_cache.extract_or_load(
        changed,
        cache_dir=tmp_path,
        extract_fn=extractor,
        snapshot_id=first["snapshot_id"],
    )

    assert result["action"] == "updated"
    assert result["reused_entries"] == 1
    assert result["processed_entries"] == 2
    assert calls == [["N001"], ["N002"], ["N002"], ["N003"]]
    updated_event = result["timeline"].set_index("entry_id").loc["N002"]
    assert updated_event["source_quote"] == "Fatigue improved"
    assert "N003.1" in result["timeline"]["event_id"].tolist()


def test_timeline_cache_reextracts_only_modified_entries():
    with TemporaryDirectory() as directory:
        _test_timeline_cache_reextracts_only_modified_entries(Path(directory))


def _test_timeline_cache_does_not_reuse_events_for_different_journal(tmp_path):
    calls = []
    extractor = fake_cache_extractor(calls)
    first_journal = cache_test_entries()
    timeline_cache.extract_or_load(
        first_journal, cache_dir=tmp_path, extract_fn=extractor
    )

    other_journal = first_journal.copy()
    other_journal["text"] = ["Different journal entry one", "Different journal entry two"]
    result = timeline_cache.extract_or_load(
        other_journal, cache_dir=tmp_path, extract_fn=extractor
    )

    assert result["action"] == "extracted"
    assert result["reused_entries"] == 0
    assert calls[-2:] == [["N001"], ["N002"]]
    assert set(result["timeline"]["source_quote"]) == set(other_journal["text"])


def test_timeline_cache_does_not_reuse_events_for_different_journal():
    with TemporaryDirectory() as directory:
        _test_timeline_cache_does_not_reuse_events_for_different_journal(Path(directory))


def _test_timeline_cache_reuses_entries_after_upload_rename(tmp_path):
    class UploadedJson(StringIO):
        def __init__(self, content, name):
            super().__init__(content)
            self.name = name

    calls = []
    extractor = fake_cache_extractor(calls)
    original_upload = UploadedJson(
        '[{"id":"N001","date":"2026-02-10","text":"Headache today"},'
        '{"id":"N002","date":"2026-02-11","text":"Fatigue yesterday"}]',
        "journal.json",
    )
    original_entries = ingest.load_entries(original_upload)
    first = timeline_cache.extract_or_load(
        original_entries, cache_dir=tmp_path, extract_fn=extractor
    )

    updated_upload = UploadedJson(
        '[{"id":"N001","date":"2026-02-10","text":"Headache today"},'
        '{"id":"N002","date":"2026-02-11","text":"Fatigue improved"},'
        '{"id":"N003","date":"2026-02-12","text":"New appointment"}]',
        "journal_updated.json",
    )
    updated_entries = ingest.load_entries(updated_upload)
    result = timeline_cache.extract_or_load(
        updated_entries,
        cache_dir=tmp_path,
        extract_fn=extractor,
        snapshot_id=first["snapshot_id"],
    )

    assert original_upload.name == "journal.json"
    assert updated_upload.name == "journal_updated.json"
    assert result["action"] == "updated"
    assert result["reused_entries"] == 1
    assert result["processed_entries"] == 2
    assert calls == [["N001"], ["N002"], ["N002"], ["N003"]]
    assert set(result["timeline"]["entry_id"]) == {"N001", "N002", "N003"}


def test_timeline_cache_reuses_entries_after_upload_rename():
    with TemporaryDirectory() as directory:
        _test_timeline_cache_reuses_entries_after_upload_rename(Path(directory))


def test_timeline_cache_resumes_after_interruption(tmp_path):
    entries = cache_test_entries_of_size(21)
    interrupted_calls = []
    successful_extractor = fake_cache_extractor([])

    def interrupt_on_second_entry(entries_df, prompt="v1"):
        ids = entries_df["id"].astype(str).tolist()
        interrupted_calls.append(ids)
        if len(interrupted_calls) == 2:
            raise RuntimeError("simulated interruption")
        return successful_extractor(entries_df, prompt=prompt)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        timeline_cache.extract_or_load(
            entries, cache_dir=tmp_path, extract_fn=interrupt_on_second_entry
        )

    interrupted_archive = timeline_cache.list_snapshots(cache_dir=tmp_path)[0]
    assert interrupted_archive["status"] == "interrupted"
    cached_csv = next((tmp_path / "snapshots").glob("*.csv"))
    assert len(pd.read_csv(cached_csv)) == 1

    resumed_calls = []
    result = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        extract_fn=fake_cache_extractor(resumed_calls),
        snapshot_id=interrupted_archive["snapshot_id"],
    )

    assert interrupted_calls == [["N000"], ["N001"]]
    assert resumed_calls == [[f"N{index:03}"] for index in range(1, 21)]
    assert len(result["timeline"]) == 21


def test_timeline_cache_retries_failed_entries(tmp_path):
    entries = cache_test_entries_of_size(3)
    first_successful_extractor = fake_cache_extractor([])
    first_calls = []

    def fail_one_entry(entries_df, prompt="v1"):
        first_calls.append(entries_df["id"].astype(str).tolist())
        events, statuses = first_successful_extractor(entries_df, prompt=prompt)
        if "N001" in statuses:
            statuses["N001"] = "error: temporary failure"
        return events, statuses

    first = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=fail_one_entry
    )
    retry_calls = []
    second = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        extract_fn=fake_cache_extractor(retry_calls),
        snapshot_id=first["snapshot_id"],
    )

    assert first_calls == [["N000"], ["N001"], ["N002"]]
    assert first["statuses"]["N001"] == "error: temporary failure"
    assert retry_calls == [["N001"]]
    assert second["reused_entries"] == 2
    assert second["processed_entries"] == 1
    assert second["statuses"] == {"N001": "ok"}
    assert set(second["timeline"]["entry_id"]) == {"N000", "N001", "N002"}


def test_timeline_cache_processes_final_partial_batch(tmp_path):
    entries = cache_test_entries_of_size(12)
    calls = []

    result = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=fake_cache_extractor(calls)
    )

    assert calls == [[f"N{index:03}"] for index in range(12)]
    assert result["processed_entries"] == 12
    assert len(result["timeline"]) == 12


def test_timeline_cache_lists_only_snapshot_pairs_and_available_metadata(tmp_path):
    entries = cache_test_entries()
    timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        prompt="v2",
        model_id="provider:model-a",
        extract_fn=fake_cache_extractor([]),
    )
    snapshots_dir = tmp_path / "snapshots"
    timeline.save_timeline(
        timeline.to_timeline([]), snapshots_dir / "orphan.csv"
    )
    (snapshots_dir / "metadata-only.json").write_text("{}", encoding="utf-8")

    snapshots = timeline_cache.list_snapshots(cache_dir=tmp_path)

    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert snapshot["event_count"] == 2
    assert snapshot["completed_entries"] == 2
    assert snapshot["prompt_version"] == "v2"
    assert snapshot["model_id"] == "provider:model-a"
    assert snapshot["status"] == "completed"
    assert snapshot["expected_entries"] == 2
    assert snapshot["snapshot_date"] is not None

    snapshot_metadata = snapshot["csv_path"].with_suffix(".json")
    snapshot_metadata.write_text(
        json.dumps({
            "completed": {"N001": "fingerprint"},
        }),
        encoding="utf-8",
    )
    snapshot_with_metadata = timeline_cache.list_snapshots(cache_dir=tmp_path)[0]
    assert snapshot_with_metadata["completed_entries"] == 1
    assert snapshot_with_metadata["prompt_version"] is None
    assert snapshot_with_metadata["model_id"] is None
    assert snapshot_with_metadata["status"] == "unknown"


def test_timeline_cache_loads_selected_snapshot_without_extraction(tmp_path, monkeypatch):
    snapshots_dir = tmp_path / "snapshots"
    snapshots_dir.mkdir()
    timelines = {
        "snapshot-a": timeline.to_timeline([{
            "event_id": "N001.1",
            "entry_id": "N001",
            "date": "2026-02-10",
            "event_type": "symptom",
            "name": "headache",
        }]),
        "snapshot-b": timeline.to_timeline([{
            "event_id": "N002.1",
            "entry_id": "N002",
            "date": "2026-02-11",
            "event_type": "symptom",
            "name": "fatigue",
        }]),
    }
    for snapshot_id, timeline_df in timelines.items():
        timeline.save_timeline(timeline_df, snapshots_dir / f"{snapshot_id}.csv")
        (snapshots_dir / f"{snapshot_id}.json").write_text(
            json.dumps({"completed": {}}), encoding="utf-8"
        )

    def unexpected_extraction(*args, **kwargs):
        pytest.fail("Loading a snapshot must not run extraction")

    monkeypatch.setattr(timeline_cache.extract, "extract_all", unexpected_extraction)
    selected = next(
        snapshot for snapshot in timeline_cache.list_snapshots(tmp_path)
        if snapshot["snapshot_id"] == "snapshot-b"
    )
    loaded = timeline_cache.load_snapshot(selected["csv_path"])

    assert loaded["event_id"].tolist() == ["N002.1"]
    assert loaded["name"].tolist() == ["fatigue"]


def test_dates():
    d = date(2026, 2, 10)
    assert timeline.resolve_date("Yesterday", "", d) == ("2026-02-09", "parsed")
    assert timeline.resolve_date("", "2026-01-03", d) == ("2026-01-03", "llm")
    assert timeline.resolve_date("", "garbage", d) == ("2026-02-10", "entry_date")


def test_quote_check():
    assert extract.quote_is_grounded("the headaches were worse", "Yesterday the headaches were worse, maybe")
    assert not extract.quote_is_grounded("made-up words", "Yesterday the headaches were worse")


def test_extraction_and_timeline():
    entries, tl, status = setup()
    assert all(v == "ok" for v in status.values())
    assert len(tl) > 20 and tl.quote_ok.all()
    assert (tl.date_method == "parsed").any()
    assert tl.date.is_monotonic_increasing
    assert set(tl.columns) == set(timeline.COLUMNS)


def test_bad_json_is_survived():
    e = {"id": "N999", "date": date(2026, 1, 1), "text": "x"}
    evs, st = extract.extract_entry(e, llm_fn=lambda *a, **k: "not json at all")
    assert evs == [] and st.startswith("error")


def _http_error(status_code, headers=None):
    class MockHTTPResponse:
        def __init__(self):
            self.status_code = status_code
            self.headers = headers or {}

    return requests.HTTPError(
        f"{status_code} synthetic API response",
        response=MockHTTPResponse(),
    )


def test_extract_entry_retries_transient_http_error_and_honors_retry_after(monkeypatch):
    calls = []
    delays = []
    entry = {"id": "N999", "date": date(2026, 1, 1), "text": "Synthetic entry"}

    def mock_llm(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise _http_error(429, {"Retry-After": "2"})
        return '{"events": []}'

    monkeypatch.setattr(extract.time, "sleep", delays.append)
    events, status = extract.extract_entry(entry, llm_fn=mock_llm)

    assert events == []
    assert status == "ok"
    assert len(calls) == 2
    assert delays == [2.0]


def test_extract_entry_uses_exponential_backoff_with_jitter(monkeypatch):
    calls = []
    delays = []
    entry = {"id": "N999", "date": date(2026, 1, 1), "text": "Synthetic entry"}

    def mock_llm(*args, **kwargs):
        calls.append(None)
        if len(calls) < 3:
            raise _http_error(503)
        return '{"events": []}'

    monkeypatch.setattr(extract.random, "uniform", lambda start, end: 0.25)
    monkeypatch.setattr(extract.time, "sleep", delays.append)
    events, status = extract.extract_entry(entry, llm_fn=mock_llm)

    assert events == []
    assert status == "ok"
    assert len(calls) == 3
    assert delays == [1.25, 2.25]


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_extract_entry_does_not_retry_permanent_http_error(monkeypatch, status_code):
    calls = []
    delays = []
    entry = {"id": "N999", "date": date(2026, 1, 1), "text": "Synthetic entry"}

    def mock_llm(*args, **kwargs):
        calls.append(None)
        raise _http_error(status_code)

    monkeypatch.setattr(extract.time, "sleep", delays.append)
    events, status = extract.extract_entry(entry, llm_fn=mock_llm)

    assert events == []
    assert status.startswith(f"error: HTTP {status_code}")
    assert len(calls) == 1
    assert delays == []


def test_extract_entry_caps_transient_http_errors_at_three_attempts(monkeypatch):
    calls = []
    delays = []
    entry = {"id": "N999", "date": date(2026, 1, 1), "text": "Synthetic entry"}

    def mock_llm(*args, **kwargs):
        calls.append(None)
        raise _http_error(503, {"Retry-After": "0"})

    monkeypatch.setattr(extract.time, "sleep", delays.append)
    events, status = extract.extract_entry(entry, llm_fn=mock_llm)

    assert events == []
    assert status.startswith("error: HTTP 503")
    assert len(calls) == 3
    assert delays == [0.0, 0.0]


def test_extract_all_pauses_after_repeated_rate_limits(monkeypatch):
    entries = cache_test_entries()
    calls = []

    def mock_llm(*args, **kwargs):
        calls.append(None)
        raise _http_error(429)

    monkeypatch.setattr(extract.time, "sleep", lambda _: None)
    events, statuses = extract.extract_all(
        entries, llm_fn=mock_llm, progress=False
    )

    assert events == []
    assert len(calls) == 3
    assert statuses["N001"].startswith("error: HTTP 429")
    assert statuses["N002"].startswith("paused:")


def test_timeline_cache_pauses_after_rate_limit_and_resume_skips_success(tmp_path):
    entries = cache_test_entries_of_size(3)
    calls = []
    successful_extractor = fake_cache_extractor([])

    def stop_after_rate_limit(entries_df, prompt="v1"):
        entry_id = str(entries_df.iloc[0]["id"])
        calls.append(entry_id)
        if entry_id == "N001":
            return [], {entry_id: "error: HTTP 429: rate limit"}
        return successful_extractor(entries_df, prompt=prompt)

    first = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=stop_after_rate_limit
    )
    assert calls == ["N000", "N001"]
    assert first["processed_entries"] == 2
    assert first["statuses"]["N002"].startswith("paused:")
    snapshot_metadata = (
        tmp_path / "snapshots" / f"{first['snapshot_id']}.json"
    )
    metadata = json.loads(snapshot_metadata.read_text(encoding="utf-8"))
    assert set(metadata["completed"]) == {"N000"}

    resumed_calls = []
    resumed = timeline_cache.extract_or_load(
        entries,
        cache_dir=tmp_path,
        extract_fn=fake_cache_extractor(resumed_calls),
        snapshot_id=first["snapshot_id"],
    )
    assert resumed_calls == [["N001"], ["N002"]]
    assert resumed["reused_entries"] == 1
    assert set(resumed["timeline"]["entry_id"]) == {"N000", "N001", "N002"}


def test_timeline_cache_applies_delay_after_checkpointing_success(tmp_path, monkeypatch):
    entries = cache_test_entries()
    calls = []
    delays = []

    def sleep_after_checkpoint(seconds):
        delays.append(seconds)
        metadata_path = next((tmp_path / "snapshots").glob("*.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert set(metadata["completed"]) == {"N001"}

    monkeypatch.setattr(
        timeline_cache.config, "EXTRACTION_REQUEST_DELAY_SECONDS", 0.5
    )
    monkeypatch.setattr(timeline_cache.time, "sleep", sleep_after_checkpoint)
    result = timeline_cache.extract_or_load(
        entries, cache_dir=tmp_path, extract_fn=fake_cache_extractor(calls)
    )

    assert result["processed_entries"] == 2
    assert calls == [["N001"], ["N002"]]
    assert delays == [0.5]


def test_retrieval_and_chat():
    entries, tl, _ = setup()
    docs = [{"id": r.id, "text": r.text, "date": str(r.date), "source": r.source} for r in entries.itertuples()]
    r = retrieve.Retriever(docs, encode_fn=fake_encoder)
    top = r.search("magnesium", "keyword", 3)
    assert top and "magnesium" in top[0][2]["text"].lower()
    for m in retrieve.Retriever.METHODS:
        assert len(r.search("blood test results", m, 5)) > 0
    fused = retrieve.rrf([[("a", 1), ("b", 0.5)], [("b", 1), ("c", 0.5)]])
    assert fused[0][0] == "b"
    c = chat.JournalChat(r, llm_fn=mock_chat)
    ans, srcs = c.ask("When did I start Medix?")
    assert "[" in ans and srcs
    ans2, _ = c.ask("and how did it go?")  # follow-up uses memory
    assert len(c.history) == 2


def test_hybrid_candidate_pool_scales_with_k_and_preserves_ranking():
    ranked_ids = [f"N{index:03d}" for index in range(1, 61)]

    class RankedIndex:
        def __init__(self):
            self.requested_k = []

        def search(self, query, k):
            self.requested_k.append(k)
            ranked = [(doc_id, 1.0) for doc_id in ranked_ids]
            return ranked if k is None else ranked[:k]

    retriever = retrieve.Retriever.__new__(retrieve.Retriever)
    retriever.docs = {
        doc_id: {
            "id": doc_id,
            "text": doc_id,
            "date": "2026-01-01",
            "source": "journal",
        }
        for doc_id in ranked_ids
    }
    retriever.bm25 = RankedIndex()
    retriever.emb = RankedIndex()

    broad_results = retriever.search("query", "hybrid", 50)
    default_results = retriever.search("query", "hybrid")

    assert [doc_id for doc_id, _, _ in broad_results] == ranked_ids[:50]
    assert broad_results[25][0] == "N026"
    assert [doc_id for doc_id, _, _ in default_results] == ranked_ids[:5]
    assert retriever.bm25.requested_k == [50, 20]
    assert retriever.emb.requested_k == [50, 20]


def test_brief_traceability():
    entries, tl, _ = setup()
    text, used = brief.make_brief(tl, llm_fn=mock_chat)
    res = brief.check_brief(text, tl.event_id)
    assert res["cited_share"] == 1.0 and not res["unknown_ids"]
    bad = brief.check_brief("The patient definitely has a serious condition that needs treatment now.\nOther sentence is cited here properly [N001.1].", tl.event_id)
    assert len(bad["uncited"]) == 1
    assert brief.check_brief("Claim with a fake source citation attached to it [Z9.9].", tl.event_id)["unknown_ids"] == ["Z9.9"]


def test_evaluation():
    entries, tl, _ = setup()
    gold = pd.DataFrame([
        {"entry_id": "N006", "event_type": "medication", "name": "Medix", "event_date": "2026-01-22"},
        {"entry_id": "N004", "event_type": "test_result", "name": "blood test", "event_date": "2026-01-15"},
        {"entry_id": "N015", "event_type": "treatment", "name": "magnesium", "event_date": ""},
    ])
    scores, extra = evaluate.extraction_scores(tl, gold)
    assert scores[scores.event_type == "ALL"].recall.iloc[0] > 0
    assert extra["quote_grounded_share"] == 1.0
    docs = [{"id": r.id, "text": r.text} for r in entries.itertuples()]
    r = retrieve.Retriever(docs, encode_fn=fake_encoder)
    q = pd.DataFrame([{"query": "magnesium", "type": "exact", "relevant_ids": "N012;N015"}])
    q["relevant"] = q["relevant_ids"].apply(lambda s: set(s.split(";")))
    pq = evaluate.retrieval_per_query(r, q)
    summ = evaluate.summarize(pq)
    assert summ.loc["keyword", "hit@5"] == 1.0
    lo, hi = evaluate.bootstrap_ci([1, 0, 1, 1, 0, 1])
    assert 0 <= lo <= hi <= 1


def test_plot(tmp_path=ROOT / "output"):
    entries, tl, _ = setup()
    p = patterns.plot_timeline(tl, symptom="headache", path=tmp_path / "test_timeline.png")
    assert Path(p).stat().st_size > 5000


def test_library_and_mixed_index():
    import library
    lib = library.load_library(ROOT / "data" / "library")
    assert lib and lib[0]["id"].startswith("P001.") and lib[0]["source"].startswith("paper:")
    entries = ingest.load_entries(ROOT / "data" / "sample_entries.csv")
    docs = [{"id": r.id, "text": r.text, "date": str(r.date), "source": r.source} for r in entries.itertuples()] + lib
    r = retrieve.Retriever(docs, encode_fn=fake_encoder)
    assert any(i.startswith("P") for i, _, _ in r.search("tension-type headache studies", "keyword", 5))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
