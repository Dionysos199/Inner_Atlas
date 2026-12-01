import sys
from datetime import date
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from mock_llm import mock_chat
import ingest, extract, timeline, retrieve, chat, brief, patterns, evaluate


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
