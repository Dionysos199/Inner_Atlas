"""The measurements. This file is where the data science result comes from.

1. Extraction: precision / recall / F1 against your hand-labeled gold sheet.
2. Retrieval: keyword vs semantic vs hybrid on your own labeled queries.
3. Traceability: share of extracted quotes that really are in the entry, and
   share of brief sentences that carry a valid citation (see brief.check_brief).
"""
import re
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- gold labels
def export_gold_sheet(entries_df, path, n=100, seed=1):
    """Writes a sheet to fill in a spreadsheet app. One row per event: duplicate
    an entry's row for each extra event. Write 'none' in event_type if an entry
    has no events. Rows with a blank event_type are ignored (not labeled)."""
    sample = entries_df.sample(n=min(n, len(entries_df)), random_state=seed).sort_values("date")
    sheet = pd.DataFrame({
        "entry_id": sample["id"], "entry_text": sample["text"],
        "event_type": "", "name": "", "event_date": "",
    })
    sheet.to_csv(path, index=False)
    return sheet


def load_gold(path):
    g = pd.read_csv(path, keep_default_na=False)
    g = g[g["event_type"].str.strip() != ""].copy()
    g["event_type"] = g["event_type"].str.strip().str.lower()
    return g


# ----------------------------------------------------------- extraction scores
def _tok(s):
    return set(re.findall(r"\w+", str(s).lower()))


def names_match(a, b):
    a, b = str(a).lower().strip(), str(b).lower().strip()
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    ta, tb = _tok(a), _tok(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.5


def extraction_scores(pred_df, gold_df):
    """Matches predicted events to gold events within each labeled entry:
    same event_type and similar name. Date accuracy is measured on matched events."""
    stats = {}  # event_type -> [tp, fp, fn]
    date_hits = date_total = 0
    labeled = set(gold_df["entry_id"])
    for eid in labeled:
        gold = gold_df[(gold_df.entry_id == eid) & (gold_df.event_type != "none")]
        pred = pred_df[pred_df.entry_id == eid]
        used = set()
        for _, g in gold.iterrows():
            st = stats.setdefault(g.event_type, [0, 0, 0])
            hit = next((i for i, p in pred.iterrows()
                        if i not in used and p.event_type == g.event_type and names_match(p["name"], g["name"])), None)
            if hit is None:
                st[2] += 1
            else:
                used.add(hit)
                st[0] += 1
                if str(g.get("event_date", "")).strip():
                    date_total += 1
                    date_hits += str(pred.loc[hit, "date"]) == str(g["event_date"]).strip()
        for i, p in pred.iterrows():
            if i not in used:
                stats.setdefault(p.event_type, [0, 0, 0])[1] += 1

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    rows = []
    for t, (tp, fp, fn) in sorted(stats.items()):
        p, r, f = prf(tp, fp, fn)
        rows.append({"event_type": t, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f})
    TP, FP, FN = (sum(v[i] for v in stats.values()) for i in range(3))
    p, r, f = prf(TP, FP, FN)
    rows.append({"event_type": "ALL", "tp": TP, "fp": FP, "fn": FN, "precision": p, "recall": r, "f1": f})
    in_scope = pred_df[pred_df.entry_id.isin(labeled)]
    extra = {
        "date_accuracy_on_matched": date_hits / date_total if date_total else float("nan"),
        "quote_grounded_share": float(in_scope["quote_ok"].astype(bool).mean()) if len(in_scope) else float("nan"),
        "date_from_entry_fallback_share": float((in_scope["date_method"] == "entry_date").mean()) if len(in_scope) else float("nan"),
    }
    return pd.DataFrame(rows), extra


# ------------------------------------------------------------ retrieval scores
def load_queries(path):
    q = pd.read_csv(path, keep_default_na=False)
    q["relevant"] = q["relevant_ids"].apply(lambda s: {x.strip() for x in str(s).split(";") if x.strip()})
    return q


def retrieval_per_query(retriever, queries_df, methods=("keyword", "semantic", "hybrid"), k=10):
    rows = []
    for _, q in queries_df.iterrows():
        for m in methods:
            ids = [i for i, _, _ in retriever.search(q["query"], m, k)]
            rel = q["relevant"]
            rank = next((r for r, i in enumerate(ids, 1) if i in rel), None)
            rows.append({
                "query": q["query"], "type": q.get("type", ""), "method": m,
                "hit@5": any(i in rel for i in ids[:5]),
                "hit@10": any(i in rel for i in ids[:10]),
                "recall@10": len(rel & set(ids[:10])) / len(rel) if rel else 0.0,
                "mrr": 1.0 / rank if rank else 0.0,
            })
    return pd.DataFrame(rows)


def summarize(per_query, by="method"):
    cols = ["hit@5", "hit@10", "recall@10", "mrr"]
    g = per_query.groupby(by if isinstance(by, list) else [by])[cols].mean()
    g["n"] = per_query.groupby(by if isinstance(by, list) else [by]).size()
    return g.round(3)


def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    """95% interval for a mean. Use it: with ~30 queries, averages alone mislead."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
