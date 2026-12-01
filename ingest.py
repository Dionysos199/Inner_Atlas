"""Load journal entries from CSV / JSONL / a folder of .txt files into one table.

Expected columns: date, text   (optional: id, source)
A .txt file needs a date in its name, e.g. 2026-03-14.txt
"""
import re
from pathlib import Path
import pandas as pd


def load_entries(path):
    if hasattr(path, "read"):
        suffix = Path(getattr(path, "name", "")).suffix.lower()
        if hasattr(path, "seek"):
            path.seek(0)
        if suffix == ".json":
            df = pd.read_json(path)
        elif suffix == ".jsonl":
            df = pd.read_json(path, lines=True)
        elif suffix in ("", ".csv"):
            df = pd.read_csv(path)
        else:
            raise ValueError("Use a .csv, .jsonl or .json file")
    else:
        path = Path(path)
        if path.is_dir():
            rows = []
            for f in sorted(path.glob("*.txt")):
                m = re.search(r"\d{4}-\d{2}-\d{2}", f.name)
                if not m:
                    raise ValueError(f"No YYYY-MM-DD date in filename: {f.name}")
                rows.append({"date": m.group(0), "text": f.read_text(encoding="utf-8")})
            df = pd.DataFrame(rows)
        elif path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix in (".jsonl", ".json"):
            df = pd.read_json(path, lines=path.suffix == ".jsonl")
        else:
            raise ValueError("Use a .csv, .jsonl or a folder of dated .txt files")

    missing = {"date", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=["date", "text"]).copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].sort_values("date", kind="stable").reset_index(drop=True)
    if "id" not in df.columns:
        df["id"] = [f"N{i + 1:03d}" for i in range(len(df))]
    if "source" not in df.columns:
        df["source"] = "journal"
    return df[["id", "date", "text", "source"]]


_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\+?\d[\d\s().-]{7,}\d"), "[number]"),
]


def redact(text):
    """Very basic redaction (emails, long numbers). Names are NOT handled:
    check anything you share by hand."""
    for rx, sub in _PATTERNS:
        text = rx.sub(sub, text)
    return text


def split_dev_test(df, dev_fraction=0.4, seed=42):
    """Random split by entry. Tune on dev only; touch test once at the end."""
    dev = df.sample(frac=dev_fraction, random_state=seed)
    test = df.drop(dev.index)
    return dev.sort_values("date"), test.sort_values("date")
