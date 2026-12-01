"""Date resolution and the structured timeline table."""
from datetime import date, datetime, time
import pandas as pd

try:
    import dateparser
except ImportError:  # works without it, just less smart about relative dates
    dateparser = None


def resolve_date(date_text, llm_date, entry_date):
    """Returns (iso_date, method). Order of trust:
    1. the phrase the patient used ('yesterday', 'last Tuesday'), parsed against the entry date
    2. the date the model proposed
    3. the entry's own date (flagged, so you can see how often this happens)"""
    if date_text and dateparser is not None:
        base = datetime.combine(entry_date, time(12))
        d = dateparser.parse(
            date_text, settings={"RELATIVE_BASE": base, "PREFER_DATES_FROM": "past"}
        )
        if d:
            return d.date().isoformat(), "parsed"
    if llm_date:
        try:
            return date.fromisoformat(llm_date[:10]).isoformat(), "llm"
        except ValueError:
            pass
    return entry_date.isoformat(), "entry_date"


COLUMNS = [
    "event_id", "entry_id", "date", "date_method", "event_type", "name", "details",
    "severity", "direction", "evidence_label", "source_quote", "quote_ok", "prompt",
]


def to_timeline(events):
    df = pd.DataFrame(events, columns=COLUMNS)
    if df.empty:
        return df
    df = df.sort_values(["date", "event_id"]).reset_index(drop=True)
    return df


def save_timeline(df, path):
    df.to_csv(path, index=False)


def load_timeline(path):
    return pd.read_csv(path, keep_default_na=False)
