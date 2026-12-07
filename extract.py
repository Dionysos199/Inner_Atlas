"""Entry text -> structured events, using a local model with a forced JSON schema.

Two prompt versions so you can compare them (a result for the report):
  v1: instructions only
  v2: instructions plus one worked example
"""
import json
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
import re
import time

import requests
from schema import EXTRACTION_SCHEMA, EVENT_TYPES
from timeline import resolve_date
import llm as llm_module

TRANSIENT_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_HTTP_ATTEMPTS = 3
RETRY_BACKOFF_BASE_SECONDS = 1.0

RULES = f"""You turn a patient's journal entry into structured events.

Rules:
- Extract only what the entry states. Never diagnose, guess causes, or add facts.
- event_type is one of: {", ".join(EVENT_TYPES)}.
- name: short label (e.g. the symptom, medication, or doctor/clinic).
- details: dose, duration, what changed, or context, in a few words. Empty string if none.
- date_text: copy the time phrase from the entry exactly ("yesterday", "last Tuesday", "since March"). Empty string if none.
- date: ISO date (YYYY-MM-DD) only if you can work it out from the entry date given; otherwise empty string.
- severity: mild, moderate, severe, or none if not stated.
- direction: better, worse, unchanged, or none if not stated.
- evidence_label:
    observed_fact = something the patient reports happened or felt
    patient_interpretation = the patient's own theory about why
    practitioner_assessment = something a doctor or professional said or concluded
- source_quote: copy the exact words from the entry that support the event. It must appear in the entry word for word.
- Keep names and terms in the entry's original language. The entry may mix languages.
- If the entry contains no events, return {{"events": []}}.
Return JSON only."""

EXAMPLE = """
Example entry (written on 2026-02-10):
"Yesterday the headaches were worse, maybe because I slept badly. Dr. Example said it could be tension and suggested trying magnesium 200 mg."
Example output:
{"events":[
 {"event_type":"symptom","name":"headache","details":"","date_text":"Yesterday","date":"2026-02-09","severity":"none","direction":"worse","evidence_label":"observed_fact","source_quote":"the headaches were worse"},
 {"event_type":"observation","name":"sleep","details":"slept badly, suspected cause of headaches","date_text":"Yesterday","date":"2026-02-09","severity":"none","direction":"none","evidence_label":"patient_interpretation","source_quote":"maybe because I slept badly"},
 {"event_type":"treatment","name":"magnesium","details":"200 mg suggested","date_text":"","date":"","severity":"none","direction":"none","evidence_label":"practitioner_assessment","source_quote":"suggested trying magnesium 200 mg"}
]}
"""

PROMPTS = {"v1": RULES, "v2": RULES + "\n" + EXAMPLE}


def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def quote_is_grounded(quote, text):
    """Cheap automatic traceability check: is the quote really in the entry?"""
    q = _norm(quote).strip(" .,;:\"'")
    return bool(q) and q in _norm(text)


def _parse(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    return json.loads(raw)


def _http_error_status(error):
    response = error.response
    status_code = response.status_code if response is not None else None
    if status_code is None:
        return f"error: {str(error)[:120]}"
    return f"error: HTTP {status_code}: {str(error)[:120]}"


def _retry_after_seconds(response):
    if response is None:
        return None
    retry_after = response.headers.get("Retry-After")
    if retry_after is None:
        return None
    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(retry_after)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _retry_delay(error, attempt):
    retry_after = _retry_after_seconds(error.response)
    if retry_after is not None:
        return retry_after
    exponential_delay = RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
    return exponential_delay + random.uniform(0.0, RETRY_BACKOFF_BASE_SECONDS)


def extract_entry(entry, prompt="v1", llm_fn=None, retries=1):
    """entry: dict/row with id, date (datetime.date), text. Returns (events, status)."""
    llm_fn = llm_fn or llm_module.chat
    messages = [
        {"role": "system", "content": PROMPTS[prompt]},
        {"role": "user", "content": f"Entry date: {entry['date']}\nEntry:\n\"\"\"\n{entry['text']}\n\"\"\""},
    ]
    last_err = ""
    non_http_failures = 0
    for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
        try:
            data = _parse(llm_fn(messages, schema=EXTRACTION_SCHEMA))
            break
        except requests.HTTPError as error:
            response = error.response
            status_code = response.status_code if response is not None else None
            last_err = _http_error_status(error)
            if status_code not in TRANSIENT_HTTP_STATUS_CODES:
                return [], last_err
            if attempt == MAX_HTTP_ATTEMPTS:
                return [], last_err
            time.sleep(_retry_delay(error, attempt))
        except Exception as e:  # bad JSON, server hiccup
            last_err = str(e)
            non_http_failures += 1
            if non_http_failures >= retries + 1 or attempt == MAX_HTTP_ATTEMPTS:
                return [], f"error: {last_err[:120]}"
    else:
        return [], f"error: {last_err[:120]}"

    events = []
    for i, ev in enumerate(data.get("events", [])):
        iso, method = resolve_date(ev.get("date_text", ""), ev.get("date", ""), entry["date"])
        events.append({
            "event_id": f"{entry['id']}.{i + 1}",
            "entry_id": entry["id"],
            "date": iso,
            "date_method": method,
            "event_type": ev.get("event_type", "observation"),
            "name": (ev.get("name") or "").strip(),
            "details": (ev.get("details") or "").strip(),
            "severity": ev.get("severity", "none"),
            "direction": ev.get("direction", "none"),
            "evidence_label": ev.get("evidence_label", "observed_fact"),
            "source_quote": (ev.get("source_quote") or "").strip(),
            "quote_ok": quote_is_grounded(ev.get("source_quote", ""), entry["text"]),
            "prompt": prompt,
        })
    return events, "ok"


def extract_all(entries_df, prompt="v1", llm_fn=None, progress=True):
    """Runs extraction over a table of entries. Returns (events list, status dict)."""
    all_events, status = [], {}
    n = len(entries_df)
    for k, (_, row) in enumerate(entries_df.iterrows(), 1):
        evs, st = extract_entry(row.to_dict(), prompt=prompt, llm_fn=llm_fn)
        all_events.extend(evs)
        status[row["id"]] = st
        if st.startswith("error: HTTP 429"):
            for _, pending_row in entries_df.iloc[k:].iterrows():
                status[pending_row["id"]] = (
                    f"paused: not attempted after repeated HTTP 429 on {row['id']}"
                )
            if progress:
                print(f"  paused after repeated HTTP 429 at entry {row['id']}")
            break
        if progress and n > 1 and (k % 10 == 0 or k == n):
            print(f"  {k}/{n} entries, {len(all_events)} events")
    return all_events, status
