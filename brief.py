"""Appointment brief where every statement points back to a timeline event."""
import re
import llm as llm_module

SYSTEM = """You prepare a short brief a patient can bring to a medical appointment.
Use ONLY the listed events. Every sentence must end with the event ids it relies on, like [N003.1][N007.2].
Sections: 1) What happened, in date order. 2) Medications and treatments tried, and what changed afterwards.
3) Questions worth asking the doctor.
Mark patient theories as the patient's own ("The patient suspects ..."); mark doctor statements as the doctor's.
Do NOT diagnose, name likely conditions, or recommend treatments or doses. Plain language. Be concise."""


def _lines(events_df):
    out = []
    for _, e in events_df.iterrows():
        sev = f", {e.severity}" if e.severity not in ("none", "", None) else ""
        dr = f", {e.direction}" if e.direction not in ("none", "", None) else ""
        out.append(f"[{e.event_id}] {e.date} | {e.event_type} | {e['name']} - {e.details}{sev}{dr} | {e.evidence_label}")
    return "\n".join(out)


def make_brief(events_df, start=None, end=None, llm_fn=None):
    df = events_df
    if start:
        df = df[df["date"] >= str(start)]
    if end:
        df = df[df["date"] <= str(end)]
    if df.empty:
        return "No events in this period.", df
    llm_fn = llm_fn or llm_module.chat
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "EVENTS:\n" + _lines(df)}]
    return llm_fn(msgs).strip(), df


def check_brief(text, valid_event_ids):
    """Automatic traceability check. Returns a dict you can report as a result:
    share of sentences with a citation, and any cited ids that do not exist."""
    valid = set(valid_event_ids)
    body = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    sentences = [s.strip() for ln in body for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", ln) if len(s.strip()) > 25]
    cited, uncited, bad_ids = 0, [], set()
    for s in sentences:
        ids = re.findall(r"\[([A-Za-z0-9.]+)\]", s)
        if ids:
            cited += 1
            bad_ids |= {i for i in ids if i not in valid}
        else:
            uncited.append(s)
    return {
        "sentences": len(sentences),
        "cited_share": cited / len(sentences) if sentences else 0.0,
        "unknown_ids": sorted(bad_ids),
        "uncited": uncited,
    }
