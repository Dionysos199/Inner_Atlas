"""Stand-in for the local model, used ONLY to test the code paths without Ollama.
It is rule-based and says nothing about real model quality."""
import json
import re

KEYWORDS = [
    ("headache", "symptom"), ("migraine", "symptom"), ("fatigue", "symptom"), ("tired", "symptom"),
    ("nauseous", "symptom"), ("nausea", "symptom"), ("Medix", "medication"), ("magnesium", "treatment"),
    ("Appointment", "appointment"), ("Blood test", "test_result"),
]
TIME = ["Yesterday", "yesterday", "last night", "this morning", "next Tuesday", "today"]


def mock_chat(messages, schema=None, **kw):
    sysmsg, user = messages[0]["content"], messages[-1]["content"]
    if schema:
        text = user.split('"""')[1]
        events = []
        for sent in re.split(r"(?<=[.?!])\s+", text.strip()):
            for kw_, et in KEYWORDS:
                if kw_.lower() in sent.lower():
                    tt = next((t for t in TIME if t in sent), "")
                    events.append({
                        "event_type": et, "name": kw_.lower(), "details": "", "date_text": tt, "date": "",
                        "severity": "mild" if "mild" in sent else "none",
                        "direction": "worse" if "worse" in sent else ("better" if "better" in sent else "none"),
                        "evidence_label": "patient_interpretation" if "maybe" in sent.lower() else "observed_fact",
                        "source_quote": sent.strip().rstrip("."),
                    })
                    break
        return json.dumps({"events": events})
    if sysmsg.startswith("Rewrite"):
        return user.split("User:")[-1].strip()
    if sysmsg.startswith("You prepare"):
        ids = re.findall(r"\[([\w.]+)\]", user)[:3]
        cites = "".join(f"[{i}]" for i in ids)
        return f"## What happened\nThe patient reported tiredness and headaches over several weeks {cites}.\n## Questions\nHow long should the current medication continue {cites}?"
    ctx_ids = re.findall(r"^\[([\w.]+)\]", user, flags=re.M)
    return f"Based on the journal, see {''.join('[' + i + ']' for i in ctx_ids[:2])}." if ctx_ids else "I can't find that in the journal."
