"""What the system extracts from each journal entry, and the four evidence labels."""

EVENT_TYPES = [
    "symptom", "medication", "appointment", "test_result",
    "treatment", "observation", "question",
]
# Research evidence comes from the library, never from a personal entry.
EVIDENCE_LABELS = ["observed_fact", "patient_interpretation", "practitioner_assessment"]
SEVERITY = ["none", "mild", "moderate", "severe"]
DIRECTION = ["none", "better", "worse", "unchanged"]

_EVENT = {
    "type": "object",
    "properties": {
        "event_type": {"type": "string", "enum": EVENT_TYPES},
        "name": {"type": "string"},
        "details": {"type": "string"},
        "date_text": {"type": "string"},
        "date": {"type": "string"},
        "severity": {"type": "string", "enum": SEVERITY},
        "direction": {"type": "string", "enum": DIRECTION},
        "evidence_label": {"type": "string", "enum": EVIDENCE_LABELS},
        "source_quote": {"type": "string"},
    },
    "required": [
        "event_type", "name", "details", "date_text", "date",
        "severity", "direction", "evidence_label", "source_quote",
    ],
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"events": {"type": "array", "items": _EVENT}},
    "required": ["events"],
}
