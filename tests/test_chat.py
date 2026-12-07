import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chat


def test_personal_health_prefilter_rejects_general_questions():
    assert chat.might_be_personal_health_experience(
        "I had a severe headache this morning."
    )
    assert chat.might_be_personal_health_experience(
        "I've been sleeping badly this week."
    )
    assert not chat.might_be_personal_health_experience(
        "Can headaches be caused by stress?"
    )
    assert not chat.might_be_personal_health_experience(
        "What is the capital of France?"
    )


def test_classifier_returns_only_personal_report_and_verbatim_date_phrase():
    calls = []

    def fake_llm(messages, schema, timeout):
        calls.append((messages, schema, timeout))
        return json.dumps({
            "is_personal_health_report": True,
            "date_phrase": "this morning",
        })

    result = chat.classify_personal_health_report(
        "I had a severe headache this morning.",
        llm_fn=fake_llm,
    )

    assert result == {
        "is_personal_health_report": True,
        "date_phrase": "this morning",
    }
    assert calls[0][0][-1]["content"] == (
        "I had a severe headache this morning."
    )
    assert calls[0][1]["required"] == [
        "is_personal_health_report",
        "date_phrase",
    ]
    assert calls[0][2] > 0


def test_classifier_discards_a_date_phrase_not_present_in_original_message():
    result = chat.classify_personal_health_report(
        "I had a headache.",
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "date_phrase": "yesterday",
        }),
    )

    assert result == {
        "is_personal_health_report": True,
        "date_phrase": None,
    }


def test_classifier_can_reject_a_hypothetical_report():
    result = chat.classify_personal_health_report(
        "If I had a migraine, what would that mean?",
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": False,
            "date_phrase": None,
        }),
    )

    assert result["is_personal_health_report"] is False


def test_date_phrase_is_resolved_relative_to_submission_date():
    anchor = date(2026, 2, 10)

    assert chat.resolve_entry_date(
        "yesterday",
        "I had a headache yesterday.",
        anchor,
    ) == date(2026, 2, 9)
    assert chat.resolve_entry_date(
        "2026-02-01",
        "I had a headache on 2026-02-01.",
        anchor,
    ) == date(2026, 2, 1)


def test_missing_or_unresolved_date_uses_submission_date(monkeypatch):
    anchor = date(2026, 2, 10)
    monkeypatch.setattr(
        chat.timeline,
        "resolve_date",
        lambda phrase, llm_date, entry_date: (entry_date.isoformat(), "entry_date"),
    )

    assert chat.resolve_entry_date(None, "I had a headache.", anchor) == anchor
    assert chat.resolve_entry_date(
        "sometime",
        "I had a headache sometime.",
        anchor,
    ) == anchor
