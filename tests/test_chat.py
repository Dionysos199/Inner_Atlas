import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chat
import evidence
import retrieve


def test_chat_prompt_does_not_force_doctor_questions_for_completed_appointments():
    assert "distinguish a completed appointment from a future one" in chat.SYSTEM
    assert "offer to record it" in chat.SYSTEM
    assert "Suggest questions to ask a doctor instead" not in chat.SYSTEM


def test_chat_prompt_guides_longitudinal_health_history_synthesis():
    prompt = " ".join(chat.SYSTEM.split())
    assert 'search_journal with k=50 and sort="relevance"' in prompt
    assert "Compare evidence across event dates and record types" in prompt
    assert "make targeted follow-up searches" in prompt
    assert "State event dates explicitly" in prompt
    assert "cite source IDs" in prompt
    assert "contradictions, plausible alternative explanations" in prompt
    assert "information missing from the journal" in prompt
    assert "Distinguish documented facts from interpretations" in prompt
    assert "never as established causes" in prompt


def test_classifier_accepts_a_completed_appointment_as_a_health_report():
    message = "I had an appointment today with an endocrinologist."
    result = chat.classify_personal_health_report(
        message,
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "appointment",
            "date_phrase": "today",
            "entry_text": message,
            "fields": {
                "source": "endocrinologist",
                "reason": None,
                "findings": None,
                "plan_or_recommendation": None,
                "limitations_or_uncertainty": None,
                "notes": None,
            },
        }),
    )

    assert result == {
        "is_personal_health_report": True,
        "record_type": "appointment",
        "date_phrase": "today",
        "entry_text": message,
        "fields": {
            "source": "endocrinologist",
            "reason": "",
            "findings": "",
            "plan_or_recommendation": "",
            "limitations_or_uncertainty": "",
            "notes": "",
        },
    }


def test_classifier_returns_only_personal_report_and_verbatim_date_phrase():
    calls = []

    def fake_llm(messages, schema, timeout):
        calls.append((messages, schema, timeout))
        return json.dumps({
            "is_personal_health_report": True,
            "record_type": "journal_entry",
            "date_phrase": "this morning",
            "entry_text": "I had a severe headache this morning.",
            "fields": None,
        })

    result = chat.classify_personal_health_report(
        "I had a severe headache this morning.",
        llm_fn=fake_llm,
    )

    assert result == {
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": "this morning",
        "entry_text": "I had a severe headache this morning.",
        "fields": None,
    }
    assert json.loads(calls[0][0][-1]["content"]) == {
        "recent_conversation": [],
        "current_user_message": "I had a severe headache this morning.",
    }
    assert calls[0][1]["required"] == [
        "is_personal_health_report",
        "record_type",
        "date_phrase",
        "entry_text",
        "fields",
    ]
    assert calls[0][2] > 0


def test_classifier_uses_previous_health_report_for_entry_followup():
    report = "I had a headache on 6 December 2026."
    history = [
        {"role": "user", "content": report},
        {"role": "assistant", "content": "What happened during the headache?"},
    ]
    seen = []

    def fake_llm(messages, schema, timeout):
        seen.append(json.loads(messages[-1]["content"]))
        return json.dumps({
            "is_personal_health_report": True,
            "record_type": "journal_entry",
            "date_phrase": "6 December 2026",
            "entry_text": report,
            "fields": None,
        })

    result = chat.classify_personal_health_report(
        "Make this as an entry.",
        llm_fn=fake_llm,
        conversation_history=history,
    )

    assert result == {
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": "6 December 2026",
        "entry_text": report,
        "fields": None,
    }
    assert seen[0]["recent_conversation"] == history
    assert seen[0]["current_user_message"] == "Make this as an entry."


def test_classifier_rejects_entry_text_not_copied_from_user_messages():
    with np.testing.assert_raises_regex(ValueError, "ungrounded entry text"):
        chat.classify_personal_health_report(
            "Make this an entry.",
            llm_fn=lambda messages, schema, timeout: json.dumps({
                "is_personal_health_report": True,
                "record_type": "journal_entry",
                "date_phrase": None,
                "entry_text": "I had a headache yesterday.",
                "fields": None,
            }),
        )


def test_classifier_discards_a_date_phrase_not_present_in_original_message():
    result = chat.classify_personal_health_report(
        "I had a headache.",
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "journal_entry",
            "date_phrase": "yesterday",
            "entry_text": "I had a headache.",
            "fields": None,
        }),
    )

    assert result == {
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": None,
        "entry_text": "I had a headache.",
        "fields": None,
    }


def test_classifier_can_reject_a_hypothetical_report():
    result = chat.classify_personal_health_report(
        "If I had a migraine, what would that mean?",
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": False,
            "record_type": "none",
            "date_phrase": None,
            "entry_text": None,
            "fields": None,
        }),
    )

    assert result["is_personal_health_report"] is False
    assert result["record_type"] == "none"
    assert result["fields"] is None


def test_classifier_extracts_lab_result_and_medication_structured_fields():
    lab_message = "My ferritin came back at 42 ng/mL (range 15-150) yesterday."
    lab_result = chat.classify_personal_health_report(
        lab_message,
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "lab_result",
            "date_phrase": "yesterday",
            "entry_text": lab_message,
            "fields": {
                "test_name": "Ferritin",
                "result": "42",
                "unit": "ng/mL",
                "reference_range": "15-150",
                "notes": None,
            },
        }),
    )
    assert lab_result == {
        "is_personal_health_report": True,
        "record_type": "lab_result",
        "date_phrase": "yesterday",
        "entry_text": lab_message,
        "fields": {
            "test_name": "Ferritin",
            "result": "42",
            "unit": "ng/mL",
            "reference_range": "15-150",
            "notes": "",
        },
    }

    med_message = "I started magnesium 200 mg nightly today."
    med_result = chat.classify_personal_health_report(
        med_message,
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "medication",
            "date_phrase": "today",
            "entry_text": med_message,
            "fields": {
                "medication_name": "Magnesium",
                "dose": "200 mg",
                "frequency": "nightly",
                "status": "started",
                "notes": None,
            },
        }),
    )
    assert med_result == {
        "is_personal_health_report": True,
        "record_type": "medication",
        "date_phrase": "today",
        "entry_text": med_message,
        "fields": {
            "medication_name": "Magnesium",
            "dose": "200 mg",
            "frequency": "nightly",
            "status": "started",
            "notes": "",
        },
    }


def test_classifier_falls_back_to_journal_entry_when_mixed_or_incomplete():
    mixed_message = "My ferritin was 42 ng/mL and I started iron 65 mg today."
    mixed_result = chat.classify_personal_health_report(
        mixed_message,
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "lab_result",
            "date_phrase": "today",
            "entry_text": mixed_message,
            "fields": {
                "test_name": "Ferritin",
                "result": "42",
                "medication_name": "Iron",
            },
        }),
    )
    assert mixed_result == {
        "is_personal_health_report": True,
        "record_type": "journal_entry",
        "date_phrase": "today",
        "entry_text": mixed_message,
        "fields": None,
    }

    incomplete_message = "I got a blood test today."
    incomplete_result = chat.classify_personal_health_report(
        incomplete_message,
        llm_fn=lambda messages, schema, timeout: json.dumps({
            "is_personal_health_report": True,
            "record_type": "lab_result",
            "date_phrase": "today",
            "entry_text": incomplete_message,
            "fields": {"test_name": "", "result": ""},
        }),
    )
    assert incomplete_result["record_type"] == "journal_entry"
    assert incomplete_result["fields"] is None


def test_classifier_rejects_invalid_record_type_or_fields_for_non_report():
    with pytest.raises(ValueError, match="record type for a non-report"):
        chat.classify_personal_health_report(
            "What causes headaches?",
            llm_fn=lambda messages, schema, timeout: json.dumps({
                "is_personal_health_report": False,
                "record_type": "journal_entry",
                "date_phrase": None,
                "entry_text": None,
                "fields": None,
            }),
        )

    with pytest.raises(ValueError, match="fields for a non-report"):
        chat.classify_personal_health_report(
            "What causes headaches?",
            llm_fn=lambda messages, schema, timeout: json.dumps({
                "is_personal_health_report": False,
                "record_type": "none",
                "date_phrase": None,
                "entry_text": None,
                "fields": {"notes": "unexpected"},
            }),
        )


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


def test_chat_direct_answer_does_not_retrieve():
    class UnusedRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, *args, **kwargs):
            raise AssertionError("search must not run for a direct-answer question")

    def fake_llm(messages, **kwargs):
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["tools"][0]["function"]["name"] == "search_journal"
        return {"role": "assistant", "content": "A diary is a record of experiences."}

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        UnusedRetriever(),
        llm_fn=fake_llm,
    ).ask("What is a diary?")

    assert answer == "A diary is a record of experiences."
    assert source_ids == []


def test_chat_requests_keyword_search_for_specific_journal_fact():
    docs = [
        {
            "id": f"N00{index}",
            "text": "I had a headache " + "headache " * (7 - index),
            "date": f"2026-11-{index:02d}",
            "created_at": f"2026-12-{index:02d}",
            "source": "journal",
        }
        for index in range(1, 6)
    ]
    docs.append({
        "id": "N066",
        "text": "I had a headache once.",
        "date": "2026-12-06",
        "created_at": "2026-11-01",
        "source": "journal",
    })
    docs.extend(
        {
            "id": f"N{index:03d}",
            "text": f"An unrelated journal report number {index}.",
            "date": f"2026-10-{index:02d}",
            "source": "journal",
        }
        for index in range(10, 20)
    )

    def encode(texts):
        return np.asarray(
            [[1.0, 0.0] for _ in texts],
            dtype=np.float32,
        )

    retriever = retrieve.Retriever(docs, encode_fn=encode)
    question = "When did I have a headache last time?"
    assert "N066" not in [
        doc_id for doc_id, _, _ in retriever.search(question, "hybrid", 5)
    ]

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "provider_metadata": {"signature": "preserve-me"},
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"headache","method":"keyword","k":20}',
                    },
                }],
            }
        tool_message = messages[-1]
        assert tool_message["role"] == "tool"
        assert '"id": "N066"' in tool_message["content"]
        assert messages[-2]["provider_metadata"] == {"signature": "preserve-me"}
        return {
            "role": "assistant",
            "content": "Your latest headache was dated 2026-12-06 [N066].",
        }

    fake_llm.supports_native_tools = True

    answer, source_ids = chat.JournalChat(
        retriever,
        llm_fn=fake_llm,
    ).ask(question)

    assert "2026-12-06 [N066]" in answer
    assert "N066" in source_ids


def test_search_journal_newest_preserves_keyword_matches_beyond_top_k():
    docs = [
        {
            "id": f"N{index:03d}",
            "text": "Headache report " + ("headache " * (70 - index)),
            "date": f"2026-11-{index:02d}",
            "source": "journal",
        }
        for index in range(1, 21)
    ]
    docs.append({
        "id": "N066",
        "text": "Headache after train journey.",
        "date": "2026-12-06",
        "source": "journal",
    })

    def encode(texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    retriever = retrieve.Retriever(docs, encode_fn=encode)
    journal_chat = chat.JournalChat(retriever)
    result = journal_chat._execute_search({
        "query": "headache",
        "method": "hybrid",
        "k": 5,
        "sort": "newest",
    })

    assert result["source_ids"][0] == "N066"
    assert result["results"][0]["event_date"] == "2026-12-06"
    assert len(result["results"]) == 21
    assert "N001" in result["source_ids"]


def test_search_journal_k50_preserves_relevance_and_evidence_metadata():
    item = evidence.EvidenceItem(
        evidence_id="M050",
        record_id="050",
        record_type="medical_record",
        evidence_type="lab_result",
        journal_id="journal-1",
        event_date="2026-02-01",
        source_id="source-050",
        source_text="Ferritin result",
        provenance={
            "source_table": "medical_records",
            "source_row": 50,
            "search_source": "medical_record:labs.csv#row50",
        },
    )
    document = item.to_search_document()
    later_document = {
        "id": "M051",
        "text": "Later but less relevant result",
        "date": "2026-03-01",
        "source": "medical_record:labs.csv#row51",
    }

    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")
        docs = {item.evidence_id: document, "M051": later_document}

        def __init__(self):
            self.search_k = []

        def search(self, query, method, k):
            self.search_k.append(k)
            return [
                (item.evidence_id, 1.0, document),
                ("M051", 0.9, later_document),
            ]

    retriever = StubRetriever()
    journal_chat = chat.JournalChat(retriever)
    k_schema = chat.SEARCH_JOURNAL_TOOL["function"]["parameters"]["properties"]["k"]

    result = journal_chat._execute_search({
        "query": "ferritin",
        "method": "keyword",
        "k": 50,
        "sort": "relevance",
    })

    assert k_schema["maximum"] == 50
    assert retriever.search_k == [50]
    assert result["source_ids"] == ["M050", "M051"]
    assert [hit["id"] for hit in result["results"]] == ["M050", "M051"]
    assert result["results"][0] == {
        "id": "M050",
        "event_date": "2026-02-01",
        "source": "medical_record:labs.csv#row50",
        "text": "Ferritin result",
    }
    details = journal_chat._execute_evidence_details(
        {"evidence_id": "M050"},
        set(result["source_ids"]),
    )
    assert details["provenance"] == {
        "source_table": "medical_records",
        "source_row": 50,
        "search_source": "medical_record:labs.csv#row50",
    }

    journal_chat._execute_search({
        "query": "ferritin",
        "method": "keyword",
        "sort": "relevance",
    })
    assert retriever.search_k[-1] == 5

    with pytest.raises(ValueError, match="integer from 1 to 50"):
        journal_chat._execute_search({
            "query": "ferritin",
            "method": "keyword",
            "k": 51,
            "sort": "relevance",
        })


def test_search_journal_date_bounds_filter_results():
    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            return [
                (entry_id, 1.0, {
                    "text": entry_id,
                    "date": event_date,
                    "source": "journal",
                })
                for entry_id, event_date in (
                    ("N001", "2026-01-01"),
                    ("N002", "2026-02-01"),
                    ("N003", "2026-03-01"),
                )
            ]

    result = chat.JournalChat(StubRetriever())._execute_search({
        "query": "event",
        "method": "keyword",
        "k": 10,
        "date_from": "2026-02-01",
        "date_to": "2026-02-28",
    })

    assert result["source_ids"] == ["N002"]
    assert result["results"][0]["event_date"] == "2026-02-01"


def test_chat_fetches_complete_evidence_details_and_supports_multiple_tool_calls():
    item = evidence.EvidenceItem(
        evidence_id="M001",
        record_id="001",
        record_type="medical_record",
        evidence_type="lab_result",
        journal_id="journal-1",
        event_date="2026-02-01",
        source_id="source-1",
        source_text="Test name: Ferritin",
        structured_values={
            "test_name": "Ferritin",
            "metadata": {"observed_on": date(2026, 2, 1)},
        },
        measurement={
            "test_name": "Ferritin",
            "raw_value": 42,
            "unit": "ng/mL",
            "reference_range": {"low": 15, "high": 150},
        },
        provenance={"source_table": "medical_records", "source_row": 4},
    )
    document = {
        "id": item.evidence_id,
        "text": item.source_text,
        "date": item.event_date,
        "source": "medical_record",
        "evidence_item": item,
    }

    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")
        docs = {item.evidence_id: document}

        def search(self, query, method, k):
            return [(item.evidence_id, 1.0, document)]

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        assert [
            tool["function"]["name"] for tool in kwargs["tools"]
        ] == ["search_journal", "get_evidence_details"]
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-search",
                        "type": "function",
                        "function": {
                            "name": "search_journal",
                            "arguments": '{"query":"ferritin","method":"keyword"}',
                        },
                    },
                    {
                        "id": "call-details",
                        "type": "function",
                        "function": {
                            "name": "get_evidence_details",
                            "arguments": '{"evidence_id":"M001"}',
                        },
                    },
                ],
            }

        tool_messages = [message for message in messages if message["role"] == "tool"]
        assert [message["tool_call_id"] for message in tool_messages] == [
            "call-search",
            "call-details",
        ]
        details = json.loads(tool_messages[1]["content"])
        assert details == {
            "evidence_id": "M001",
            "record_id": "001",
            "record_type": "medical_record",
            "evidence_type": "lab_result",
            "journal_id": "journal-1",
            "event_date": "2026-02-01",
            "source_id": "source-1",
            "source_text": "Test name: Ferritin",
            "structured_values": {
                "test_name": "Ferritin",
                "metadata": {"observed_on": "2026-02-01"},
            },
            "measurement": {
                "test_name": "Ferritin",
                "raw_value": 42,
                "unit": "ng/mL",
                "reference_range": {"low": 15, "high": 150},
            },
            "provenance": {"source_table": "medical_records", "source_row": 4},
        }
        return {"role": "assistant", "content": "The ferritin result is 42 ng/mL."}

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        StubRetriever(),
        llm_fn=fake_llm,
    ).ask("What was my ferritin result?")

    assert answer == "The ferritin result is 42 ng/mL."
    assert source_ids == ["M001"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"evidence_id": ""}, "non-empty evidence_id"),
        ({"evidence_id": " M001"}, "non-empty evidence_id"),
        ({"evidence_id": 12}, "non-empty evidence_id"),
        ({"evidence_id": "M404"}, "Unknown evidence ID"),
        ({"evidence_id": "M002"}, "was not returned by search_journal"),
    ],
)
def test_evidence_details_reject_malformed_unknown_and_unexposed_ids(
    arguments,
    message,
):
    class StubRetriever:
        docs = {
            evidence_id: {
                "evidence_item": evidence.EvidenceItem(
                    evidence_id=evidence_id,
                    record_id=evidence_id,
                    record_type="journal_entry",
                    evidence_type="journal_entry",
                    journal_id="journal-1",
                    event_date=None,
                    source_id=None,
                    source_text="Entry text",
                )
            }
            for evidence_id in ("M001", "M002")
        }

    journal_chat = chat.JournalChat(StubRetriever())
    with pytest.raises(ValueError, match=message):
        journal_chat._execute_evidence_details(arguments, {"M001"})


def test_evidence_details_exposure_is_reset_for_each_ask():
    item = evidence.EvidenceItem(
        evidence_id="M001",
        record_id="001",
        record_type="medical_record",
        evidence_type="lab_result",
        journal_id="journal-1",
        event_date=None,
        source_id=None,
        source_text="Ferritin result",
    )
    document = {
        "id": item.evidence_id,
        "text": item.source_text,
        "date": None,
        "source": "medical_record",
        "evidence_item": item,
    }

    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")
        docs = {item.evidence_id: document}

        def search(self, query, method, k):
            return [(item.evidence_id, 1.0, document)]

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "search-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"ferritin","method":"keyword"}',
                    },
                }],
            }
        if len(calls) == 2:
            return {"role": "assistant", "content": "Found M001."}
        if len(calls) == 3:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "details-2",
                    "type": "function",
                    "function": {
                        "name": "get_evidence_details",
                        "arguments": '{"evidence_id":"M001"}',
                    },
                }],
            }

        details_result = json.loads(messages[-1]["content"])
        assert messages[-1]["tool_call_id"] == "details-2"
        assert "was not returned by search_journal" in details_result["error"]
        return {"role": "assistant", "content": "I cannot access those details."}

    fake_llm.supports_native_tools = True
    journal_chat = chat.JournalChat(StubRetriever(), llm_fn=fake_llm)

    first_answer, first_sources = journal_chat.ask("Find ferritin.")
    second_answer, second_sources = journal_chat.ask("Show M001 details.")

    assert first_answer == "Found M001."
    assert first_sources == ["M001"]
    assert second_answer == "I cannot access those details."
    assert second_sources == []


def test_chat_preserves_followup_history_for_tool_decisions():
    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            return [("N066", 1.0, {
                "text": "A headache was recorded.",
                "date": "2026-12-06",
                "source": "journal",
            })]

    def fake_llm(messages, **kwargs):
        combined = "\n".join(
            message["content"]
            for message in messages
            if isinstance(message.get("content"), str)
        )
        if "When did that happen?" not in combined:
            raise AssertionError("follow-up context was not preserved")
        if len([message for message in messages if message["role"] == "tool"]) == 0:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"the headache","method":"keyword","k":5}',
                    },
                }],
            }
        return {"role": "assistant", "content": "It happened on 2026-12-06 [N066]."}

    fake_llm.supports_native_tools = True
    journal_chat = chat.JournalChat(StubRetriever(), llm_fn=fake_llm)
    journal_chat.history = [(
        "What was the last symptom?",
        "You had a headache [N066].",
    )]

    answer, source_ids = journal_chat.ask("When did that happen?")

    assert "[N066]" in answer
    assert source_ids == ["N066"]


def test_chat_reports_unavailable_fact_after_empty_tool_result():
    class EmptyRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            return []

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"unrecorded surgery","method":"hybrid","k":5}',
                    },
                }],
            }
        assert '"results": []' in messages[-1]["content"]
        return {"role": "assistant", "content": "I can't find that in the journal."}

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        EmptyRetriever(),
        llm_fn=fake_llm,
    ).ask("Did I have surgery?")

    assert answer == "I can't find that in the journal."
    assert source_ids == []


def test_chat_handles_malformed_tool_arguments():
    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            raise AssertionError("invalid arguments must not reach the retriever")

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"","method":"other","k":3}',
                    },
                }],
            }
        assert '"error"' in messages[-1]["content"]
        return {"role": "assistant", "content": "The search arguments were invalid."}

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        StubRetriever(),
        llm_fn=fake_llm,
    ).ask("Find something")

    assert "invalid" in answer
    assert source_ids == []


@pytest.mark.parametrize("call_id", [None, "", "   ", 42])
def test_chat_repairs_missing_or_malformed_tool_call_ids(call_id):
    class EmptyRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            return []

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "search_journal",
                        "arguments": '{"query":"headache","method":"keyword","k":5}',
                    },
                }],
            }
        assistant_tool_call = messages[-2]["tool_calls"][0]
        tool_result = messages[-1]
        assert assistant_tool_call["id"]
        assert tool_result["tool_call_id"] == assistant_tool_call["id"]
        return {"role": "assistant", "content": "No matching record was found."}

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        EmptyRetriever(),
        llm_fn=fake_llm,
    ).ask("When did I have a headache?")

    assert answer == "No matching record was found."
    assert source_ids == []


def test_chat_stops_after_tool_iteration_limit():
    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def search(self, query, method, k):
            return []

    calls = []

    def fake_llm(messages, **kwargs):
        calls.append(messages)
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": f"call-{len(calls)}",
                "type": "function",
                "function": {
                    "name": "search_journal",
                    "arguments": '{"query":"headache","method":"keyword","k":5}',
                },
            }],
        }

    fake_llm.supports_native_tools = True
    answer, source_ids = chat.JournalChat(
        StubRetriever(),
        llm_fn=fake_llm,
    ).ask("Keep searching")

    assert len(calls) == chat.MAX_TOOL_ITERATIONS
    assert "maximum number" in answer
    assert source_ids == []


def test_chat_text_only_provider_remains_text_only():
    calls = []

    class EmptyRetriever:
        def __init__(self):
            self.searches = []

        def search(self, query, method, k):
            self.searches.append((query, method, k))
            return []

    def fake_llm(messages):
        calls.append(messages)
        assert messages[-1]["content"].startswith("CONTEXT:")
        return "This provider does not use tools."

    retriever = EmptyRetriever()
    answer, source_ids = chat.JournalChat(
        retriever,
        llm_fn=fake_llm,
    ).ask("General question")

    assert answer == "This provider does not use tools."
    assert source_ids == []
    assert len(calls) == 1
    assert [search[1] for search in retriever.searches] == ["hybrid", "keyword"]


def test_chat_uses_automatic_retrieval_for_providers_without_tool_support():
    class StubRetriever:
        METHODS = ("keyword", "semantic", "hybrid")

        def __init__(self):
            self.searches = []

        def search(self, query, method, k):
            self.searches.append((query, method, k))
            return [("N066", 1.0, {
                "text": "Headache was recorded on 2026-12-06.",
                "date": "2026-12-06",
                "source": "journal",
            })] if method == "keyword" else []

    retriever = StubRetriever()
    calls = []

    def text_only_llm(messages):
        calls.append(messages)
        assert "[N066] (2026-12-06, journal)" in messages[-1]["content"]
        return "The headache is recorded on 2026-12-06 [N066]."

    answer, source_ids = chat.JournalChat(
        retriever,
        llm_fn=text_only_llm,
    ).ask("When was my headache?")

    assert answer.endswith("[N066].")
    assert source_ids == ["N066"]
    assert [search[1] for search in retriever.searches] == ["hybrid", "keyword"]
    assert len(calls) == 1
