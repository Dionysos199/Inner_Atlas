"""Chat over the journal with short-term memory and entry detection.

Same idea as the course notebook's ContextChatEngine (retriever + memory + prompt
+ LLM), written out step by step so each stage can be measured, and pointed at a
local Ollama model instead of a cloud API.
"""
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import uuid

import evidence
import llm as llm_module
import timeline


_CLASSIFIER_EXECUTOR = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="journal-entry-classifier",
)
_CLASSIFICATION_TIMEOUT_SECONDS = 30

RECORD_TYPES = (
    "none",
    "journal_entry",
    "appointment",
    "lab_result",
    "medication",
)

RECORD_FIELD_NAMES = {
    "appointment": (
        "source",
        "reason",
        "findings",
        "plan_or_recommendation",
        "limitations_or_uncertainty",
        "notes",
    ),
    "lab_result": (
        "test_name",
        "result",
        "unit",
        "reference_range",
        "notes",
    ),
    "medication": (
        "medication_name",
        "dose",
        "frequency",
        "status",
        "notes",
    ),
}

_EXCLUSIVE_FIELD_GROUPS = {
    "appointment": {
        "source",
        "reason",
        "findings",
        "plan_or_recommendation",
        "limitations_or_uncertainty",
    },
    "lab_result": {"test_name", "result", "unit", "reference_range"},
    "medication": {"medication_name", "dose", "frequency", "status"},
}

_JOURNAL_CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "is_personal_health_report": {"type": "boolean"},
        "record_type": {
            "type": "string",
            "enum": list(RECORD_TYPES),
        },
        "date_phrase": {"type": ["string", "null"]},
        "entry_text": {"type": ["string", "null"]},
        "fields": {
            "type": ["object", "null"],
            "properties": {
                "source": {"type": ["string", "null"]},
                "reason": {"type": ["string", "null"]},
                "findings": {"type": ["string", "null"]},
                "plan_or_recommendation": {"type": ["string", "null"]},
                "limitations_or_uncertainty": {"type": ["string", "null"]},
                "test_name": {"type": ["string", "null"]},
                "result": {"type": ["string", "null"]},
                "unit": {"type": ["string", "null"]},
                "reference_range": {"type": ["string", "null"]},
                "medication_name": {"type": ["string", "null"]},
                "dose": {"type": ["string", "null"]},
                "frequency": {"type": ["string", "null"]},
                "status": {"type": ["string", "null"]},
                "notes": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    "required": [
        "is_personal_health_report",
        "record_type",
        "date_phrase",
        "entry_text",
        "fields",
    ],
    "additionalProperties": False,
}

_JOURNAL_CLASSIFICATION_PROMPT = """Use the recent conversation to interpret the current user message.
Classify whether it reports the user's own actual health experience, or asks to
record a health experience already reported. Return false for retrospective
questions about journal facts, general medical questions, information, or
hypothetical statements.

When true, entry_text must be copied exactly from one user message in the
conversation, selecting the health report rather than an instruction to record it.
Never use assistant text as evidence or add details. Return null if no exact user
message can be selected.
For date_phrase, copy one exact date or relative-date phrase from entry_text, or
return null if none is present. Never normalize, infer, or invent a date.

Set record_type to:
- "none" when is_personal_health_report is false.
- "appointment" only when entry_text clearly describes one appointment, visit, or consultation.
- "lab_result" only when entry_text clearly describes one lab test, biomarker measurement, or diagnostic test result.
- "medication" only when entry_text clearly describes taking, starting, changing, or stopping a medication or supplement.
- "journal_entry" for general symptoms or health observations, or whenever the record type is ambiguous or mixes multiple record types (e.g., symptoms, an appointment, and a medication together).

For fields:
- Return null when record_type is "none" or "journal_entry".
- For "appointment", return an object using only keys from source, reason, findings, plan_or_recommendation, limitations_or_uncertainty, notes.
- For "lab_result", return an object using only keys from test_name, result, unit, reference_range, notes.
- For "medication", return an object using only keys from medication_name, dose, frequency, status, notes.
- Extract field values strictly from entry_text; use null for any field not stated. Never invent details or use assistant text.

Return only a JSON object with exactly these keys:
- is_personal_health_report: boolean
- record_type: "none" | "journal_entry" | "appointment" | "lab_result" | "medication"
- date_phrase: string or null
- entry_text: string or null
- fields: object or null"""


def _normalize_structured_fields(record_type, raw_fields):
    """Validate and normalize extracted fields, falling back to journal_entry if mixed or empty."""
    if raw_fields is None:
        return "journal_entry", None
    if not isinstance(raw_fields, dict):
        raise ValueError("The classifier returned invalid structured fields.")

    allowed_keys = RECORD_FIELD_NAMES[record_type]
    non_empty_exclusive_groups = [
        group_name
        for group_name, group_keys in _EXCLUSIVE_FIELD_GROUPS.items()
        if any(
            isinstance(raw_fields.get(key), str) and raw_fields.get(key).strip()
            for key in group_keys
        )
    ]
    if len(non_empty_exclusive_groups) > 1 or (
        non_empty_exclusive_groups and non_empty_exclusive_groups != [record_type]
    ):
        return "journal_entry", None

    normalized = {}
    for key in allowed_keys:
        value = raw_fields.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError("The classifier returned a non-string structured field.")
        normalized[key] = value.strip() if isinstance(value, str) else ""

    if record_type == "lab_result" and not normalized["test_name"]:
        return "journal_entry", None
    if record_type == "medication" and not normalized["medication_name"]:
        return "journal_entry", None
    if record_type == "appointment" and not any(normalized.values()):
        return "journal_entry", None

    return record_type, normalized


def classify_personal_health_report(text, llm_fn=None, conversation_history=None):
    """Classify a report in context and only return verbatim user-provided text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A non-empty message is required for classification.")
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in (conversation_history or [])[-8:]
        if isinstance(message, dict)
        and message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
    ]
    transcript = {
        "recent_conversation": history,
        "current_user_message": text,
    }
    classifier = llm_fn or llm_module.chat
    raw = classifier(
        [
            {"role": "system", "content": _JOURNAL_CLASSIFICATION_PROMPT},
            {
                "role": "user",
                "content": json.dumps(transcript, ensure_ascii=False),
            },
        ],
        schema=_JOURNAL_CLASSIFICATION_SCHEMA,
        timeout=_CLASSIFICATION_TIMEOUT_SECONDS,
    )
    try:
        result = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The classifier did not return valid JSON.") from exc
    expected_keys = {
        "is_personal_health_report",
        "record_type",
        "date_phrase",
        "entry_text",
        "fields",
    }
    if (
        not isinstance(result, dict)
        or set(result) != expected_keys
        or not isinstance(result.get("is_personal_health_report"), bool)
        or result.get("record_type") not in RECORD_TYPES
        or (
            result.get("date_phrase") is not None
            and not isinstance(result.get("date_phrase"), str)
        )
        or (
            result.get("entry_text") is not None
            and not isinstance(result.get("entry_text"), str)
        )
    ):
        raise ValueError("The classifier returned an invalid result.")

    is_report = result["is_personal_health_report"]
    record_type = result["record_type"]
    entry_text = result["entry_text"]
    raw_fields = result["fields"]
    user_messages = [
        message["content"]
        for message in history
        if message["role"] == "user"
    ] + [text]
    if is_report:
        if not entry_text or entry_text not in user_messages:
            raise ValueError("The classifier returned ungrounded entry text.")
        if record_type == "none":
            record_type = "journal_entry"
    else:
        if entry_text is not None:
            raise ValueError("The classifier returned entry text for a non-report.")
        if record_type != "none":
            raise ValueError("The classifier returned a record type for a non-report.")
        if raw_fields is not None:
            raise ValueError("The classifier returned fields for a non-report.")

    date_phrase = result["date_phrase"]
    if not date_phrase or not entry_text or date_phrase not in entry_text:
        date_phrase = None

    if not is_report:
        fields = None
    elif record_type == "journal_entry":
        if raw_fields is not None and not isinstance(raw_fields, dict):
            raise ValueError("The classifier returned invalid structured fields.")
        fields = None
    else:
        record_type, fields = _normalize_structured_fields(record_type, raw_fields)

    return {
        "is_personal_health_report": is_report,
        "record_type": record_type,
        "date_phrase": date_phrase,
        "entry_text": entry_text,
        "fields": fields,
    }


def resolve_entry_date(date_phrase, original_text, submission_date):
    """Resolve a quoted date phrase against the date the message was submitted."""
    if date_phrase and date_phrase in original_text:
        resolved, _ = timeline.resolve_date(date_phrase, "", submission_date)
        return date.fromisoformat(resolved)
    return submission_date


def submit_personal_health_classification(
    text, llm_fn=None, conversation_history=None
):
    """Run classification off the chat-response path."""
    return _CLASSIFIER_EXECUTOR.submit(
        classify_personal_health_report,
        text,
        llm_fn,
        conversation_history,
    )

SYSTEM = """You help a patient explore their own health journal and research notes.
Rules:
- Answer general knowledge and conversational questions directly. Do not search the journal unless
  evidence from the user's journal or research library would help.
- Use the search_journal tool when a question requires journal facts, patient history, or specific
  sources. Choose the search method and query needed for the question.
- For latest or last-event questions, request sort="newest" and include the event type in the query.
- Use the user's current message for a brief, natural acknowledgment. Do not infer
  details beyond what the user said.
- Use only CONTEXT passages for claims about the journal or research. Cite each such
  statement with its passage id, like [N012] or [P003.2].
- If a question about the journal is not answered by CONTEXT, say exactly:
  "I can't find that in the journal."
- Keep personal observations separate from published research; say which one a statement comes from.
- Never diagnose or recommend treatment or doses.
- Use the user's wording and timing to distinguish a completed appointment from a future one.
  For a completed appointment, acknowledge it and ask what happened or offer to record it;
  do not give preparation advice unless the user asks.
- For questions about the latest or last occurrence, compare the journal dates in the
  context and cite the record with the latest date. These are journal event dates.
- For broad longitudinal health-history, trend, or change-over-time questions, use
  search_journal with k=50 and sort="relevance". Compare evidence across event dates
  and record types, not only the most recent entries; make targeted follow-up searches
  when important evidence is missing.
- State event dates explicitly when available and cite source IDs. Identify evidence
  that supports the answer, contradictions, plausible alternative explanations, and
  information missing from the journal. Distinguish documented facts from interpretations;
  describe possible associations as possibilities, never as established causes.
- Use plain language a non-specialist can follow. Keep answers short."""

CONDENSE = ("Rewrite the last user question as one standalone question, using the conversation "
            "for missing context. Return only the question.")


MAX_TOOL_ITERATIONS = 4

SEARCH_JOURNAL_TOOL = {
    "type": "function",
    "function": {
        "name": "search_journal",
        "description": (
            "Search the user's local health journal and research library for evidence "
            "needed to answer the current question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A focused search query.",
                },
                "method": {
                    "type": "string",
                    "enum": ["keyword", "semantic", "hybrid"],
                    "description": "The retrieval operation to use.",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": (
                        "Candidate count for semantic or hybrid search. Matching keyword "
                        "results are also returned to preserve recall."
                    ),
                },
                "date_from": {
                    "type": "string",
                    "description": "Optional inclusive lower event-date bound, YYYY-MM-DD.",
                },
                "date_to": {
                    "type": "string",
                    "description": "Optional inclusive upper event-date bound, YYYY-MM-DD.",
                },
                "sort": {
                    "type": "string",
                    "enum": ["relevance", "newest", "oldest"],
                    "description": "Order matching passages by relevance or event date.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

GET_EVIDENCE_DETAILS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_evidence_details",
        "description": (
            "Return the complete structured details for an evidence ID returned by "
            "search_journal during the current request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "evidence_id": {
                    "type": "string",
                    "description": "An evidence ID returned by search_journal.",
                },
            },
            "required": ["evidence_id"],
            "additionalProperties": False,
        },
    },
}


class JournalChat:
    def __init__(self, retriever, llm_fn=None, method="hybrid", k=5, memory_turns=4, condense=True):
        self.r, self.llm = retriever, llm_fn or llm_module.chat
        self.method, self.k, self.turns, self.condense = method, k, memory_turns, condense
        self.history = []  # [(question, answer)]

    def _standalone(self, question):
        if not (self.condense and self.history):
            return question
        convo = "\n".join(
            f"User: {q}\nAssistant: {a}" for q, a in self.history[-self.turns:]
        )
        msgs = [
            {"role": "system", "content": CONDENSE},
            {"role": "user", "content": f"{convo}\nUser: {question}"},
        ]
        return self.llm(msgs).strip() or question

    def _messages(self, question):
        messages = [{"role": "system", "content": SYSTEM}]
        for q, a in self.history[-self.turns:]:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": question})
        return messages

    def _legacy_answer(self, question):
        standalone = self._standalone(question)
        hits = self.r.search(standalone, self.method, self.k)
        keyword_hits = self.r.search(standalone, "keyword", None)
        by_id = {doc_id: (doc_id, score, doc) for doc_id, score, doc in hits}
        by_id.update(
            {
                doc_id: (doc_id, score, doc)
                for doc_id, score, doc in keyword_hits
            }
        )
        hits = sorted(
            by_id.values(),
            key=lambda hit: (str(hit[2].get("date") or ""), hit[0]),
            reverse=True,
        )
        context = "\n\n".join(
            f"[{doc_id}] ({doc.get('date', '')}, {doc.get('source', '')}) {doc['text']}"
            for doc_id, _, doc in hits
        )
        messages = self._messages(question)
        messages[-1]["content"] = f"CONTEXT:\n{context}\n\nQUESTION: {question}"
        answer = self.llm(messages).strip()
        return answer, [doc_id for doc_id, _, _ in hits]

    @staticmethod
    def _parse_date_argument(value, name):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a YYYY-MM-DD string.")
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a valid YYYY-MM-DD date.") from exc
        if parsed.isoformat() != value:
            raise ValueError(f"{name} must use YYYY-MM-DD format.")
        return parsed

    def _execute_search(self, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        query = arguments.get("query")
        method = arguments.get("method", "hybrid")
        k = arguments.get("k", self.k)
        date_from = self._parse_date_argument(arguments.get("date_from"), "date_from")
        date_to = self._parse_date_argument(arguments.get("date_to"), "date_to")
        sort = arguments.get("sort", "newest")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search_journal requires a non-empty string query.")
        if method not in self.r.METHODS:
            raise ValueError("search_journal method must be keyword, semantic, or hybrid.")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
            raise ValueError("search_journal k must be an integer from 1 to 50.")
        if sort not in {"relevance", "newest", "oldest"}:
            raise ValueError("sort must be relevance, newest, or oldest.")
        if date_from and date_to and date_from > date_to:
            raise ValueError("date_from must not be later than date_to.")

        retrieval_k = (
            None
            if method == "keyword" and sort in {"newest", "oldest"}
            else k
        )
        hits = self.r.search(query.strip(), method, retrieval_k)
        if method != "keyword":
            keyword_hits = self.r.search(query.strip(), "keyword", None)
            by_id = {doc_id: (doc_id, score, doc) for doc_id, score, doc in hits}
            by_id.update(
                {
                    doc_id: (doc_id, score, doc)
                    for doc_id, score, doc in keyword_hits
                }
            )
            hits = list(by_id.values())

        def event_date(hit):
            value = hit[2].get("date")
            try:
                return date.fromisoformat(str(value))
            except (TypeError, ValueError):
                return None

        hits = [
            hit
            for hit in hits
            if (
                (date_from is None or (event_date(hit) and event_date(hit) >= date_from))
                and (date_to is None or (event_date(hit) and event_date(hit) <= date_to))
            )
        ]
        if sort == "newest":
            hits.sort(
                key=lambda hit: (event_date(hit) or date.min, hit[0]),
                reverse=True,
            )
        elif sort == "oldest":
            hits.sort(key=lambda hit: (event_date(hit) or date.max, hit[0]))
        results = [
            {
                "id": doc_id,
                "event_date": doc.get("date") or None,
                "source": doc.get("source", ""),
                "text": doc["text"],
            }
            for doc_id, _, doc in hits
        ]
        return {
            "results": results,
            "source_ids": [doc_id for doc_id, _, _ in hits],
        }

    @staticmethod
    def _json_default(value):
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable."
        )

    def _execute_evidence_details(self, arguments, exposed_evidence_ids):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        evidence_id = arguments.get("evidence_id")
        if (
            not isinstance(evidence_id, str)
            or not evidence_id
            or evidence_id != evidence_id.strip()
        ):
            raise ValueError("get_evidence_details requires a non-empty evidence_id string.")

        document = self.r.docs.get(evidence_id)
        if document is None:
            raise ValueError(f"Unknown evidence ID: {evidence_id}.")
        if evidence_id not in exposed_evidence_ids:
            raise ValueError(
                f"Evidence ID {evidence_id} was not returned by search_journal "
                "during this request."
            )
        item = document.get("evidence_item")
        if not isinstance(item, evidence.EvidenceItem):
            raise ValueError(f"Evidence details are unavailable for ID {evidence_id}.")

        fields = (
            "evidence_id",
            "record_id",
            "record_type",
            "evidence_type",
            "journal_id",
            "event_date",
            "source_id",
            "source_text",
            "structured_values",
            "measurement",
            "provenance",
        )
        result = {field: getattr(item, field) for field in fields}
        return json.loads(
            json.dumps(
                result,
                ensure_ascii=False,
                default=self._json_default,
                allow_nan=False,
            )
        )

    @staticmethod
    def _normalize_tool_calls(tool_calls):
        if not isinstance(tool_calls, list):
            raise ValueError("The model returned malformed tool calls.")
        normalized = []
        seen_ids = set()
        for call in tool_calls:
            if not isinstance(call, dict):
                raise ValueError("The model returned a malformed tool call.")
            function = call.get("function")
            if (
                not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"].strip()
            ):
                raise ValueError("The model returned a malformed tool function.")
            call_id = call.get("id")
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or call_id != call_id.strip()
                or call_id in seen_ids
            ):
                call_id = f"call_{uuid.uuid4().hex}"
            seen_ids.add(call_id)
            normalized.append(
                {
                    **call,
                    "id": call_id,
                    "type": "function",
                    "function": function,
                }
            )
        return normalized

    def ask(self, question):
        tool_capable = getattr(self.llm, "supports_native_tools", False)
        if not tool_capable:
            answer, source_ids = self._legacy_answer(question)
            self.history.append((question, answer))
            return answer, source_ids

        messages = self._messages(question)
        source_ids = []
        exposed_evidence_ids = set()
        for _ in range(MAX_TOOL_ITERATIONS):
            response = self.llm(
                messages,
                tools=[SEARCH_JOURNAL_TOOL, GET_EVIDENCE_DETAILS_TOOL],
                tool_choice="auto",
                return_response=True,
            )

            if isinstance(response, str):
                answer = response.strip()
                self.history.append((question, answer))
                return answer, list(dict.fromkeys(source_ids))
            if not isinstance(response, dict):
                raise ValueError("The Gemini-compatible provider returned an invalid response.")

            tool_calls = response.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                answer = response.get("content")
                if not isinstance(answer, str):
                    raise ValueError("The model returned neither text nor tool calls.")
                answer = answer.strip()
                self.history.append((question, answer))
                return answer, list(dict.fromkeys(source_ids))

            tool_calls = self._normalize_tool_calls(tool_calls)
            assistant_message = dict(response)
            assistant_message["role"] = "assistant"
            assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)

            for tool_call in tool_calls:
                tool_call_id = tool_call["id"]
                function = tool_call["function"]
                if function["name"] not in {
                    "search_journal",
                    "get_evidence_details",
                }:
                    tool_result = {
                        "error": (
                            "Only the search_journal and get_evidence_details tools "
                            "are available."
                        )
                    }
                else:
                    raw_arguments = function.get("arguments", "{}")
                    try:
                        arguments = (
                            json.loads(raw_arguments)
                            if isinstance(raw_arguments, str)
                            else raw_arguments
                        )
                        if function["name"] == "search_journal":
                            tool_result = self._execute_search(arguments)
                            source_ids.extend(tool_result["source_ids"])
                            exposed_evidence_ids.update(tool_result["source_ids"])
                        else:
                            tool_result = self._execute_evidence_details(
                                arguments,
                                exposed_evidence_ids,
                            )
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        tool_result = {"error": str(exc)}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": function["name"],
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        answer = (
            "I reached the maximum number of journal-search steps. "
            "Please refine the question and try again."
        )
        self.history.append((question, answer))
        return answer, list(dict.fromkeys(source_ids))
