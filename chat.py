"""Chat over the journal with short-term memory and entry detection.

Same idea as the course notebook's ContextChatEngine (retriever + memory + prompt
+ LLM), written out step by step so each stage can be measured, and pointed at a
local Ollama model instead of a cloud API.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import re

import llm as llm_module
import timeline


_CLASSIFIER_EXECUTOR = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="journal-entry-classifier",
)
_CLASSIFICATION_TIMEOUT_SECONDS = 30
_PERSONAL_REFERENCE = re.compile(r"\b(?:i|i['’]m|i['’]ve|i have|my|we|our)\b", re.I)
_HEALTH_EXPERIENCE = re.compile(
    r"\b(?:ache|aches|aching|allergy|anxious|anxiety|breathless|"
    r"cough|cramp|dizzy|dizziness|fatigue|fever|headache|insomnia|"
    r"medication|migraine|nausea|nauseous|pain|rash|sick|sleep|"
    r"sleeping|slept|sore|symptom|tired|vomit)\b",
    re.I,
)

_JOURNAL_CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "is_personal_health_report": {"type": "boolean"},
        "date_phrase": {"type": ["string", "null"]},
    },
    "required": ["is_personal_health_report", "date_phrase"],
    "additionalProperties": False,
}

_JOURNAL_CLASSIFICATION_PROMPT = """Classify whether the user's message reports their own actual health experience.
Return true only for a personal past or current experience. Return false for general
medical questions or information, and for hypothetical or conditional statements.
Do not rewrite the message or provide advice.

For date_phrase, copy one exact date or relative-date phrase from the user's message,
or return null if none is present. Never normalize, infer, or invent a date.
Return only a JSON object with exactly these keys:
- is_personal_health_report: boolean
- date_phrase: string or null"""


def might_be_personal_health_experience(text):
    """Cheap local gate before making an LLM classification request."""
    return bool(
        isinstance(text, str)
        and _PERSONAL_REFERENCE.search(text)
        and _HEALTH_EXPERIENCE.search(text)
    )


def classify_personal_health_report(text, llm_fn=None):
    """Classify a likely health report without changing its original text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A non-empty message is required for classification.")
    classifier = llm_fn or llm_module.chat
    raw = classifier(
        [
            {"role": "system", "content": _JOURNAL_CLASSIFICATION_PROMPT},
            {"role": "user", "content": text},
        ],
        schema=_JOURNAL_CLASSIFICATION_SCHEMA,
        timeout=_CLASSIFICATION_TIMEOUT_SECONDS,
    )
    try:
        result = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The classifier did not return valid JSON.") from exc
    if (
        not isinstance(result, dict)
        or set(result) != {
            "is_personal_health_report",
            "date_phrase",
        }
        or not isinstance(result.get("is_personal_health_report"), bool)
        or (
            result.get("date_phrase") is not None
            and not isinstance(result.get("date_phrase"), str)
        )
    ):
        raise ValueError("The classifier returned an invalid result.")

    date_phrase = result["date_phrase"]
    if not date_phrase or date_phrase not in text:
        date_phrase = None
    return {
        "is_personal_health_report": result["is_personal_health_report"],
        "date_phrase": date_phrase,
    }


def resolve_entry_date(date_phrase, original_text, submission_date):
    """Resolve a quoted date phrase against the date the message was submitted."""
    if date_phrase and date_phrase in original_text:
        resolved, _ = timeline.resolve_date(date_phrase, "", submission_date)
        return date.fromisoformat(resolved)
    return submission_date


def submit_personal_health_classification(text, llm_fn=None):
    """Run classification off the chat-response path."""
    return _CLASSIFIER_EXECUTOR.submit(
        classify_personal_health_report,
        text,
        llm_fn,
    )

SYSTEM = """You help a patient explore their own health journal and research notes.
Rules:
- Answer ONLY from the CONTEXT passages. Each passage has an id in square brackets.
- After every statement, cite the passage ids it came from, like [N012] or [P003.2].
- If the context does not contain the answer, say exactly: "I can't find that in the journal."
- Keep personal observations separate from published research; say which one a statement comes from.
- Never diagnose, never recommend treatment or doses. Suggest questions to ask a doctor instead.
- Use plain language a non-specialist can follow. Keep answers short."""

CONDENSE = ("Rewrite the last user question as one standalone question, using the conversation "
            "for missing context. Return only the question.")


class JournalChat:
    def __init__(self, retriever, llm_fn=None, method="hybrid", k=5, memory_turns=4, condense=True):
        self.r, self.llm = retriever, llm_fn or llm_module.chat
        self.method, self.k, self.turns, self.condense = method, k, memory_turns, condense
        self.history = []  # [(question, answer)]

    def _standalone(self, question):
        if not (self.condense and self.history):
            return question
        convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in self.history[-self.turns:])
        msgs = [{"role": "system", "content": CONDENSE},
                {"role": "user", "content": f"{convo}\nUser: {question}"}]
        return self.llm(msgs).strip() or question

    def ask(self, question):
        standalone = self._standalone(question)
        hits = self.r.search(standalone, self.method, self.k)
        context = "\n\n".join(f"[{i}] ({d.get('date', '')}, {d.get('source', '')}) {d['text']}"
                              for i, _, d in hits)
        msgs = [{"role": "system", "content": SYSTEM}]
        for q, a in self.history[-self.turns:]:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})
        answer = self.llm(msgs).strip()
        self.history.append((question, answer))
        return answer, [i for i, _, _ in hits]
