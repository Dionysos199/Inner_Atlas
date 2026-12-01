"""Chat over the journal with short-term memory.

Same idea as the course notebook's ContextChatEngine (retriever + memory + prompt
+ LLM), written out step by step so each stage can be measured, and pointed at a
local Ollama model instead of a cloud API.
"""
import llm as llm_module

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
