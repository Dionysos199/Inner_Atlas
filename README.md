# Inner Atlas

**A personal health diary with an AI assistant.**

Inner Atlas begins as an intimate diary: a place to write about your health in your own words, without having to sound like a doctor. Over time it grows into a personal archive that also holds consultations, lab results and research. An AI assistant helps you explore that history in conversation, with the evidence visible and the uncertainty intact.

- **Traceability:** answers cite the dated diary entries and documents they draw on.
- **Explicit uncertainty:** associations are leads, not proof. If the diary holds no evidence, the assistant is instructed to say so.
- **Human control:** the assistant can suggest a diary entry in your own words. Only you can save it.

Under the hood: entries in, structured timeline out, searchable with sources, appointment brief with citations. Each stage (retriever, memory, prompt, LLM) is written out step by step so it can be measured.

## Privacy rules
- By default, text generation uses Ollama on your computer and embeddings are computed locally.
- The app also offers external **OpenAI-compatible APIs**, **Google Gemini** through its OpenAI-compatible endpoint, and the **Anthropic Claude API**. This is a significant privacy risk for health data: the selected provider receives raw journal text for extraction, retrieved passages and questions for chat, and derived timeline events for briefs. The provider and its subprocessors may process, log, retain, or use submitted data according to their terms. HTTPS protects data in transit but does not prevent the provider from accessing it.
- Before enabling an external provider, review its privacy, retention, and model-training policies and confirm that you have the required consent/authorization. Do not send real health data unless the provider is approved for that use. Prefer synthetic or carefully redacted data. The app requires an explicit acknowledgment before sending external LLM requests; this does not make the transfer private or compliant.
- `data/sample_entries.csv` is synthetic. Keep your real entries only on your machine.
- Never share `data/`, `output/timeline.csv`, or the gold sheet. For demos and screenshots use redacted or invented examples.
- `ingest.redact()` is basic (emails, numbers). It does not remove names.

## Setup (once)
1. Install Ollama, then `ollama pull llama3.1`
2. `pip install -r requirements.txt`
3. `pytest`  (runs the full test suite with mock models, no Ollama or external API needed)
4. `jupyter notebook journal.ipynb` and run it top to bottom on the sample data.

## Streamlit interface
From this directory, run `streamlit run app.py`. The first screen is **Search & Chat / Conversations**. Use **Journal** to create and switch journals, select the bundled synthetic sample, upload CSV/JSON/JSONL entries with `date` and `text` fields, import a folder of dated TXT entries, add structured medical-record CSVs, enter lab or diagnostic-test records manually (automated extraction from uploaded PDFs or images is not implemented yet), or upload journal-scoped research materials in PDF, TXT, or Markdown format. **Timeline** includes the Appointment Brief section; **Settings** contains model controls.

Run Streamlit only on your own computer and do not expose its server publicly when using personal entries. The default language model is local Ollama. External mode offers an OpenAI-compatible HTTPS chat-completions API or Anthropic Claude. Gemini uses Google's OpenAI-compatible endpoint; its base URL and model are saved in the Git-ignored `.streamlit/gemini.toml`, and its API key is saved in `.streamlit/secrets.toml` (or can be supplied through Streamlit secrets or `GEMINI_API_KEY`). The local secrets file is plaintext; do not commit it. External requests require an explicit privacy-risk acknowledgment before sending journal-derived data.
Semantic search uses a local embedding model.
Journals, entries, structured medical records, original research-material files, and conversations are stored in the local SQLite database at `output/journal/journals.sqlite3`. Research uploads are associated with the selected journal; identical file contents are not stored twice within that journal. Conversation records are associated with one journal; switching journals filters the list and clears the active chat context. Existing conversations from the former JSON store are imported once as unassigned, preserved in `output/conversations/conversations.json`, and require an explicit journal association before use.

Retrieval indexes are stored under `output/retrieval_indexes/`, separately per journal. The Journal page shows whether the index is ready, outdated, or missing and offers an update when needed. Each index combines that journal's entries, medical records, and uploaded research materials with the intentionally global papers in `data/library/`. After confirming a conversational journal entry, the app rebuilds the index automatically; if refresh fails, the chat offers a retry. A valid index is reused when journal entries, available research passages and medical records, and the embedding model are unchanged. Semantic vectors persist to disk; the lightweight BM25 structure is reconstructed from the current documents.

Chat interprets journal-entry requests in recent conversation context and proposes only exact text supplied by the user. Entries are written only after explicit confirmation. For questions about the latest occurrence, retrieval includes all matching keyword evidence and compares the journal entry dates, rather than record-creation timestamps.

Extraction archives are stored locally under `output/timeline_cache/snapshots/`. The Timeline screen reuses an exact completed archive for the selected journal, prompt, and model; changed or interrupted work is continued incrementally when compatible. **Rebuild timeline** explicitly creates a fresh extraction. New snapshots are journal-scoped. Older snapshots without journal metadata remain intact and require confirmation before loading or resuming; incompatible or unknown archives are not silently associated with a journal. Archive deletion removes only the selected snapshot's CSV and metadata after confirmation. Local app data is covered by the existing `output/` ignore rule.

## Your data
CSV, JSON, or JSONL with `date` and `text` fields (one row per entry). Or a folder of files named like `2026-03-14.txt`.
Global papers and notes: drop `.txt`, `.md` or `.pdf` into `data/library/`. Journal-specific research materials can be uploaded and removed from the Journal page.

## Evaluation
`evaluate.py` measures extraction F1, retrieval hit@k and citation rate.
1. **Extraction:** run on the sample, then on about 20 of your entries. Read every extracted event and compare prompts v1 and v2. Fix the prompt, not the data.
2. **Retrieval and chat:** compare keyword, semantic and hybrid search, and try follow-up questions. Check that the assistant says "I can't find that in the journal" when it should.
3. **Brief:** generate a brief and run the citation check.
4. **Measured results:** export the gold sheet, label entries by hand and write 30-40 queries. This labeling is not finished, so there are no measured results yet.

## What is tested and what is not
Tested with mock models and fakes (`pytest`): Streamlit UI flows, SQLite journal/conversation stores, LLM provider clients, Gemini settings, parsing, date resolution, quote check, indexes, fusion, chat memory and tool calls, brief citation check, metrics, plot.
**Not tested: the quality of any real model.** Whether llama3.1 extracts well from your entries, in your languages, is exactly what the evaluation measures. Expect mistakes, especially with relative dates and non-English text.

## Files
app - Streamlit UI | config - settings | llm - Ollama, OpenAI-compatible, Gemini, and Claude clients | gemini_settings - local Gemini config
journal_store - SQLite journals, entries, medical records, and research uploads | conversation_store - SQLite conversations
schema - event fields and evidence labels | ingest - load, redact, split | extract - entries to events
timeline - dates and table | timeline_cache - extraction snapshots | library - papers and uploads to passages
retrieve - keyword, semantic, hybrid | chat - chat with memory and entry detection | brief - brief and citation check
patterns - timeline plot | evaluate - all measurements

## Limits
No diagnosis, treatment advice or doses. The plot shows timing only. One person's data: findings do not generalize and do not show cause.
