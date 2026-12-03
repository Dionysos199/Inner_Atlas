# Personal Health Journal (local, privacy-preserving)

Entries in, structured timeline out, searchable with sources, appointment brief with citations.
Built from the course RAG notebook (retriever + memory + prompt + LLM), rewritten step by step so each stage can be measured.

## Privacy rules
- By default, text generation uses Ollama on your computer and embeddings are computed locally.
- The app also offers external **OpenAI-compatible APIs** and the **Anthropic Claude API**. This is a significant privacy risk for health data: the selected provider receives raw journal text for extraction, retrieved passages and questions for chat, and derived timeline events for briefs. The provider and its subprocessors may process, log, retain, or use submitted data according to their terms. HTTPS protects data in transit but does not prevent the provider from accessing it.
- Before enabling an external provider, review its privacy, retention, and model-training policies and confirm that you have the required consent/authorization. Do not send real health data unless the provider is approved for that use. Prefer synthetic or carefully redacted data. The app requires an explicit acknowledgment before sending external LLM requests; this does not make the transfer private or compliant.
- `data/sample_entries.csv` is synthetic. Keep your real entries only on your machine.
- Never share `data/`, `output/timeline.csv`, or the gold sheet. For the report and portfolio use redacted or invented examples.
- `ingest.redact()` is basic (emails, numbers). It does not remove names.

## Setup (once)
1. Install Ollama, then `ollama pull llama3.1`
2. `pip install -r requirements.txt`
3. `python tests/test_pipeline.py`  (checks the code with a mock model, no Ollama needed)
4. `jupyter notebook journal.ipynb` and run it top to bottom on the sample data.

## Streamlit interface
From this directory, run `streamlit run app.py`. The app opens with synthetic sample data; choose **Upload file** to load CSV, JSON, or JSONL entries with `date` and `text` fields. Use the sidebar to create and switch between persistent conversations or manage extraction archives. The Timeline tab loads archives without extraction or extracts into a new archive / explicitly selected resume archive; Conversations builds the local retrieval index and answers questions; Appointment brief generates a cited summary.

Run Streamlit only on your own computer and do not expose its server publicly when using personal entries. The default language model is local Ollama; you can choose a model name in the sidebar. External mode offers an OpenAI-compatible HTTPS chat-completions API (configure its base URL, model, and API key) or the Anthropic Claude API (enter a Claude model name and Anthropic API key). Both require an explicit privacy-risk acknowledgment before sending requests. Never put API keys in source code or commit them.
Semantic search uses a local embedding model.
Extraction archives are stored locally under `output/timeline_cache/snapshots/`, separately from conversations in `output/conversations/`. Archives are never automatically reused: select an archive and choose **Continue / Resume** to reuse matching entry fingerprints. Reuse requires known, matching model and prompt metadata; legacy, incomplete, or incompatible archives are not reused. Changed entries are re-extracted into a separate archive so the selected source remains intact. Archive deletion removes only the selected snapshot's CSV and metadata after confirmation. Conversations and archives remain local and are covered by the existing `output/` ignore rule.

## Your data
CSV, JSON, or JSONL with `date` and `text` fields (one row per entry). Or a folder of files named like `2026-03-14.txt`.
Papers and notes: drop `.txt`, `.md` or `.pdf` into `data/library/`.

## Three days
**Day 1 - extraction and timeline.** Run on the sample, then ~20 of your entries. Read every extracted event. Compare prompts v1 and v2. Fix the prompt, not the data. Run all entries and save the timeline.
**Day 2 - retrieval, library, chat.** Build the index, compare keyword / semantic / hybrid by eye, add 3-5 papers, try the chat with follow-ups. Check it says "I can't find that in the journal" when it should.
**Day 3 - brief, patterns, evaluation start.** Generate a brief and run the citation check. Export the gold sheet and label as many entries as you can. Write 30-40 queries.

After day 3 you have a working prototype. The measured results (extraction F1, retrieval hit@k, citation rate) need the labeling to be finished.

## What is tested and what is not
Tested with a mock model: parsing, date resolution, quote check, indexes, fusion, chat memory, brief citation check, metrics, plot.
**Not tested: the quality of any real model.** Whether llama3.1 extracts well from your entries, in your languages, is exactly what the evaluation measures. Expect mistakes, especially with relative dates and non-English text.

## Files
config - settings | llm - Ollama client | schema - event fields and evidence labels | ingest - load, redact, split
extract - entries to events | timeline - dates and table | library - papers to passages | retrieve - keyword, semantic, hybrid
chat - chat with memory | brief - brief and citation check | patterns - timeline plot | evaluate - all measurements

## Limits
No diagnosis, treatment advice or doses. The plot shows timing only. One person's data: findings do not generalize and do not show cause.
