# Personal Health Journal (local, privacy-preserving)

Entries in, structured timeline out, searchable with sources, appointment brief with citations.
Built from the course RAG notebook (retriever + memory + prompt + LLM), rewritten step by step so each stage can be measured.

## Privacy rules
- The course notebook used Groq, a cloud API. **Do not use it for health text.** This project uses Ollama (local) instead.
- `data/sample_entries.csv` is synthetic. Keep your real entries only on your machine.
- Never share `data/`, `output/timeline.csv`, or the gold sheet. For the report and portfolio use redacted or invented examples.
- `ingest.redact()` is basic (emails, numbers). It does not remove names.

## Setup (once)
1. Install Ollama, then `ollama pull llama3.1`
2. `pip install -r requirements.txt`
3. `python tests/test_pipeline.py`  (checks the code with a mock model, no Ollama needed)
4. `jupyter notebook journal.ipynb` and run it top to bottom on the sample data.

## Streamlit interface
From this directory, run `streamlit run app.py`. The app opens with synthetic sample data; choose **Upload CSV** to load your own CSV with `date,text` columns. Use the Timeline tab to extract events, Search & chat to build the local retrieval index and ask questions, and Appointment brief to generate a cited summary.

Run Streamlit only on your own computer and do not expose its server publicly when using personal entries. Text generation uses your local Ollama server; semantic search uses a local embedding model.

## Your data
CSV with columns `date,text` (one row per entry). Or a folder of files named like `2026-03-14.txt`.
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
