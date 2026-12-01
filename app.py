"""Local Streamlit interface for the personal health journal pipeline."""
from datetime import date
from io import BytesIO

import pandas as pd
import streamlit as st

import brief
import chat
import config
import extract
import ingest
import library
import patterns
import retrieve
import timeline


st.set_page_config(page_title="Personal Health Journal", layout="wide")
st.title("Personal Health Journal")
st.caption("Explore your journal timeline, search entries, and prepare a sourced appointment brief.")
st.info(
    "Privacy: run this app on your own computer. Journal text is sent only to your configured "
    "local Ollama server; do not expose this Streamlit server to the internet."
)


def clear_derived_state():
    st.session_state.timeline_df = None
    st.session_state.retriever = None
    st.session_state.journal_chat = None
    st.session_state.pop("last_chat_result", None)


if "entries" not in st.session_state:
    st.session_state.entries = None
    st.session_state.entries_source = None
    clear_derived_state()

with st.sidebar:
    st.header("Journal data")
    data_choice = st.radio("Choose entries", ["Sample data", "Upload file"])
    if data_choice == "Sample data":
        if st.session_state.entries_source != "Sample data":
            st.session_state.entries = ingest.load_entries(config.DATA / "sample_entries.csv")
            st.session_state.entries_source = "Sample data"
            clear_derived_state()
        st.caption("The bundled sample is synthetic.")
    else:
        uploaded_file = st.file_uploader(
            "Upload journal entries",
            type=["csv", "json", "jsonl"],
        )
        if st.button("Load uploaded journal", disabled=uploaded_file is None):
            try:
                st.session_state.entries = ingest.load_entries(uploaded_file)
                st.session_state.entries_source = uploaded_file.name
                clear_derived_state()
                st.success(f"Loaded {len(st.session_state.entries)} entries.")
            except Exception as exc:
                st.error(f"Could not load the uploaded journal: {exc}")

entries = st.session_state.entries
if entries is None:
    st.warning("Choose sample data or upload a CSV to continue.")
    st.stop()

st.caption(f"Current journal: {st.session_state.entries_source} | {len(entries)} entries")

timeline_tab, chat_tab, brief_tab = st.tabs(["Timeline", "Search & chat", "Appointment brief"])

with timeline_tab:
    st.subheader("Extract events from entries")
    prompt_version = st.selectbox("Extraction prompt", ["v1", "v2"], index=1)
    if st.button("Extract events", type="primary"):
        try:
            with st.spinner("Extracting events with the local language model..."):
                events, statuses = extract.extract_all(entries, prompt=prompt_version)
                st.session_state.timeline_df = timeline.to_timeline(events)
            failures = {key: value for key, value in statuses.items() if value != "ok"}
            if failures:
                st.warning(f"{len(failures)} entries had extraction errors: {failures}")
            else:
                st.success(f"Extracted {len(events)} events.")
        except Exception as exc:
            st.error(f"Extraction failed. Check that Ollama is running and the configured model is available. Details: {exc}")

    timeline_df = st.session_state.timeline_df
    if timeline_df is None:
        st.info("Extract events to view the timeline and enable the brief.")
    elif timeline_df.empty:
        st.info("No events were extracted.")
    else:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Journal entries", len(entries))
        metric_cols[1].metric("Extracted events", len(timeline_df))
        metric_cols[2].metric("Quotes found in entries", f"{timeline_df.quote_ok.mean():.0%}")
        st.dataframe(timeline_df, use_container_width=True, hide_index=True)

        symptoms = sorted(timeline_df.loc[timeline_df.event_type == "symptom", "name"].dropna().unique())
        selection = st.selectbox("Plot symptom", ["All symptoms"] + symptoms)
        image_buffer = BytesIO()
        try:
            patterns.plot_timeline(
                timeline_df,
                symptom=None if selection == "All symptoms" else selection,
                path=image_buffer,
            )
            st.image(image_buffer.getvalue(), caption="Timing only; association does not establish cause.")
        except Exception as exc:
            st.error(f"Could not plot the timeline: {exc}")

with chat_tab:
    st.subheader("Search your journal and research notes")
    st.caption("Answers are grounded in retrieved passages and should not be treated as medical advice.")
    if st.session_state.retriever is None:
        if st.button("Build local search index"):
            try:
                with st.spinner("Building the local search index..."):
                    entry_docs = [
                        {"id": row.id, "text": row.text, "date": str(row.date), "source": row.source}
                        for row in entries.itertuples()
                    ]
                    library_docs = library.load_library(config.DATA / "library")
                    st.session_state.retriever = retrieve.Retriever(
                        entry_docs + library_docs, cache_dir=config.OUT
                    )
                    st.session_state.journal_chat = chat.JournalChat(st.session_state.retriever)
                st.success(f"Indexed {len(entry_docs)} journal entries and {len(library_docs)} research passages.")
            except Exception as exc:
                st.error(f"Could not build the search index: {exc}")

    journal_chat = st.session_state.journal_chat
    if journal_chat is not None:
        question = st.text_input("Ask a question about your journal")
        if st.button("Ask", disabled=not question.strip()):
            try:
                with st.spinner("Searching and preparing an answer..."):
                    answer, sources = journal_chat.ask(question.strip())
                st.session_state.last_chat_result = (answer, sources)
            except Exception as exc:
                st.error(f"Chat request failed. Check Ollama and the configured model. Details: {exc}")

        for past_question, past_answer in journal_chat.history:
            with st.chat_message("user"):
                st.write(past_question)
            with st.chat_message("assistant"):
                st.write(past_answer)
        if "last_chat_result" in st.session_state:
            st.caption("Source IDs for the latest answer: " + ", ".join(st.session_state.last_chat_result[1]))

with brief_tab:
    st.subheader("Prepare an appointment brief")
    timeline_df = st.session_state.timeline_df
    if timeline_df is None or timeline_df.empty:
        st.info("Extract events first to create a brief.")
    else:
        date_values = pd.to_datetime(timeline_df["date"], errors="coerce").dropna()
        min_date = date_values.min().date() if not date_values.empty else date.today()
        max_date = date_values.max().date() if not date_values.empty else date.today()
        first_col, last_col = st.columns(2)
        start_date = first_col.date_input("From", value=min_date)
        end_date = last_col.date_input("To", value=max_date)
        if st.button("Generate brief"):
            if start_date > end_date:
                st.error("The start date must be on or before the end date.")
            else:
                try:
                    with st.spinner("Generating a brief with the local language model..."):
                        brief_text, used_events = brief.make_brief(
                            timeline_df, start=start_date, end=end_date
                        )
                    st.markdown(brief_text)
                    check = brief.check_brief(brief_text, used_events.event_id)
                    st.caption(
                        f"Citation check: {check['cited_share']:.0%} of sentences cited; "
                        f"unknown event IDs: {', '.join(check['unknown_ids']) or 'none'}."
                    )
                    if check["uncited"]:
                        st.warning("Some sentences have no citations: " + " | ".join(check["uncited"]))
                except Exception as exc:
                    st.error(f"Brief generation failed. Check Ollama and the configured model. Details: {exc}")
