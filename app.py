"""Local Streamlit interface for the personal health journal pipeline."""
import hashlib
from datetime import date
from io import BytesIO

import pandas as pd
import streamlit as st  # pyright: ignore[reportMissingImports]

import brief
import chat
import config
import conversation_store
import extract
import ingest
import library
import llm
import patterns
import retrieve
import timeline_cache


st.set_page_config(page_title="Personal Health Journal", layout="wide")
st.title("Personal Health Journal")
st.caption("Explore your journal timeline, search entries, and prepare a sourced appointment brief.")
st.info("Run this app on your own computer and do not expose its Streamlit server to the internet.")


def clear_derived_state():
    st.session_state.timeline_df = None
    st.session_state.retriever = None
    st.session_state.journal_chat = None
    st.session_state.pop("last_chat_result", None)
    st.session_state.pop("active_archive_id", None)
    st.session_state.pop("active_archive_mode", None)
    st.session_state.pop("resume_snapshot_id", None)


def _chat_history_pairs(messages):
    history = []
    pending_question = None
    for message in messages:
        if message["role"] == "user":
            pending_question = message["content"]
        elif message["role"] == "assistant" and pending_question is not None:
            history.append((pending_question, message["content"]))
            pending_question = None
    return history


def _archive_label(snapshot):
    model_label = snapshot["model_id"] or "Unknown model"
    prompt_label = snapshot["prompt_version"] or "Unknown prompt"
    completed = snapshot["completed_entries"]
    expected = snapshot["expected_entries"]
    progress = (
        f"{completed}/{expected}"
        if completed is not None and expected is not None
        else f"{completed if completed is not None else '?'} completed"
    )
    date_label = snapshot["snapshot_date"].strftime("%Y-%m-%d")
    return (
        f"{snapshot['snapshot_id'][:10]} · {model_label} · {prompt_label} · "
        f"{progress} · {snapshot['status']} · {date_label}"
    )


if "entries" not in st.session_state:
    st.session_state.entries = None
    st.session_state.entries_source = None
    clear_derived_state()

with st.sidebar:
    st.header("Language model")
    provider = st.selectbox(
        "LLM provider",
        [
            "Local Ollama",
            "External OpenAI-compatible API",
            "Anthropic Claude API",
        ],
        help="Local Ollama is the default. External providers receive the text sent for generation.",
    )
    if provider == "Local Ollama":
        model = st.text_input("Ollama model", value=config.LLM_MODEL).strip()
        llm_fn = llm.create_chat_fn("ollama", model=model)
        model_id = f"ollama:{config.OLLAMA_URL}:{model}"
        model_ready = bool(model.strip())
        provider_name = "Ollama"
    else:
        st.error(
            "**High privacy risk — sensitive health data may leave your computer.** "
            "The external provider will receive journal entries during extraction, retrieved "
            "journal passages, your question, and prior chat history during chat, or derived "
            "timeline events for a brief. The provider and its subprocessors may process, log, "
            "retain, or use this content under their own terms. HTTPS does not prevent provider "
            "access. Do not use real health data unless you have reviewed the provider's privacy, "
            "retention, and training policies and have the required consent/authorization. "
            "Prefer synthetic or carefully redacted data."
        )
        if provider == "External OpenAI-compatible API":
            provider_id = "openai-compatible"
            base_url = st.text_input(
                "External API base URL",
                value="https://api.openai.com/v1",
                help="Must be HTTPS and use the OpenAI-compatible chat-completions API.",
            ).strip()
            model = st.text_input("External model name", value="gpt-4o-mini").strip()
            api_key = st.text_input("API key (optional for some endpoints)", type="password")
            provider_name = "external provider"
        else:
            provider_id = "anthropic"
            base_url = "https://api.anthropic.com"
            model = st.text_input("Claude model name", value="claude-sonnet-5-5").strip()
            api_key = st.text_input("Anthropic API key", type="password")
            provider_name = "Claude (Anthropic)"

        consent_target = hashlib.sha256(
            f"{provider_id}\n{base_url}\n{model}".encode("utf-8")
        ).hexdigest()[:16]
        privacy_acknowledged = st.checkbox(
            "I understand and accept that sensitive journal-derived data will be sent to this "
            "external provider.",
            key=f"external_privacy_ack_{consent_target}",
        )
        llm_fn = llm.create_chat_fn(
            provider_id, model=model, base_url=base_url, api_key=api_key
        )
        model_id = f"{provider_id}:{base_url}:{model}"
        key_ready = provider_id != "anthropic" or bool(api_key.strip())
        model_ready = bool(privacy_acknowledged and model.strip() and base_url and key_ready)
        if not privacy_acknowledged:
            st.caption("External LLM requests are disabled until you acknowledge this risk.")
        elif not key_ready:
            st.caption("Enter an Anthropic API key to enable Claude requests.")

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

with st.sidebar:
    st.divider()
    st.subheader("Conversations")
    try:
        conversations = conversation_store.list_conversations()
    except Exception as exc:
        st.error(f"Could not read saved conversations. Details: {exc}")
        st.stop()

    if "conversation_picker_generation" not in st.session_state:
        st.session_state.conversation_picker_generation = 0
    if st.button("New conversation", key="new_conversation"):
        try:
            new_conversation = conversation_store.create_conversation()
            st.session_state.active_conversation_id = new_conversation["id"]
            st.session_state.conversation_picker_generation += 1
            conversations = conversation_store.list_conversations()
        except Exception as exc:
            st.error(f"Could not create a conversation. Details: {exc}")

    if conversations:
        conversation_ids = [item["id"] for item in conversations]
        title_by_id = {item["id"]: item["title"] for item in conversations}
        active_id = st.session_state.get("active_conversation_id")
        if active_id not in conversation_ids:
            active_id = conversation_ids[0]
        picker_key = (
            f"conversation_picker_{st.session_state.conversation_picker_generation}"
        )
        if st.session_state.get(picker_key) not in conversation_ids:
            st.session_state[picker_key] = active_id
        selected_conversation_id = st.selectbox(
            "Open conversation",
            conversation_ids,
            format_func=lambda value: title_by_id[value],
            key=picker_key,
        )
        st.session_state.active_conversation_id = selected_conversation_id
        st.caption(f"Active: {title_by_id[selected_conversation_id]}")
        confirm_conversation_delete = st.checkbox(
            "Confirm conversation deletion",
            key=f"confirm_conversation_delete_{selected_conversation_id}",
        )
        if st.button(
            "Delete conversation",
            disabled=not confirm_conversation_delete,
            key=f"delete_conversation_{selected_conversation_id}",
        ):
            try:
                conversation_store.delete_conversation(selected_conversation_id)
                st.session_state.pop("active_conversation_id", None)
                st.session_state.conversation_picker_generation += 1
                st.success("Conversation deleted.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not delete the conversation. Details: {exc}")
    else:
        st.caption("No saved conversations.")

    st.divider()
    st.subheader("Extraction Archives")
    try:
        saved_snapshots = timeline_cache.list_snapshots()
    except Exception as exc:
        saved_snapshots = []
        st.error(f"Could not scan extraction archives. Details: {exc}")

    if not saved_snapshots:
        st.caption("No extraction archives are available.")
    else:
        if "archive_picker_generation" not in st.session_state:
            st.session_state.archive_picker_generation = 0
        snapshot_by_id = {
            snapshot["snapshot_id"]: snapshot for snapshot in saved_snapshots
        }
        archive_ids = list(snapshot_by_id)
        archive_picker_key = (
            f"archive_picker_{st.session_state.archive_picker_generation}"
        )
        if st.session_state.get(archive_picker_key) not in archive_ids:
            st.session_state[archive_picker_key] = archive_ids[0]
        selected_snapshot_id = st.selectbox(
            "Select archive",
            archive_ids,
            format_func=lambda value: _archive_label(snapshot_by_id[value]),
            key=archive_picker_key,
        )
        selected_snapshot = snapshot_by_id[selected_snapshot_id]
        st.caption(
            f"{selected_snapshot['event_count']} events · "
            f"{selected_snapshot['snapshot_date'].strftime('%Y-%m-%d %H:%M UTC')}"
        )
        active_archive_id = st.session_state.get("active_archive_id")
        if active_archive_id:
            st.caption(
                f"Active archive: {active_archive_id} "
                f"({st.session_state.get('active_archive_mode', 'loaded')})"
            )
        load_col, resume_col = st.columns(2)
        if load_col.button("Load", key=f"load_snapshot_{selected_snapshot_id}"):
            try:
                st.session_state.timeline_df = timeline_cache.load_snapshot(
                    selected_snapshot["csv_path"]
                )
                st.session_state.active_archive_id = selected_snapshot_id
                st.session_state.active_archive_mode = "loaded"
                st.session_state.pop("resume_snapshot_id", None)
                st.success(f"Loaded archive {selected_snapshot_id}. No extraction ran.")
            except Exception as exc:
                st.error(f"Could not load the archive. Details: {exc}")
        if resume_col.button(
            "Continue / Resume",
            key=f"resume_snapshot_{selected_snapshot_id}",
        ):
            st.session_state.resume_snapshot_id = selected_snapshot_id
            st.session_state.active_archive_id = selected_snapshot_id
            st.session_state.active_archive_mode = "selected for resume"
            st.success(f"Selected archive {selected_snapshot_id} for resumption.")
        if st.session_state.get("resume_snapshot_id"):
            if st.button("Stop resuming this archive", key="stop_resuming_archive"):
                st.session_state.pop("resume_snapshot_id", None)
                st.session_state.active_archive_mode = "loaded"
                st.rerun()

        confirm_archive_delete = st.checkbox(
            "Confirm permanent archive deletion",
            key=f"confirm_archive_delete_{selected_snapshot_id}",
        )
        if st.button(
            "Delete archive",
            disabled=not confirm_archive_delete,
            key=f"delete_snapshot_{selected_snapshot_id}",
        ):
            try:
                timeline_cache.delete_snapshot(selected_snapshot_id)
                if st.session_state.get("active_archive_id") == selected_snapshot_id:
                    st.session_state.pop("active_archive_id", None)
                    st.session_state.pop("active_archive_mode", None)
                    st.session_state.pop("resume_snapshot_id", None)
                    st.session_state.timeline_df = None
                st.session_state.archive_picker_generation += 1
                st.success(f"Deleted archive {selected_snapshot_id}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not delete the archive. Details: {exc}")

timeline_tab, chat_tab, brief_tab = st.tabs(["Timeline", "Conversations", "Appointment brief"])

with timeline_tab:
    active_archive_id = st.session_state.get("active_archive_id")
    if active_archive_id:
        st.caption(
            f"Active extraction archive: {active_archive_id} "
            f"({st.session_state.get('active_archive_mode', 'loaded')})"
        )
    st.subheader("Extract events from entries")
    prompt_version = st.selectbox("Extraction prompt", ["v1", "v2"], index=1)

    resume_snapshot_id = st.session_state.get("resume_snapshot_id")
    extract_button_label = (
        "Resume selected archive" if resume_snapshot_id else "Extract to new archive"
    )
    if st.button(extract_button_label, type="primary", disabled=not model_ready):
        try:
            with st.spinner(f"Using {provider_name} for extraction..."):
                result = timeline_cache.extract_or_load(
                    entries,
                    prompt=prompt_version,
                    model_id=model_id,
                    snapshot_id=resume_snapshot_id,
                    extract_fn=lambda batch, prompt: extract.extract_all(
                        batch, prompt=prompt, llm_fn=llm_fn
                    ),
                )
                st.session_state.timeline_df = result["timeline"]
                st.session_state.active_archive_id = result["snapshot_id"]
                st.session_state.active_archive_mode = "loaded"
                st.session_state.pop("resume_snapshot_id", None)
            if result["compatibility"] == "incompatible":
                st.warning(
                    "The selected archive used a different model or prompt. "
                    "No results were reused; a separate archive was created."
                )
            elif result["compatibility"] == "unknown":
                st.warning(
                    "The selected archive lacks model or prompt metadata. "
                    "Compatibility is unknown, so no results were reused."
                )
            failures = {
                key: value for key, value in result["statuses"].items() if value != "ok"
            }
            if result["action"] == "loaded":
                st.success(
                    f"Loaded archive {result['snapshot_id']}. No extraction was run."
                )
            elif result["action"] == "updated":
                st.info(
                    f"Continued into archive {result['snapshot_id']}: reused "
                    f"{result['reused_entries']} unchanged "
                    f"entries and processed {result['processed_entries']} new or changed entries."
                )
            else:
                st.success(
                    f"Processed {result['processed_entries']} entries into archive "
                    f"{result['snapshot_id']}."
                )
            if failures:
                st.warning(
                    f"{len(failures)} entries had extraction errors and will be retried next time: "
                    f"{failures}"
                )
        except Exception as exc:
            st.error(
                f"Timeline loading or extraction failed with {provider_name}. "
                f"Details: {exc}"
            )

    timeline_df = st.session_state.timeline_df
    if timeline_df is None:
        st.info("Load a saved timeline or extract events to view the timeline and enable the brief.")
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
    st.subheader("Conversations")
    st.caption("Answers are grounded in retrieved passages and should not be treated as medical advice.")
    if provider != "Local Ollama":
        st.caption(
            "Building the search index is local. Asking a question sends retrieved passages "
            "and the question to the selected external provider."
        )

    active_conversation_id = st.session_state.get("active_conversation_id")
    selected_conversation = None
    if active_conversation_id:
        try:
            selected_conversation = conversation_store.get_conversation(
                active_conversation_id
            )
        except Exception as exc:
            st.error(f"Could not load the selected conversation. Details: {exc}")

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
                    st.session_state.journal_chat = chat.JournalChat(
                        st.session_state.retriever, llm_fn=llm_fn
                    )
                st.success(f"Indexed {len(entry_docs)} journal entries and {len(library_docs)} research passages.")
            except Exception as exc:
                st.error(f"Could not build the search index: {exc}")

    journal_chat = st.session_state.journal_chat
    if selected_conversation is None:
        st.info("Start a conversation from the sidebar to begin chatting.")
    else:
        st.markdown(f"**Active conversation:** {selected_conversation['title']}")
        for message in selected_conversation["messages"]:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if message["role"] == "assistant" and message.get("source_ids"):
                    st.caption("Sources: " + ", ".join(message["source_ids"]))

    if journal_chat is not None and selected_conversation is not None:
        journal_chat.llm = llm_fn
        journal_chat.history = _chat_history_pairs(selected_conversation["messages"])
        if model_ready:
            question = st.chat_input("Ask a question about your journal")
        else:
            question = None
            st.caption("Configure the selected LLM provider to send a question.")
        if question:
            try:
                conversation_store.append_message(
                    active_conversation_id, "user", question
                )
                with st.chat_message("user"):
                    st.write(question)
                with st.spinner("Searching and preparing an answer..."):
                    answer, sources = journal_chat.ask(question.strip())
                conversation_store.append_message(
                    active_conversation_id,
                    "assistant",
                    answer,
                    source_ids=sources,
                )
                with st.chat_message("assistant"):
                    st.write(answer)
                    if sources:
                        st.caption("Sources: " + ", ".join(sources))
            except Exception as exc:
                st.error(f"Chat request failed with {provider_name}. Details: {exc}")
    elif selected_conversation is not None:
        st.info("Build the local search index to enable retrieval-grounded chat.")

with brief_tab:
    st.subheader("Prepare an appointment brief")
    timeline_df = st.session_state.timeline_df
    if timeline_df is None or timeline_df.empty:
        st.info("Load a saved timeline or extract events first to create a brief.")
    else:
        date_values = pd.to_datetime(timeline_df["date"], errors="coerce").dropna()
        min_date = date_values.min().date() if not date_values.empty else date.today()
        max_date = date_values.max().date() if not date_values.empty else date.today()
        first_col, last_col = st.columns(2)
        start_date = first_col.date_input("From", value=min_date)
        end_date = last_col.date_input("To", value=max_date)
        if st.button("Generate brief", disabled=not model_ready):
            if start_date > end_date:
                st.error("The start date must be on or before the end date.")
            else:
                try:
                    with st.spinner(f"Generating a brief with {provider_name}..."):
                        brief_text, used_events = brief.make_brief(
                            timeline_df, start=start_date, end=end_date, llm_fn=llm_fn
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
                    st.error(f"Brief generation failed with {provider_name}. Details: {exc}")
