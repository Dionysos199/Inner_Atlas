"""Local Streamlit interface for the personal health journal pipeline."""
import hashlib
from datetime import date
from io import BytesIO
import uuid

import pandas as pd
import streamlit as st  # pyright: ignore[reportMissingImports]

import brief
import chat
import config
import conversation_store
import extract
import gemini_settings
import journal_store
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


def _search_documents(entries, journal_id):
    entry_docs = [
        {
            "id": row.id,
            "text": row.text,
            "date": str(row.date),
            "source": row.source,
        }
        for row in entries.itertuples()
    ]
    library_docs = library.load_library(config.DATA / "library")
    journal_documents = journal_db.load_research_documents(journal_id)
    library_docs.extend(library.load_uploaded_documents(journal_documents))
    for record in journal_db.list_medical_records(journal_id):
        record_fields = (
            ("Test name", record["test_name"]),
            ("Date", record["date"]),
            ("Result / value", record["result"]),
            ("Unit", record["unit"]),
            ("Reference range", record["reference_range"]),
            ("Notes", record["notes"]),
            ("Provider/report source", record["source"]),
            ("Reason", record["reason"]),
            ("Findings", record["findings"]),
            ("Plan / recommendation", record["plan_or_recommendation"]),
            ("Limitations / uncertainty", record["limitations_or_uncertainty"]),
        )
        lines = [
            f"{label}: {value}"
            for label, value in record_fields
            if value
        ]
        if record["original_filename"]:
            lines.append(f"Imported file: {record['original_filename']}")
            lines.append(f"Imported row: {record['source_row']}")
        lines.extend(
            f"{label}: {value}"
            for label, value in record["additional_fields"].items()
            if value
        )
        library_docs.append(
            {
                "id": f"M{record['record_id']}",
                "text": "\n".join(lines),
                "date": record["date"],
                "source": (
                    f"medical_record:{record['original_filename']}"
                    f"#row{record['source_row']}"
                    if record["record_origin"] == "imported"
                    else "medical_record:manual"
                ),
            }
        )
    return entry_docs, library_docs


def _build_search_components(docs, journal_id, llm_fn):
    retriever = retrieve.Retriever(
        docs,
        cache_dir=config.OUT,
        journal_id=journal_id,
    )
    return retriever, chat.JournalChat(retriever, llm_fn=llm_fn)


def _timeline_fingerprint(timeline_df):
    row_hashes = pd.util.hash_pandas_object(timeline_df, index=True).values
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _install_search_index(entries, journal_id, llm_fn):
    st.session_state.entries = entries
    st.session_state.loaded_journal_id = journal_id
    entry_docs, library_docs = _search_documents(entries, journal_id)
    retriever, journal_chat = _build_search_components(
        entry_docs + library_docs,
        journal_id,
        llm_fn,
    )
    st.session_state.retriever = retriever
    st.session_state.journal_chat = journal_chat
    return len(entry_docs), len(library_docs)


_NAVIGATION_WIDGET_KEYS = {
    "llm_provider",
    "ollama_model",
    "external_api_base_url",
    "external_model",
    "external_api_key",
    "anthropic_model",
    "anthropic_api_key",
    "gemini_base_url_input",
    "gemini_model_choice",
    "gemini_custom_model_id",
    "gemini_api_key_replacement",
}
_NAVIGATION_WIDGET_PREFIXES = (
    "external_privacy_ack_",
    "journal_entry_date_",
    "appointment_brief_start_",
    "appointment_brief_end_",
)


def _save_navigation_widget_state():
    saved_state = dict(st.session_state.get("_navigation_widget_state", {}))
    for key in _NAVIGATION_WIDGET_KEYS:
        if key in st.session_state:
            saved_state[key] = st.session_state[key]
    for key in st.session_state:
        if key.startswith(_NAVIGATION_WIDGET_PREFIXES):
            saved_state[key] = st.session_state[key]
    st.session_state["_navigation_widget_state"] = saved_state


for _key, _value in st.session_state.get("_navigation_widget_state", {}).items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


@st.fragment(run_every="1s")
def _poll_pending_journal_classification():
    pending = st.session_state.get("pending_journal_entry")
    if not pending or pending.get("status") != "classifying":
        return
    future = pending["future"]
    if not future.done():
        st.caption("Checking whether this message is a personal health entry...")
        return

    try:
        classification = future.result()
        if (
            not isinstance(classification, dict)
            or not isinstance(
                classification.get("is_personal_health_report"), bool
            )
            or (
                classification.get("date_phrase") is not None
                and not isinstance(classification.get("date_phrase"), str)
            )
            or (
                classification.get("entry_text") is not None
                and not isinstance(classification.get("entry_text"), str)
            )
        ):
            raise ValueError("The classifier returned an invalid result.")
        if not classification["is_personal_health_report"]:
            st.session_state.pop("pending_journal_entry", None)
            st.rerun()
            return
        entry_text = classification.get("entry_text")
        if (
            not isinstance(entry_text, str)
            or entry_text not in pending["candidate_user_texts"]
        ):
            raise ValueError("The classifier returned ungrounded entry text.")
        date_phrase = classification.get("date_phrase")
        entry_date = chat.resolve_entry_date(
            date_phrase,
            entry_text,
            pending["submission_date"],
        )
    except Exception:
        st.session_state.pop("pending_journal_entry", None)
        st.session_state["journal_detection_notice"] = (
            "Journal-entry detection was unavailable. Your chat response is "
            "unaffected, and nothing was saved."
        )
        st.rerun()
        return

    pending["original_text"] = entry_text
    pending["date_phrase"] = (
        date_phrase if date_phrase and date_phrase in entry_text else None
    )
    pending["entry_date"] = entry_date
    pending["status"] = "proposal"
    st.session_state.pending_journal_entry = pending
    st.rerun()


def _render_pending_journal_entry(
    current_journal_id,
    current_conversation_id,
    current_journal_name,
    llm_fn,
):
    notice = st.session_state.pop("journal_detection_notice", None)
    if notice:
        st.info(notice)
    saved_notice = st.session_state.pop("journal_entry_saved_notice", None)
    if saved_notice:
        st.success(saved_notice)
    refresh_notice = st.session_state.pop("journal_index_refresh_notice", None)
    if refresh_notice:
        st.success(refresh_notice)

    refresh_error = st.session_state.get("journal_index_refresh_error")
    if refresh_error:
        if refresh_error["journal_id"] != current_journal_id:
            st.warning(
                "A saved entry's search index still needs refreshing. "
                "Select its journal before retrying."
            )
        else:
            st.warning(
                "The entry was saved, but the search index could not be refreshed."
            )
            st.caption(f"Details: {refresh_error['details']}")
            if st.button(
                "Retry index refresh",
                key=f"retry_search_index_{current_journal_id}",
            ):
                try:
                    with st.spinner("Refreshing the local search index..."):
                        store = journal_store.JournalStore()
                        refreshed_entries = store.load_entries(current_journal_id)
                        entry_count, library_count = _install_search_index(
                            refreshed_entries,
                            current_journal_id,
                            llm_fn,
                        )
                except Exception as exc:
                    st.session_state["journal_index_refresh_error"] = {
                        "journal_id": current_journal_id,
                        "details": str(exc),
                    }
                    st.error(f"Index refresh retry failed. Details: {exc}")
                else:
                    st.session_state.pop("journal_index_refresh_error", None)
                    st.session_state["journal_index_refresh_notice"] = (
                        f"Search index refreshed: {entry_count} journal entries "
                        f"and {library_count} research and medical-record passages."
                    )
                    st.rerun()

    pending = st.session_state.get("pending_journal_entry")
    if not pending or pending.get("status") != "proposal":
        return

    changed_context = []
    if current_journal_id != pending["journal_id"]:
        changed_context.append("journal")
    if current_conversation_id != pending["conversation_id"]:
        changed_context.append("conversation")
    context_matches = not changed_context

    with st.chat_message("assistant"):
        st.markdown("**Potential journal entry**")
        st.text(pending["original_text"])
        if not context_matches:
            st.warning(
                "This proposal cannot be saved because the selected "
                + " and ".join(changed_context)
                + " changed. Return to the original journal and conversation, "
                "or cancel the proposal."
            )

        date_key = f"journal_entry_date_{pending['token']}"
        if date_key not in st.session_state:
            st.session_state[date_key] = pending["entry_date"]
        with st.form(f"journal_entry_confirmation_{pending['token']}"):
            st.date_input(
                "Entry date",
                key=date_key,
            )
            cancel_col, save_col = st.columns(2)
            cancel = cancel_col.form_submit_button(
                "Cancel",
                key=f"cancel_journal_entry_{pending['token']}",
            )
            save = save_col.form_submit_button(
                "Save",
                type="primary",
                key=f"save_journal_entry_{pending['token']}",
                disabled=not context_matches,
            )

        if cancel:
            st.session_state.pop("pending_journal_entry", None)
            st.session_state["journal_detection_notice"] = (
                "Proposal cancelled. No journal entry was saved."
            )
            st.rerun()
        if save:
            if (
                current_journal_id != pending["journal_id"]
                or current_conversation_id != pending["conversation_id"]
            ):
                st.error(
                    "The selected journal or conversation changed. "
                    "The proposal was not saved."
                )
                return
            try:
                store = journal_store.JournalStore()
                saved_entry = store.append_entry(
                    pending["journal_id"],
                    st.session_state[date_key],
                    pending["original_text"],
                    source="conversation",
                )
            except Exception as exc:
                st.error(f"Could not save the journal entry. Details: {exc}")
                return

            st.session_state.pop("pending_journal_entry", None)
            clear_derived_state()
            st.session_state["journal_entry_saved_notice"] = (
                f"Journal entry {saved_entry['entry_id']} was saved."
            )
            try:
                refreshed_entries = store.load_entries(pending["journal_id"])
                with st.spinner("Refreshing the local search index..."):
                    entry_count, library_count = _install_search_index(
                        refreshed_entries,
                        pending["journal_id"],
                        llm_fn,
                    )
                st.session_state.entries_source = current_journal_name
                st.session_state.pop("journal_index_refresh_error", None)
                st.session_state["journal_entry_saved_notice"] = (
                    f"Journal entry {saved_entry['entry_id']} was saved. "
                    f"Search index refreshed with {entry_count} journal entries "
                    f"and {library_count} research and medical-record passages."
                )
            except Exception as exc:
                st.session_state.retriever = None
                st.session_state.journal_chat = None
                st.session_state["journal_index_refresh_error"] = {
                    "journal_id": pending["journal_id"],
                    "details": str(exc),
                }
            st.rerun()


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
        f"{'Unassigned legacy · ' if snapshot.get('unassigned') else ''}"
        f"{snapshot['snapshot_id'][:10]} · {model_label} · {prompt_label} · "
        f"{progress} · {snapshot['status']} · {date_label}"
    )


def _read_streamlit_secrets():
    try:
        return st.secrets
    except FileNotFoundError:
        return {}


def _save_gemini_settings():
    base_url = st.session_state.get("gemini_base_url_input", "").strip()
    model_choice = st.session_state.get("gemini_model_choice", "")
    model = (
        st.session_state.get("gemini_custom_model_id", "").strip()
        if model_choice == "Custom"
        else model_choice
    )
    api_key = st.session_state.get("gemini_api_key_replacement", "").strip()
    if not base_url:
        st.session_state["gemini_settings_save_message"] = (
            "error",
            "Enter a Gemini base URL.",
        )
        return
    if not model:
        st.session_state["gemini_settings_save_message"] = (
            "error",
            "Enter a Gemini model ID.",
        )
        return

    try:
        gemini_settings.save_gemini_settings(base_url, model)
        if api_key:
            gemini_settings.save_gemini_api_key(api_key)
        st.session_state["gemini_settings_save_message"] = (
            "success",
            "Gemini settings saved locally.",
        )
        st.session_state["gemini_api_key_replacement"] = ""
    except (OSError, TypeError, ValueError) as exc:
        message = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
        st.session_state["gemini_settings_save_message"] = (
            "error",
            f"Could not save Gemini settings: {message}",
        )


def _delete_archive(snapshot_id):
    try:
        timeline_cache.delete_snapshot(snapshot_id)
        if st.session_state.get("active_archive_id") == snapshot_id:
            st.session_state.pop("active_archive_id", None)
            st.session_state.pop("active_archive_mode", None)
            st.session_state.pop("resume_snapshot_id", None)
            st.session_state.timeline_df = None
        st.session_state.archive_picker_generation += 1
    except Exception as exc:
        st.session_state["archive_delete_error"] = (
            f"Could not delete the archive. Details: {exc}"
        )
    st.rerun()


@st.dialog("Delete archive?", dismissible=False)
def _confirm_archive_deletion(snapshot_id):
    st.write(f"Permanently delete archive `{snapshot_id}`?")
    cancel_col, delete_col = st.columns(2)
    cancel_col.button("Cancel", key=f"cancel_archive_delete_{snapshot_id}")
    delete_col.button(
        "Delete",
        key=f"confirm_archive_delete_{snapshot_id}",
        type="primary",
        on_click=_delete_archive,
        args=(snapshot_id,),
    )


@st.dialog("Delete conversation?", dismissible=False)
def _confirm_conversation_deletion(conversation_id):
    st.write("Permanently delete this conversation and its messages?")
    cancel_col, delete_col = st.columns(2)
    cancel_col.button(
        "Cancel",
        key=f"cancel_conversation_delete_{conversation_id}",
    )
    delete_col.button(
        "Delete",
        key=f"confirm_conversation_delete_{conversation_id}",
        type="primary",
        on_click=_delete_conversation,
        args=(conversation_id,),
    )


def _delete_conversation(conversation_id):
    try:
        conversation_store.delete_conversation(conversation_id)
        if st.session_state.get("active_conversation_id") == conversation_id:
            st.session_state.pop("active_conversation_id", None)
        st.session_state.conversation_picker_generation += 1
    except Exception as exc:
        st.session_state["conversation_delete_error"] = (
            f"Could not delete the conversation. Details: {exc}"
        )
    st.rerun()


def _show_import_result(result, store, journal_id):
    status = result["status"]
    if status == "imported":
        try:
            entries = store.load_entries(journal_id)
        except Exception as exc:
            st.error(
                "The source was imported, but the journal could not be reloaded. "
                f"Details: {exc}"
            )
            return
        clear_derived_state()
        st.session_state.entries = entries
        st.session_state.loaded_journal_id = journal_id
        st.success(
            f"Imported {result['entry_count']} entries from "
            f"{result['original_filename']}."
        )
    elif status == "already_imported":
        st.info(
            f"{result['original_filename']} was already imported; "
            f"{result['entry_count']} entries were left unchanged."
        )
    elif status == "source_changed":
        st.warning(
            f"{result['original_filename']} has changed since it was imported. "
            "Nothing was imported; choose a different journal to keep both versions."
        )
    elif status == "identical_content":
        st.info(
            f"{result['original_filename']} has the same content as "
            f"{result['existing_filename']}; nothing was imported."
        )
    elif status == "invalid_ids":
        details = []
        if result["duplicate_ids"]:
            details.append("duplicate IDs: " + ", ".join(result["duplicate_ids"]))
        if result["colliding_ids"]:
            details.append("IDs already in this journal: " + ", ".join(result["colliding_ids"]))
        st.error("The import was rejected (" + "; ".join(details) + "). No entries were added.")
    else:
        st.error(f"The source was not imported (unexpected status: {status}).")


if "entries" not in st.session_state:
    st.session_state.entries = None
    st.session_state.entries_source = None
    clear_derived_state()
if "active_journal_id" not in st.session_state:
    st.session_state.active_journal_id = None
if "loaded_journal_id" not in st.session_state:
    st.session_state.loaded_journal_id = None

try:
    journal_db = journal_store.JournalStore()
    journals = journal_db.list_journals()
    if not journals:
        sample_journal = journal_db.create_journal("Sample data")
        journal_db.import_source(
            sample_journal["journal_id"],
            config.DATA / "sample_entries.csv",
        )
        journals = journal_db.list_journals()
except Exception as exc:
    st.error(f"Could not load local journals. Details: {exc}")
    st.stop()

journal_ids = [journal["journal_id"] for journal in journals]
journal_by_id = {journal["journal_id"]: journal for journal in journals}
sample_journal_id = next(
    (
        journal["journal_id"]
        for journal in journals
        if journal["name"] == "Sample data"
    ),
    None,
)
journal_picker_options = [
    journal_id for journal_id in journal_ids
    if journal_id != sample_journal_id
]
selected_journal_id = st.session_state.get("active_journal_id")
if selected_journal_id not in journal_ids:
    selected_journal_id = journal_db.get_setting("active_journal_id")
if selected_journal_id not in journal_ids:
    selected_journal_id = next(
        (
            journal["journal_id"]
            for journal in journals
            if journal["name"] != "Sample data"
        ),
        journal_ids[0],
    )
if st.session_state.get("journal_selector") in journal_picker_options:
    selected_journal_id = st.session_state["journal_selector"]
elif selected_journal_id == sample_journal_id:
    st.session_state["journal_selector"] = None
elif st.session_state.get("journal_selector") not in journal_picker_options:
    st.session_state["journal_selector"] = selected_journal_id
st.session_state.active_journal_id = selected_journal_id


def _create_journal_from_picker():
    journal_name = st.session_state.get("new_journal_name", "").strip()
    if not journal_name:
        return
    try:
        new_journal = journal_db.create_journal(journal_name)
    except Exception as exc:
        st.session_state["journal_action_notice"] = (
            "error",
            f"Could not create a journal. Details: {exc}",
        )
        return

    new_journal_id = new_journal["journal_id"]
    st.session_state.active_journal_id = new_journal_id
    st.session_state["journal_selector"] = new_journal_id
    st.session_state["new_journal_name"] = ""
    st.session_state["journal_action_notice"] = (
        "success",
        f"Created journal '{journal_name}'.",
    )


def _open_sample_journal():
    try:
        sample_journal = next(
            (
                journal
                for journal in journal_db.list_journals()
                if journal["name"] == "Sample data"
            ),
            None,
        )
        if sample_journal is None:
            sample_journal = journal_db.create_journal("Sample data")
            journal_db.import_source(
                sample_journal["journal_id"],
                config.DATA / "sample_entries.csv",
            )
    except Exception as exc:
        st.session_state["journal_action_notice"] = (
            "error",
            f"Could not open sample data. Details: {exc}",
        )
        return

    sample_journal_id = sample_journal["journal_id"]
    st.session_state.active_journal_id = sample_journal_id
    st.session_state["journal_selector"] = sample_journal_id
    st.session_state["journal_action_notice"] = (
        "info",
        "Sample data is now selected.",
    )


def _open_conversation_view():
    st.session_state["main_navigation"] = "Search & Chat / Conversations"


selector_col, create_col, sample_col, conversation_col = st.columns(
    [5, 1.4, 1.5, 1.8],
    vertical_alignment="bottom",
)
with selector_col:
    journal_choice = st.selectbox(
        "Select journal",
        journal_picker_options,
        index=None,
        format_func=lambda value: journal_by_id[value]["name"],
        placeholder=(
            "Sample data is active"
            if selected_journal_id == sample_journal_id
            else "Select a journal"
        ),
        disabled=not journal_picker_options,
        key="journal_selector",
        on_change=_save_navigation_widget_state,
    )
    if journal_choice is not None:
        selected_journal_id = journal_choice
with create_col:
    with st.popover("New journal", icon=":material/add:"):
        new_journal_name = st.text_input(
            "Journal name",
            key="new_journal_name",
        ).strip()
        st.button(
            "Create journal",
            disabled=not new_journal_name,
            key="create_journal",
            on_click=_create_journal_from_picker,
        )
with sample_col:
    st.button(
        "Sample data",
        type="tertiary",
        key="open_sample_journal",
        on_click=_open_sample_journal,
    )
with conversation_col:
    st.button(
        "Conversation",
        icon=":material/chat:",
        type="primary",
        key="open_conversation_view",
        on_click=_open_conversation_view,
    )

selected_journal = journal_by_id[selected_journal_id]
st.session_state.active_journal_id = selected_journal_id
if st.session_state.loaded_journal_id != selected_journal_id:
    try:
        loaded_entries = journal_db.load_entries(selected_journal_id)
        clear_derived_state()
        st.session_state.pop("active_conversation_id", None)
        st.session_state.entries = loaded_entries
        st.session_state.entries_source = selected_journal["name"]
        st.session_state.loaded_journal_id = selected_journal_id
    except Exception as exc:
        st.error(f"Could not load the selected journal. Details: {exc}")
        st.stop()
if journal_db.get_setting("active_journal_id") != selected_journal_id:
    journal_db.set_setting("active_journal_id", selected_journal_id)

journal_action_notice = st.session_state.pop("journal_action_notice", None)
if journal_action_notice:
    level, message = journal_action_notice
    if level == "success":
        st.success(message)
    elif level == "info":
        st.info(message)
    else:
        st.error(message)

navigation_items = [
    "Search & Chat / Conversations",
    "Timeline",
    "Journal",
    "Settings",
]
if st.session_state.get("main_navigation") == "Appointment Brief":
    st.session_state["main_navigation"] = "Timeline"
selected_section = st.sidebar.radio(
    "Navigation",
    navigation_items,
    key="main_navigation",
    label_visibility="collapsed",
    on_change=_save_navigation_widget_state,
)

section_slots = {}
section_slots["Settings"] = st.empty()
with section_slots["Settings"].container():
    st.subheader("Language model")
    provider = st.selectbox(
        "LLM provider",
        [
            "Local Ollama",
            "External OpenAI-compatible API",
            "Anthropic Claude API",
            "Google Gemini API",
        ],
        help="Local Ollama is the default. External providers receive the text sent for generation.",
        key="llm_provider",
    )
    if provider == "Local Ollama":
        model = st.text_input(
            "Ollama model",
            value=config.LLM_MODEL,
            key="ollama_model",
        ).strip()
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
                key="external_api_base_url",
            ).strip()
            model = st.text_input(
                "External model name",
                value="gpt-4o-mini",
                key="external_model",
            ).strip()
            api_key = st.text_input(
                "API key (optional for some endpoints)",
                type="password",
                key="external_api_key",
            )
            provider_name = "external provider"
        elif provider == "Anthropic Claude API":
            provider_id = "anthropic"
            base_url = "https://api.anthropic.com"
            model = st.text_input(
                "Claude model name",
                value="claude-sonnet-5-5",
                key="anthropic_model",
            ).strip()
            api_key = st.text_input(
                "Anthropic API key",
                type="password",
                key="anthropic_api_key",
            )
            provider_name = "Claude (Anthropic)"
        else:
            provider_id = "gemini-openai-compatible"
            provider_name = "Gemini"
            try:
                saved_gemini_settings = gemini_settings.load_gemini_settings()
            except (OSError, ValueError) as exc:
                st.error(f"Could not load Gemini settings: {exc}")
                saved_gemini_settings = {
                    "base_url": gemini_settings.DEFAULT_GEMINI_BASE_URL,
                    "model_id": gemini_settings.DEFAULT_GEMINI_MODEL,
                }
            saved_base_url = saved_gemini_settings["base_url"]
            saved_model = saved_gemini_settings["model_id"]
            if "gemini_base_url_input" not in st.session_state:
                st.session_state["gemini_base_url_input"] = saved_base_url
            if "gemini_model_choice" not in st.session_state:
                st.session_state["gemini_model_choice"] = (
                    saved_model
                    if saved_model in gemini_settings.GEMINI_MODELS
                    else "Custom"
                )
            if "gemini_custom_model_id" not in st.session_state:
                st.session_state["gemini_custom_model_id"] = (
                    saved_model
                    if saved_model not in gemini_settings.GEMINI_MODELS
                    else ""
                )

            st.subheader("Gemini configuration")
            st.text_input(
                "Gemini base URL",
                key="gemini_base_url_input",
            )
            model_choice = st.selectbox(
                "Gemini model",
                [*gemini_settings.GEMINI_MODELS, "Custom"],
                key="gemini_model_choice",
            )
            if model_choice == "Custom":
                model = st.text_input(
                    "Custom Gemini model ID",
                    key="gemini_custom_model_id",
                ).strip()
            else:
                model = model_choice
            base_url = st.session_state["gemini_base_url_input"].strip()
            st.caption(
                "The saved API key is masked. Enter a replacement to update it. "
                "The local secrets file is plaintext and excluded from Git."
            )
            configured_api_key = gemini_settings.get_gemini_api_key(
                secrets=_read_streamlit_secrets()
            )
            if configured_api_key:
                st.caption("A Gemini API key is configured.")
            st.text_input(
                "Gemini API key",
                type="password",
                key="gemini_api_key_replacement",
            )
            st.button(
                "Save settings",
                key="save_gemini_settings",
                on_click=_save_gemini_settings,
            )
            settings_save_message = st.session_state.pop(
                "gemini_settings_save_message", None
            )
            if settings_save_message:
                level, message = settings_save_message
                if level == "success":
                    st.success(message)
                else:
                    st.error(message)
            api_key = (
                st.session_state.get("gemini_api_key_replacement", "").strip()
                or configured_api_key
            )

        consent_target = hashlib.sha256(
            f"{provider_id}\n{base_url}\n{model}".encode("utf-8")
        ).hexdigest()[:16]
        privacy_acknowledged = st.checkbox(
            "I understand and accept that sensitive journal-derived data will be sent to this "
            "external provider.",
            key=f"external_privacy_ack_{consent_target}",
        )
        llm_fn = llm.create_chat_fn(
            provider_id,
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
        model_id = f"{provider_id}:{base_url}:{model}"
        key_ready = (
            bool(api_key.strip())
            if provider_id in {"anthropic", "gemini-openai-compatible"}
            else True
        )
        model_ready = bool(privacy_acknowledged and model.strip() and base_url and key_ready)
        if not privacy_acknowledged:
            st.caption("External LLM requests are disabled until you acknowledge this risk.")
        elif not key_ready:
            st.caption(f"Enter an API key to enable {provider_name} requests.")

        if provider == "Google Gemini API" and st.button(
            "Test connection",
            key="test_gemini_connection",
            disabled=not model_ready,
        ):
            try:
                llm.test_openai_compatible_connection(
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                )
                st.success("Gemini connection succeeded.")
            except Exception as exc:
                message = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
                st.error(f"Gemini connection failed: {message}")

section_slots["Journal"] = st.empty()
with section_slots["Journal"].container():
    st.subheader("Journal")
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Upload CSV, JSON, or JSONL",
            type=["csv", "json", "jsonl"],
            key="journal_file_upload",
        )
        if st.button(
            "Import uploaded file",
            disabled=uploaded_file is None,
            key="import_uploaded_journal",
        ):
            try:
                result = journal_db.import_source(
                    selected_journal_id,
                    uploaded_file,
                    original_filename=uploaded_file.name,
                )
                _show_import_result(result, journal_db, selected_journal_id)
            except Exception as exc:
                st.error(f"Could not import the journal file. Details: {exc}")

    with st.container(border=True):
        txt_folder = st.text_input(
            "TXT folder path",
            help="Import a folder containing only dated .txt journal files.",
            key="journal_txt_folder",
        ).strip()
        if st.button(
            "Import TXT folder",
            disabled=not txt_folder,
            key="import_journal_folder",
        ):
            try:
                result = journal_db.import_source(selected_journal_id, txt_folder)
                _show_import_result(result, journal_db, selected_journal_id)
            except Exception as exc:
                st.error(f"Could not import the TXT folder. Details: {exc}")

    with st.container(border=True):
        st.subheader("Structured medical records")
        medical_record_notice_key = (
            f"medical_record_notice_{selected_journal_id}"
        )
        medical_record_notice = st.session_state.pop(
            medical_record_notice_key, None
        )
        if medical_record_notice:
            st.success(medical_record_notice)
        st.caption(
            "Import appointments, examinations, and test results as separate "
            "structured records, not journal entries."
        )
        medical_records_file = st.file_uploader(
            "Upload medical-record CSV",
            type=["csv"],
            key=f"medical_records_upload_{selected_journal_id}",
        )
        if st.button(
            "Import medical records",
            disabled=medical_records_file is None,
            key=f"import_medical_records_{selected_journal_id}",
        ):
            try:
                result = journal_db.import_medical_records(
                    selected_journal_id,
                    medical_records_file,
                    original_filename=medical_records_file.name,
                )
                status = result["status"]
                if status == "imported":
                    st.success(
                        f"Imported {result['record_count']} medical records from "
                        f"{result['original_filename']} into "
                        f"{selected_journal['name']}."
                    )
                elif status == "already_imported":
                    st.info(
                        f"{result['original_filename']} was already imported; "
                        f"{result['record_count']} medical records were left unchanged."
                    )
                elif status == "identical_content":
                    st.info(
                        f"This file has the same content as "
                        f"{result['existing_filename']}; no duplicate medical "
                        "records were added."
                    )
                elif status == "source_changed":
                    st.warning(
                        f"{result['original_filename']} has changed since it was "
                        "imported. No records were added; use a different filename "
                        "to keep both versions."
                    )
                else:
                    st.error(
                        "The medical-record source was not imported "
                        f"(unexpected status: {status})."
                    )
            except Exception as exc:
                st.error(f"Could not import medical records. Details: {exc}")

        st.subheader("Add a lab result or test")
        st.caption(
            "For imaging and other diagnostic tests, leave numeric result fields "
            "blank and describe the report or impression in notes."
        )
        with st.form(f"manual_medical_record_{selected_journal_id}"):
            test_name = st.text_input(
                "Test name",
                key=f"medical_test_name_{selected_journal_id}",
            )
            test_date_key = f"medical_test_date_{selected_journal_id}"
            if test_date_key not in st.session_state:
                st.session_state[test_date_key] = date.today()
            test_date = st.date_input(
                "Test date",
                key=test_date_key,
            )
            result_col, unit_col, range_col = st.columns(3)
            result_value = result_col.text_input(
                "Result / value (optional)",
                key=f"medical_test_result_{selected_journal_id}",
            )
            result_unit = unit_col.text_input(
                "Unit (optional)",
                key=f"medical_test_unit_{selected_journal_id}",
            )
            reference_range = range_col.text_input(
                "Reference range (optional)",
                key=f"medical_test_range_{selected_journal_id}",
            )
            test_notes = st.text_area(
                "Notes (optional)",
                key=f"medical_test_notes_{selected_journal_id}",
            )
            add_test_record = st.form_submit_button("Add test record")
        if add_test_record:
            try:
                journal_db.add_medical_test_record(
                    selected_journal_id,
                    test_date,
                    test_name,
                    result=result_value,
                    unit=result_unit,
                    reference_range=reference_range,
                    notes=test_notes,
                )
            except Exception as exc:
                st.error(f"Could not add the test record. Details: {exc}")
            else:
                st.success(f"Added {test_name.strip()} to this journal.")

        try:
            medical_records = journal_db.list_medical_records(selected_journal_id)
        except Exception as exc:
            st.error(f"Could not load medical records. Details: {exc}")
        else:
            imported_records = [
                record
                for record in medical_records
                if record["record_origin"] == "imported"
            ]
            if imported_records:
                medical_records_df = pd.DataFrame(imported_records)
                display_columns = {
                    "date": "Date",
                    "source": "Source",
                    "reason": "Reason",
                    "findings": "Findings",
                    "plan_or_recommendation": "Plan / recommendation",
                    "limitations_or_uncertainty": "Limitations / uncertainty",
                }
                st.dataframe(
                    medical_records_df[list(display_columns)].rename(
                        columns=display_columns
                    ),
                    hide_index=True,
                )
                imported_filenames = sorted(
                    {
                        record["original_filename"]
                        for record in imported_records
                        if record["original_filename"]
                    }
                )
                if imported_filenames:
                    st.caption(
                        "Imported from: " + ", ".join(imported_filenames)
                    )
            else:
                st.caption("No structured medical records have been imported.")

            manual_records = [
                record
                for record in medical_records
                if record["record_origin"] == "manual"
            ]
            if manual_records:
                st.markdown("**Manually entered lab results and tests**")
                for record in manual_records:
                    with st.container(border=True):
                        st.text(f"{record['test_name']} · {record['date']}")
                        if record["result"]:
                            value = record["result"]
                            if record["unit"]:
                                value += f" {record['unit']}"
                            st.text(f"Result / value: {value}")
                        if record["reference_range"]:
                            st.text(
                                f"Reference range: {record['reference_range']}"
                            )
                        if record["notes"]:
                            st.text(f"Notes: {record['notes']}")

            if medical_records:
                record_labels = {
                    record["record_id"]: (
                        f"{record['date']} · "
                        f"{record['test_name'] or record['reason'] or record['source'] or 'Medical record'}"
                    )
                    for record in medical_records
                }
                with st.expander("Manage medical records"):
                    record_to_remove = st.selectbox(
                        "Record to remove",
                        list(record_labels),
                        format_func=record_labels.__getitem__,
                        key=f"medical_record_to_remove_{selected_journal_id}",
                    )
                    if st.button(
                        "Remove selected record",
                        key=f"remove_medical_record_{selected_journal_id}",
                    ):
                        try:
                            removed = journal_db.remove_medical_record(
                                selected_journal_id,
                                record_to_remove,
                            )
                        except Exception as exc:
                            st.error(f"Could not remove the medical record. Details: {exc}")
                        else:
                            if removed:
                                st.session_state[medical_record_notice_key] = (
                                    "Medical record removed."
                                )
                                st.rerun()
                            else:
                                st.info(
                                    "That record is no longer in this journal."
                                )

    with st.container(border=True):
        st.subheader("Research materials")
        removal_notice_key = (
            f"research_material_notice_{selected_journal_id}"
        )
        removal_notice = st.session_state.pop(removal_notice_key, None)
        if removal_notice:
            st.success(removal_notice)
        st.caption(
            "Upload reference documents for this journal. PDF, TXT, and Markdown "
            "files are stored separately from journal entries."
        )
        research_file = st.file_uploader(
            "Upload research material",
            type=["pdf", "txt", "md"],
            key=f"research_material_upload_{selected_journal_id}",
        )
        if st.button(
            "Add research material",
            disabled=research_file is None,
            key=f"add_research_material_{selected_journal_id}",
        ):
            try:
                result = journal_db.add_research_document(
                    selected_journal_id,
                    research_file,
                    original_filename=research_file.name,
                )
                if result["status"] == "uploaded":
                    st.success(
                        f"Added {result['original_filename']} to "
                        f"{selected_journal['name']}."
                    )
                elif result["status"] == "already_exists":
                    st.info(
                        f"{result['original_filename']} is already stored for "
                        f"{selected_journal['name']}; no duplicate was added."
                    )
                else:
                    st.error(
                        "The research material was not added "
                        f"(unexpected status: {result['status']})."
                    )
            except Exception as exc:
                st.error(f"Could not add research material. Details: {exc}")

        try:
            research_documents = journal_db.list_research_documents(
                selected_journal_id
            )
        except Exception as exc:
            st.error(f"Could not load research materials. Details: {exc}")
        else:
            if research_documents:
                for document in research_documents:
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.write(
                            f"{document['original_filename']} · "
                            f"{document['file_format'].upper()} · "
                            f"uploaded {document['uploaded_at']}"
                        )
                        if st.button(
                            "Remove",
                            key=(
                                f"remove_research_material_"
                                f"{document['document_id']}"
                            ),
                        ):
                            try:
                                removed = journal_db.remove_research_document(
                                    selected_journal_id,
                                    document["document_id"],
                                )
                            except Exception as exc:
                                st.error(
                                    "Could not remove research material. "
                                    f"Details: {exc}"
                                )
                            else:
                                if removed:
                                    st.session_state[removal_notice_key] = (
                                        f"Removed {document['original_filename']}."
                                    )
                                    st.rerun()
                                else:
                                    st.info(
                                        "That research material is no longer "
                                        "associated with this journal."
                                    )
            else:
                st.caption("No research materials have been added to this journal.")

    st.caption(
        f"Selected journal: {selected_journal['name']} · "
        f"{selected_journal['entry_count']} entries · "
        f"{selected_journal['source_count']} sources"
    )

    entry_docs, library_docs = _search_documents(
        st.session_state.entries,
        selected_journal_id,
    )
    all_docs = entry_docs + library_docs
    expected_index_path = retrieve.index_cache_path(
        all_docs,
        journal_id=selected_journal_id,
        cache_dir=config.OUT,
    )
    if (
        st.session_state.retriever is not None
        and st.session_state.retriever.emb.cache_path == expected_index_path
    ):
        cache_status = "ready"
    else:
        if st.session_state.retriever is not None:
            st.session_state.retriever = None
            st.session_state.journal_chat = None
        cache_status = retrieve.index_status(
            all_docs,
            journal_id=selected_journal_id,
            cache_dir=config.OUT,
        )
    index_refresh_error = st.session_state.get("journal_index_refresh_error")
    index_refresh_blocked = bool(
        index_refresh_error
        and index_refresh_error["journal_id"] == selected_journal_id
    )
    if index_refresh_blocked:
        cache_status = "outdated"

    with st.container(border=True):
        st.subheader("Local search index")
        if cache_status == "ready" and st.session_state.retriever is None:
            try:
                with st.spinner("Loading the saved search index..."):
                    (
                        st.session_state.retriever,
                        st.session_state.journal_chat,
                    ) = _build_search_components(
                        all_docs,
                        selected_journal_id,
                        llm_fn,
                    )
                st.session_state.pop("journal_index_refresh_error", None)
            except Exception as exc:
                st.error(f"Could not load the saved search index: {exc}")

        if cache_status != "ready":
            button_label = (
                "Update local search index"
                if cache_status == "outdated"
                else "Build local search index"
            )
            if st.button(
                button_label,
                key="build_search_index",
                disabled=not all_docs or index_refresh_blocked,
            ):
                try:
                    with st.spinner(
                        "Indexing this journal and its research and medical records..."
                    ):
                        (
                            st.session_state.retriever,
                            st.session_state.journal_chat,
                        ) = _build_search_components(
                            all_docs,
                            selected_journal_id,
                            llm_fn,
                        )
                    st.session_state.pop("journal_index_refresh_error", None)
                    cache_status = "ready"
                    st.success(
                        f"Indexed {len(entry_docs)} journal entries and "
                        f"{len(library_docs)} research and medical-record passages."
                    )
                except Exception as exc:
                    st.error(f"Could not build the search index: {exc}")

        if cache_status == "ready":
            st.success("Index status: ready")
        elif cache_status == "outdated":
            st.warning("Index status: outdated; update it to search current sources.")
        else:
            st.info("Index status: missing; build it to enable journal chat.")

entries = st.session_state.entries
if entries is None:
    st.warning("Select or create a journal to continue.")
    st.stop()

st.caption(f"Current journal: {st.session_state.entries_source} | {len(entries)} entries")

section_slots["Timeline"] = st.empty()
with section_slots["Timeline"].container():
    st.subheader("Extraction archives")
    try:
        saved_snapshots = timeline_cache.list_snapshots(
            journal_id=selected_journal_id
        )
    except Exception as exc:
        saved_snapshots = []
        st.error(f"Could not scan extraction archives. Details: {exc}")
    archive_delete_error = st.session_state.pop("archive_delete_error", None)
    if archive_delete_error:
        st.error(archive_delete_error)

    if not saved_snapshots:
        st.caption("No extraction archives are available for this journal.")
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
        archive_picker, archive_actions = st.columns(
            [5, 1],
            vertical_alignment="bottom",
        )
        selected_snapshot_id = archive_picker.selectbox(
            "Select extraction archive",
            archive_ids,
            format_func=lambda value: _archive_label(snapshot_by_id[value]),
            key=archive_picker_key,
        )
        selected_snapshot = snapshot_by_id[selected_snapshot_id]
        with archive_actions.popover(
            "More",
            icon=":material/more_vert:",
            key=f"archive_actions_{selected_snapshot_id}",
        ):
            if st.button(
                "Delete archive",
                icon=":material/delete:",
                key=f"open_archive_delete_{selected_snapshot_id}",
            ):
                _confirm_archive_deletion(selected_snapshot_id)
        st.caption(
            f"{selected_snapshot['event_count']} events · "
            f"{selected_snapshot['snapshot_date'].strftime('%Y-%m-%d %H:%M UTC')}"
        )
        legacy_archive_confirmed = True
        if selected_snapshot["unassigned"]:
            legacy_archive_confirmed = st.checkbox(
                "I confirm this unassigned legacy archive belongs to this journal.",
                key=f"confirm_legacy_archive_{selected_snapshot_id}",
            )
        active_archive_id = st.session_state.get("active_archive_id")
        if active_archive_id:
            st.caption(
                f"Active archive: {active_archive_id} "
                f"({st.session_state.get('active_archive_mode', 'loaded')})"
            )
        load_col, resume_col = st.columns(2)
        if load_col.button(
            "Load",
            key=f"load_snapshot_{selected_snapshot_id}",
            disabled=not legacy_archive_confirmed,
        ):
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
            disabled=not legacy_archive_confirmed,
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

    active_archive_id = st.session_state.get("active_archive_id")
    if active_archive_id:
        st.caption(
            f"Active extraction archive: {active_archive_id} "
            f"({st.session_state.get('active_archive_mode', 'loaded')})"
        )
    st.subheader("Extract events from entries")
    prompt_version = st.selectbox("Extraction prompt", ["v1", "v2"], index=1)

    resume_snapshot_id = st.session_state.get("resume_snapshot_id")
    try:
        cached_timeline_snapshot = timeline_cache.find_cached_snapshot(
            entries,
            prompt=prompt_version,
            model_id=model_id,
            journal_id=selected_journal_id,
        )
    except Exception as exc:
        cached_timeline_snapshot = None
        st.error(f"Could not inspect cached timelines. Details: {exc}")
    extract_button_label = (
        "Resume selected archive"
        if resume_snapshot_id
        else "Use cached timeline or extract"
    )
    can_use_or_extract = model_ready or (
        not resume_snapshot_id and cached_timeline_snapshot is not None
    )
    use_or_rebuild = st.columns(2)
    if use_or_rebuild[0].button(
        extract_button_label,
        type="primary",
        disabled=not can_use_or_extract,
    ):
        try:
            if not model_ready and cached_timeline_snapshot is not None:
                st.session_state.timeline_df = timeline_cache.load_snapshot(
                    cached_timeline_snapshot["csv_path"]
                )
                st.session_state.active_archive_id = (
                    cached_timeline_snapshot["snapshot_id"]
                )
                st.session_state.active_archive_mode = "loaded"
                result = {
                    "compatibility": "compatible",
                    "statuses": {},
                    "action": "loaded",
                    "snapshot_id": cached_timeline_snapshot["snapshot_id"],
                    "processed_entries": 0,
                    "reused_entries": len(entries),
                }
            else:
                with st.spinner(f"Using {provider_name} for extraction..."):
                    result = timeline_cache.extract_or_load(
                        entries,
                        prompt=prompt_version,
                        model_id=model_id,
                        snapshot_id=resume_snapshot_id,
                        journal_id=selected_journal_id,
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
                    "The selected archive used a different journal, model, or prompt. "
                    "No results were reused; a separate archive was created."
                )
            elif result["compatibility"] == "unknown":
                st.warning(
                    "The selected archive lacks journal, model, or prompt metadata. "
                    "No results were reused."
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

    if use_or_rebuild[1].button(
        "Rebuild timeline",
        disabled=not model_ready,
        key="rebuild_timeline",
    ):
        try:
            with st.spinner(f"Using {provider_name} for extraction..."):
                result = timeline_cache.extract_or_load(
                    entries,
                    prompt=prompt_version,
                    model_id=model_id,
                    journal_id=selected_journal_id,
                    force_rebuild=True,
                    extract_fn=lambda batch, prompt: extract.extract_all(
                        batch, prompt=prompt, llm_fn=llm_fn
                    ),
                )
                st.session_state.timeline_df = result["timeline"]
                st.session_state.active_archive_id = result["snapshot_id"]
                st.session_state.active_archive_mode = "loaded"
                st.session_state.pop("resume_snapshot_id", None)
            failures = {
                key: value for key, value in result["statuses"].items() if value != "ok"
            }
            st.success(
                f"Rebuilt {result['processed_entries']} entries into archive "
                f"{result['snapshot_id']}."
            )
            if failures:
                st.warning(
                    f"{len(failures)} entries had extraction errors and will be retried next time: "
                    f"{failures}"
                )
        except Exception as exc:
            st.error(
                f"Timeline rebuild failed with {provider_name}. "
                f"Details: {exc}"
            )

    timeline_df = st.session_state.timeline_df
    if timeline_df is None:
        st.info("Load a saved timeline or extract events to view the timeline.")
    elif timeline_df.empty:
        st.info("No events were extracted.")
    else:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Journal entries", len(entries))
        metric_cols[1].metric("Extracted events", len(timeline_df))
        metric_cols[2].metric("Quotes found in entries", f"{timeline_df.quote_ok.mean():.0%}")
        st.caption("Timeline events with dates, types, and source quotes.")
        st.dataframe(
            timeline_df,
            hide_index=True,
        )

        symptoms = sorted(timeline_df.loc[timeline_df.event_type == "symptom", "name"].dropna().unique())
        selection = st.selectbox("Plot symptom", ["All symptoms"] + symptoms)
        image_buffer = BytesIO()
        try:
            patterns.plot_timeline(
                timeline_df,
                symptom=None if selection == "All symptoms" else selection,
                path=image_buffer,
            )
            st.image(
                image_buffer.getvalue(),
                caption=(
                    "Symptom timing across the selected journal date range. "
                    "Timing only; association does not establish cause."
                ),
            )
        except Exception as exc:
            st.error(f"Could not plot the timeline: {exc}")

    with st.expander("Prepare an appointment brief"):
        timeline_df = st.session_state.timeline_df
        if timeline_df is None or timeline_df.empty:
            st.info("Load a saved timeline or extract events before generating a brief.")
        else:
            date_values = pd.to_datetime(
                timeline_df["date"], errors="coerce"
            ).dropna()
            min_date = date_values.min().date() if not date_values.empty else date.today()
            max_date = date_values.max().date() if not date_values.empty else date.today()
            start_key = f"appointment_brief_start_{selected_journal_id}"
            end_key = f"appointment_brief_end_{selected_journal_id}"
            if start_key not in st.session_state:
                st.session_state[start_key] = min_date
            if end_key not in st.session_state:
                st.session_state[end_key] = max_date
            first_col, last_col = st.columns(2)
            start_date = first_col.date_input("From", key=start_key)
            end_date = last_col.date_input("To", key=end_key)
            if st.button(
                "Generate brief",
                disabled=not model_ready,
                key=f"generate_appointment_brief_{selected_journal_id}",
            ):
                if start_date > end_date:
                    st.error("The start date must be on or before the end date.")
                else:
                    try:
                        with st.spinner(f"Generating a brief with {provider_name}..."):
                            brief_text, used_events = brief.make_brief(
                                timeline_df,
                                start=start_date,
                                end=end_date,
                                llm_fn=llm_fn,
                            )
                        check = brief.check_brief(
                            brief_text,
                            used_events.event_id,
                        )
                        brief_results = dict(
                            st.session_state.get("appointment_brief_results", {})
                        )
                        brief_results[selected_journal_id] = {
                            "timeline_fingerprint": _timeline_fingerprint(timeline_df),
                            "text": brief_text,
                            "check": check,
                            "start_date": start_date.isoformat(),
                            "end_date": end_date.isoformat(),
                        }
                        st.session_state["appointment_brief_results"] = brief_results
                    except Exception as exc:
                        st.error(
                            f"Brief generation failed with {provider_name}. "
                            f"Details: {exc}"
                        )

            brief_results = st.session_state.get("appointment_brief_results", {})
            brief_result = brief_results.get(selected_journal_id)
            if (
                brief_result
                and brief_result["timeline_fingerprint"]
                == _timeline_fingerprint(timeline_df)
            ):
                st.caption(
                    f"Generated for {brief_result['start_date']} through "
                    f"{brief_result['end_date']}."
                )
                st.markdown(brief_result["text"])
                check = brief_result["check"]
                st.caption(
                    f"Citation check: {check['cited_share']:.0%} of sentences cited; "
                    f"unknown event IDs: {', '.join(check['unknown_ids']) or 'none'}."
                )
                if check["uncited"]:
                    st.warning(
                        "Some sentences have no citations: "
                        + " | ".join(check["uncited"])
                    )

section_slots["Search & Chat / Conversations"] = st.empty()
with section_slots["Search & Chat / Conversations"].container():
    st.subheader("Search & Chat / Conversations")
    st.caption(
        f"Current journal: {selected_journal['name']} · {len(entries)} entries"
    )
    st.caption(
        "Answers are grounded in retrieved passages and should not be treated as medical advice."
    )
    if provider != "Local Ollama":
        st.caption(
            "Building the search index is local. Asking a question sends retrieved passages "
            "and the question to the selected external provider."
        )

    try:
        journal_conversations = conversation_store.list_conversations(
            journal_id=selected_journal_id
        )
        unassigned_conversations = [
            item
            for item in conversation_store.list_conversations()
            if item["journal_id"] is None
        ]
    except Exception as exc:
        st.error(f"Could not read saved conversations. Details: {exc}")
        st.stop()
    conversation_delete_error = st.session_state.pop(
        "conversation_delete_error",
        None,
    )
    if conversation_delete_error:
        st.error(conversation_delete_error)

    if "conversation_picker_generation" not in st.session_state:
        st.session_state.conversation_picker_generation = 0
    if st.button("New conversation", key="new_conversation"):
        try:
            new_conversation = conversation_store.create_conversation(
                selected_journal_id
            )
            st.session_state.active_conversation_id = new_conversation["id"]
            st.session_state.conversation_picker_generation += 1
            journal_conversations = conversation_store.list_conversations(
                journal_id=selected_journal_id
            )
        except Exception as exc:
            st.error(f"Could not create a conversation. Details: {exc}")

    if journal_conversations:
        conversation_ids = [item["id"] for item in journal_conversations]
        title_by_id = {item["id"]: item["title"] for item in journal_conversations}
        active_id = st.session_state.get("active_conversation_id")
        if active_id not in conversation_ids:
            active_id = conversation_ids[0]
        picker_key = (
            f"conversation_picker_{st.session_state.conversation_picker_generation}"
        )
        if st.session_state.get(picker_key) not in conversation_ids:
            st.session_state[picker_key] = active_id
        conversation_picker, conversation_actions = st.columns(
            [5, 1],
            vertical_alignment="bottom",
        )
        active_conversation_id = conversation_picker.selectbox(
            "Open conversation",
            conversation_ids,
            format_func=lambda value: title_by_id[value],
            key=picker_key,
        )
        st.session_state.active_conversation_id = active_conversation_id
        with conversation_actions.popover(
            "More",
            icon=":material/more_vert:",
            key=f"conversation_actions_{active_conversation_id}",
        ):
            if st.button(
                "Delete conversation",
                icon=":material/delete:",
                key=f"open_conversation_delete_{active_conversation_id}",
            ):
                _confirm_conversation_deletion(active_conversation_id)
    else:
        active_conversation_id = None
        st.session_state.pop("active_conversation_id", None)
        st.caption("No conversations for this journal yet.")

    if unassigned_conversations:
        with st.expander("Unassigned legacy conversations"):
            st.caption(
                "These older conversations have no saved journal association. "
                "Choose one and explicitly attach it before continuing."
            )
            legacy_ids = [item["id"] for item in unassigned_conversations]
            legacy_titles = {
                item["id"]: item["title"] for item in unassigned_conversations
            }
            legacy_picker, legacy_actions = st.columns(
                [5, 1],
                vertical_alignment="bottom",
            )
            legacy_id = legacy_picker.selectbox(
                "Legacy conversation",
                legacy_ids,
                format_func=lambda value: legacy_titles[value],
                key="legacy_conversation_picker",
            )
            with legacy_actions.popover(
                "More",
                icon=":material/more_vert:",
                key=f"legacy_conversation_actions_{legacy_id}",
            ):
                if st.button(
                    "Delete conversation",
                    icon=":material/delete:",
                    key=f"open_legacy_conversation_delete_{legacy_id}",
                ):
                    _confirm_conversation_deletion(legacy_id)
            if st.button(
                f"Associate with {selected_journal['name']}",
                key="assign_legacy_conversation",
            ):
                try:
                    conversation_store.assign_conversation(
                        legacy_id, selected_journal_id
                    )
                    st.session_state.active_conversation_id = legacy_id
                    st.session_state.conversation_picker_generation += 1
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not associate the conversation. Details: {exc}")

    selected_conversation = None
    if active_conversation_id:
        try:
            selected_conversation = conversation_store.get_conversation(
                active_conversation_id
            )
            if selected_conversation["journal_id"] != selected_journal_id:
                st.session_state.pop("active_conversation_id", None)
                selected_conversation = None
        except Exception as exc:
            st.error(f"Could not load the selected conversation. Details: {exc}")

    if selected_conversation is not None:
        title_key = (
            f"conversation_title_{active_conversation_id}_"
            f"{selected_conversation['updated_at']}"
        )
        st.text_input(
            "Conversation title",
            value=selected_conversation["title"],
            key=title_key,
        )
        if st.button("Save title", key=f"save_title_{active_conversation_id}"):
            try:
                conversation_store.rename_conversation(
                    active_conversation_id,
                    st.session_state[title_key],
                )
                st.session_state.conversation_picker_generation += 1
                st.rerun()
            except Exception as exc:
                st.error(f"Could not rename the conversation. Details: {exc}")
        for message in selected_conversation["messages"]:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if message["role"] == "assistant" and message.get("source_ids"):
                    st.caption("Sources: " + ", ".join(message["source_ids"]))

    journal_chat = st.session_state.journal_chat
    if journal_chat is not None and selected_conversation is not None:
        journal_chat.llm = llm_fn
        journal_chat.history = _chat_history_pairs(selected_conversation["messages"])
        if not model_ready:
            st.caption("Configure the selected LLM provider in Settings to ask a question.")
    elif selected_conversation is not None:
        if (
            index_refresh_error
            and index_refresh_error["journal_id"] == selected_journal_id
        ):
            st.info("The saved entry is waiting for an index refresh. Retry below.")
        else:
            st.info("Build the local search index in Journal to enable chat.")

for section_name, slot in section_slots.items():
    if section_name != selected_section:
        slot.empty()

if selected_section == "Search & Chat / Conversations":
    pending_journal_entry = st.session_state.get("pending_journal_entry")
    if (
        pending_journal_entry
        and pending_journal_entry.get("status") == "classifying"
    ):
        _poll_pending_journal_classification()
    elif (
        pending_journal_entry
        or st.session_state.get("journal_detection_notice")
        or st.session_state.get("journal_entry_saved_notice")
        or st.session_state.get("journal_index_refresh_error")
        or st.session_state.get("journal_index_refresh_notice")
    ):
        _render_pending_journal_entry(
            selected_journal_id,
            active_conversation_id,
            selected_journal["name"],
            llm_fn,
        )

    if journal_chat is not None and selected_conversation is not None and model_ready:
        question = st.chat_input("Ask a question about your journal")
        if question:
            submission_date = date.today()
            classification_history = selected_conversation["messages"][-8:]
            pending_at_submission = bool(
                st.session_state.get("pending_journal_entry")
            )
            try:
                conversation_store.append_message(
                    active_conversation_id,
                    "user",
                    question,
                )
                with st.spinner("Searching and preparing an answer..."):
                    answer, sources = journal_chat.ask(question.strip())
                conversation_store.append_message(
                    active_conversation_id,
                    "assistant",
                    answer,
                    source_ids=sources,
                )
            except Exception as exc:
                st.error(f"Chat request failed with {provider_name}. Details: {exc}")
                if pending_at_submission:
                    st.info(
                        "Journal-entry detection was skipped because an earlier "
                        "check or proposal is still pending. Your message remains "
                        "saved in the conversation."
                    )
            else:
                if st.session_state.get("pending_journal_entry"):
                    st.session_state["journal_detection_notice"] = (
                        "This new message was saved and answered. Journal-entry "
                        "detection was skipped because an earlier check or proposal "
                        "is still pending."
                    )
                else:
                    try:
                        future = chat.submit_personal_health_classification(
                            question,
                            llm_fn,
                            classification_history,
                        )
                        st.session_state["pending_journal_entry"] = {
                            "status": "classifying",
                            "future": future,
                            "token": uuid.uuid4().hex,
                            "original_text": question,
                            "candidate_user_texts": [
                                message["content"]
                                for message in classification_history
                                if message["role"] == "user"
                            ] + [question],
                            "journal_id": selected_journal_id,
                            "journal_name": selected_journal["name"],
                            "conversation_id": active_conversation_id,
                            "submission_date": submission_date,
                        }
                    except Exception:
                        st.session_state["journal_detection_notice"] = (
                            "Journal-entry detection was unavailable. Your chat "
                            "response is unaffected, and nothing was saved."
                        )
                st.rerun()
