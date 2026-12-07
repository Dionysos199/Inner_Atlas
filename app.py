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

search_tab, timeline_tab, brief_tab, journal_tab, settings_tab = st.tabs(
    [
        "Search & Chat / Conversations",
        "Timeline",
        "Appointment Brief",
        "Journal",
        "Settings",
    ],
    key="main_tabs",
    on_change="rerun",
)

with settings_tab:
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
        elif provider == "Anthropic Claude API":
            provider_id = "anthropic"
            base_url = "https://api.anthropic.com"
            model = st.text_input("Claude model name", value="claude-sonnet-5-5").strip()
            api_key = st.text_input("Anthropic API key", type="password")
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
            st.text_input("Gemini base URL", key="gemini_base_url_input")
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
            "openai-compatible" if provider == "Google Gemini API" else provider_id,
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

with journal_tab:
    st.subheader("Journal")
    if "journal_picker_generation" not in st.session_state:
        st.session_state.journal_picker_generation = 0
    new_journal_name = st.text_input("New journal name", key="new_journal_name").strip()
    if st.button(
        "Create journal",
        disabled=not new_journal_name,
        key="create_journal",
    ):
        try:
            new_journal = journal_db.create_journal(new_journal_name)
            st.session_state.active_journal_id = new_journal["journal_id"]
            st.session_state.journal_picker_generation += 1
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create a journal. Details: {exc}")

    journal_ids = [journal["journal_id"] for journal in journals]
    journal_by_id = {journal["journal_id"]: journal for journal in journals}
    picker_key = f"journal_picker_{st.session_state.journal_picker_generation}"
    selected_journal_id = st.session_state.get("active_journal_id")
    if selected_journal_id is None:
        selected_journal_id = journal_db.get_setting("active_journal_id")
    if selected_journal_id not in journal_ids:
        selected_journal_id = journal_ids[0]
    if st.session_state.get(picker_key) not in journal_ids:
        st.session_state[picker_key] = selected_journal_id
    selected_journal_id = st.selectbox(
        "Select journal",
        journal_ids,
        format_func=lambda value: journal_by_id[value]["name"],
        key=picker_key,
    )
    selected_journal = journal_by_id[selected_journal_id]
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
    st.session_state.active_journal_id = selected_journal_id
    if journal_db.get_setting("active_journal_id") != selected_journal_id:
        journal_db.set_setting("active_journal_id", selected_journal_id)

    st.subheader("Journal source")
    with st.container(border=True):
        st.markdown("**Sample data**")
        st.caption("Bundled synthetic sample entries for trying the app.")
        if st.button("Open sample data", key="open_sample_journal"):
            try:
                sample_journals = [
                    item for item in journals if item["name"] == "Sample data"
                ]
                if sample_journals:
                    sample_journal = sample_journals[0]
                else:
                    sample_journal = journal_db.create_journal("Sample data")
                    journal_db.import_source(
                        sample_journal["journal_id"],
                        config.DATA / "sample_entries.csv",
                    )
                journal_db.set_setting(
                    "active_journal_id", sample_journal["journal_id"]
                )
                st.session_state.active_journal_id = sample_journal["journal_id"]
                st.session_state.journal_picker_generation += 1
                st.rerun()
            except Exception as exc:
                st.error(f"Could not open sample data. Details: {exc}")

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

    st.caption(
        f"Selected journal: {selected_journal['name']} · "
        f"{selected_journal['entry_count']} entries · "
        f"{selected_journal['source_count']} sources"
    )

    entry_docs = [
        {
            "id": row.id,
            "text": row.text,
            "date": str(row.date),
            "source": row.source,
        }
        for row in st.session_state.entries.itertuples()
    ]
    library_docs = library.load_library(config.DATA / "library")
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

    with st.container(border=True):
        st.subheader("Local search index")
        if cache_status == "ready" and st.session_state.retriever is None:
            try:
                with st.spinner("Loading the saved search index..."):
                    st.session_state.retriever = retrieve.Retriever(
                        all_docs,
                        cache_dir=config.OUT,
                        journal_id=selected_journal_id,
                    )
                    st.session_state.journal_chat = chat.JournalChat(
                        st.session_state.retriever,
                        llm_fn=llm_fn,
                    )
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
                disabled=not all_docs,
            ):
                try:
                    with st.spinner(
                        "Indexing this journal and the research library..."
                    ):
                        st.session_state.retriever = retrieve.Retriever(
                            all_docs,
                            cache_dir=config.OUT,
                            journal_id=selected_journal_id,
                        )
                        st.session_state.journal_chat = chat.JournalChat(
                            st.session_state.retriever,
                            llm_fn=llm_fn,
                        )
                    cache_status = "ready"
                    st.success(
                        f"Indexed {len(entry_docs)} journal entries and "
                        f"{len(library_docs)} research passages."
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

with timeline_tab:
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
        st.info("Load a saved timeline or extract events to view the timeline and enable the brief.")
    elif timeline_df.empty:
        st.info("No events were extracted.")
    else:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Journal entries", len(entries))
        metric_cols[1].metric("Extracted events", len(timeline_df))
        metric_cols[2].metric("Quotes found in entries", f"{timeline_df.quote_ok.mean():.0%}")
        st.dataframe(
            timeline_df,
            hide_index=True,
            alt="Extracted journal events with dates, types, and source quotes",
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
                caption="Timing only; association does not establish cause.",
                alt="Symptom timing across the selected journal date range",
            )
        except Exception as exc:
            st.error(f"Could not plot the timeline: {exc}")

with search_tab:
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
        st.info("Build the local search index in Journal to enable chat.")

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

if (
    st.session_state.get("main_tabs", "Search & Chat / Conversations")
    == "Search & Chat / Conversations"
    and journal_chat is not None
    and selected_conversation is not None
    and model_ready
):
    question = st.chat_input("Ask a question about your journal")
    if question:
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
            st.rerun()
        except Exception as exc:
            st.error(f"Chat request failed with {provider_name}. Details: {exc}")
