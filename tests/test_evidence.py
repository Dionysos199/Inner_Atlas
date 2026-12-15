from io import BytesIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evidence
import journal_store
import library


class UploadedFile(BytesIO):
    def __init__(self, filename, content):
        super().__init__(content)
        self.name = filename


def test_stored_records_adapt_to_evidence_without_changing_search_ids(tmp_path):
    store = journal_store.JournalStore(tmp_path / "journals.sqlite3")
    journal = store.create_journal("Evidence journal")
    journal_id = journal["journal_id"]

    entry_import = store.import_source(
        journal_id,
        UploadedFile(
            "entries.csv",
            b"date,text,source\n2026-03-14,Vitamin D was discussed.,journal",
        ),
    )
    store.import_medical_records(
        journal_id,
        UploadedFile(
            "labs.csv",
            b"date,source,reason,findings,plan_or_recommendation,"
            b"limitations_or_uncertainty,test_name,result,unit,reference_range\n"
            b"2026-03-15,Clinic,Follow-up,Vitamin D result,Review,,"
            b"Vitamin D,32,ng/mL,20-50\n",
        ),
    )
    store.add_medication_record(
        journal_id,
        "2026-03-16",
        "Vitamin D",
        dose="1,000 IU",
        frequency="daily",
    )
    store.add_research_document(
        journal_id,
        UploadedFile("vitamin-d.txt", b"Vitamin D research passage."),
    )

    entries = store.list_entries(journal_id)
    medical_records = store.list_medical_records(journal_id)
    medications = store.list_medications(journal_id)
    research_documents = store.load_research_documents(journal_id)
    source_by_id = {
        source["source_id"]: source for source in store.list_sources(journal_id)
    }

    entry_item = evidence.adapt_journal_entry(
        entries[0], source_by_id[entry_import["source_id"]]
    )
    medical_item = evidence.adapt_medical_record(
        medical_records[0],
        source_by_id[medical_records[0]["source_id"]],
    )
    medication_item = evidence.adapt_medication(medications[0])
    passage = library.load_uploaded_documents(research_documents)[0]
    document_id, _, chunk_number = passage["id"][1:].rpartition(".")
    research_item = evidence.adapt_research_passage(
        research_documents[0],
        passage["id"],
        chunk_number,
        passage["text"],
    )

    assert (entry_item.record_type, entry_item.record_id) == ("journal_entry", "N001")
    assert entry_item.journal_id == journal_id
    assert entry_item.event_date == "2026-03-14"
    assert entry_item.source_id == entry_import["source_id"]
    assert entry_item.provenance["source_filename"] == "entries.csv"
    assert entry_item.source_text == "Vitamin D was discussed."

    assert (medical_item.record_type, medical_item.record_id) == (
        "medical_record",
        medical_records[0]["record_id"],
    )
    assert medical_item.evidence_type == "lab_result"
    assert medical_item.journal_id == journal_id
    assert medical_item.event_date == "2026-03-15"
    assert medical_item.source_id == medical_records[0]["source_id"]
    assert medical_item.provenance["source_row"] == 1
    assert medical_item.provenance["source_filename"] == "labs.csv"
    assert medical_item.measurement == {
        "test_name": "Vitamin D",
        "raw_value": "32",
        "unit": "ng/mL",
        "reference_range": "20-50",
    }
    assert medical_item.structured_values["additional_fields"]["result"] == "32"

    assert (medication_item.record_type, medication_item.record_id) == (
        "medication",
        medications[0]["medication_id"],
    )
    assert medication_item.journal_id == journal_id
    assert medication_item.event_date == "2026-03-16"
    assert medication_item.source_id is None
    assert medication_item.structured_values["dose"] == "1,000 IU"
    assert medication_item.structured_values["frequency"] == "daily"

    assert document_id == research_documents[0]["document_id"]
    assert (research_item.record_type, research_item.record_id) == (
        "research_document",
        research_documents[0]["document_id"],
    )
    assert research_item.evidence_type == "research_passage"
    assert research_item.journal_id == journal_id
    assert research_item.event_date is None
    assert research_item.provenance["source_checksum"] == research_documents[0]["checksum"]
    assert research_item.provenance["chunk_number"] == "1"
    assert research_item.source_text == "Vitamin D research passage."

    entry_doc = entry_item.to_search_document()
    medical_doc = medical_item.to_search_document()
    medication_doc = medication_item.to_search_document()
    assert (
        entry_doc["id"],
        entry_doc["text"],
        entry_doc["date"],
        entry_doc["source"],
    ) == ("N001", entry_item.source_text, "2026-03-14", "journal")
    assert medical_doc["id"] == f"M{medical_records[0]['record_id']}"
    assert medical_doc["source"] == "medical_record:labs.csv#row1"
    assert medication_doc["id"] == f"MED{medications[0]['medication_id']}"
    assert medication_doc["source"] == "medication:conversation"
    assert research_item.to_search_document()["id"] == passage["id"]
    assert store.list_entries(journal_id) == entries
    assert store.list_medical_records(journal_id) == medical_records
    assert store.list_medications(journal_id) == medications
    assert store.load_research_documents(journal_id) == research_documents


def test_unknown_or_uncertain_dates_are_not_filled_or_normalized():
    missing_date = evidence.adapt_journal_entry(
        {
            "entry_id": "N404",
            "journal_id": "journal-one",
            "source_id": None,
            "date": None,
            "text": "Date not recorded.",
            "source": "journal",
        }
    )
    uncertain_date = evidence.adapt_journal_entry(
        {
            "entry_id": "N405",
            "journal_id": "journal-one",
            "source_id": None,
            "date": "around 2026",
            "text": "Date is approximate.",
            "source": "journal",
        }
    )
    undated_research = evidence.adapt_research_passage(
        {
            "document_id": "document-one",
            "journal_id": "journal-one",
            "original_filename": "paper.txt",
            "file_format": "txt",
            "checksum": "a" * 64,
        },
        "Rdocument-one.1",
        "1",
        "Undated source passage.",
    )

    assert missing_date.event_date is None
    assert missing_date.to_search_document()["date"] == ""
    assert uncertain_date.event_date == "around 2026"
    assert undated_research.event_date is None
    assert undated_research.to_search_document()["date"] == ""


def test_static_library_passage_keeps_citation_and_unknown_journal():
    item = evidence.adapt_library_passage(
        {
            "id": "P001.2",
            "text": "Published evidence excerpt.",
            "date": "",
            "source": "paper:review.txt",
        }
    )

    assert item.evidence_id == "P001.2"
    assert item.record_id == "review.txt"
    assert item.journal_id is None
    assert item.event_date is None
    assert item.source_text == "Published evidence excerpt."
