"""Canonical, read-only representations of records used as evidence."""
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    record_id: Optional[str]
    record_type: str
    evidence_type: str
    journal_id: Optional[str]
    event_date: Optional[str]
    source_id: Optional[str]
    source_text: str
    structured_values: Mapping[str, Any] = field(default_factory=dict)
    measurement: Optional[Mapping[str, Any]] = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def to_search_document(self):
        return {
            "id": self.evidence_id,
            "text": self.source_text,
            "date": self.event_date or "",
            "source": self.provenance.get("search_source", ""),
            "evidence_item": self,
        }


def _optional_date(value):
    if value is None or value == "":
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _source_provenance(source_record):
    if source_record is None:
        return {}
    return {
        "source_filename": source_record.get("original_filename"),
        "source_checksum": source_record.get("checksum"),
        "source_format": source_record.get("source_format"),
        "source_imported_at": source_record.get("imported_at"),
    }


def adapt_journal_entry(record, source_record=None):
    source_id = record.get("source_id")
    provenance = {
        "source_id": source_id,
        "source_label": record.get("source"),
        "search_source": record.get("source", ""),
        "source_table": "entries",
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
    }
    provenance.update(_source_provenance(source_record))
    return EvidenceItem(
        evidence_id=str(record["entry_id"]),
        record_id=str(record["entry_id"]),
        record_type="journal_entry",
        evidence_type="journal_entry",
        journal_id=record.get("journal_id"),
        event_date=_optional_date(record.get("date")),
        source_id=source_id,
        source_text=record.get("text") or "",
        structured_values={"source": record.get("source")},
        provenance=provenance,
    )


def _medical_record_text(record):
    fields = (
        ("Test name", record.get("test_name")),
        ("Date", record.get("date")),
        ("Result / value", record.get("result")),
        ("Unit", record.get("unit")),
        ("Reference range", record.get("reference_range")),
        ("Notes", record.get("notes")),
        ("Provider/report source", record.get("source")),
        ("Reason", record.get("reason")),
        ("Findings", record.get("findings")),
        ("Plan / recommendation", record.get("plan_or_recommendation")),
        ("Limitations / uncertainty", record.get("limitations_or_uncertainty")),
    )
    lines = [f"{label}: {value}" for label, value in fields if value]
    if record.get("original_filename"):
        lines.append(f"Imported file: {record['original_filename']}")
        lines.append(f"Imported row: {record.get('source_row')}")
    lines.extend(
        f"{label}: {value}"
        for label, value in record.get("additional_fields", {}).items()
        if value
    )
    return "\n".join(lines)


def adapt_medical_record(record, source_record=None):
    source_id = record.get("source_id")
    record_id = str(record["record_id"])
    additional_fields = dict(record.get("additional_fields", {}))
    source_filename = (
        record.get("original_filename")
        or (source_record or {}).get("original_filename")
    )
    search_source = (
        f"medical_record:{source_filename}#row{record.get('source_row')}"
        if record.get("record_origin") == "imported"
        else "medical_record:manual"
    )
    structured_values = {
        key: record.get(key)
        for key in (
            "date",
            "source",
            "reason",
            "findings",
            "plan_or_recommendation",
            "limitations_or_uncertainty",
            "test_name",
            "result",
            "unit",
            "reference_range",
            "notes",
        )
    }
    structured_values["additional_fields"] = additional_fields
    test_name = record.get("test_name") or additional_fields.get("test_name")
    raw_value = record.get("result") or additional_fields.get("result")
    unit = record.get("unit") or additional_fields.get("unit")
    reference_range = (
        record.get("reference_range")
        or additional_fields.get("reference_range")
    )
    measurement_values = {
        "test_name": test_name,
        "raw_value": raw_value,
        "unit": unit,
        "reference_range": reference_range,
    }
    measurement = (
        measurement_values
        if any(value not in (None, "") for value in measurement_values.values())
        else None
    )
    provenance = {
        "source_id": source_id,
        "source_row": record.get("source_row"),
        "source_filename": source_filename,
        "source_checksum": (source_record or {}).get("checksum"),
        "source_format": (source_record or {}).get("source_format"),
        "source_imported_at": (source_record or {}).get("imported_at"),
        "record_origin": record.get("record_origin"),
        "search_source": search_source,
        "source_table": "medical_records",
        "imported_at": record.get("imported_at"),
    }
    return EvidenceItem(
        evidence_id=f"M{record_id}",
        record_id=record_id,
        record_type="medical_record",
        evidence_type=(
            "lab_result"
            if any(
                (
                    record.get(field_name)
                    or additional_fields.get(field_name)
                )
                for field_name in ("test_name", "result", "unit")
            )
            else "medical_record"
        ),
        journal_id=record.get("journal_id"),
        event_date=_optional_date(record.get("date")),
        source_id=source_id,
        source_text=_medical_record_text(record),
        structured_values=structured_values,
        measurement=measurement,
        provenance=provenance,
    )


def _medication_text(record):
    fields = (
        ("Medication name", record.get("medication_name")),
        ("Date", record.get("date")),
        ("Dose", record.get("dose")),
        ("Frequency", record.get("frequency")),
        ("Status", record.get("status")),
        ("Notes", record.get("notes")),
    )
    return "\n".join(
        f"{label}: {value}" for label, value in fields if value
    )


def adapt_medication(record):
    medication_id = str(record["medication_id"])
    provenance = {
        "source_id": None,
        "source_table": "medications",
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "search_source": "medication:conversation",
    }
    return EvidenceItem(
        evidence_id=f"MED{medication_id}",
        record_id=medication_id,
        record_type="medication",
        evidence_type="medication",
        journal_id=record.get("journal_id"),
        event_date=_optional_date(record.get("date")),
        source_id=None,
        source_text=_medication_text(record),
        structured_values={
            key: record.get(key)
            for key in (
                "medication_name",
                "date",
                "dose",
                "frequency",
                "status",
                "notes",
            )
        },
        provenance=provenance,
    )


def adapt_research_passage(document, passage_id, chunk_number, text):
    document_id = str(document["document_id"])
    provenance = {
        "source_id": None,
        "source_table": "research_documents",
        "document_id": document_id,
        "source_filename": document.get("original_filename"),
        "source_checksum": document.get("checksum"),
        "source_format": document.get("file_format"),
        "uploaded_at": document.get("uploaded_at"),
        "chunk_number": chunk_number,
        "search_source": f"research:{document.get('original_filename', '')}",
    }
    return EvidenceItem(
        evidence_id=passage_id,
        record_id=document_id,
        record_type="research_document",
        evidence_type="research_passage",
        journal_id=document.get("journal_id"),
        event_date=None,
        source_id=None,
        source_text=text,
        structured_values={
            "original_filename": document.get("original_filename"),
            "file_format": document.get("file_format"),
            "checksum": document.get("checksum"),
        },
        provenance=provenance,
    )


def adapt_library_passage(document):
    source = document.get("source", "")
    filename = source.partition(":")[2] if ":" in source else None
    return EvidenceItem(
        evidence_id=document["id"],
        record_id=filename,
        record_type="research_document",
        evidence_type="research_passage",
        journal_id=None,
        event_date=None,
        source_id=None,
        source_text=document["text"],
        structured_values={"original_filename": filename},
        provenance={
            "source_id": None,
            "source_table": None,
            "source_filename": filename,
            "source_checksum": None,
            "search_source": source,
        },
    )
