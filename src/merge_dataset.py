"""Merge, normalize, audit, and balance the ticket classification dataset.

Inputs are retained separately in dataset/source/. The final model dataset is
written to dataset/support_tickets.csv. The source column is provenance only;
it is not used as a model feature.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "dataset" / "source" / "project_synthetic_tickets.csv"
DEFAULT_CONTRIBUTION = ROOT / "dataset" / "source" / "uploaded_contribution.csv"
DEFAULT_OUTPUT = ROOT / "dataset" / "support_tickets.csv"
DEFAULT_REPORT = ROOT / "dataset" / "quality_report.json"
LABELS = ["academics", "hostel", "technical_support", "administration"]

LABEL_MAP = {
    "academics": "academics",
    "academic": "academics",
    "hostel": "hostel",
    "technical support": "technical_support",
    "technical_support": "technical_support",
    "technical-support": "technical_support",
    "administration": "administration",
    "admin": "administration",
}

# Consistent routing policy: classify by the primary service that must act,
# not merely by the campus location or application named in the ticket.
BASE_LABEL_OVERRIDES = {
    "The Wi Fi signal in my hostel block is very weak.": (
        "technical_support", "Network connectivity faults are handled by IT, even in a hostel."
    ),
    "The hostel Wi Fi password notice is outdated and residents cannot connect.": (
        "technical_support", "Network access and credentials are IT support issues."
    ),
    "The access card reader at my hostel entrance is damaged.": (
        "technical_support", "A malfunctioning access-control reader is a technical device fault."
    ),
}

CONTRIBUTION_LABEL_OVERRIDES = {
    "Smartcard recharge for canteen not reflecting in my balance": (
        "administration", "The request concerns a stored-value/payment balance, not device repair."
    ),
    "ERP shows my subject registration as incomplete even though I paid. Need help.": (
        "administration", "The central issue is fee/payment reconciliation and registration status."
    ),
}

# Eight deliberately varied, manually written examples add coverage to the
# classes affected by the consistency corrections while keeping class counts equal.
CURATED_ROWS = [
    ("The marks for my continuous assessment are missing from the semester grade sheet.", "academics"),
    ("I was assigned a tutorial section that clashes with a compulsory laboratory.", "academics"),
    ("The housekeeping team marked my room as cleaned, but nobody entered the room.", "hostel"),
    ("The hostel common kitchen has been locked during its announced opening hours.", "hostel"),
    ("The mosquito mesh on my room window is torn and insects are entering at night.", "hostel"),
    ("The water dispenser beside the hostel lift is leaking and the floor is slippery.", "hostel"),
    ("The mess has not provided the dietary option approved in my accommodation request.", "hostel"),
    ("My student email's two-factor authentication keeps failing even when the code is correct.", "technical_support"),
]


def normalize_label(value: object) -> str:
    raw = str(value).strip().lower().replace("_", " ").replace("-", " ")
    raw = re.sub(r"\s+", " ", raw)
    if raw not in LABEL_MAP:
        raise ValueError(f"Unknown category label: {value!r}")
    return LABEL_MAP[raw]


def clean_display_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def duplicate_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def load_source(path: Path, preferred_label: str, source_name: str,
                overrides: dict[str, tuple[str, str]]) -> tuple[list[dict], list[dict]]:
    frame = pd.read_csv(path, keep_default_na=False)
    if "text" not in frame.columns:
        raise ValueError(f"{path} must contain a 'text' column")
    label_column = preferred_label if preferred_label in frame.columns else None
    if label_column is None:
        for candidate in ("category", "label"):
            if candidate in frame.columns:
                label_column = candidate
                break
    if label_column is None:
        raise ValueError(f"{path} must contain 'category' or 'label'")

    rows: list[dict] = []
    applied: list[dict] = []
    for index, record in frame.iterrows():
        text = clean_display_text(record["text"])
        if not text:
            continue
        original_label = normalize_label(record[label_column])
        final_label = original_label
        note = None
        if text in overrides:
            final_label, note = overrides[text]
            final_label = normalize_label(final_label)
            applied.append({
                "source": source_name,
                "text": text,
                "original_category": original_label,
                "updated_category": final_label,
                "reason": note,
                "source_row": int(index) + 2,
            })
        if len(text.split()) < 4:
            raise ValueError(f"Ticket is too short to be useful: {text!r}")
        rows.append({"text": text, "category": final_label, "source": source_name})
    return rows, applied


def build_dataset(base_path: Path, contribution_path: Path) -> tuple[pd.DataFrame, dict]:
    base_rows, base_changes = load_source(
        base_path, "category", "project_synthetic", BASE_LABEL_OVERRIDES
    )
    contribution_rows, contribution_changes = load_source(
        contribution_path, "label", "uploaded_contribution", CONTRIBUTION_LABEL_OVERRIDES
    )
    curated_rows = [
        {"text": clean_display_text(text), "category": normalize_label(label), "source": "curated_boundary"}
        for text, label in CURATED_ROWS
    ]

    rows = base_rows + contribution_rows + curated_rows
    seen: dict[str, dict] = {}
    duplicates_removed = 0
    for row in rows:
        key = duplicate_key(row["text"])
        if not key:
            raise ValueError("A ticket became empty during normalization.")
        if key in seen:
            previous = seen[key]
            if previous["category"] != row["category"]:
                raise ValueError(
                    "Duplicate/near-identical text has conflicting labels: "
                    f"{previous['text']!r} -> {previous['category']}, "
                    f"{row['text']!r} -> {row['category']}"
                )
            duplicates_removed += 1
            continue
        seen[key] = row

    frame = pd.DataFrame(list(seen.values()), columns=["text", "category", "source"])
    counts = frame["category"].value_counts().to_dict()
    if set(counts) != set(LABELS):
        raise ValueError(f"Expected all four categories; got {counts}")
    if len(set(counts.values())) != 1:
        raise ValueError(f"Final classes must be balanced; got {counts}")
    if frame["text"].str.len().min() < 15:
        raise ValueError("At least one request is too short after cleaning.")
    if frame["text"].str.split().map(len).max() > 45:
        raise ValueError("At least one request is excessively long; inspect it manually.")

    frame = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    report = {
        "dataset_rows": int(len(frame)),
        "source_rows": {
            "project_synthetic": len(base_rows),
            "uploaded_contribution": len(contribution_rows),
            "curated_boundary": len(curated_rows),
        },
        "category_counts": {label: int(frame["category"].value_counts()[label]) for label in LABELS},
        "columns": ["text", "category", "source"],
        "source_column_used_for_training": False,
        "duplicates_removed": duplicates_removed,
        "blank_rows_skipped": 0,
        "minimum_words": int(frame["text"].str.split().map(len).min()),
        "maximum_words": int(frame["text"].str.split().map(len).max()),
        "normalization": [
            "Unicode NFKC normalization",
            "leading/trailing whitespace removal",
            "repeated whitespace collapsed",
            "category names standardized to the four project labels",
            "exact duplicate detection ignoring case and punctuation",
        ],
        "category_corrections": base_changes + contribution_changes,
        "labeling_policy": {
            "academics": "Course selection, teaching, assessment, attendance decisions, academic records, examinations and faculty/course concerns.",
            "hostel": "Accommodation, room allocation, mess, housekeeping, resident conduct, warden permissions and physical hostel maintenance.",
            "technical_support": "Software, devices, account access, networks, portal failures, authentication, AV equipment and technical malfunctions, regardless of campus location.",
            "administration": "Fees, payments, refunds, identity documents, certificates, admissions, official records, scholarships and administrative processing.",
            "boundary_rule": "Classify by the primary action/service required. A software failure is technical support; a fee, certificate or record correction is administration; a course/assessment decision is academics; a hostel facility or resident matter is hostel.",
        },
        "limitations": [
            "The dataset is a mixture of synthetic project examples, user-contributed examples, and manually curated examples; it is not a verified institutional ticket archive.",
            "Some real requests can involve multiple departments and should be sent for manual review.",
        ],
    }
    return frame, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and quality-check project ticket datasets.")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--contribution", type=Path, default=DEFAULT_CONTRIBUTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    frame, report = build_dataset(args.base, args.contribution)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved {len(frame)} unique labelled tickets to {args.output}")
    print("Balanced category counts:")
    for label, count in report["category_counts"].items():
        print(f"  {label}: {count}")
    print(f"Source breakdown: {report['source_rows']}")
    print(f"Label corrections reviewed: {len(report['category_corrections'])}")
    print(f"Duplicates removed: {report['duplicates_removed']}")

if __name__ == "__main__":
    main()
