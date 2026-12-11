"""Regression tests for the expanded dataset and its held-out review sets."""
from __future__ import annotations

import re
import unicodedata
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
LABELS = {"academics", "hostel", "technical_support", "administration"}
EXPANSION_SOURCE = "synthetic_expansion_v1"


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


class DatasetQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DATA / "support_tickets.csv", keep_default_na=False)
        cls.original = pd.read_csv(DATA / "original_student_support_tickets.csv", keep_default_na=False)
        cls.groups = pd.read_csv(DATA / "ticket_groups.csv", keep_default_na=False)
        cls.ambiguous = pd.read_csv(DATA / "ambiguous_test_cases.csv", keep_default_na=False)
        cls.irrelevant = pd.read_csv(DATA / "irrelevant_test_cases.csv", keep_default_na=False)

    def test_all_four_categories_have_1112_examples(self):
        counts = self.data["category"].value_counts().to_dict()
        self.assertEqual(set(counts), LABELS)
        self.assertEqual(set(counts.values()), {1112})

    def test_exactly_1000_new_examples_per_category(self):
        new = self.data[self.data["source"] == EXPANSION_SOURCE]
        counts = new["category"].value_counts().to_dict()
        self.assertEqual(set(counts), LABELS)
        self.assertEqual(set(counts.values()), {1000})

    def test_original_448_rows_are_preserved_as_a_prefix(self):
        self.assertEqual(len(self.original), 448)
        pd.testing.assert_frame_equal(
            self.data.iloc[:len(self.original)].reset_index(drop=True),
            self.original.reset_index(drop=True),
            check_dtype=False,
        )

    def test_ticket_text_is_nonempty_and_unique(self):
        self.assertTrue(self.data["text"].astype(str).str.strip().ne("").all())
        normalized = self.data["text"].map(canonical)
        self.assertEqual(normalized.nunique(), len(self.data))

    def test_only_expected_labels_are_present(self):
        self.assertEqual(set(self.data["category"].unique()), LABELS)

    def test_group_sidecar_covers_every_ticket(self):
        self.assertEqual(len(self.groups), len(self.data))
        self.assertEqual(set(self.groups["text"]), set(self.data["text"]))
        self.assertTrue(self.groups["group_id"].astype(str).str.strip().ne("").all())

    def test_manual_review_sets_are_separate_and_complete(self):
        self.assertEqual(len(self.ambiguous), 100)
        self.assertEqual(len(self.irrelevant), 100)
        self.assertTrue(self.ambiguous["expected_status"].eq("manual_review").all())
        self.assertTrue(self.irrelevant["expected_status"].eq("manual_review").all())
        training_texts = set(self.data["text"])
        self.assertFalse(set(self.ambiguous["text"]).intersection(training_texts))
        self.assertFalse(set(self.irrelevant["text"]).intersection(training_texts))


if __name__ == "__main__":
    unittest.main()
