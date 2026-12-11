"""Unit tests for text normalization and manual-review rules."""
import unittest
from src.predict import review_decision
from src.preprocessing import clean_text

class PreprocessingTests(unittest.TestCase):
    def test_html_and_spaces_are_cleaned(self):
        self.assertEqual(clean_text(" <b>HOSTEL</b>   room! "), "hostel room")
    def test_url_is_replaced(self):
        self.assertIn("urltoken", clean_text("Portal error at https://example.com/help"))

class ManualReviewTests(unittest.TestCase):
    def test_short_input_is_reviewed(self):
        review, reason = review_decision("hostel issue", [0.9, 0.04, 0.03, 0.03])
        self.assertTrue(review)
        self.assertIn("short", reason.lower())
    def test_irrelevant_input_is_reviewed(self):
        review, reason = review_decision("Who won the cricket match yesterday?", [0.85, 0.05, 0.05, 0.05])
        self.assertTrue(review)
        self.assertIn("related", reason.lower())
    def test_low_confidence_is_reviewed(self):
        review, reason = review_decision("My hostel room water supply has stopped", [0.40, 0.30, 0.20, 0.10])
        self.assertTrue(review)
        self.assertIn("threshold", reason.lower())
    def test_clear_domain_request_passes_review_gate(self):
        review, _ = review_decision("The hostel room water supply has stopped today", [0.92, 0.03, 0.03, 0.02])
        self.assertFalse(review)

    def test_cross_department_overlap_is_sent_for_review(self):
        review, reason = review_decision(
            "I need to change my hostel room because the Wi-Fi and room condition are both poor",
            [0.80, 0.10, 0.06, 0.04],
        )
        self.assertTrue(review)
        self.assertIn("overlapping", reason.lower())

if __name__ == "__main__":
    unittest.main()
