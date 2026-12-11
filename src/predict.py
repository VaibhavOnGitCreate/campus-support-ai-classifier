"""Load a trained model and classify one student-support ticket."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "logistic_regression.joblib"
CONFIDENCE_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.12

DOMAIN_TERMS = {
    "academics": {
        "academic", "academics", "assignment", "attendance", "class", "course",
        "credit", "elective", "exam", "examination", "faculty", "grade", "lecture",
        "marks", "practical", "professor", "result", "semester", "subject",
        "syllabus", "timetable", "university", "student",
    },
    "hostel": {
        "block", "cleaning", "cooler", "fan", "floor", "hostel", "housekeeping",
        "laundry", "mess", "room", "warden", "washroom", "water", "wing",
    },
    "technical_support": {
        "app", "application", "browser", "computer", "dashboard", "email", "error",
        "internet", "login", "laptop", "network", "password", "portal", "printer",
        "server", "software", "support", "website", "vpn", "authentication",
    },
    "administration": {
        "administration", "admission", "address", "certificate", "document", "enrollment",
        "fee", "identity", "id", "migration", "office", "payment", "receipt", "refund",
        "record", "scholarship", "transcript", "verification", "name",
    },
}


def _has_domain_signal(text: str) -> bool:
    tokens = set(clean_text(text).split())
    return any(tokens.intersection(terms) for terms in DOMAIN_TERMS.values())


def _has_cross_department_cues(text: str) -> bool:
    """Flag common cases where a service location and service type overlap."""
    cleaned = clean_text(text)
    tokens = set(cleaned.split())
    patterns = [
        # Hostel context combined with a card, online allocation, or network fault.
        ({"hostel", "room", "block"}, {"card", "reader", "wifi", "wi", "fi", "network", "portal", "allocation", "online"}),
        # Academic administration versus a portal/device problem.
        ({"exam", "examination", "attendance", "timetable", "elective", "class", "section", "revaluation", "result"}, {"portal", "page", "scanner", "biometric", "login", "system", "error", "erp", "loading"}),
        # Accounts/records action versus a payment or university-system fault.
        ({"fee", "payment", "receipt", "scholarship", "certificate", "registration"}, {"portal", "app", "website", "upload", "error", "reader", "cannot", "system", "erp", "course"}),
        # Identity/administrative issuance mixed with a device or access fault.
        ({"id", "card", "identity"}, {"reader", "gate", "printer", "scanner", "error", "device"}),
        # Course registration combined with a fee or accounts issue.
        ({"registration", "course"}, {"fee", "payment", "accounts", "receipt", "ledger"}),
        # Classroom delivery issue versus equipment or software support.
        ({"class", "lecture", "assessment", "practical"}, {"projector", "microphone", "computer", "browser", "software", "device"}),
    ]
    return any(tokens.intersection(left) and tokens.intersection(right) for left, right in patterns)


def review_decision(text: str, probabilities: Any) -> tuple[bool, str]:
    """Apply the documented confidence, margin, length, and relevance rules."""
    cleaned = clean_text(text)
    token_count = len(cleaned.split())
    scores = sorted((float(score) for score in probabilities), reverse=True)
    top_score = scores[0] if scores else 0.0
    margin = top_score - scores[1] if len(scores) > 1 else top_score

    if token_count < 4:
        return True, "The request is too short to classify reliably."
    if not _has_domain_signal(cleaned):
        return True, "The request does not appear related to student support."
    if _has_cross_department_cues(cleaned):
        return True, "The request contains overlapping department and service cues; manual routing is recommended."
    if top_score < CONFIDENCE_THRESHOLD:
        return True, f"Top confidence is below the {CONFIDENCE_THRESHOLD:.2f} threshold."
    if margin < MARGIN_THRESHOLD:
        return True, f"The two leading categories are too close (margin < {MARGIN_THRESHOLD:.2f})."
    return False, "The prediction passed the confidence and relevance checks."


@lru_cache(maxsize=8)
def _load_model(model_path: str):
    """Load each model once per server process."""
    return joblib.load(model_path)


def predict_ticket(text: str, model_path: Path | str = DEFAULT_MODEL) -> dict[str, Any]:
    """Return the predicted class, probabilities, and manual-review decision."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a non-empty support request.")
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run: python -m src.train")

    model = _load_model(str(model_path.resolve()))
    cleaned = clean_text(text)
    predicted = str(model.predict([cleaned])[0])
    probabilities = model.predict_proba([cleaned])[0]
    confidence = float(probabilities.max())
    per_class = {str(label): float(prob) for label, prob in zip(model.classes_, probabilities)}
    needs_review, reason = review_decision(text, probabilities)
    return {
        "ticket": text,
        "predicted_category": predicted,
        "confidence": confidence,
        "status": "manual_review_required" if needs_review else "automatically_classified",
        "manual_review": needs_review,
        "review_reason": reason,
        "category_probabilities": per_class,
    }

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Classify a student support ticket.")
    parser.add_argument("text", help="Ticket text to classify")
    args = parser.parse_args()
    print(json.dumps(predict_ticket(args.text), indent=2))
