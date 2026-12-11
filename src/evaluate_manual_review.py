"""Evaluate manual-review routing on separate ambiguous and irrelevant cases."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.predict import predict_ticket

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RESULTS = ROOT / "results"
MODEL_NAMES = ["naive_bayes", "logistic_regression"]
TEST_FILES = ["ambiguous_test_cases.csv", "irrelevant_test_cases.csv"]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict] = {}
    misses: list[dict[str, str]] = []

    for model_name in MODEL_NAMES:
        model_path = ROOT / "models" / f"{model_name}.joblib"
        metrics[model_name] = {}
        for filename in TEST_FILES:
            frame = pd.read_csv(DATA / filename, keep_default_na=False)
            reviewed = 0
            for row in frame.itertuples(index=False):
                result = predict_ticket(row.text, model_path=model_path)
                reviewed += int(result["manual_review"])
                if not result["manual_review"]:
                    misses.append({
                        "model": model_name,
                        "test_file": filename,
                        "text": row.text,
                        "predicted_category": result["predicted_category"],
                        "confidence": str(round(result["confidence"], 6)),
                        "review_reason": result["review_reason"],
                    })
            metrics[model_name][filename] = {
                "total_cases": int(len(frame)),
                "manual_review_cases": int(reviewed),
                "automatically_classified_cases": int(len(frame) - reviewed),
                "manual_review_rate": round(reviewed / len(frame), 6) if len(frame) else 0.0,
            }

    (RESULTS / "manual_review_evaluation.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(misses, columns=[
        "model", "test_file", "text", "predicted_category", "confidence", "review_reason"
    ]).to_csv(RESULTS / "manual_review_misses.csv", index=False, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Manual-review misses saved: {len(misses)}")


if __name__ == "__main__":
    main()
