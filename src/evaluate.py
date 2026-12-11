"""Evaluate both saved models on the untouched holdout test set."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from src.preprocessing import clean_text
from src.train import LABELS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODEL_NAMES = ["naive_bayes", "logistic_regression"]


def main() -> None:
    test_path = RESULTS / "test_set.csv"
    if not test_path.exists():
        raise FileNotFoundError("Holdout test set missing. Run: python -m src.train")
    test = pd.read_csv(test_path)
    X_test = test["text"].fillna("").astype(str).map(clean_text)
    y_test = test["category"].astype(str)
    metrics = {}
    RESULTS.mkdir(parents=True, exist_ok=True)

    for name in MODEL_NAMES:
        path = MODELS / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model missing: {path}. Run: python -m src.train")
        model = joblib.load(path)
        predicted = model.predict(X_test)
        confidence = model.predict_proba(X_test).max(axis=1)
        matrix = confusion_matrix(y_test, predicted, labels=LABELS)
        accuracy = accuracy_score(y_test, predicted)
        macro_f1 = f1_score(y_test, predicted, average="macro", zero_division=0)
        metrics[name] = {
            "accuracy": float(accuracy), "macro_f1": float(macro_f1),
            "classification_report": classification_report(
                y_test, predicted, labels=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix": matrix.tolist(), "labels": LABELS,
        }

        report = pd.DataFrame({"text": test["text"], "actual_category": y_test,
                               "predicted_category": predicted, "confidence": confidence})
        errors = report[report.actual_category != report.predicted_category]
        errors.to_csv(RESULTS / f"incorrect_predictions_{name}.csv", index=False)

        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix, interpolation="nearest")
        ax.set_title(f"Confusion Matrix — {name.replace('_', ' ').title()}")
        fig.colorbar(image, ax=ax)
        ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=35, ha="right")
        ax.set_yticks(range(len(LABELS)), labels=LABELS)
        ax.set_xlabel("Predicted category")
        ax.set_ylabel("Actual category")
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                ax.text(c, r, str(matrix[r, c]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(RESULTS / f"confusion_matrix_{name}.png", dpi=160)
        plt.close(fig)

        print(f"\n{name.replace('_', ' ').title()}")
        print(f"Accuracy: {accuracy:.3f} | Macro F1: {macro_f1:.3f} | Errors: {len(errors)}")
        if len(errors):
            print("Up to three incorrect predictions (use these observed errors in your report):")
            for _, row in errors.head(3).iterrows():
                print(f"  Actual={row.actual_category} | Predicted={row.predicted_category} | Ticket={row.text}")

    (RESULTS / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nSaved metrics, confusion matrices, and error CSVs in results/.")

if __name__ == "__main__":
    main()
