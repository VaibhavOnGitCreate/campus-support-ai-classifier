"""One-command launcher: check models, train if needed, evaluate, start Flask."""
from __future__ import annotations

# Limit numerical-library threads before importing scikit-learn / NumPy.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "support_tickets.csv"
MODEL_DIR = ROOT / "models"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
MODEL_FILES = [
    MODEL_DIR / "naive_bayes.joblib",
    MODEL_DIR / "logistic_regression.joblib",
]


def models_are_ready() -> bool:
    """Check that both models exist, load correctly, and match the current CSV."""
    if not DATASET_PATH.exists() or not MODEL_METADATA_PATH.exists():
        return False
    if not all(path.is_file() for path in MODEL_FILES):
        return False

    try:
        import joblib
        from src.train import dataset_sha256

        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        if metadata.get("dataset_sha256") != dataset_sha256(DATASET_PATH):
            print("The dataset has changed since training; models need refreshing.")
            return False

        for model_path in MODEL_FILES:
            model = joblib.load(model_path)
            if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
                return False
        return True
    except Exception as exc:
        print(f"Could not reuse existing models ({exc}). Retraining is required.")
        return False


def prepare_models() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Training dataset not found. Expected: dataset/support_tickets.csv"
        )

    if models_are_ready():
        print("Found both trained models. Skipping training.")
    else:
        print("Trained models missing, invalid, or out of date. Training both models...")
        from src.train import main as train_models
        train_models()

        print("Evaluating the trained models on the fixed holdout set...")
        from src.evaluate import main as evaluate_models
        from src.evaluate_manual_review import main as evaluate_review
        evaluate_models()
        evaluate_review()

    results_path = ROOT / "results" / "evaluation_results.json"
    if not results_path.exists():
        print("Evaluation report not found. Creating it now...")
        from src.evaluate import main as evaluate_models
        evaluate_models()

    review_results_path = ROOT / "results" / "manual_review_evaluation.json"
    if not review_results_path.exists():
        print("Manual-review evaluation not found. Creating it now...")
        from src.evaluate_manual_review import main as evaluate_review
        evaluate_review()


def main() -> None:
    prepare_models()

    try:
        from app.app import create_app
    except ModuleNotFoundError as exc:
        if exc.name == "flask":
            raise SystemExit(
                "Flask is not installed. Activate your project environment and run: "
                "python -m pip install -r requirements.txt"
            ) from exc
        raise

    flask_app = create_app()
    host = "127.0.0.1"
    port = 5000
    print("\nStudent Support Ticket Classifier is ready.")
    print(f"Open http://{host}:{port} in your browser.")
    print("Press CTRL+C to stop the server.\n")
    # Disable the reloader so model checks/training are never started twice.
    flask_app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
