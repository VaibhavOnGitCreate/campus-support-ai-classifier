"""Flask web application and JSON API for ticket classification."""
from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_ticket  # noqa: E402

MODEL_OPTIONS = {
    "logistic_regression": "Logistic Regression (Alternative)",
    "naive_bayes": "Multinomial Naive Bayes (Baseline)",
}
MODEL_PATHS = {
    name: ROOT / "models" / f"{name}.joblib"
    for name in MODEL_OPTIONS
}


def create_app() -> Flask:
    flask_app = Flask(__name__, template_folder="templates", static_folder="static")

    @flask_app.get("/")
    def index():
        return render_template(
            "index.html",
            model_options=MODEL_OPTIONS,
            selected_model="logistic_regression",
            ticket_text="",
            result=None,
            error=None,
        )

    @flask_app.post("/predict")
    def predict_form():
        ticket_text = request.form.get("ticket_text", "")
        model_name = request.form.get("model_name", "logistic_regression")
        if model_name not in MODEL_OPTIONS:
            model_name = "logistic_regression"

        try:
            result = predict_ticket(ticket_text, model_path=MODEL_PATHS[model_name])
            probability_rows = sorted(
                result["category_probabilities"].items(),
                key=lambda item: item[1],
                reverse=True,
            )
            return render_template(
                "index.html",
                model_options=MODEL_OPTIONS,
                selected_model=model_name,
                ticket_text=ticket_text,
                result=result,
                probability_rows=probability_rows,
                error=None,
            )
        except (ValueError, FileNotFoundError) as exc:
            return render_template(
                "index.html",
                model_options=MODEL_OPTIONS,
                selected_model=model_name,
                ticket_text=ticket_text,
                result=None,
                error=str(exc),
            ), 400

    @flask_app.post("/api/predict")
    def predict_api():
        payload = request.get_json(silent=True) or {}
        ticket_text = payload.get("text", "")
        model_name = payload.get("model", "logistic_regression")
        if model_name not in MODEL_OPTIONS:
            return jsonify({"error": "Unknown model. Choose logistic_regression or naive_bayes."}), 400
        try:
            result = predict_ticket(ticket_text, model_path=MODEL_PATHS[model_name])
            return jsonify(result)
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @flask_app.get("/health")
    def health():
        status = {name: path.is_file() for name, path in MODEL_PATHS.items()}
        return jsonify({"status": "ok" if all(status.values()) else "models_missing", "models": status})

    return flask_app


if __name__ == "__main__":
    # Convenience route for direct Flask-only launch after model training.
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
