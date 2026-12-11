"""Train two text classifiers using one fixed stratified holdout split.

When dataset/ticket_groups.csv is present, use a stratified group split so
synthetic variants from the same authored scenario cannot appear in both train
and test partitions. This is stricter than a random row split and reduces
paraphrase leakage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "support_tickets.csv"
GROUPS_PATH = ROOT / "dataset" / "ticket_groups.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
LABELS = ["academics", "hostel", "technical_support", "administration"]
RANDOM_STATE = 42
TEST_SIZE = 0.20


def build_models() -> dict[str, Pipeline]:
    vectorizer_args = dict(
        ngram_range=(1, 2), min_df=1, max_features=12000,
        strip_accents="unicode", sublinear_tf=True,
    )
    return {
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer_args)),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer_args)),
            ("classifier", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            )),
        ]),
    }


def fixed_split(data: pd.DataFrame):
    """Return train/test indices plus split metadata using a fixed seed."""
    if GROUPS_PATH.exists():
        group_table = pd.read_csv(GROUPS_PATH, keep_default_na=False)
        required = {"text", "group_id"}
        if not required.issubset(group_table.columns):
            raise ValueError("ticket_groups.csv must contain text and group_id columns.")
        if group_table["text"].duplicated().any():
            raise ValueError("ticket_groups.csv contains duplicate text rows; group mapping is ambiguous.")
        group_map = dict(zip(group_table["text"], group_table["group_id"]))
        groups = data["text"].map(group_map)
        if groups.isna().any():
            missing_count = int(groups.isna().sum())
            raise ValueError(f"{missing_count} dataset rows are missing from ticket_groups.csv.")

        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE
        )
        # The first fold is the fixed 20% holdout. Scenario groups are never
        # split across train and test.
        train_idx, test_idx = next(splitter.split(data["text"], data["category"], groups))
        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("Group leakage detected between train and test.")
        metadata = {
            "split_strategy": "StratifiedGroupKFold",
            "n_splits": 5,
            "selected_fold": 0,
            "group_aware": True,
            "group_count": int(groups.nunique()),
            "train_group_count": int(len(train_groups)),
            "test_group_count": int(len(test_groups)),
            "train_test_group_overlap": 0,
        }
        return train_idx, test_idx, metadata

    # Compatibility fallback for older copies of the repository. New expanded
    # datasets should use the group sidecar generated with the dataset.
    train_idx, test_idx = train_test_split(
        range(len(data)), test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=data["category"],
    )
    return train_idx, test_idx, {
        "split_strategy": "stratified_train_test_split",
        "group_aware": False,
        "group_count": None,
        "train_group_count": None,
        "test_group_count": None,
        "train_test_group_overlap": None,
    }


def dataset_sha256(path: Path = DATA_PATH) -> str:
    """Return a stable hash so the launcher can detect a changed dataset."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset missing. Run: python dataset/generate_dataset.py")
    data = pd.read_csv(DATA_PATH, keep_default_na=False)
    if not {"text", "category"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'text' and 'category' columns.")
    data = data.dropna(subset=["text", "category"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip().str.lower()
    unknown = sorted(set(data["category"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    if data["category"].nunique() != 4 or data["category"].value_counts().min() < 2:
        raise ValueError("All four categories need at least two examples each.")

    train_idx, test_idx, split_info = fixed_split(data)
    X_train = data.iloc[train_idx]["text"].map(clean_text)
    X_test = data.iloc[test_idx]["text"].map(clean_text)
    y_train = data.iloc[train_idx]["category"]
    y_test = data.iloc[test_idx]["category"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": data.iloc[test_idx]["text"].values,
                  "category": y_test.values}).to_csv(
        RESULTS_DIR / "test_set.csv", index=False, encoding="utf-8"
    )
    metadata = {
        "dataset_rows": int(len(data)), "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)), "test_size_actual": round(len(X_test) / len(data), 6),
        "random_state": RANDOM_STATE, "stratified": True, "labels": LABELS,
        **split_info,
        "train_category_counts": {k: int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_category_counts": {k: int(v) for k, v in y_test.value_counts().sort_index().items()},
    }
    (RESULTS_DIR / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    model_files = {}
    for name, model in build_models().items():
        # Each TF-IDF vectorizer is fitted on training text only.
        model.fit(X_train, y_train)
        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)
        model_files[name] = model_path.name
        print(f"Trained and saved {name}.")

    model_metadata = {
        "dataset_sha256": dataset_sha256(),
        "dataset_rows": int(len(data)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "split_strategy": metadata["split_strategy"],
        "models": model_files,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    print(f"Split complete: {len(X_train)} training / {len(X_test)} test examples.")
    print(f"Split strategy: {metadata['split_strategy']}")
    print("Next: python -m src.evaluate")


if __name__ == "__main__":
    main()
