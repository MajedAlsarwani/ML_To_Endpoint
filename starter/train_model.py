# Script to train machine learning model.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    CAT_FEATURES,
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    save_artifacts,
    train_model,
)

ROOT = Path(__file__).resolve().parents[1]


def main():
    """ Train, evaluate and save the model. """
    data = pd.read_csv(ROOT / "data" / "census.csv")
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["salary"]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label="salary",
        training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label="salary",
        training=False, encoder=encoder, lb=lb
    )

    model = train_model(X_train, y_train)
    save_artifacts(model, encoder, lb)

    precision, recall, fbeta = compute_model_metrics(
        y_test, inference(model, X_test)
    )
    print(f"precision={precision:.4f} recall={recall:.4f} f1={fbeta:.4f}")

    lines = [
        f"{r['feature']}={r['value']} | n={r['count']} | "
        f"precision={r['precision']:.4f} recall={r['recall']:.4f} "
        f"f1={r['fbeta']:.4f}"
        for r in compute_slice_metrics(test, model, encoder, lb)
    ]
    (ROOT / "slice_output.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
