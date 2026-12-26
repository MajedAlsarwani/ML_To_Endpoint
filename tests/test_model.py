import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import process_data
from starter.ml.model import (
    CAT_FEATURES,
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    load_artifacts,
    save_artifacts,
    train_model,
)


@pytest.fixture(scope="module")
def data():
    return pd.read_csv("data/census.csv").head(500)


@pytest.fixture(scope="module")
def trained(data):
    X, y, encoder, lb = process_data(
        data, categorical_features=CAT_FEATURES, label="salary"
    )
    return train_model(X, y), encoder, lb, X


def test_train_model(trained):
    assert isinstance(trained[0], RandomForestClassifier)


def test_inference(trained):
    model, _, _, X = trained
    preds = inference(model, X)
    assert preds.shape == (len(X),)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics():
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])
    assert compute_model_metrics(y, preds) == (0.5, 0.5, 0.5)


def test_compute_slice_metrics(data, trained):
    model, encoder, lb, _ = trained
    results = compute_slice_metrics(
        data, model, encoder, lb, categorical_features=["sex"]
    )
    assert [r["value"] for r in results] == ["Female", "Male"]
    assert sum(r["count"] for r in results) == len(data)


def test_save_and_load_artifacts(tmp_path, trained):
    model, encoder, lb, X = trained
    save_artifacts(model, encoder, lb, tmp_path)
    loaded = load_artifacts(tmp_path)[0]
    np.testing.assert_array_equal(inference(loaded, X), inference(model, X))
