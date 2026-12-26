from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from starter.ml.data import process_data

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
ARTIFACTS = ("model", "encoder", "lb")


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=1
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def compute_slice_metrics(data, model, encoder, lb,
                          categorical_features=CAT_FEATURES, label="salary"):
    """ Compute model performance for every value of each categorical feature.

    Inputs
    ------
    data : pd.DataFrame
        Cleaned data, including the label column.
    model : RandomForestClassifier
        Trained machine learning model.
    encoder : OneHotEncoder
        Fitted encoder.
    lb : LabelBinarizer
        Fitted label binarizer.
    categorical_features : list[str]
        Features to slice on.
    label : str
        Name of the label column.
    Returns
    -------
    results : list[dict]
        One entry per (feature, value) with the sample count and metrics.
    """
    X, y, _, _ = process_data(
        data, categorical_features=CAT_FEATURES, label=label,
        training=False, encoder=encoder, lb=lb
    )
    preds = inference(model, X)

    results = []
    for feature in categorical_features:
        for value in sorted(data[feature].unique()):
            mask = (data[feature] == value).to_numpy()
            precision, recall, fbeta = compute_model_metrics(
                y[mask], preds[mask]
            )
            results.append({
                "feature": feature,
                "value": value,
                "count": int(mask.sum()),
                "precision": float(precision),
                "recall": float(recall),
                "fbeta": float(fbeta),
            })
    return results


def save_artifacts(model, encoder, lb, model_dir=MODEL_DIR):
    """ Save the model and fitted preprocessors to `model_dir`. """
    for name, artifact in zip(ARTIFACTS, (model, encoder, lb)):
        joblib.dump(artifact, Path(model_dir) / f"{name}.joblib", compress=3)


def load_artifacts(model_dir=MODEL_DIR):
    """ Load and return (model, encoder, lb) from `model_dir`. """
    return tuple(
        joblib.load(Path(model_dir) / f"{name}.joblib") for name in ARTIFACTS
    )
