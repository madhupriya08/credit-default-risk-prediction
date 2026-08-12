import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_data import generate_dataset
from train_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_gradient_boosting_pipeline,
    build_logistic_regression_pipeline,
    build_preprocessor,
    evaluate_model,
)


@pytest.fixture(scope="module")
def small_split():
    df = generate_dataset(n_samples=2_000, random_state=2)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["default"]
    split_at = 1_500
    return X.iloc[:split_at], X.iloc[split_at:], y.iloc[:split_at], y.iloc[split_at:]


def test_preprocessor_has_expected_transformers():
    preprocessor = build_preprocessor()
    names = [name for name, _, _ in preprocessor.transformers]
    assert names == ["num", "cat"]


def test_preprocessor_output_is_numeric_and_one_hot(small_split):
    X_train, _, _, _ = small_split
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)
    # numeric columns + one-hot expansion of loan_type (5) and risk_tier (3)
    expected_width = len(NUMERIC_FEATURES) + 5 + 3
    assert transformed.shape == (len(X_train), expected_width)
    assert np.issubdtype(np.asarray(transformed).dtype, np.floating)


@pytest.mark.parametrize(
    "build_pipeline", [build_logistic_regression_pipeline, build_gradient_boosting_pipeline]
)
def test_evaluate_model_returns_expected_metrics_and_confusion_matrix(small_split, build_pipeline):
    X_train, X_test, y_train, y_test = small_split
    metrics, cm = evaluate_model("model", build_pipeline, X_train, y_train, X_test, y_test)

    expected_keys = {"model", "accuracy", "precision", "recall", "f1_score", "roc_auc"}
    assert set(metrics.keys()) == expected_keys
    for key in expected_keys - {"model"}:
        assert 0.0 <= metrics[key] <= 1.0

    assert cm.shape == (2, 2)
    assert cm.sum() == len(y_test)
