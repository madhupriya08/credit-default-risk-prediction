"""
Deeper analysis of the trained credit default models: which features drive
risk the most, and how the precision/recall trade-off shifts as the
classification threshold moves away from the default 0.5 cutoff.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from train_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    build_gradient_boosting_pipeline,
    build_logistic_regression_pipeline,
    load_data,
)

# Candidate decision thresholds to sweep, replacing the default 0.5 cutoff.
THRESHOLDS = np.round(np.arange(0.1, 0.95, 0.05), 2)


def get_feature_names(preprocessor):
    """Feature names after the ColumnTransformer: numeric passthrough + one-hot columns."""
    cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    return NUMERIC_FEATURES + list(cat_names)


def feature_importance_table(name, pipeline):
    """
    Extract a feature -> importance mapping from a fitted pipeline.
    Gradient Boosting exposes feature_importances_ (impurity-based); Logistic
    Regression has no direct equivalent, so we use the absolute value of its
    coefficients on the standardized/encoded features as a comparable proxy
    for how strongly each feature pushes the prediction toward "default".
    """
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_feature_names(preprocessor)

    if hasattr(clf, "feature_importances_"):
        importance = clf.feature_importances_
    else:
        importance = np.abs(clf.coef_[0])

    return (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
        .assign(model=name)
    )


def threshold_sweep(name, pipeline, X_test, y_test):
    """
    Precision/recall/F1 at each candidate threshold. The default .predict()
    cutoff is 0.5, but a lender may prefer a lower threshold to catch more
    defaulters (higher recall) at the cost of more false positives, or a
    higher threshold to only flag the loans it's most confident about.
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    rows = []
    for threshold in THRESHOLDS:
        y_pred = (y_proba >= threshold).astype(int)
        rows.append(
            {
                "model": name,
                "threshold": threshold,
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1_score": f1_score(y_test, y_pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    log_reg = build_logistic_regression_pipeline()
    log_reg.fit(X_train, y_train)

    gbm = build_gradient_boosting_pipeline()
    gbm.fit(X_train, y_train)

    importance_tables = [
        feature_importance_table("Logistic Regression", log_reg),
        feature_importance_table("Gradient Boosting", gbm),
    ]
    importance_df = pd.concat(importance_tables, ignore_index=True)

    print("Top 5 features by importance, per model:")
    for name in ["Logistic Regression", "Gradient Boosting"]:
        print(f"\n{name}:")
        print(
            importance_df[importance_df["model"] == name]
            .head(5)[["feature", "importance"]]
            .round(4)
            .to_string(index=False)
        )

    importance_df.round(4).to_csv("results/feature_importance.csv", index=False)
    print("\nSaved results/feature_importance.csv")

    threshold_tables = [
        threshold_sweep("Logistic Regression", log_reg, X_test, y_test),
        threshold_sweep("Gradient Boosting", gbm, X_test, y_test),
    ]
    threshold_df = pd.concat(threshold_tables, ignore_index=True)

    print("\nBest F1-score threshold per model:")
    best_rows = threshold_df.loc[threshold_df.groupby("model")["f1_score"].idxmax()]
    print(best_rows.round(4).to_string(index=False))

    threshold_df.round(4).to_csv("results/threshold_analysis.csv", index=False)
    print("\nSaved results/threshold_analysis.csv")
