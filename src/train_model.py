"""
Credit default risk model training and comparison.

Loads the synthetic loan dataset, builds a preprocessing pipeline
(StandardScaler for numeric features, OneHotEncoder for categorical
features), and trains/compares two classifiers: Logistic Regression
and Gradient Boosting.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "credit_score",
    "loan_amount",
    "interest_rate",
    "debt_to_income",
    "employment_years",
    "previous_defaults",
]
CATEGORICAL_FEATURES = ["loan_type", "risk_tier"]
TARGET = "default"


def load_data(path="data/loan_data.csv"):
    df = pd.read_csv(path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return X, y


def build_preprocessor():
    """ColumnTransformer that scales numeric features and one-hot encodes categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_logistic_regression_pipeline():
    """
    Logistic Regression baseline. class_weight='balanced' re-weights the loss
    so the majority (non-default) class doesn't dominate training, since only
    ~15% of loans default -- without it, the model could get ~85% accuracy by
    always predicting "no default" while missing nearly every real default.
    """
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def build_gradient_boosting_pipeline():
    """
    Gradient Boosting comparison model. Boosted trees can capture non-linear
    interactions between features (e.g. high DTI only being risky when credit
    score is also low) that a linear model like Logistic Regression cannot.
    """
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )


MODELS = {
    "Logistic Regression": build_logistic_regression_pipeline,
    "Gradient Boosting": build_gradient_boosting_pipeline,
}


def evaluate_model(name, build_pipeline, X_train, y_train, X_test, y_test):
    """Fit a model and compute the full evaluation metric set plus confusion matrix."""
    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)
    return metrics, cm


if __name__ == "__main__":
    X, y = load_data()

    # Stratified split preserves the ~15% default rate in both train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Train size: {len(X_train):,}  Test size: {len(X_test):,}")
    print(f"Train default rate: {y_train.mean():.2%}  Test default rate: {y_test.mean():.2%}\n")

    results = []
    confusion_matrices = {}
    for name, build_pipeline in MODELS.items():
        metrics, cm = evaluate_model(name, build_pipeline, X_train, y_train, X_test, y_test)
        results.append(metrics)
        confusion_matrices[name] = cm

        print(f"=== {name} ===")
        print(f"Confusion matrix (rows=actual, cols=predicted [No Default, Default]):\n{cm}\n")

    results_df = pd.DataFrame(results).set_index("model")
    print("Model comparison:")
    print(results_df.round(4).to_string())

    results_df.round(4).to_csv("results/model_comparison.csv")

    with open("results/confusion_matrices.txt", "w") as f:
        for name, cm in confusion_matrices.items():
            f.write(f"{name}\n")
            f.write("rows=actual, cols=predicted [No Default, Default]\n")
            f.write(f"{cm}\n\n")

    print("\nSaved results/model_comparison.csv and results/confusion_matrices.txt")
