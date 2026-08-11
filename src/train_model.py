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


if __name__ == "__main__":
    X, y = load_data()

    # Stratified split preserves the ~15% default rate in both train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Train size: {len(X_train):,}  Test size: {len(X_test):,}")
    print(f"Train default rate: {y_train.mean():.2%}  Test default rate: {y_test.mean():.2%}")

    for name, build_pipeline in MODELS.items():
        model = build_pipeline()
        model.fit(X_train, y_train)
        print(f"{name} test accuracy: {model.score(X_test, y_test):.4f}")
