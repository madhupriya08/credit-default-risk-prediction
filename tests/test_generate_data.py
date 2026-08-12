import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_data import LOAN_TYPES, RISK_TIERS, generate_dataset

EXPECTED_COLUMNS = [
    "loan_id",
    "loan_type",
    "risk_tier",
    "credit_score",
    "loan_amount",
    "interest_rate",
    "debt_to_income",
    "employment_years",
    "previous_defaults",
    "default",
]


@pytest.fixture(scope="module")
def dataset():
    # Smaller than production (50,000) so the test suite stays fast, but large
    # enough for the default-rate and per-tier assertions to be statistically stable.
    return generate_dataset(n_samples=20_000, random_state=1)


def test_schema_and_row_count(dataset):
    assert list(dataset.columns) == EXPECTED_COLUMNS
    assert len(dataset) == 20_000
    assert dataset["loan_id"].is_unique


def test_categorical_values_are_valid(dataset):
    assert set(dataset["loan_type"].unique()) <= set(LOAN_TYPES)
    assert set(dataset["risk_tier"].unique()) <= set(RISK_TIERS)


def test_credit_score_within_valid_range(dataset):
    assert dataset["credit_score"].between(300, 850).all()


def test_default_is_binary(dataset):
    assert set(dataset["default"].unique()) <= {0, 1}


def test_overall_default_rate_is_realistic(dataset):
    # The generator is calibrated for ~15%; allow tolerance for sampling noise.
    default_rate = dataset["default"].mean()
    assert 0.10 <= default_rate <= 0.20


def test_default_rate_increases_with_risk_tier(dataset):
    # Higher risk tier must mean higher observed default rate -- this is the
    # core signal the models depend on to learn anything useful.
    rate_by_tier = dataset.groupby("risk_tier")["default"].mean()
    assert rate_by_tier["Low"] < rate_by_tier["Medium"] < rate_by_tier["High"]


def test_generation_is_deterministic_given_seed(dataset):
    repeat = generate_dataset(n_samples=20_000, random_state=1)
    assert dataset.equals(repeat)
