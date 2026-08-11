"""
Synthetic consumer lending dataset generator.

Produces a realistic loan portfolio where the probability of default is
driven by credit score, debt-to-income ratio, prior defaults, and risk
tier -- rather than being random noise. This mirrors how a real credit
risk dataset behaves and gives the downstream models real signal to learn.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42

LOAN_TYPES = ["Personal", "Auto", "Mortgage", "Credit Card", "Student"]
LOAN_TYPE_PROBS = [0.25, 0.22, 0.18, 0.20, 0.15]
# Median loan amount per loan type, used as the center of a lognormal draw.
LOAN_TYPE_BASE_AMOUNT = {
    "Personal": 12_000,
    "Auto": 26_000,
    "Mortgage": 240_000,
    "Credit Card": 8_000,
    "Student": 32_000,
}

RISK_TIERS = ["Low", "Medium", "High"]
RISK_TIER_PROBS = [0.45, 0.35, 0.20]
# Index used to scale risk-dependent distributions: Low=0, Medium=1, High=2.
RISK_TIER_INDEX = {"Low": 0, "Medium": 1, "High": 2}


def _sample_risk_dependent(rng, risk_idx, means, stds, low, high):
    """Draw a normal variable whose mean/std depend on risk tier, then clip."""
    mean = np.select(
        [risk_idx == 0, risk_idx == 1, risk_idx == 2], means
    )
    std = np.select(
        [risk_idx == 0, risk_idx == 1, risk_idx == 2], stds
    )
    values = rng.normal(mean, std)
    return np.clip(values, low, high)


def _calibrate_intercept(raw_score, target_rate, rng, tol=0.0015, max_iter=60):
    """
    Binary-search an intercept so that mean(sigmoid(raw_score - intercept))
    lands on target_rate. Keeps the overall default rate realistic (12-18%)
    regardless of how the other coefficients are tuned.
    """
    lo, hi = -10.0, 10.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        rate = 1 / (1 + np.exp(-(raw_score - mid)))
        rate = rate.mean()
        if abs(rate - target_rate) < tol:
            return mid
        if rate > target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_dataset(n_samples=50_000, target_default_rate=0.15, random_state=RANDOM_STATE):
    """Generate a synthetic consumer lending dataset as a pandas DataFrame."""
    rng = np.random.default_rng(random_state)
    n = n_samples

    risk_tier = rng.choice(RISK_TIERS, size=n, p=RISK_TIER_PROBS)
    risk_idx = np.vectorize(RISK_TIER_INDEX.get)(risk_tier)

    # Credit score worsens as risk tier increases.
    credit_score = _sample_risk_dependent(
        rng, risk_idx, means=[725, 655, 575], stds=[40, 45, 55], low=300, high=850
    ).round().astype(int)

    # Debt-to-income ratio rises with risk tier.
    debt_to_income = _sample_risk_dependent(
        rng, risk_idx, means=[0.24, 0.35, 0.48], stds=[0.08, 0.08, 0.09], low=0.02, high=0.65
    ).round(3)

    # Years in current employment: most borrowers cluster low, long tail of veterans.
    employment_years = np.clip(rng.gamma(shape=2.2, scale=3.0, size=n), 0, 40).round(1)

    # Prior defaults: Poisson-distributed, rate increases with risk tier.
    prev_default_lambda = np.select(
        [risk_idx == 0, risk_idx == 1, risk_idx == 2], [0.08, 0.35, 0.9]
    )
    previous_defaults = np.clip(rng.poisson(prev_default_lambda), 0, 5)

    loan_type = rng.choice(LOAN_TYPES, size=n, p=LOAN_TYPE_PROBS)
    base_amount = np.vectorize(LOAN_TYPE_BASE_AMOUNT.get)(loan_type)
    loan_amount = rng.lognormal(mean=np.log(base_amount), sigma=0.4)
    loan_amount = np.round(loan_amount, 2)

    # Interest rate: higher for lower credit scores and riskier tiers, plus noise.
    interest_rate = (
        3.5
        + (850 - credit_score) / 850 * 14
        + risk_idx * 1.2
        + rng.normal(0, 0.6, n)
    )
    interest_rate = np.clip(interest_rate, 3.0, 29.99).round(2)

    # Default probability: a logistic function of the risk-driving features.
    # Higher weight = stronger influence on default likelihood.
    raw_score = (
        2.6 * ((700 - credit_score) / 100)      # lower score -> higher risk
        + 3.0 * debt_to_income                  # higher DTI -> higher risk
        + 0.55 * previous_defaults               # prior defaults -> higher risk
        + 0.8 * risk_idx                         # riskier tier -> higher risk
        - 0.35 * (employment_years / 10)         # tenure -> lower risk
        + 0.10 * ((interest_rate - 10) / 5)      # rate priced risk, minor effect
    )
    intercept = _calibrate_intercept(raw_score, target_default_rate, rng)
    default_probability = 1 / (1 + np.exp(-(raw_score - intercept)))
    default = rng.binomial(1, default_probability)

    loan_id = [f"L{100000 + i}" for i in range(n)]

    df = pd.DataFrame(
        {
            "loan_id": loan_id,
            "loan_type": loan_type,
            "risk_tier": risk_tier,
            "credit_score": credit_score,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "debt_to_income": debt_to_income,
            "employment_years": employment_years,
            "previous_defaults": previous_defaults,
            "default": default,
        }
    )
    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv("data/loan_data.csv", index=False)

    default_rate = dataset["default"].mean()
    print(f"Generated {len(dataset):,} records -> data/loan_data.csv")
    print(f"Overall default rate: {default_rate:.2%}")
    print(dataset.groupby("risk_tier")["default"].mean().sort_values())
