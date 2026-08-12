# Credit Default Risk Prediction

A machine learning project that predicts whether a consumer loan will default,
using a synthetic but realistically-structured lending dataset. Built to
demonstrate an end-to-end classification workflow: data generation,
preprocessing, model comparison, and evaluation on an imbalanced target.

## What this project does

1. **Generates a synthetic loan portfolio** (`src/generate_data.py`) of 50,000
   consumer loans across five loan types (Personal, Auto, Mortgage, Credit
   Card, Student). Default is not random — it's driven by a logistic
   combination of credit score, debt-to-income ratio, prior defaults,
   employment tenure, and risk tier, calibrated so the dataset's overall
   default rate lands at **14.84%**, matching real-world consumer lending
   portfolios (typically 5-20% depending on loan type and vintage).
2. **Builds a preprocessing + modeling pipeline** (`src/train_model.py`) using
   scikit-learn's `ColumnTransformer`: numeric features are standardized
   (`StandardScaler`), categorical features (`loan_type`, `risk_tier`) are
   one-hot encoded.
3. **Trains and compares two classifiers** on a stratified 80/20 train/test
   split, then reports accuracy, precision, recall, F1, ROC-AUC, and
   confusion matrices for each.

## Why two models were compared

- **Logistic Regression** (`class_weight='balanced'`) is the industry-standard
  baseline for credit risk — it's interpretable (coefficients map directly to
  risk factors, which matters for regulatory explainability in real lending),
  fast to train, and a reasonable floor for performance.
- **Gradient Boosting** can capture non-linear interactions between features
  that a linear model can't — for example, a high debt-to-income ratio might
  only be dangerous when combined with a low credit score, not on its own.
  Comparing the two shows whether that added complexity is actually worth it.

`class_weight='balanced'` matters here because only ~15% of loans default: a
model that just predicts "no default" every time would already be ~85%
accurate while being useless. Balancing the class weights forces Logistic
Regression to actually learn the minority (default) class instead of ignoring it.

## What the metrics mean

| Metric | What it tells you |
|---|---|
| **Accuracy** | Overall % of correct predictions. Misleading alone on imbalanced data (see above). |
| **Precision** | Of the loans predicted to default, what fraction actually did. High precision = fewer false alarms on good borrowers. |
| **Recall** | Of the loans that actually defaulted, what fraction the model caught. High recall = fewer missed defaults (the costlier error for a lender). |
| **F1-score** | Harmonic mean of precision and recall — a single number balancing both. |
| **ROC-AUC** | Probability the model ranks a random defaulter as riskier than a random non-defaulter, across all decision thresholds. Threshold-independent, so it's the fairest apples-to-apples comparison between models. |
| **Confusion matrix** | Raw counts of true/false positives and negatives — shows exactly where each model's errors land. |

## Results

Run on a stratified 80/20 split (40,000 train / 10,000 test loans, both sets
preserving the 14.84% default rate):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8759 | 0.5512 | 0.8821 | 0.6784 | 0.9512 |
| Gradient Boosting | 0.9204 | 0.7571 | 0.6826 | 0.7179 | 0.9498 |

**Confusion matrices** (rows = actual, columns = predicted `[No Default, Default]`):

```
Logistic Regression          Gradient Boosting
[[7450 1066]                 [[8191  325]
 [ 175 1309]]                 [ 471 1013]]
```

**Interpretation:** the two models trade off differently. Logistic Regression
catches 88.2% of actual defaulters (recall) but at the cost of far more false
alarms — over half of its "will default" predictions are wrong (55.1%
precision). Gradient Boosting is more conservative and precise (75.7%
precision, 92.0% accuracy) but misses more real defaulters (68.3% recall).
ROC-AUC is nearly identical for both (0.9512 vs 0.9498), meaning they rank
risk almost equally well overall — the difference is really about where each
model's default threshold sits, not underlying discriminative power.

In a real lending context, this trade-off matters: missing a defaulter
(false negative) usually costs more than declining a good borrower (false
positive), which is why a lender might prefer Logistic Regression's higher
recall despite its lower precision — or tune Gradient Boosting's decision
threshold downward to catch more defaulters at the cost of precision.

## Feature importance

`src/analyze_model.py` extracts which features drive each model's
predictions: Gradient Boosting's built-in `feature_importances_`, and the
absolute value of Logistic Regression's coefficients as a comparable proxy.
Both models agree on the top driver:

| Logistic Regression | Gradient Boosting |
|---|---|
| credit_score (1.79) | credit_score (0.57) |
| risk_tier_Low (1.16) | interest_rate (0.27) |
| risk_tier_High (0.40) | risk_tier_High (0.11) |
| previous_defaults (0.38) | previous_defaults (0.04) |
| risk_tier_Medium (0.38) | debt_to_income (0.01) |

`credit_score` dominates both models, consistent with how the dataset's
default probability was constructed. Gradient Boosting leans more on
`interest_rate` (which itself encodes credit risk since rates are
risk-priced), while Logistic Regression spreads weight across the risk-tier
categories since it can't combine features non-linearly the way trees can.

## Threshold tuning

The default 0.5 classification cutoff isn't necessarily optimal. Sweeping
thresholds from 0.10 to 0.90 and picking the one that maximizes F1-score for
each model:

| Model | Best threshold | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.75 | 0.6949 | 0.7736 | 0.7321 |
| Gradient Boosting | 0.35 | 0.6985 | 0.7635 | 0.7296 |

Both models improve over their default-threshold F1-scores (0.6784 and
0.7179 respectively) once tuned — Logistic Regression needs a *higher*
threshold since its balanced class weights push it toward over-predicting
defaults, while Gradient Boosting needs a *lower* threshold since it's
naturally conservative about the minority class. This is a reminder that
`.predict()`'s default 0.5 cutoff is just a starting point, not the optimal
operating point for an imbalanced problem.

## Project structure

```
src/generate_data.py    # synthetic dataset generator
src/train_model.py      # preprocessing, training, evaluation
src/analyze_model.py    # feature importance + threshold tuning
tests/                  # unit tests (pytest)
data/loan_data.csv      # generated dataset (50,000 records)
results/model_comparison.csv    # metrics table
results/confusion_matrices.txt  # confusion matrices
results/feature_importance.csv  # feature importance per model
results/threshold_analysis.csv  # precision/recall/F1 across thresholds
```

## Running it

```bash
pip install -r requirements-dev.txt
python3 src/generate_data.py   # regenerates data/loan_data.csv
python3 src/train_model.py     # trains both models, prints + saves results
python3 src/analyze_model.py   # feature importance + threshold tuning
pytest tests/                  # runs the unit test suite
```
