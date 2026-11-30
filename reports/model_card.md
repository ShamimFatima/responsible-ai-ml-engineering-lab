# Model Card: loan-default-risk v1.0.0

## Intended use
Rank consumer-loan applications by probability of default.
Applications with probability >= 0.16 are REFERRED to a human
underwriter; others are approved.
Not for automated rejection without human review.

## Model
- Estimator: LogisticRegression
- Features: age, income, loan_amount, credit_score, years_employed, existing_debt, region
- Excluded on purpose: gender
- Threshold selected using out-of-fold training predictions
- False negative cost: 5.0
- False positive cost: 1.0

## Evaluation (held-out test set, n=1000)

| Metric | Original (with gender) | Candidate (without gender) |
|---|---|---|
| ROC AUC | 0.7614 | 0.7597 |
| Business cost | 557.0 | 552.0 |
| Disparate impact | 0.5961 | 0.9176 |
| TPR gap | 0.0188 | 0.0539 |

## Most influential features

- loan_amount: 0.1145
- credit_score: 0.1014
- income: 0.1002
- existing_debt: 0.0782

## Known limitations and risks

- Historical training labels contain bias against female applicants.
- Removing gender does not automatically eliminate proxy discrimination.
- The model was trained on synthetic data.
- Production use requires validation on representative real-world data.
- Monitor input drift and per-group approval rates.
