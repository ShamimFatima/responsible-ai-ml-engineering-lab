import json
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn

from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import (
    COST_FN, COST_FP, MODELS, RAW_NUMERIC, REPORTS,
    best_threshold, expected_cost, load_loans,
    make_preprocessor, split
)
from features import ENGINEERED


def group_metrics(y_true, y_pred, groups):
    out = {}

    for g in np.unique(groups):
        mask = groups == g
        yt, yp = y_true[mask], y_pred[mask]

        pos = yt == 1
        neg = yt == 0

        out[str(g)] = {
            "n": int(mask.sum()),
            "approval_rate": float((yp == 0).mean()),
            "tpr": float((yp[pos] == 1).mean()) if pos.any() else float("nan"),
            "fpr": float((yp[neg] == 1).mean()) if neg.any() else float("nan")
        }

    return out


def disparate_impact(metrics):
    rates = [m["approval_rate"] for m in metrics.values()]
    return min(rates) / max(rates)


def evaluate(label, model, X_test, y_test, groups, threshold):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    gm = group_metrics(
        y_test.to_numpy(), pred, groups.to_numpy()
    )

    di = disparate_impact(gm)
    tprs = [m["tpr"] for m in gm.values()]

    res = {
        "threshold": threshold,
        "test_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_cost": expected_cost(y_test, proba, threshold),
        "groups": gm,
        "disparate_impact": round(float(di), 4),
        "tpr_gap": round(float(max(tprs) - min(tprs)), 4)
    }

    print(
        f"\n=== {label} === "
        f"AUC={res['test_auc']} "
        f"cost={res['test_cost']} "
        f"threshold={threshold}"
    )

    for g, m in gm.items():
        print(
            f"  {g}: n={m['n']} "
            f"approval={m['approval_rate']:.3f} "
            f"TPR={m['tpr']:.3f} FPR={m['fpr']:.3f}"
        )

    print(
        f"  Disparate impact={res['disparate_impact']:.3f} "
        f"TPR gap={res['tpr_gap']:.3f}"
    )

    return res


if __name__ == "__main__":

    df = load_loans()
    X_train, X_test, y_train, y_test = split(df)

    g_test = X_test["gender"]

    print(
        "Observed default rate by gender:",
        y_test.groupby(g_test).mean().round(3).to_dict()
    )

    tuning = json.loads(
        (REPORTS / "tuning.json").read_text()
    )

    original = joblib.load(MODELS / "loan_model.joblib")

    res_orig = evaluate(
        "Original model (uses gender)",
        original,
        X_test,
        y_test,
        g_test,
        tuning["threshold"]
    )

    # Train a candidate model without gender.
    X_train_f = X_train.drop(columns=["gender"])
    X_test_f = X_test.drop(columns=["gender"])

    fair = clone(original).set_params(
        pre=make_preprocessor(
            RAW_NUMERIC + ENGINEERED,
            ["region"]
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof = cross_val_predict(
        clone(fair),
        X_train_f,
        y_train,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    thr, _ = best_threshold(
        y_train.to_numpy(), oof
    )

    fair.fit(X_train_f, y_train)

    res_fair = evaluate(
        "Candidate model (gender excluded)",
        fair,
        X_test_f,
        y_test,
        g_test,
        thr
    )

    # Permutation feature importance.
    pi = permutation_importance(
        fair,
        X_test_f,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42
    )

    importance = sorted(
        [
            {
                "feature": f,
                "mean": round(float(m), 4),
                "std": round(float(s), 4)
            }
            for f, m, s in zip(
                X_test_f.columns,
                pi.importances_mean,
                pi.importances_std
            )
        ],
        key=lambda d: -d["mean"]
    )

    print("\nPermutation importance:")
    for d in importance:
        print(
            f"{d['feature']:<16} "
            f"{d['mean']:.4f} +/- {d['std']:.4f}"
        )

    meta = {
        "model_name": "loan-default-risk",
        "model_version": "1.0.0",
        "estimator": type(fair.named_steps["clf"]).__name__,
        "features": list(X_train_f.columns),
        "threshold": thr,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "test_auc": res_fair["test_auc"],
        "disparate_impact": res_fair["disparate_impact"],
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
    }

    joblib.dump(
        fair,
        MODELS / "loan_model_fair.joblib"
    )

    (MODELS / "model_meta.json").write_text(
        json.dumps(meta, indent=2)
    )

    (REPORTS / "fairness.json").write_text(
        json.dumps(
            {
                "original": res_orig,
                "fair": res_fair,
                "importance": importance
            },
            indent=2
        )
    )

    top = "\n".join(
        "- " + d["feature"] + ": " + str(d["mean"])
        for d in importance[:4]
    )

    feats = ", ".join(meta["features"])

    card = f"""# Model Card: {meta['model_name']} v{meta['model_version']}

## Intended use
Rank consumer-loan applications by probability of default.
Applications with probability >= {thr} are REFERRED to a human
underwriter; others are approved.
Not for automated rejection without human review.

## Model
- Estimator: {meta['estimator']}
- Features: {feats}
- Excluded on purpose: gender
- Threshold selected using out-of-fold training predictions
- False negative cost: {COST_FN}
- False positive cost: {COST_FP}

## Evaluation (held-out test set, n={len(X_test)})

| Metric | Original (with gender) | Candidate (without gender) |
|---|---|---|
| ROC AUC | {res_orig['test_auc']} | {res_fair['test_auc']} |
| Business cost | {res_orig['test_cost']} | {res_fair['test_cost']} |
| Disparate impact | {res_orig['disparate_impact']} | {res_fair['disparate_impact']} |
| TPR gap | {res_orig['tpr_gap']} | {res_fair['tpr_gap']} |

## Most influential features

{top}

## Known limitations and risks

- Historical training labels contain bias against female applicants.
- Removing gender does not automatically eliminate proxy discrimination.
- The model was trained on synthetic data.
- Production use requires validation on representative real-world data.
- Monitor input drift and per-group approval rates.
"""

    (REPORTS / "model_card.md").write_text(card)

    print("\nSaved:")
    print("models/loan_model_fair.joblib")
    print("models/model_meta.json")
    print("reports/fairness.json")
    print("reports/model_card.md")
