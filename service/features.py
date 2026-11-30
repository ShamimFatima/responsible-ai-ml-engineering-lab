import numpy as np
import pandas as pd

ENGINEERED = ["debt_to_income", "loan_to_income"]

def add_features(X):
    X = X.copy()
    X["debt_to_income"] = (
        X["loan_amount"] + X["existing_debt"]
    ) / X["income"]

    X["loan_to_income"] = X["loan_amount"] / X["income"]

    X[ENGINEERED] = X[ENGINEERED].replace(
        [np.inf, -np.inf], np.nan
    )
    return X
