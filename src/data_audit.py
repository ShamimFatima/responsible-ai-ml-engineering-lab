import pandas as pd
from common import DATA, TARGET, RAW_NUMERIC

df = pd.read_csv(DATA / "loans.csv")

print("Raw shape:", df.shape)
print("Duplicate rows:", int(df.duplicated().sum()))

clean = df.drop_duplicates().reset_index(drop=True)

print("Clean shape:", clean.shape)
print("\nMissing values:")
missing = clean.isna().sum()
print(pd.DataFrame({
    "count": missing[missing > 0],
    "pct": (missing[missing > 0] / len(clean) * 100).round(1)
}))

print("\nOverall default rate:", round(clean[TARGET].mean(), 3))
print("\nDefault rate by gender:")
print(clean.groupby("gender")[TARGET].mean().round(3))

print("\nNumeric correlations:")
print(clean[RAW_NUMERIC + [TARGET]].corr()[TARGET].drop(TARGET).round(3))

clean.to_csv(DATA / "loans_clean.csv", index=False)
print("\nSaved data/loans_clean.csv")
