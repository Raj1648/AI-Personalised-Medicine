import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from catboost import CatBoostClassifier

# -----------------------
# Load dataset
# -----------------------
df = pd.read_csv("data/final_v5_pharmgkb_dataset.csv")
df = df.drop(columns=["patient_id", "evidence_source"], errors="ignore")

X = df.drop(columns=["recommendation", "toxicity_risk_score", "effectiveness_score"])

y = df["recommendation"]

# -----------------------
# Detect categorical
# -----------------------
cat_cols = [c for c in X.columns if X[c].dtype == "object"]

for c in cat_cols:
    X[c] = X[c].fillna("Unknown").astype(str)

for c in X.columns:
    if c not in cat_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)

# -----------------------
# K Fold
# -----------------------
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

acc_scores = []
f1_scores = []

# -----------------------
# Manual Fold Training
# -----------------------
for fold, (train_idx, test_idx) in enumerate(kf.split(X, y), 1):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.08,
        loss_function="MultiClass",
        verbose=False,
        random_seed=42,
        cat_features=cat_cols,
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test).flatten()

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="weighted")

    acc_scores.append(acc)
    f1_scores.append(f1)

    print(f"Fold {fold}: Accuracy={acc:.3f}, F1={f1:.3f}")

# -----------------------
# Final Results
# -----------------------
print("\n===== FINAL 5-FOLD CV =====")
print(f"Accuracy: {np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}")
print(f"F1 Score: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")
