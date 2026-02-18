import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import SGDClassifier

# LOAD
train = pd.read_csv("heart_disease_train.csv")
test  = pd.read_csv("heart_disease_test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# TARGET to 0/1
if train["Heart Disease"].dtype == "object":
    train["Heart Disease"] = train["Heart Disease"].map({"Absence": 0, "Presence": 1})

# FEATURE ENGINEERING
def add_features(df):
    df = df.copy()
    df["age_chol"] = df["Age"] * df["Cholesterol"]
    df["age_bp"] = df["Age"] * df["BP"]
    df["bp_chol"] = df["BP"] * df["Cholesterol"]
    df["stress_combo"] = df["ST depression"] * df["Exercise angina"]
    df["vessel_thal"] = df["Number of vessels fluro"] * df["Thallium"]
    return df

train = add_features(train)
test  = add_features(test)

# SPLIT
y = train["Heart Disease"]
X = train.drop(columns=["Heart Disease"])

test_ids = test["id"].copy()

X = X.drop(columns=["id"])
test = test.drop(columns=["id"])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# PREPROCESS
numeric_cols = X.select_dtypes(include=["number"]).columns
cat_cols = X.select_dtypes(exclude=["number"]).columns

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ],
    remainder="drop"
)

# FAST MODEL (logistic regression trained with SGD)
# This is MUCH faster than LogisticRegression on big data.
clf = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=2000,
        tol=1e-3,
        random_state=42
    ))
])

# TRAIN + AUC
clf.fit(X_train, y_train)

val_probs = clf.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_val, val_probs)
print("Validation AUC:", auc)

# TRAIN FULL + SUBMISSION
clf.fit(X, y)
test_probs = clf.predict_proba(test)[:, 1]

submission = pd.DataFrame({
    "id": test_ids,
    "Heart Disease": test_probs
})

submission.to_csv("submission.csv", index=False)
print("✅ Wrote submission.csv")
print(submission.head())
