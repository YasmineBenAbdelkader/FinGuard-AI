
"""
FinGuard-AI
Fraud Detection - XGBoost Training Pipeline

Pipeline:
1. Load synthetic transaction dataset
2. Feature engineering
3. Train / Validation / Test split
4. Categorical and numerical preprocessing
5. XGBoost training
6. Threshold optimization on validation data
7. Final evaluation on test data
8. Save complete model artifact
9. Save training baseline for drift monitoring
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "transactions.csv"
MODEL_PATH = ROOT / "model.joblib"
BASELINE_PATH = ROOT / "data" / "baseline.json"

RANDOM_STATE = 42

TARGET = "is_fraud"


# Numerical features
NUMERIC_FEATURES = [
    "amount",
    "hour",
    "customer_age_days",
    "historical_tx_count",
    "avg_customer_amount",
    "is_new_beneficiary",
    "failed_attempts_24h",
    "amount_ratio",
    "is_night",
    "is_cross_border"
]


# Categorical features
CATEGORICAL_FEATURES = [
    "sender_country",
    "receiver_country",
    "operation_type",
    "channel"
]


FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing."
        )

    missing_features = [
        col for col in [
            "amount",
            "hour",
            "customer_age_days",
            "historical_tx_count",
            "avg_customer_amount",
            "is_new_beneficiary",
            "failed_attempts_24h",
            "sender_country",
            "receiver_country",
            "operation_type",
            "channel"
        ]
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing input columns: {missing_features}"
        )

    if df[FEATURES[:7] + CATEGORICAL_FEATURES].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values in model features."
        )

    print("\nDATASET LOADED")
    print("Shape:", df.shape)

    return df


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def create_features(df):

    df = df.copy()

    # Amount compared with customer's usual amount
    df["amount_ratio"] = (
        df["amount"] /
        df["avg_customer_amount"].clip(lower=1)
    )

    # Night transaction indicator
    df["is_night"] = (
        (df["hour"] >= 0) &
        (df["hour"] <= 4)
    ).astype(int)

    # Cross-border transaction indicator
    df["is_cross_border"] = (
        df["sender_country"] !=
        df["receiver_country"]
    ).astype(int)

    return df


# ============================================================
# 4. DATA PREPROCESSING
# ============================================================

def build_preprocessor():

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            ),

            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            )

        ],

        remainder="drop"

    )

    return preprocessor


# ============================================================
# 5. MODEL EVALUATION
# ============================================================

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {

        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "threshold": float(threshold),

        "fraud_rate": float(
            np.mean(y_true)
        )

    }

    return metrics, predictions


# ============================================================
# 6. SAVE BASELINE FOR DRIFT MONITORING
# ============================================================

def save_baseline(X_train):

    baseline = {}

    # Numerical feature distributions
    for feature in NUMERIC_FEATURES:

        values = X_train[feature].dropna()

        sample = values.sample(
            min(1000, len(values)),
            random_state=RANDOM_STATE
        )

        baseline[feature] = {

            "kind": "numeric",

            "values": [
                float(value)
                for value in sample.tolist()
            ]

        }

    # Categorical feature distributions
    for feature in CATEGORICAL_FEATURES:

        baseline[feature] = {

            "kind": "categorical",

            "counts": {
                str(key): int(value)
                for key, value in
                X_train[feature].value_counts().items()
            }

        }

    BASELINE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    BASELINE_PATH.write_text(
        json.dumps(
            baseline,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        f"\nBaseline saved: {BASELINE_PATH}"
    )


# ============================================================
# 7. TRAINING PIPELINE
# ============================================================

def train():

    print("\n" + "=" * 55)
    print("FINGUARD-AI - XGBOOST TRAINING")
    print("=" * 55)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    df = create_features(df)

    # --------------------------------------------------------
    # Separate features and target
    # --------------------------------------------------------

    X = df[FEATURES].copy()

    y = df[TARGET].astype(int)

    print("\nFeature matrix:", X.shape)

    print("\nTarget distribution:")
    print(y.value_counts())

    # --------------------------------------------------------
    # Train / Validation / Test split
    # --------------------------------------------------------

    X_train_valid, X_test, y_train_valid, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.15,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    X_train, X_valid, y_train, y_valid = (
        train_test_split(
            X_train_valid,
            y_train_valid,
            test_size=0.1765,
            random_state=RANDOM_STATE,
            stratify=y_train_valid
        )
    )

    print("\nDataset splitting:")

    print("Training:", X_train.shape)
    print("Validation:", X_valid.shape)
    print("Testing:", X_test.shape)

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    preprocessor = build_preprocessor()

    X_train_transformed = (
        preprocessor.fit_transform(X_train)
    )

    X_valid_transformed = (
        preprocessor.transform(X_valid)
    )

    X_test_transformed = (
        preprocessor.transform(X_test)
    )

    print("\nPreprocessing completed.")

    print(
        "Transformed features:",
        X_train_transformed.shape[1]
    )

    # --------------------------------------------------------
    # Class imbalance handling
    # --------------------------------------------------------

    positives = int(y_train.sum())

    negatives = int(
        len(y_train) - positives
    )

    if positives == 0:
        raise ValueError(
            "Training dataset contains no fraud examples."
        )

    scale_pos_weight = (
        negatives / positives
    )

    print("\nClass imbalance:")

    print("Positive samples:", positives)
    print("Negative samples:", negatives)

    print(
        "scale_pos_weight:",
        round(scale_pos_weight, 2)
    )

    # --------------------------------------------------------
    # XGBoost model
    # --------------------------------------------------------

    model = XGBClassifier(

        n_estimators=300,

        max_depth=3,

        learning_rate=0.04,

        subsample=0.9,

        colsample_bytree=0.9,

        min_child_weight=2,

        reg_lambda=2.0,

        objective="binary:logistic",

        eval_metric="aucpr",

        scale_pos_weight=scale_pos_weight,

        random_state=RANDOM_STATE,

        n_jobs=2,

        tree_method="hist"

    )

    print("\nTraining XGBoost...")

    model.fit(
        X_train_transformed,
        y_train
    )

    print("Training completed.")

    # --------------------------------------------------------
    # Threshold selection using validation data
    # --------------------------------------------------------

    valid_probabilities = (
        model.predict_proba(
            X_valid_transformed
        )[:, 1]
    )

    candidate_thresholds = np.linspace(
        0.05,
        0.95,
        91
    )

    best_threshold = max(

        candidate_thresholds,

        key=lambda threshold: f1_score(
            y_valid,
            valid_probabilities >= threshold,
            zero_division=0
        )

    )

    best_threshold = float(best_threshold)

    print(
        "\nSelected threshold:",
        round(best_threshold, 4)
    )

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    test_probabilities = (
        model.predict_proba(
            X_test_transformed
        )[:, 1]
    )

    metrics, predictions = evaluate_model(
        y_test,
        test_probabilities,
        best_threshold
    )

    print("\nFINAL TEST METRICS")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Normal",
                "Fraud"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Save complete model artifact
    # --------------------------------------------------------

    artifact = {

        "preprocessor": preprocessor,

        "model": model,

        "features": FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "metrics": metrics,

        # Important: threshold is saved here
        "threshold": best_threshold,

        "feature_names": (
            preprocessor.get_feature_names_out().tolist()
        )

    }

    joblib.dump(
        artifact,
        MODEL_PATH
    )

    print(
        f"\nModel saved: {MODEL_PATH}"
    )

    # --------------------------------------------------------
    # Save baseline for drift monitoring
    # --------------------------------------------------------

    save_baseline(X_train)

    print("\n" + "=" * 55)
    print("TRAINING PIPELINE COMPLETED")
    print("=" * 55)

    return metrics


# ============================================================
# 8. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train()
