
import joblib
import pandas as pd

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"


# ============================================================
# LOAD MODEL ARTIFACT
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found: {MODEL_PATH}"
    )

artifact = joblib.load(MODEL_PATH)

preprocessor = artifact["preprocessor"]
model = artifact["model"]
FEATURES = artifact["features"]
THRESHOLD = artifact["threshold"]


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(transaction: dict) -> pd.DataFrame:

    df = pd.DataFrame([transaction])

    df["amount_ratio"] = (
        df["amount"] /
        df["avg_customer_amount"].clip(lower=1)
    )

    df["is_night"] = (
        (df["hour"] >= 0) &
        (df["hour"] <= 4)
    ).astype(int)

    df["is_cross_border"] = (
        df["sender_country"] !=
        df["receiver_country"]
    ).astype(int)

    return df


# ============================================================
# FRAUD PREDICTION
# ============================================================

def predict_transaction(transaction: dict) -> dict:

    try:

        # 1. Feature engineering
        features = create_features(transaction)

        # 2. Select features in training order
        X = features[FEATURES]

        # 3. Apply fitted preprocessing
        X_transformed = preprocessor.transform(X)

        # 4. Predict fraud probability
        fraud_probability = float(
            model.predict_proba(X_transformed)[0][1]
        )

        # 5. Apply the selected threshold
        prediction = int(
            fraud_probability >= THRESHOLD
        )

        # 6. Determine risk level
        if fraud_probability >= 0.80:
            risk_level = "HIGH"

        elif fraud_probability >= 0.50:
            risk_level = "MEDIUM"

        else:
            risk_level = "LOW"

        return {

            "fraud_probability": round(
                fraud_probability, 4
            ),

            "prediction": (
                "FRAUD" if prediction else "NORMAL"
            ),

            "risk_level": risk_level,

            "threshold": round(
                float(THRESHOLD), 4
            )

        }

    except Exception as e:

        raise ValueError(
            f"Transaction prediction failed: {str(e)}"
        ) from e
