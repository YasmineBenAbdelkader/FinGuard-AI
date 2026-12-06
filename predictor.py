
import joblib
import pandas as pd
import xgboost as xgb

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
THRESHOLD = float(artifact["threshold"])
FEATURE_NAMES = artifact["feature_names"]


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(transaction: dict) -> pd.DataFrame:
    """
    Generate engineered features required by the model.
    """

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
# MODEL INPUT PREPARATION
# ============================================================

def prepare_model_input(transaction: dict):
    """
    Apply feature engineering and fitted preprocessing.
    """

    features = create_features(transaction)

    X = features[FEATURES]

    X_transformed = preprocessor.transform(X)

    return X_transformed


# ============================================================
# FRAUD PREDICTION
# ============================================================

def predict_transaction(transaction: dict) -> dict:
    """
    Predict the fraud probability and risk level.
    """

    try:

        # 1. Prepare model input
        X_transformed = prepare_model_input(transaction)

        # 2. Predict fraud probability
        fraud_probability = float(
            model.predict_proba(X_transformed)[0, 1]
        )

        # 3. Apply validation-selected threshold
        prediction = int(
            fraud_probability >= THRESHOLD
        )

        # 4. Determine risk level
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
                THRESHOLD, 4
            )
        }

    except Exception as e:

        raise ValueError(
            f"Transaction prediction failed: {str(e)}"
        ) from e


# ============================================================
# TREE SHAP EXPLAINABILITY
# ============================================================

def explain_transaction(
    transaction: dict,
    top_n: int = 5
) -> dict:
    """
    Explain an individual prediction using native XGBoost TreeSHAP.

    Positive contribution:
        Pushes the model output towards the fraud class.

    Negative contribution:
        Pushes the model output away from the fraud class.

    Contributions are expressed in the model's raw output space,
    not directly as probability percentages.
    """

    try:

        # 1. Validate top_n
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError(
                "top_n must be a positive integer."
            )

        # 2. Prepare model input
        X_transformed = prepare_model_input(transaction)

        # 3. Check feature alignment
        if X_transformed.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                "Mismatch between transformed features "
                "and saved feature names."
            )

        if model.get_booster().num_features() != len(FEATURE_NAMES):
            raise ValueError(
                "Mismatch between XGBoost features "
                "and saved feature names."
            )

        # 4. Create XGBoost DMatrix
        dmatrix = xgb.DMatrix(X_transformed)

        # 5. Calculate native TreeSHAP contributions
        shap_values = model.get_booster().predict(
            dmatrix,
            pred_contribs=True
        )

        # 6. Extract contributions for the transaction
        contributions = shap_values[0]

        # The last value is the expected/base value
        feature_contributions = contributions[:-1]
        base_value = float(contributions[-1])

        # 7. Build explanation DataFrame
        explanation_df = pd.DataFrame({
            "feature": FEATURE_NAMES,
            "contribution": feature_contributions
        })

        # 8. Calculate absolute importance
        explanation_df["importance"] = (
            explanation_df["contribution"].abs()
        )

        # 9. Sort by importance
        explanation_df = explanation_df.sort_values(
            by="importance",
            ascending=False
        )

        # 10. Select top features
        top_features_df = explanation_df.head(top_n)

        # 11. Format results
        top_features = []

        for _, row in top_features_df.iterrows():

            contribution = float(row["contribution"])

            if contribution > 0:
                impact = "increases_fraud_score"

            elif contribution < 0:
                impact = "decreases_fraud_score"

            else:
                impact = "neutral"

            top_features.append({
                "feature": str(row["feature"]),
                "contribution": round(contribution, 6),
                "importance": round(
                    float(row["importance"]), 6
                ),
                "impact": impact
            })

        return {
            "base_value": round(base_value, 6),
            "top_features": top_features
        }

    except Exception as e:

        raise ValueError(
            f"Transaction explanation failed: {str(e)}"
        ) from e
