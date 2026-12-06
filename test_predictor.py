
import pandas as pd
import pytest
from pathlib import Path

from predictor import predict_transaction


# ============================================================
# TEST CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"


@pytest.fixture(scope="module")
def transactions():
    """Load the synthetic transaction dataset once."""

    df = pd.read_csv(DATA_PATH)

    assert not df.empty
    assert "is_fraud" in df.columns

    return df


# ============================================================
# TEST 1: MODEL PREDICTION FOR NORMAL AND FRAUDULENT SAMPLES
# ============================================================

@pytest.mark.parametrize("label", [0, 1])
def test_predict_transaction_returns_valid_result(transactions, label):
    """Verify that the model returns a valid prediction."""

    sample = transactions[
        transactions["is_fraud"] == label
    ].iloc[0]

    transaction = sample.drop(
        labels=["transaction_id", "is_fraud"]
    ).to_dict()

    result = predict_transaction(transaction)

    # Check result structure
    assert isinstance(result, dict)

    expected_keys = {
        "fraud_probability",
        "prediction",
        "risk_level",
        "threshold",
    }

    assert expected_keys.issubset(result.keys())

    # Check probability range
    probability = result["fraud_probability"]

    assert isinstance(probability, (int, float))
    assert 0 <= probability <= 1

    # Check prediction class
    assert result["prediction"] in ["NORMAL", "FRAUD"]

    # Check risk category
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]

    # Check threshold
    assert 0 <= result["threshold"] <= 1

    # Check prediction consistency with threshold
    expected_prediction = (
        "FRAUD"
        if probability >= result["threshold"]
        else "NORMAL"
    )

    assert result["prediction"] == expected_prediction


# ============================================================
# TEST 2: DATASET AVAILABILITY
# ============================================================

def test_dataset_exists():
    """Verify that the transaction dataset exists."""

    assert DATA_PATH.exists()


# ============================================================
# TEST 3: DATASET LABELS
# ============================================================

def test_dataset_contains_both_classes(transactions):
    """Verify that normal and fraudulent samples are available."""

    labels = set(transactions["is_fraud"].unique())

    assert labels == {0, 1}
