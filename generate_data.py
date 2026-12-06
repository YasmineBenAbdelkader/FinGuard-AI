
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42
N_TRANSACTIONS = 5000

OUTPUT_PATH = Path("data/transactions.csv")

COUNTRIES = [
    "LU", "FR", "DE", "BE", "NL", "CH",
    "GB", "US", "AE", "NG", "RU", "IR"
]

COUNTRY_WEIGHTS = [
    0.30, 0.12, 0.12, 0.10, 0.08, 0.05,
    0.05, 0.05, 0.04, 0.03, 0.03, 0.03
]

OPERATIONS = [
    "card_payment",
    "bank_transfer",
    "cash_withdrawal",
    "international_transfer",
    "online_payment"
]

OPERATION_WEIGHTS = [0.35, 0.25, 0.12, 0.16, 0.12]


# ==========================================
# DATA GENERATION
# ==========================================

def generate_transactions(
    n=N_TRANSACTIONS,
    seed=RANDOM_STATE
):

    rng = np.random.default_rng(seed)

    # 1. Geographic information

    sender = rng.choice(
        COUNTRIES,
        n,
        p=COUNTRY_WEIGHTS
    )

    receiver = rng.choice(
        COUNTRIES,
        n,
        p=COUNTRY_WEIGHTS
    )

    # 2. Transaction information

    operation = rng.choice(
        OPERATIONS,
        n,
        p=OPERATION_WEIGHTS
    )

    amount = np.clip(
        rng.lognormal(3.8, 1.15, n),
        2,
        25000
    )

    hour = rng.integers(0, 24, n)

    channel = rng.choice(
        ["mobile", "web", "branch", "atm"],
        n,
        p=[0.48, 0.30, 0.12, 0.10]
    )

    # 3. Customer information

    customer_age_days = rng.integers(
        30, 5000, n
    )

    historical_tx_count = rng.poisson(
        35, n
    )

    avg_customer_amount = np.clip(
        rng.lognormal(4.0, 0.8, n),
        5,
        2500
    )

    # 4. Behavioral indicators

    is_new_beneficiary = rng.binomial(
        1, 0.18, n
    )

    failed_attempts_24h = np.clip(
        rng.poisson(0.18, n),
        0,
        6
    )

    # ======================================
    # FRAUD RISK SIMULATION
    # ======================================

    high_risk_demo_countries = {
        "NG", "RU", "IR"
    }

    risk_score = (
        -4.15

        + 1.45 * np.isin(
            receiver,
            list(high_risk_demo_countries)
        )

        + 0.85 * np.isin(
            sender,
            list(high_risk_demo_countries)
        )

        + 0.95 * (
            operation == "international_transfer"
        )

        + 0.80 * (
            operation == "cash_withdrawal"
        )

        + 0.75 * (hour <= 4)

        + 0.90 * (amount > 3000)

        + 0.70 * (amount > 7000)

        + 0.85 * is_new_beneficiary

        + 0.45 * (failed_attempts_24h >= 2)

        + 0.45 * (customer_age_days < 120)

        + 0.35 * (
            amount > 3 * avg_customer_amount
        )

        + rng.normal(0, 0.65, n)
    )

    # ======================================
    # TARGET GENERATION
    # ======================================

    # Exactly 3% positive labels for a controlled
    # synthetic and imbalanced dataset.

    fraud_count = int(n * 0.03)

    ranked_risk = (
        risk_score + rng.normal(0, 0.08, n)
    )

    fraud_indices = np.argpartition(
        ranked_risk,
        -fraud_count
    )[-fraud_count:]

    is_fraud = np.zeros(n, dtype=int)

    is_fraud[fraud_indices] = 1

    # ======================================
    # BUILD DATAFRAME
    # ======================================

    df = pd.DataFrame({

        "transaction_id": [
            f"TX-{i:06d}"
            for i in range(1, n + 1)
        ],

        "amount": np.round(amount, 2),

        "sender_country": sender,

        "receiver_country": receiver,

        "hour": hour,

        "operation_type": operation,

        "customer_age_days": customer_age_days,

        "historical_tx_count": historical_tx_count,

        "avg_customer_amount": np.round(
            avg_customer_amount, 2
        ),

        "is_new_beneficiary": is_new_beneficiary,

        "failed_attempts_24h": failed_attempts_24h,

        "channel": channel,

        "is_fraud": is_fraud
    })

    return df


# ==========================================
# SAVE DATASET
# ==========================================

def main():

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = generate_transactions()

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nDATASET GENERATED SUCCESSFULLY")

    print("-" * 45)

    print(f"Number of transactions: {len(df)}")

    print(
        f"Fraudulent transactions: "
        f"{df['is_fraud'].sum()}"
    )

    print(
        f"Fraud rate: "
        f"{df['is_fraud'].mean():.2%}"
    )

    print("\nDataset shape:", df.shape)

    print("\nClass distribution:")

    print(df["is_fraud"].value_counts())

    print("\nFirst transactions:")

    print(df.head())

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
