
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/transactions.csv")
REPORT_DIR = Path("reports")

TARGET = "is_fraud"

REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDATASET LOADED SUCCESSFULLY")

    print("-" * 55)

    print("Shape:", df.shape)

    return df


# ==========================================
# 1. DATA QUALITY
# ==========================================

def data_quality_analysis(df):

    print("\n1. DATA QUALITY ANALYSIS")

    print("-" * 55)

    print("\nMissing values:")

    print(df.isnull().sum())

    print("\nDuplicate rows:")

    print(df.duplicated().sum())

    print("\nDuplicate transaction IDs:")

    print(df["transaction_id"].duplicated().sum())

    print("\nData types:")

    print(df.dtypes)

    print("\nNumerical statistics:")

    print(df.describe().round(2))

    print("\nCategorical statistics:")

    print(df.describe(include="object"))


# ==========================================
# 2. TARGET DISTRIBUTION
# ==========================================

def target_analysis(df):

    print("\n2. TARGET DISTRIBUTION")

    print("-" * 55)

    counts = df[TARGET].value_counts()

    percentages = df[TARGET].value_counts(
        normalize=True
    ) * 100

    print("\nClass counts:")

    print(counts)

    print("\nClass percentages:")

    print(percentages.round(2))

    fig = px.pie(
        names=["Normal", "Fraud"],
        values=[
            counts.get(0, 0),
            counts.get(1, 0)
        ],
        title="Transaction Class Distribution",
        hole=0.45
    )

    fig.write_html(
        REPORT_DIR / "fraud_distribution.html"
    )


# ==========================================
# 3. AMOUNT ANALYSIS
# ==========================================

def amount_analysis(df):

    print("\n3. AMOUNT ANALYSIS")

    print("-" * 55)

    print("\nAmount statistics by fraud class:")

    print(
        df.groupby(TARGET)["amount"]
        .describe()
        .round(2)
    )

    fig = px.histogram(
        df,
        x="amount",
        color=TARGET,
        nbins=50,
        barmode="overlay",
        opacity=0.7,
        title="Transaction Amount Distribution"
    )

    fig.write_html(
        REPORT_DIR / "amount_distribution.html"
    )

    fig = px.box(
        df,
        x=TARGET,
        y="amount",
        color=TARGET,
        title="Transaction Amount vs Fraud"
    )

    fig.write_html(
        REPORT_DIR / "amount_vs_fraud.html"
    )


# ==========================================
# 4. CATEGORICAL ANALYSIS
# ==========================================

def categorical_analysis(df):

    print("\n4. CATEGORICAL ANALYSIS")

    print("-" * 55)

    categorical_features = [
        "sender_country",
        "receiver_country",
        "operation_type",
        "channel"
    ]

    for feature in categorical_features:

        print(f"\nFeature: {feature}")

        print(
            df[feature]
            .value_counts()
        )

        print("\nFraud rate by category:")

        fraud_rates = (
            df.groupby(feature)[TARGET]
            .agg(["count", "sum", "mean"])
            .rename(columns={
                "count": "transactions",
                "sum": "fraud_count",
                "mean": "fraud_rate"
            })
        )

        fraud_rates["fraud_rate"] *= 100

        print(
            fraud_rates
            .sort_values("fraud_rate", ascending=False)
            .round(2)
        )

        fig = px.bar(
            fraud_rates.reset_index(),
            x=feature,
            y="fraud_rate",
            title=f"Fraud Rate by {feature}",
            labels={
                "fraud_rate": "Fraud rate (%)"
            }
        )

        fig.write_html(
            REPORT_DIR / f"{feature}_fraud_rate.html"
        )


# ==========================================
# 5. TEMPORAL ANALYSIS
# ==========================================

def temporal_analysis(df):

    print("\n5. TEMPORAL ANALYSIS")

    print("-" * 55)

    fraud_by_hour = (
        df.groupby("hour")[TARGET]
        .mean()
        .mul(100)
    )

    print("\nFraud rate by hour:")

    print(fraud_by_hour.round(2))

    fig = px.line(
        x=fraud_by_hour.index,
        y=fraud_by_hour.values,
        markers=True,
        title="Fraud Rate by Transaction Hour",
        labels={
            "x": "Hour",
            "y": "Fraud rate (%)"
        }
    )

    fig.write_html(
        REPORT_DIR / "fraud_by_hour.html"
    )


# ==========================================
# 6. CUSTOMER BEHAVIOR
# ==========================================

def behavioral_analysis(df):

    print("\n6. CUSTOMER BEHAVIOR ANALYSIS")

    print("-" * 55)

    df = df.copy()

    df["amount_ratio"] = (
        df["amount"] /
        df["avg_customer_amount"].clip(lower=1)
    )

    print("\nAverage amount ratio by class:")

    print(
        df.groupby(TARGET)["amount_ratio"]
        .describe()
        .round(2)
    )

    print("\nNew beneficiary vs fraud:")

    print(
        pd.crosstab(
            df["is_new_beneficiary"],
            df[TARGET],
            normalize="index"
        ).round(3)
    )

    print("\nFailed attempts vs fraud:")

    print(
        df.groupby("failed_attempts_24h")[TARGET]
        .mean()
        .round(3)
    )


# ==========================================
# 7. CORRELATION ANALYSIS
# ==========================================

def correlation_analysis(df):

    print("\n7. CORRELATION ANALYSIS")

    print("-" * 55)

    numeric_df = df.select_dtypes(
        include=np.number
    )

    correlation = numeric_df.corr()

    print("\nCorrelation with target:")

    print(
        correlation[TARGET]
        .sort_values(ascending=False)
        .round(3)
    )

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Numerical Feature Correlation"
    )

    fig.write_html(
        REPORT_DIR / "correlation_matrix.html"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    df = load_data()

    data_quality_analysis(df)

    target_analysis(df)

    amount_analysis(df)

    categorical_analysis(df)

    temporal_analysis(df)

    behavioral_analysis(df)

    correlation_analysis(df)

    print("\n" + "=" * 55)

    print("EDA COMPLETED SUCCESSFULLY")

    print("Reports saved in:", REPORT_DIR)

    print("=" * 55)


if __name__ == "__main__":
    main()
