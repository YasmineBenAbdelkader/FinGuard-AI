
import pandas as pd

from predictor import predict_transaction


# Load dataset
df = pd.read_csv("data/transactions.csv")


# Select one known fraudulent transaction
fraud_transaction = df[
    df["is_fraud"] == 1
].iloc[0]


# Keep the original label only for test comparison
actual_label = int(fraud_transaction["is_fraud"])

transaction = fraud_transaction.drop(
    labels=["transaction_id", "is_fraud"]
).to_dict()


# Run prediction
result = predict_transaction(transaction)


print("\nACTUAL LABEL:")
print("FRAUD" if actual_label == 1 else "NORMAL")

print("\nPREDICTION:")
print(result)
