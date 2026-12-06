# FinGuard-AI - Demonstration Alert Rules

Document ID: DEMO-ALERT-001
Version: 1.0
Document type: Synthetic demonstration policy

## 1. Purpose

This document defines fictional alert handling rules
for the FinGuard-AI portfolio demonstration.

These rules are not official regulatory thresholds.

## 2. Alert Risk Categories

### LOW RISK

A transaction with a relatively low model risk score.

Suggested action:
- Retain the transaction analysis.
- Continue routine monitoring where appropriate.

### MEDIUM RISK

A transaction with indicators requiring additional attention.

Suggested action:
- Review transaction history.
- Examine beneficiary information.
- Compare activity with customer behavior.

### HIGH RISK

A transaction with a high model risk score.

Suggested action:
- Prioritize human investigation.
- Review relevant customer information.
- Examine transaction context.
- Document the investigation findings.

## 3. Risk Indicators

The following indicators may contribute to a transaction
risk assessment:

- Transaction amount relative to customer history.
- New beneficiary.
- Unusual transaction time.
- Cross-border activity.
- Failed transaction attempts.
- Operation type.
- Geographic risk indicators.

No single indicator automatically proves suspicious activity.

## 4. Investigation Workflow

1. Receive an alert.
2. Review the model prediction.
3. Identify contributing risk indicators.
4. Retrieve relevant AML documentation.
5. Review customer and transaction context.
6. Record findings.
7. Submit the case for appropriate human review.

## 5. Model Limitations

The model is trained on synthetic data.

Its probability scores are not calibrated estimates
of real-world fraud probability.

Model predictions must not automatically trigger
customer restrictions or regulatory reporting.

## 6. Human Oversight

An analyst remains responsible for reviewing
the available evidence and documenting the final decision.

