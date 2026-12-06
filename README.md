# FinGuard-AI 🛡️

### Transactional Fraud Detection & AML Investigation Copilot

FinGuard-AI is an AI-powered portfolio project combining Machine Learning, Explainable AI, Retrieval-Augmented Generation (RAG), and MLOps for transactional fraud detection and AML investigation assistance.

## Project Objectives

- Detect potentially fraudulent banking transactions using Machine Learning.
- Explain predictions using local model explanations.
- Retrieve relevant AML/KYC documentation using RAG.
- Generate structured investigation reports using an optional LLM.
- Monitor model predictions, latency, and data drift.
- Expose prediction capabilities through a REST API.

## Tech Stack

- Python 3.11
- Pandas, NumPy
- Scikit-learn, XGBoost
- SHAP-style local explanations (XGBoost TreeSHAP contributions)
- TF-IDF, Cosine Similarity
- OpenAI API (optional)
- FastAPI, Streamlit
- Plotly

## Current Progress

- [x] Synthetic transaction dataset generation
- [x] 5,000 transactions generated
- [x] 3% synthetic fraud class
- [ ] Exploratory Data Analysis
- [ ] Feature Engineering
- [ ] XGBoost model training and evaluation
- [ ] Local explainability
- [ ] Regulatory RAG pipeline
- [ ] AML investigation report generation
- [ ] FastAPI integration
- [ ] Streamlit dashboard
- [ ] Monitoring and MLOps
- [ ] Cloud deployment

## Dataset

The project currently uses 5,000 fictional banking transactions with 13 columns and approximately 3% positive fraud labels.

All data is synthetic and intended exclusively for educational and portfolio purposes.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/FinGuard-AI.git
cd FinGuard-AI

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
python generate_data.py
```

## Disclaimer

This is an educational prototype. It does not constitute a certified AML compliance solution and must not be used for real banking decisions.

Regulatory documents and thresholds included in this project are fictional demonstration materials.