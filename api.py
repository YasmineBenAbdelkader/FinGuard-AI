
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predictor import predict_transaction
from rag_engine import ask_aml_copilot


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.joblib"

app = FastAPI(
    title="FinGuard-AI API",
    description=(
        "AI-powered financial fraud detection and AML investigation "
        "assistant using XGBoost and Retrieval-Augmented Generation."
    ),
    version="1.0.0",
)


# ============================================================
# PYDANTIC REQUEST MODELS
# ============================================================

class TransactionInput(BaseModel):
    """Input schema for a bank transaction."""

    amount: float = Field(gt=0)

    sender_country: str = Field(min_length=2, max_length=5)
    receiver_country: str = Field(min_length=2, max_length=5)

    hour: int = Field(ge=0, le=23)

    operation_type: str = Field(min_length=2)
    customer_age_days: int = Field(ge=0)

    historical_tx_count: int = Field(ge=0)
    avg_customer_amount: float = Field(gt=0)

    is_new_beneficiary: int = Field(ge=0, le=1)
    failed_attempts_24h: int = Field(ge=0)

    channel: str = Field(min_length=2)


class AMLQuestion(BaseModel):
    """Input schema for the AML Copilot."""

    question: str = Field(min_length=5, max_length=1000)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health", tags=["System"])
def health_check():
    """Check whether the API and model artifact are available."""

    return {
        "status": "healthy",
        "service": "FinGuard-AI",
        "model_artifact_exists": MODEL_PATH.exists(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# FRAUD DETECTION ENDPOINT
# ============================================================

@app.post("/analyze-transaction", tags=["Fraud Detection"])
def analyze_transaction(transaction: TransactionInput):
    """
    Analyze a bank transaction using the trained XGBoost model.

    Returns a fraud score, predicted class and risk category.
    """

    try:
        transaction_data = transaction.model_dump()

        analysis = predict_transaction(transaction_data)

        return {
            "success": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transaction": transaction_data,
            "analysis": analysis,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transaction analysis failed: {str(error)}",
        )


# ============================================================
# AML RAG COPILOT ENDPOINT
# ============================================================

@app.post("/ask-aml-copilot", tags=["AML Copilot"])
def ask_aml_question(request: AMLQuestion):
    """
    Retrieve relevant information from the AML/KYC knowledge base.

    Current implementation is retrieval-only:
    it returns relevant evidence excerpts and their citations.
    """

    try:
        result = ask_aml_copilot(request.question)

        return {
            "success": True,
            "copilot": "FinGuard-AI AML Copilot",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "result": result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"AML Copilot failed: {str(error)}",
        )
