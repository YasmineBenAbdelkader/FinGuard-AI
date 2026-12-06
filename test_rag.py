
import pytest

from rag_engine import ask_aml_copilot, rag_engine


# ============================================================
# TEST 1: KNOWLEDGE BASE
# ============================================================

def test_knowledge_base_is_loaded():
    """Verify that the AML knowledge base is loaded."""

    assert len(rag_engine.documents) == 3
    assert len(rag_engine.chunks) > 0


# ============================================================
# TEST 2: DOCUMENT CHUNKING
# ============================================================

def test_chunks_have_required_fields():
    """Verify that each chunk contains its metadata and text."""

    required_fields = {
        "chunk_id",
        "source",
        "section",
        "text",
    }

    for chunk in rag_engine.chunks:
        assert required_fields.issubset(chunk.keys())
        assert chunk["text"].strip() != ""


# ============================================================
# TEST 3: RELEVANT INFORMATION RETRIEVAL
# ============================================================

def test_retrieval_returns_relevant_evidence():
    """Verify that a relevant AML question retrieves evidence."""

    question = (
        "What should an analyst review "
        "when investigating an unusual international transfer?"
    )

    result = ask_aml_copilot(question)

    assert result["success"] is True
    assert result["has_evidence"] is True
    assert len(result["retrieved_chunks"]) > 0

    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0


# ============================================================
# TEST 4: CITATION VALIDATION
# ============================================================

def test_citations_are_valid():
    """Verify that retrieved citations reference existing chunks."""

    question = (
        "What should an analyst review "
        "when investigating an unusual international transfer?"
    )

    result = ask_aml_copilot(question)

    assert result["citations_valid"] is True
    assert len(result["citations"]) > 0

    existing_chunk_ids = {
        chunk["chunk_id"]
        for chunk in rag_engine.chunks
    }

    for citation in result["citations"]:
        assert citation["chunk_id"] in existing_chunk_ids


# ============================================================
# TEST 5: UNKNOWN QUESTION / NO EVIDENCE
# ============================================================

def test_unknown_question_returns_no_evidence():
    """Verify that an unrelated question does not produce unsupported evidence."""

    result = ask_aml_copilot(
        "What is the capital of Japan?"
    )

    assert result["success"] is True
    assert result["has_evidence"] is False
    assert len(result["citations"]) == 0


# ============================================================
# TEST 6: EMPTY QUESTION VALIDATION
# ============================================================

def test_empty_question_is_rejected():
    """Verify that an empty question is rejected."""

    with pytest.raises(ValueError):
        ask_aml_copilot("")
