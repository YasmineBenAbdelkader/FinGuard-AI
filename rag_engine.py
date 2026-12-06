
"""
FinGuard-AI
AML Investigation Copilot - RAG Engine

Features:
- Markdown document ingestion
- Section-based chunking
- TF-IDF vectorization
- Cosine similarity retrieval
- Source-grounded answers
- Citation validation
"""

from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "docs_reglementaires"

TOP_K = 3

MIN_SIMILARITY = 0.05

SUPPORTED_FILES = [
    "AML_KYC.md",
    "DEMO_ALERT_RULES.md",
    "RISK_COUNTRIES.md"
]


# ============================================================
# 2. DOCUMENT LOADING
# ============================================================

def load_documents():

    documents = []

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCUMENTS_DIR}"
        )

    for filename in SUPPORTED_FILES:

        file_path = DOCUMENTS_DIR / filename

        if not file_path.exists():
            print(f"Warning: {filename} not found.")
            continue

        content = file_path.read_text(
            encoding="utf-8"
        )

        documents.append({
            "source": filename,
            "content": content
        })

    if not documents:
        raise ValueError(
            "No regulatory documents were loaded."
        )

    return documents


# ============================================================
# 3. DOCUMENT CHUNKING
# ============================================================

def chunk_documents(documents):

    chunks = []

    for document in documents:

        source = document["source"]
        content = document["content"]

        current_section = "General"

        lines = content.splitlines()

        section_lines = []

        def save_section(section, lines_buffer):

            text = "\n".join(lines_buffer).strip()

            if not text:
                return

            # Split large sections into smaller chunks
            paragraphs = re.split(
                r"\n\s*\n",
                text
            )

            current_text = []
            word_count = 0
            chunk_number = 1

            for paragraph in paragraphs:

                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                paragraph_words = paragraph.split()

                # Keep paragraphs together when possible
                if (
                    word_count + len(paragraph_words) > 180
                    and current_text
                ):

                    chunk_text = "\n".join(current_text)

                    chunks.append({
                        "chunk_id": (
                            f"{source}::"
                            f"{section}::"
                            f"{chunk_number}"
                        ),
                        "source": source,
                        "section": section,
                        "text": chunk_text
                    })

                    chunk_number += 1
                    current_text = []
                    word_count = 0

                current_text.append(paragraph)
                word_count += len(paragraph_words)

            if current_text:

                chunks.append({
                    "chunk_id": (
                        f"{source}::"
                        f"{section}::"
                        f"{chunk_number}"
                    ),
                    "source": source,
                    "section": section,
                    "text": "\n".join(current_text)
                })

        for line in lines:

            heading_match = re.match(
                r"^(#{1,3})\s+(.+)$",
                line.strip()
            )

            if heading_match:

                # Save the previous section
                save_section(
                    current_section,
                    section_lines
                )

                current_section = heading_match.group(2).strip()
                section_lines = []

            else:

                section_lines.append(line)

        # Save the last section
        save_section(
            current_section,
            section_lines
        )

    return chunks


# ============================================================
# 4. TF-IDF RETRIEVAL ENGINE
# ============================================================

class RAGEngine:

    def __init__(self):

        self.documents = []
        self.chunks = []

        self.vectorizer = None
        self.document_vectors = None

        self.is_ready = False

        self.load_knowledge_base()

    def load_knowledge_base(self):

        # Load Markdown documents
        self.documents = load_documents()

        # Split documents into chunks
        self.chunks = chunk_documents(
            self.documents
        )

        if not self.chunks:
            raise ValueError(
                "No document chunks were generated."
            )

        # Extract text from chunks
        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000
        )

        # Fit the vectorizer on the knowledge base
        self.document_vectors = (
            self.vectorizer.fit_transform(texts)
        )

        self.is_ready = True

        print("\nRAG KNOWLEDGE BASE LOADED")
        print("Documents:", len(self.documents))
        print("Chunks:", len(self.chunks))
        print(
            "Vocabulary size:",
            len(self.vectorizer.vocabulary_)
        )

    # --------------------------------------------------------
    # 5. RETRIEVAL
    # --------------------------------------------------------

    def retrieve(
        self,
        question: str,
        top_k: int = TOP_K
    ) -> list:

        if not self.is_ready:
            raise RuntimeError(
                "RAG engine is not initialized."
            )

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        # Transform the question into a TF-IDF vector
        query_vector = self.vectorizer.transform(
            [question]
        )

        # Calculate cosine similarities
        similarities = cosine_similarity(
            query_vector,
            self.document_vectors
        ).flatten()

        # Rank chunks by similarity
        ranked_indices = similarities.argsort()[::-1]

        results = []

        for index in ranked_indices:

            score = float(similarities[index])

            # Ignore irrelevant passages
            if score < MIN_SIMILARITY:
                continue

            chunk = self.chunks[index]

            results.append({

                "chunk_id": chunk["chunk_id"],

                "source": chunk["source"],

                "section": chunk["section"],

                "text": chunk["text"],

                "similarity": round(score, 4)

            })

            if len(results) >= top_k:
                break

        return results

    # --------------------------------------------------------
    # 6. CITATION VALIDATION
    # --------------------------------------------------------

    def validate_citations(
        self,
        citations: list
    ) -> bool:

        valid_chunk_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
        }

        for citation in citations:

            if citation["chunk_id"] not in valid_chunk_ids:
                return False

        return True

    # --------------------------------------------------------
    # 7. GROUNDED DEMO ANSWER
    # --------------------------------------------------------

    def answer_question(
        self,
        question: str,
        top_k: int = TOP_K
    ) -> dict:

        retrieved_chunks = self.retrieve(
            question,
            top_k=top_k
        )

        if not retrieved_chunks:

            return {

                "success": True,

                "mode": "retrieval_only",

                "question": question,

                "answer": (
                    "Insufficient information in the "
                    "available documentation to answer "
                    "this question reliably."
                ),

                "citations": [],

                "retrieved_chunks": [],

                "has_evidence": False

            }

        # Create citations only from retrieved documents
        citations = []

        for chunk in retrieved_chunks:

            citations.append({

                "chunk_id": chunk["chunk_id"],

                "source": chunk["source"],

                "section": chunk["section"]

            })

        # Verify that every citation exists
        citations_valid = self.validate_citations(
            citations
        )

        if not citations_valid:
            raise ValueError(
                "Citation validation failed."
            )

        # Demo mode: return evidence excerpts.
        # No unsupported LLM-generated claims.
        answer_parts = []

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):

            answer_parts.append(
                f"[{index}] {chunk['text']}"
            )

        answer = "\n\n".join(answer_parts)

        return {

            "success": True,

            "mode": "retrieval_only",

            "question": question,

            "answer": answer,

            "citations": citations,

            "retrieved_chunks": retrieved_chunks,

            "has_evidence": True,

            "citations_valid": True

        }


# ============================================================
# 8. INITIALIZE RAG ENGINE
# ============================================================

rag_engine = RAGEngine()


# ============================================================
# 9. PUBLIC FUNCTION
# ============================================================

def ask_aml_copilot(question: str) -> dict:

    return rag_engine.answer_question(
        question=question,
        top_k=TOP_K
    )
