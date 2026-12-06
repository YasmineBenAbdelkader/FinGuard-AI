
from rag_engine import ask_aml_copilot, rag_engine


print("\n" + "=" * 55)
print("FINGUARD-AI - RAG ENGINE TEST")
print("=" * 55)


# Test 1: Check knowledge base
print("\nKNOWLEDGE BASE")

print("Documents:", len(rag_engine.documents))
print("Chunks:", len(rag_engine.chunks))


# Test 2: Ask a question
question = (
    "What should an analyst review "
    "when investigating an unusual international transfer?"
)

print("\nQUESTION:")
print(question)


result = ask_aml_copilot(question)


print("\nANSWER:")
print(result["answer"])


print("\nCITATIONS:")

for citation in result["citations"]:

    print(
        f"- {citation['source']} "
        f"| Section: {citation['section']}"
    )


print("\nVALIDATION:")
print("Has evidence:", result["has_evidence"])
print("Citations valid:", result.get("citations_valid"))


# Test 3: Question outside the knowledge base
print("\n" + "-" * 55)
print("TEST: QUESTION WITHOUT EVIDENCE")

unknown_result = ask_aml_copilot(
    "What is the capital of Japan?"
)

print("Answer:", unknown_result["answer"])
print("Has evidence:", unknown_result["has_evidence"])


print("\nRAG TEST COMPLETED")
