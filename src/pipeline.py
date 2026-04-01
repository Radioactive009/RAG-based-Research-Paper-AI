import time
from src.retrieval import create_retriever
from src.llm import get_llm


def rag_pipeline(query, use_chroma=False, model_name="mini", chunk_size=500):
    start_time = time.time()

    # Create retriever
    retriever = create_retriever(
        use_chroma=use_chroma,
        model_name=model_name,
        chunk_size=chunk_size
    )

    llm = get_llm()

    # Retrieve documents
    docs = retriever.invoke(query)

    # 🔥 Clean context (remove noisy OCR content)
    clean_docs = []
    for doc in docs:
        text = doc.page_content.strip()

        if "Exercise" in text or "Solution" in text:
            continue

        clean_docs.append(text)

    # Limit context size
    context = "\n\n".join(clean_docs[:3])

    # Prompt
    prompt = f"""
You are a research paper assistant.

STRICT RULES:
- Answer ONLY using the provided context
- If answer is not in context, say: "Not found in document"
- DO NOT use your own knowledge
- DO NOT guess
- DO NOT add extra info

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate response
    response = llm.invoke(prompt)

    end_time = time.time()
    total_time = end_time - start_time

    return response, total_time


if __name__ == "__main__":
    query = input("Ask your research question: ")

    # 🔥 All configurations for comparison
    configs = [
        (False, "mini", 500),
        (False, "mpnet", 500),
        (True, "mini", 500),
        (True, "mpnet", 500),
        (False, "mini", 300),
        (False, "mini", 1000),
    ]

    for use_chroma, model, chunk_size in configs:
        print("\n==============================")

        db_name = "Chroma" if use_chroma else "FAISS"
        print(f"DB: {db_name} | Model: {model} | Chunk: {chunk_size}")

        try:
            answer, time_taken = rag_pipeline(
                query,
                use_chroma=use_chroma,
                model_name=model,
                chunk_size=chunk_size
            )

            print("\nAnswer:\n")
            print(answer)

            print(f"\nTime taken: {time_taken:.2f} seconds")

        except Exception as e:
            print(f"\nError occurred: {e}")

        print("==============================\n")