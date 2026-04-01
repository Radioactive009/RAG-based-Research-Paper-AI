from src.embeddings import create_embeddings


def create_retriever(use_chroma=False, model_name="mini", chunk_size=500):
    # Create chunks and embeddings
    chunks, embeddings = create_embeddings(model_name, chunk_size)

    if not chunks:
        print("❌ No data available!")
        return None

    if use_chroma:
        from langchain_community.vectorstores import Chroma
        import uuid

        # 🔥 Unique collection name to avoid dimension conflicts
        collection_name = f"collection_{model_name}_{chunk_size}_{uuid.uuid4().hex[:6]}"

        print(f"🔵 Using Chroma DB | Collection: {collection_name}")

        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name
        )

    else:
        from langchain_community.vectorstores import FAISS

        print("🟢 Using FAISS DB")

        db = FAISS.from_documents(chunks, embeddings)

    # 🔥 Stronger retrieval (more context)
    retriever = db.as_retriever(search_kwargs={"k": 5})

    return retriever