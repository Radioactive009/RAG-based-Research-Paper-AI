from src.retrieval import create_vectorstore, load_retrieval_assets


def create_faiss_db(model_name="mini", chunk_size=500):
    chunks, embeddings = load_retrieval_assets(
        model_name=model_name,
        chunk_size=chunk_size,
    )
    return create_vectorstore(
        chunks=chunks,
        embeddings=embeddings,
        backend="faiss",
        model_name=model_name,
        chunk_size=chunk_size,
    )


def create_chroma_db(model_name="mini", chunk_size=500):
    chunks, embeddings = load_retrieval_assets(
        model_name=model_name,
        chunk_size=chunk_size,
    )
    return create_vectorstore(
        chunks=chunks,
        embeddings=embeddings,
        backend="chroma",
        model_name=model_name,
        chunk_size=chunk_size,
    )


if __name__ == "__main__":
    create_faiss_db()
    create_chroma_db()
