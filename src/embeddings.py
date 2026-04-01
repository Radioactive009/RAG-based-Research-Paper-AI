from langchain_huggingface import HuggingFaceEmbeddings
from src.chunking import chunk_documents


def get_embedding_model(model_name="mini"):
    if model_name == "mini":
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    elif model_name == "mpnet":
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )


def create_embeddings(model_name="mini", chunk_size=500):
    print(f"\nUsing model: {model_name}, chunk size: {chunk_size}")

    chunks = chunk_documents(chunk_size=chunk_size)

    if not chunks:
        print("No chunks available!")
        return None, None

    embeddings = get_embedding_model(model_name)

    return chunks, embeddings