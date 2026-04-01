from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion import load_documents


def chunk_documents(chunk_size=500, chunk_overlap=50):
    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(docs)

    return chunks


if __name__ == "__main__":
    chunks = chunk_documents()

    print(f"Total chunks created: {len(chunks)}")
    if not chunks:
        print("\nNo chunks were created. Verify that the PDF contains extractable text and try again.")
    else:
        print("\nSample chunk:\n")
        print(chunks[0].page_content[:500])