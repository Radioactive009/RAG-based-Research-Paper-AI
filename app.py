import streamlit as st
import os
from src.chunking import chunk_documents
from langchain_community.vectorstores import FAISS
from src.embeddings import get_embedding_model
from src.llm import get_llm

st.set_page_config(page_title="Research Assistant", layout="wide")

# 🎨 Styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📄 AI Research Paper Assistant")
st.write("Upload a paper and ask questions!")

# 📤 Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")


# 🔥 CACHE VECTOR DB
@st.cache_resource
def load_vectorstore():
    chunks = chunk_documents()
    embeddings = get_embedding_model()
    db = FAISS.from_documents(chunks, embeddings)
    return db


# Load cached DB
db = load_vectorstore()
retriever = db.as_retriever(search_kwargs={"k": 3})

llm = get_llm()

# 💬 Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

query = st.chat_input("Ask something about your paper...")

if query:
    st.session_state.chat_history.append(("user", query))

    with st.spinner("Thinking..."):

        docs = retriever.invoke(query)

        # Clean context
        clean_docs = []
        for doc in docs:
            text = doc.page_content.strip()
            if "Exercise" in text or "Solution" in text:
                continue
            clean_docs.append(text)

        context = "\n\n".join(clean_docs[:3])

        prompt = f"""
You are a research assistant.

Answer clearly and concisely using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

        response = llm.invoke(prompt)

    st.session_state.chat_history.append(("bot", response))

# 💬 Display Chat
for role, message in st.session_state.chat_history:
    if role == "user":
        with st.chat_message("user"):
            st.write(message)
    else:
        with st.chat_message("assistant"):
            st.write(message)