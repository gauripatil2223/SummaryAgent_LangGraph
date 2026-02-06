from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
import os
import pickle

DB_PATH = "faiss_store"

embeddings = OllamaEmbeddings(model="nomic-embed-text")


def build_vector_store():
    """Run once to create vector DB"""
    docs = [
        Document(
            page_content="API migration delayed due to dependency issues. Engineering to reassess timelines.",
            metadata={"date": "2024-01-20", "meeting": "Engineering Sync"}
        ),
        Document(
            page_content="Marketing requested final assets by Feb 10. Campaign launch depends on design approval.",
            metadata={"date": "2024-01-25", "meeting": "Marketing Review"}
        ),
    ]

    db = FAISS.from_documents(docs, embeddings)
    db.save_local(DB_PATH)


def load_vector_store():
    if not os.path.exists(DB_PATH):
        raise RuntimeError("Vector store not found. Run build_vector_store() once.")
    return FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
