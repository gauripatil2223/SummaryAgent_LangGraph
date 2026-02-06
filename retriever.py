from vector_store import load_vector_store
from typing import Optional


def retrieve_past_meetings(query: str, k: int = 2) -> Optional[str]:
    """
    Retrieve semantically similar past meeting notes
    using FAISS + Ollama embeddings.
    """

    db = load_vector_store()

    # Semantic similarity search
    results = db.similarity_search(query, k=k)

    if not results:
        return None

    formatted_results = []

    for doc in results:
        meeting = doc.metadata.get("meeting", "Unknown Meeting")
        date = doc.metadata.get("date", "Unknown Date")

        formatted_results.append(
            f"Source: {meeting} ({date})\n{doc.page_content}"
        )

    return "\n\n".join(formatted_results)
