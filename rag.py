import re
import faiss
import numpy as np
from google import genai


def create_embedding(client, text):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)


def load_best_practices(filepath="data/resume_best_practices.txt"):
    """Load and chunk best practices by section (== headers ==)."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Split by section headers (== SECTION NAME ==)
    sections = re.split(r'\n(?===\s)', content)
    # Filter out empty chunks
    chunks = [s.strip() for s in sections if s.strip()]
    return chunks


def build_vector_store(client, chunks):
    """Build a FAISS index from text chunks."""
    vectors = np.array([create_embedding(client, c) for c in chunks])
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def retrieve_relevant_practices(client, query, index, chunks, top_k=3):
    """Retrieve the top_k most relevant best practice chunks for a query."""
    query_vector = create_embedding(client, query).reshape(1, -1)
    distances, indices = index.search(query_vector, top_k)
    results = [chunks[i] for i in indices[0] if i < len(chunks)]
    return "\n\n".join(results)
