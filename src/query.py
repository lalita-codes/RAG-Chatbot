# ============================================
# QUERY.PY — Runs EVERY TIME a question is asked
# Takes user question → Retrieves relevant chunks → Generates grounded answer
# ============================================

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False" #for maintaining data privacy.

from src.embeddings import generate_embedding
import chromadb

from src import config
from src.generator import generate_answer


def load_vector_db():
    """
    Connects to the existing vector database created by ingest.py.
    """
    try:
        client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        collection = client.get_or_create_collection(name=config.COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(f"Could not connect to vector database: {e}")

    # Edge case: vector DB exists but is empty (ingest.py was never run)
    if collection.count() == 0:
        raise RuntimeError(
            "Vector database is empty. Please run ingestion first: python -m src.ingest"
        )

    return collection


def retrieve_chunks(collection, question, top_k):
    """
    Embeds the question, retrieves similar chunks,
    and filters them using the distance threshold.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Generate question embedding using Ollama
    try:
        query_embedding = generate_embedding(question)
    except Exception as e:
        raise RuntimeError(f"Failed to embed the question: {e}")

    # Search for similar chunks in ChromaDB
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
    except Exception as e:
        raise RuntimeError(f"Failed to search vector database: {e}")

    #retrieved_chunks = results["documents"][0]
    #sources = results["metadatas"][0]

    #return retrieved_chunks, sources
    retrieved_chunks = results["documents"][0]
    sources = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n--- Retrieval Distance Scores ---")

    filtered_chunks = []
    filtered_sources = []

    for i, (chunk, source, distance) in enumerate(
        zip(retrieved_chunks, sources, distances)
    ):
        print(f"Chunk {i+1}: Distance = {distance:.4f}")

        if distance <= config.SIMILARITY_THRESHOLD:
            filtered_chunks.append(chunk)
            filtered_sources.append(source)

    print(f"\nRelevant chunks found: {len(filtered_chunks)}")

    return filtered_chunks, filtered_sources


def run_query(question):
    """
    Main query pipeline:
    1. Load vector DB
    2. Retrieve relevant chunks
    3. Build prompt
    4. (Generation step — connected separately once LLM is set up)
    """

    # ---------- STEP 1: Load embedding model ----------
    try:
        generate_embedding("Testing Ollama embedding model.")
        print("Ollama embedding model is ready.")
    except Exception as e:
        print(f"Query stopped — embedding service failed: {e}")
        return

    # ---------- STEP 2: Connect to vector DB ----------
    try:
        collection = load_vector_db()
    except RuntimeError as e:
        print(f"Query stopped — {e}")
        return

    # ---------- STEP 3: Retrieve relevant chunks ----------
    try:
        retrieved_chunks, sources = retrieve_chunks(
            collection, question, config.TOP_K_RESULTS
        )
    except (ValueError, RuntimeError) as e:
        print(f"Query stopped — {e}")
        return

    if not retrieved_chunks:
        print("\nI don't have enough information to answer this.")
        return

    print("\n--- Retrieved Chunks ---")
    for i, chunk in enumerate(retrieved_chunks):
        print(f"\n[{i+1}] {chunk[:150]}...")

    # ---------- STEP 4: Generate answer using Ollama ----------
    context = "\n\n".join(retrieved_chunks)

    try:
        answer = generate_answer(
            question,
            context
        )

    except Exception as e:
        print(f"Generation failed — {e}")
        return


    print("\n--- Answer ---")
    print(answer)

    print("\n--- Sources ---")
    for src in sources:
        print(f"- {src['source']} (chunk {src['chunk_index']})")

    return answer, sources


# Allows this file to be run directly, or imported from main.py
if __name__ == "__main__":
    user_question = input("Ask a question about Artificial Intelligence: ")
    run_query(user_question)