# ============================================
# INGEST.PY — Runs ONCE (or per new document) to prepare data
# Loads PDF → Cleans → Chunks text → Creates embeddings → Stores in vector DB
# ============================================

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from src.embeddings import generate_embedding
import chromadb

from src import config
from src.utils import load_pdf_text, chunk_text


def clean_text(text):
    """
    Removes unwanted sections like References from PDF text.
    """
    if "References" in text:
        text = text.split("References")[0]

    return text.strip()


def run_ingestion():
    """
    Main ingestion pipeline:
    1. Load PDF text
    2. Clean text
    3. Split into chunks
    4. Embed each chunk
    5. Store in the vector database (safe for multiple documents)
    """

    # ---------- STEP 1: Load PDF ----------
    print("Step 1: Loading PDF...")
    try:
        full_text = load_pdf_text(config.PDF_PATH)
    except Exception as e:
        print(f"Ingestion stopped — could not load PDF: {e}")
        return

    print(f"Loaded document, {len(full_text)} characters extracted.")

    # ---------- STEP 2: Clean PDF text ----------
    print("\nStep 2: Cleaning extracted text...")
    try:
        full_text = clean_text(full_text)
    except Exception as e:
        print(f"Cleaning failed: {e}")
        return

    print(f"After cleaning: {len(full_text)} characters remaining.")

    # ---------- STEP 3: Chunk text ----------
    print("\nStep 3: Chunking text...")
    try:
        chunks = chunk_text(
            full_text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP
        )
    except ValueError as e:
        print(f"Ingestion stopped — chunking failed: {e}")
        return

    if not chunks:
        print("Ingestion stopped — no chunks were created.")
        return

    print(f"Created {len(chunks)} chunks.")

    # ---------- STEP 4: Check embedding service ----------
    print("\nStep 4: Checking Ollama embedding service...")
    try:
        generate_embedding("Testing Ollama embedding model.")
        print("Ollama embedding model is ready.")
    except Exception as e:
        print(f"Ingestion stopped — embedding service failed: {e}")
        return

    # ---------- STEP 5: Set up vector database ----------
    print("\nStep 5: Connecting to vector database...")
    try:
        client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        collection = client.get_or_create_collection(name=config.COLLECTION_NAME)
    except Exception as e:
        print(f"Ingestion stopped — could not connect to vector database: {e}")
        return

    # ---------- STEP 6: Embed and store each chunk ----------
    print("\nStep 6: Embedding and storing chunks...")
    success_count = 0

    # Use the PDF's filename to make chunk IDs unique PER DOCUMENT.
    # This means adding a new PDF later will NOT collide with or delete
    # chunks from previously ingested documents.
    pdf_filename = os.path.basename(config.PDF_PATH)

    for i, chunk in enumerate(chunks):
        try:
            embedding = generate_embedding(chunk)
            chunk_id = f"{pdf_filename}_chunk_{i}"   # unique per document + index

            # upsert = "update if this ID already exists, insert if it's new"
            # Safe to re-run on the same document (updates cleanly),
            # and safe to add a different document (no collisions).
            collection.upsert(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "source": pdf_filename,
                    "chunk_index": i
                }]
            )
            success_count += 1
        except Exception as e:
            print(f"Warning: Failed to store chunk {i}: {e}")
            continue

    print(f"\nIngestion complete. {success_count}/{len(chunks)} chunks stored successfully.")
    print(f"Total chunks now in database: {collection.count()}")


if __name__ == "__main__":
    run_ingestion()