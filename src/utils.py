# ============================================
# UTILS.PY — Reusable helper functions
# Shared logic used by both ingest.py and query.py
# Includes error handling and edge case checks
# ============================================

from pypdf import PdfReader


def load_pdf_text(pdf_path):
    """
    Loads a PDF file and extracts all text from it.
    Returns one combined string of all pages' text.
    Raises clear errors if the file is missing, unreadable, or has no text.
    """
    try:
        reader = PdfReader(pdf_path)
    except FileNotFoundError:
        print(f"Error: Could not find PDF at path: {pdf_path}")
        raise
    except Exception as e:
        print(f"Error: Could not open PDF (it may be corrupted or password-protected): {e}")
        raise

    full_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:  # some pages may return None or empty text
            full_text += page_text + "\n"

    # Edge case: PDF opened fine, but no extractable text
    # (likely a scanned/image-based PDF with no real text layer)
    if not full_text.strip():
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned/image-based document (would need OCR)."
        )

    return full_text


def chunk_text(text, chunk_size=500, overlap=50):
    """
    Splits text into paragraph-aware chunks while preserving context.
    Falls back gracefully if a paragraph is longer than the chunk size.
    """

    # Edge case: empty text
    if not text or not text.strip():
        print("Warning: No text provided to chunk.")
        return []

    # Edge case: invalid chunk_size
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    # Edge case: invalid overlap
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    # Split into paragraphs
    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # If paragraph fits, append it
        if len(current_chunk) + len(paragraph) + 2 <= chunk_size:

            if current_chunk:
                current_chunk += "\n\n"

            current_chunk += paragraph

        else:

            # Save current chunk
            if current_chunk:
                chunks.append(current_chunk)

            # Very long paragraph
            if len(paragraph) > chunk_size:

                start = 0

                while start < len(paragraph):

                    end = start + chunk_size
                    chunks.append(paragraph[start:end]) #Take characters from start to end - 1

                    start += chunk_size - overlap

                current_chunk = ""

            else:

                current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return chunks