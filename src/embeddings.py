
# ============================================
# EMBEDDINGS.PY
# Generates text embeddings using Ollama
#
# Purpose:
# Converts text into numerical vectors using
# the nomic-embed-text model.
# ============================================

import requests

from src import config


def generate_embedding(text):
    """
    Generates an embedding for the given text
    using Ollama's local embedding API.
    """

    # ---------- STEP 1: Validate input text ----------
    try:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        # ---------- STEP 2: Prepare Ollama API URL ----------
        url = "http://localhost:11434/api/embed"

        # ---------- STEP 3: Prepare API request payload ----------
        payload = {
            "model": config.EMBEDDING_MODEL_NAME,
            "input": text
        }

        # ---------- STEP 4: Send request to Ollama ----------
        response = requests.post(
            url,
            json=payload,
            timeout=120
        )

        # Raise an error if the API returns an unsuccessful status
        response.raise_for_status()

        # ---------- STEP 5: Extract embedding from response ----------
        result = response.json()

        embeddings = result.get("embeddings", [])

        # Check whether Ollama returned a valid embedding
        if not embeddings or not embeddings[0]:
            raise RuntimeError(
                "No embedding received from Ollama."
            )

        # Return the numerical vector
        return embeddings[0]

    # ---------- ERROR HANDLING ----------

    except ValueError:
        # Handles empty or invalid input text
        raise

    except requests.exceptions.ConnectionError:
        # Handles Ollama server connection problems
        raise RuntimeError(
            "Ollama server not reachable. "
            "Please start Ollama first."
        )

    except requests.exceptions.Timeout:
        # Handles requests that take too long
        raise RuntimeError(
            "Ollama embedding request timed out."
        )

    except requests.exceptions.RequestException as e:
        # Handles HTTP and other request-related errors
        raise RuntimeError(
            f"Embedding API request failed: {e}"
        )

    except Exception as e:
        # Handles unexpected errors
        raise RuntimeError(
            f"Embedding generation failed: {e}"
        )
