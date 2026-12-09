# ============================================
# GENERATOR.PY
# Local LLM Generation Layer
#
# RAG Flow:
# Retrieved Context
#       |
#       v
# Prompt Creation
#       |
#       v
# Ollama Llama 3.1
#       |
#       v
# Final Answer
# ============================================


import requests

from src import config


def build_generation_prompt(question, context):
    """
    Creates a grounded prompt using retrieved RAG context.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context.strip():
        raise ValueError("Context cannot be empty.")


    return f"""
You are a helpful AI assistant that answers questions
based on the provided context.

Follow these rules strictly:

1. Answer using ONLY the information in the context.
2. Give a direct, clear, and natural answer.
3. Do not repeat the question in your answer.
4. Do not turn your answer into another question.
5. Use simple language and keep the answer concise.
6. If the context does not contain enough information,
   respond exactly:
   "I don't have enough information to answer this."
7. Never invent facts or use outside knowledge.

Context:
{context}

Question:
{question}

Answer:
"""


def generate_answer(question, context):
    """
    Sends prompt to Ollama and returns generated response.
    """

    prompt = build_generation_prompt(
        question,
        context
    )


    payload = {
        "model": config.LLM_MODEL_NAME,
        "prompt": prompt,
        "stream": False  #avoid Token-by-token streaming 
    }


    try:

        response = requests.post(
            config.OLLAMA_BASE_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()


    except requests.exceptions.ConnectionError:

        raise RuntimeError(
            "Ollama server not reachable. "
            "Start Ollama first."
        )


    except requests.exceptions.Timeout:

        raise RuntimeError(
            "Ollama request timed out."
        )


    except Exception as e:

        raise RuntimeError(
            f"LLM generation failed: {e}"
        )


    result = response.json()


    answer = result.get(
        "response",
        ""
    )


    if not answer.strip():

        raise RuntimeError(
            "Empty response received from Ollama."
        )


    return answer.strip()