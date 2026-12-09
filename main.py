# ============================================
# MAIN.PY — Single entry point for the whole project
# Supports two commands: ingest and query
# ============================================

import argparse
from src.ingest import run_ingestion
from src.query import run_query


def handle_ingest():
    """
    Runs the ingestion pipeline: load PDF, chunk, embed, store in vector DB.
    """
    print("Starting ingestion pipeline...\n")
    try:
        run_ingestion()
    except Exception as e:
        print(f"Ingestion failed unexpectedly: {e}")


def handle_query():
    """
    Starts an interactive query session: takes a question, retrieves,
    builds prompt, and (once connected) generates an answer.
    """
    question = input("Ask a question about Artificial Intelligence: ").strip()

    if not question:
        print("No question entered. Exiting.")
        return

    try:
        run_query(question)
    except Exception as e:
        print(f"Query failed unexpectedly: {e}")


def main():
    """
    Parses command-line arguments and routes to the correct pipeline.

    Usage:
        python main.py ingest
        python main.py query
    """
    parser = argparse.ArgumentParser(
        description="RAG System — Ask questions about Artificial Intelligence (Wikipedia source)"
    )
    parser.add_argument(
        "command",
        choices=["ingest", "query"],
        help="'ingest' to build the vector database, 'query' to ask a question"
    )

    args = parser.parse_args()

    if args.command == "ingest":
        handle_ingest()
    elif args.command == "query":
        handle_query()


if __name__ == "__main__":
    main()