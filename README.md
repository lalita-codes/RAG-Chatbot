# Local RAG-Based Question Answering System

A Retrieval-Augmented Generation (RAG) application that answers questions from PDF documents using locally running AI models. It combines semantic search with a Large Language Model (LLM) to generate context-aware answers while reducing unsupported responses.

## Features

- **PDF Processing:** Extracts and cleans text from PDF documents.
- **Text Chunking:** Splits documents into smaller chunks with configurable overlap.
- **Local Embeddings:** Generates text embeddings using Ollama and `nomic-embed-text`.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Semantic Search:** Retrieves relevant document chunks based on the user's question.
- **Similarity Filtering:** Filters retrieved results using a configurable distance threshold.
- **LLM-Based Answers:** Uses Llama 3.1 to generate answers from retrieved context.
- **Source Tracking:** Displays source document information for retrieved content.
- **Fallback Response:** Returns a predefined response when sufficient information is unavailable.

## Technologies Used

- Python 3.11
- Ollama
- Llama 3.1
- Nomic Embed Text
- ChromaDB
- PyPDF
- Requests
- python-dotenv

## Project Structure

```text
RAG_Project/
│
├── data/
│   └── Artificial_intelligence.pdf
│
├── src/
│   ├── config.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── ingest.py
│   ├── query.py
│   └── utils.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Make sure the Ollama service is running before executing the application.

### 5. PDF Document

The project is configured to process:

`data/Artificial_intelligence.pdf`

Place the PDF at this location before running the ingestion process.

### 6. Ingest the PDF

```bash
python main.py ingest
```

This extracts the PDF content, creates text chunks, generates embeddings, and stores them in ChromaDB.

### 7. Ask Questions

```bash
python main.py query
```

Enter your question when prompted. The system retrieves relevant document content and generates an answer using the local LLM.

## How It Works

1. **Document Loading:** Extracts text from the input PDF.
2. **Text Chunking:** Divides extracted text into manageable chunks.
3. **Embedding Generation:** Converts chunks into numerical vectors using the Ollama embedding model.
4. **Vector Storage:** Stores vectors and metadata in ChromaDB.
5. **Semantic Retrieval:** Converts the user's question into an embedding and retrieves similar chunks.
6. **Similarity Filtering:** Filters retrieved chunks using a configurable distance threshold.
7. **Answer Generation:** Passes relevant context to Llama 3.1 to generate a grounded response.

## Configuration

You can customize the following settings in `src/config.py`:

| Parameter | Description |
|---|---|
| `CHUNK_SIZE` | Number of characters per text chunk |
| `CHUNK_OVERLAP` | Overlap between consecutive chunks |
| `EMBEDDING_MODEL_NAME` | Ollama embedding model |
| `LLM_MODEL_NAME` | Ollama language model |
| `TOP_K_RESULTS` | Maximum number of retrieved chunks |
| `SIMILARITY_THRESHOLD` | Maximum allowed retrieval distance |

## Key Learning Outcomes

- Understanding Retrieval-Augmented Generation (RAG) architecture.
- Working with local Large Language Models using Ollama.
- Generating and managing text embeddings.
- Implementing semantic search with vector databases.
- Building context-grounded question-answering systems.
- Handling insufficient context to reduce unsupported answers.

## Future Improvements

- Support multiple PDF documents.
- Build a web interface using Streamlit or FastAPI.
- Improve retrieval quality through threshold evaluation and reranking.
- Add document upload and management features.

---

**Note:** This project uses Ollama to run the Llama 3.1 language model and Nomic Embed Text embedding model locally. The PDF file `Artificial_intelligence.pdf` is used as the knowledge source for question answering.