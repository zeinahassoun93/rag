# RAG Knowledge Engine

An end-to-end Retrieval-Augmented Generation (RAG) pipeline built with **Python**, **LangChain**, **Postgres (pgvector)**, and **Google Gemini**.

This system ingests unstructured data (PDFs), converts them into vector embeddings, stores them in a vector database, and uses an LLM to answer user questions based *only* on that specific data.

## Architecture

```mermaid
graph LR
    A[PDF Documents] -->|Ingest| B(LangChain Loader)
    B -->|Chunk & Embed| C[Google Gemini Embeddings]
    C -->|Store| D[(Postgres + pgvector)]
    
    E[User Question] -->|Vector Search| D
    D -->|Retrieve Context| F[LLM Construction]
    F -->|Context + Prompt| G[Google Gemini 1.5]
    G -->|Answer| H[Final Output]

🛠 Tech Stack

- Language: Python 3.10+
- Orchestration: Docker & Docker Compose
- Vector Database: PostgreSQL with pgvector extension
- LLM Framework: LangChain
- AI Models:
    - Embedding: Google text-embedding-004
    - Generation: Google gemini-3-flash

🚀 How to Run

1. Prerequisites
    - Docker Desktop installed and running.
    - Python 3.10+ installed.
    - A Google AI Studio API Key (Free).

2. Setup
    Clone the repo and set up the environment:

    # Clone repository
    git clone [https://github.com/zeinahassoun93/rag.git](https://github.com/zeinahassoun93/rag.git)
    cd rag

    # Create virtual environment
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate

    # Install dependencies
    pip install -r requirements.txt

3. Configuration
    Create a .env file in the root directory:

    POSTGRES_USER=admin
    POSTGRES_PASSWORD=adminpassword
    POSTGRES_DB=rag_db
    POSTGRES_HOST=localhost
    POSTGRES_PORT=5432
    GOOGLE_API_KEY=your_google_api_key_here

4. Usage
    Step 1: Start the Database
        docker-compose up -d
    Step 2: Ingest Data Place your PDF in data/raw/sample.pdf and run:
        python src/ingestion/ingest.py
    Step 3: Ask a Question Run the RAG pipeline:
        python src/app/rag.py