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
    F -->|Context + Prompt| G[Google Gemini 3]
    G -->|Answer| H[Final Output]
```
🛠 Tech Stack

- Language: Python 3.10+
- Orchestration: Docker & Docker Compose
- Vector Database: PostgreSQL with pgvector extension
- LLM Framework: LangChain
- AI Models:
    - Embedding: Google text-embedding-004
    - Generation: Google gemini-3-flash
- Frontend: Streamlit

🚀 How to Run

1. Prerequisites
    - Docker Desktop installed and running.
    - Python 3.10+ installed.
    - A Google AI Studio API Key (Free).

2. Setup <br>
    Clone the repo and set up the environment:
    #####  Clone repository
       git clone https://github.com/zeinahassoun93/rag.git <br>
       cd rag
    #####  Create virtual environment
       python -m venv venv <br>
       source venv/bin/activate  # Windows: venv\Scripts\activate
    ##### Install dependencies
        pip install -r requirements.txt

4. Configuration <br>
    Create a .env file in the root directory:
    
       POSTGRES_USER=admin<br>
       POSTGRES_PASSWORD=adminpassword<br>
       POSTGRES_DB=rag_db<br>
       POSTGRES_HOST=localhost<br>
       POSTGRES_PORT=5432<br>
       GOOGLE_API_KEY=your_google_api_key_here

5. Usage<br>
    Step 1: Start the Database<br>
    
       docker-compose up -d
        
    Step 2: Launch the Web UI (Recommended)<br>
    
        streamlit run src/app/ui.py<br>
        - Opens automatically in your browser.<br>
        - Supports uploading new PDFs.<br>
        - Allows switching between previously uploaded files.<br>
        
    Step 3: Run via CLI (Optional) If you prefer the terminal:<br>
    
        # Ingest a specific file<br>
            python src/ingestion/ingest.py<br>
            
        # Ask a question<br>
            python src/app/rag.py
