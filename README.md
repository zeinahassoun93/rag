# 🧠 RAG Knowledge Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-orange?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/AI-Google%20Gemini-8E75B2?logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

### 📝 Overview
This is an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline designed to answer questions based on private, unstructured data.

Unlike standard LLMs that can hallucinate, this engine retrieves precise context from your PDF documents before generating an answer. It leverages **Google's Gemini-3-Flash** for high-speed inference and **PostgreSQL (pgvector)** for enterprise-grade vector storage.
### 🏗️ Architecture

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
### ✨ Key Features
- Advanced Embeddings: Uses google-text-embedding-004 for high-quality semantic search.
- Vector Storage: Implements pgvector within PostgreSQL for scalable similarity search.
- Interactive UI: Built with Streamlit for easy document upload and Q&A.
- Containerized: Fully Dockerized environment for consistent deployment.

### 🛠 Tech Stack
- Language: Python 3.10+
- Orchestration: Docker & Docker Compose
- Vector Database: PostgreSQL with pgvector extension
- LLM Framework: LangChain
- AI Models:
    - Embedding: Google text-embedding-004
    - Generation: Google gemini-3-flash
- Frontend: Streamlit
  
### 📂 Project Structure
    rag/
    ├── data/raw/            # Storage for uploaded PDF documents
    ├── src/
    │   ├── app/             # Application logic (Streamlit UI & RAG chain)
    │   ├── ingestion/       # Scripts for loading & embedding PDFs
    ├── docker-compose.yml   # Database service configuration
    └── requirements.txt     # Python dependencies
### 🚀 How to Run

#### 1. Prerequisites
    - Docker Desktop installed and running.
    - Python 3.10+ installed.
    - A Google AI Studio API Key (Free).

#### 2. Setup: Clone the repo and set up the environment
    # Clone repository
        git clone https://github.com/zeinahassoun93/rag.git <br>
        cd rag
    # Create virtual environment
        python -m venv venv <br>
        source venv/bin/activate  # Windows: venv\Scripts\activate
    # Install dependencies
        pip install -r requirements.txt

#### 3. Configuration: Create a .env file in the root directory
       POSTGRES_USER=admin
       POSTGRES_PASSWORD=adminpassword
       POSTGRES_DB=rag_db
       POSTGRES_HOST=localhost
       POSTGRES_PORT=5432
       GOOGLE_API_KEY=your_google_api_key_here

#### 5. Usage
###### Step 1: Start the Database
    docker-compose up -d
###### Step 2: Launch the Web UI (Recommended)
    streamlit run src/app/ui.py<br>
- Opens automatically in your browser.
- Supports uploading new PDFs.
- Allows switching between previously uploaded files.
###### Step 3: Run via CLI (Optional) If you prefer the terminal:
    # Ingest a specific file
        python src/ingestion/ingest.py
            
    # Ask a question<br>
        python src/app/rag.py
