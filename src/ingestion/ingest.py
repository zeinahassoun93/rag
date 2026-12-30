import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.documents import Document


DB_CONNECTION = "postgresql+psycopg2://admin:adminpassword@localhost:5432/rag_db"
COLLECTION_NAME = "project_documents_v2"

def ingest_pdf(file_path: str):

    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return
    
    print("Step 1: Loading the file")
    loader = PyPDFLoader(file_path)
    raw_documents = loader.load()
    print(f"Number of pages loaded: {len(raw_documents)}")
    
    print("Step 2: Splitting the text")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap=200
        )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"Splitted into {len(chunks)} chunks.")

    print("Step 3: Embedding and Storing")
    embeddings = GoogleGenerativeAIEmbeddings(model= "models/gemini-embedding-001")

    # This line send the text to OpenAI and gets numbers
    # connect to postgres
    # insterts the texts and numbers into the DB
    vector_store = PGVector(
        embeddings = embeddings,
        collection_name = COLLECTION_NAME,
        connection = DB_CONNECTION,
        use_jsonb = True,
    )
    vector_store.add_documents(chunks)

    print("Ingestion complete.")

if __name__ == "__main__":
    test_file = "data/raw/sample.pdf"

    ingest_pdf(test_file)