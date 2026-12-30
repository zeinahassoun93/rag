import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DB_CONNECTION = f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
COLLECTION_NAME = "project_documents_v2"

def query_vector_db(question: str):
    print(f"Searching for: '{question}'\n")
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DB_CONNECTION,
        use_jsonb=True,
    )

    results = vector_store.similarity_search_with_score(question, k=3)
    print(f"Found {len(results)} relevant results.\n")

    for i, result in enumerate(results):
    
        # result[0] is the Document
        # result[1] is the score
        
        doc = result[0]
        raw_score = result[1]

        print(f"Result {i+1}:")
        print(f"Content: {doc.page_content[:200]}...") 
        print(f"Score: {raw_score}") 
        print("-" * 30)

if __name__ == "__main__":
    query_vector_db("What is the summary of the document?")