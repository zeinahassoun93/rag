import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DB_CONNECTION = f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
COLLECTION_NAME = "project_documents_v2"

def format_docs(docs):
    """
    Helper function to combine retrieved documents into a single string.
    """
    return "\n\n".join(doc.page_content for doc in docs)

def run_rag_pipeline(question: str):
    print(f"Asking RAG System: '{question}'\n")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DB_CONNECTION,
        use_jsonb=True,
    )
    
    retriever = vector_store.as_retriever(
        search_type="similarity", 
        search_kwargs={"k": 3} # Get top 3 chunks
    )

    #  Setup the LLM (The Brain) (Gemini Flash here)
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    
    # We tell the AI: "You are an assistant. Use the context provided."
    template = """Answer the question based ONLY on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # Build the RAG Chain
    # Retrieval -> Format -> Prompt -> LLM -> String Output
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    
    print("Generating Answer\n")
    response = rag_chain.invoke(question)
    
    print("\nFINAL ANSWER:")
    print(response)

if __name__ == "__main__":
    
    run_rag_pipeline("What is the summary of this document?")

