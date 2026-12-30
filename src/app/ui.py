import os
import sys
import streamlit as st
from dotenv import load_dotenv
import psycopg2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.ingestion.ingest import ingest_pdf
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DB_CONNECTION = f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
COLLECTION_NAME = "project_documents_v2"

def get_uploaded_files():
   
    try:
        raw_db_url = DB_CONNECTION.replace("+psycopg2", "")
        
        conn = psycopg2.connect(raw_db_url)
        cur = conn.cursor()
        
        # query = "SELECT DISTINCT cmetadata->>'source' FROM langchain_pg_embedding;"
        # cur.execute(query)
        query = """
            SELECT DISTINCT e.cmetadata->>'source'
            FROM langchain_pg_embedding e
            JOIN langchain_pg_collection c ON e.collection_id = c.uuid
            WHERE c.name = %s;
            """
        cur.execute(query, (COLLECTION_NAME,))
        files = [row[0] for row in cur.fetchall() if row[0] is not None]
        
        cur.close()
        conn.close()
        return files
    except Exception as e:
        st.error(f"Error fetching files: {e}")
        return []

def get_rag_chain(target_source_path):
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DB_CONNECTION,
        use_jsonb=True,
    )
    
    # Filter: Only search chunks from the selected file
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 5,
            "filter": {"source": target_source_path} 
        }
    )

    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)

    template = """You are a helpful assistant. Answer the question based ONLY on the following context.
    If the answer is not in the context, say "I don't see that information in this specific document."

    Context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

# UI Setup
st.set_page_config(page_title="RAG Chatbot")
st.title("RAG Knowledge Engine")

# Initialize Session State
if "active_file" not in st.session_state:
    st.session_state.active_file = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Manager")
    
    # Toggle between Upload and Select
    mode = st.radio("Mode", ["Upload New", "Select Existing"])
    
    if mode == "Upload New":
        uploaded_file = st.file_uploader("Choose a PDF", type="pdf")
        if uploaded_file is not None:
            save_path = f"data/raw/{uploaded_file.name}"
            
            if st.button("Ingest & Chat"):
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                with st.spinner("Ingesting..."):
                    try:
                        ingest_pdf(save_path)
                        st.session_state.active_file = save_path
                        st.session_state.messages = [] # Reset chat for new context
                        st.success("✅ Ingested!")
                        st.rerun() # Refresh to update existing files
                    except Exception as e:
                        st.error(f"Error: {e}")

    elif mode == "Select Existing":
        existing_files = get_uploaded_files()
        
        if not existing_files:
            st.warning("No files found in database.")
        else:
            display_names = [os.path.basename(f) for f in existing_files]
            selected_name = st.selectbox("Choose a file:", display_names)
            
            full_path_map = {os.path.basename(f): f for f in existing_files}
            selected_path = full_path_map[selected_name]
            
            if st.button("Load Chat Context"):
                st.session_state.active_file = selected_path
                st.session_state.messages = [] # Reset chat for new context
                st.success(f"Context switched to: {selected_name}")

    # Active File Indicator
    st.divider()
    if st.session_state.active_file:
        st.info(f"🔒 **Active Context:**\n{os.path.basename(st.session_state.active_file)}")
    else:
        st.warning("⚠️ No active file selected.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question..."):
    if not st.session_state.active_file:
        st.error("Please upload or select a file first!")
    else:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            try:
                rag_chain = get_rag_chain(st.session_state.active_file)
                response = rag_chain.invoke(prompt)
                message_placeholder.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                message_placeholder.error(f"Error: {e}")