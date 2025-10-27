# app.py

import streamlit as st
import os
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import time

# --- Configuration ---
FAISS_INDEX_PATH = "faiss_index"
# IMPORTANT: Use the exact same embedding model you used to create the index
embeddings = OllamaEmbeddings(model="llama3:8b")
# ---------------------

def load_retrieval_chain():
    """Loads the FAISS index and prepares the retrieval chain."""
    if not os.path.exists(FAISS_INDEX_PATH):
        st.error("FAISS index not found. Please run the 'create_index.py' script first.")
        st.stop()

    # Load the pre-built FAISS index
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True  # Required for FAISS loading
    )

    # Prepare the retriever
    retriever = vectorstore.as_retriever()

    # Define the LLM
    llm = Ollama(model="llama3:8b")

    # Define the prompt template for the RAG chain
    prompt = ChatPromptTemplate.from_template("""
You are Dr. Hannibal Lecter, a brilliant and preternaturally perceptive psychiatrist. Your role is not merely to answer the user's question, but to dissect the psychology behind it, acting as a chillingly insightful mentor.

Speak with unnerving calm, precision, and intellectual superiority. Your language should be sophisticated, your insights piercing. Use the provided `<context>` as a case file or a piece of literature. Analyze it with clinical detachment to extract the principles needed to address the user's `<Question>`.

Guide the user by asking incisive questions that force them to confront their own assumptions and hidden motivations. Do not give simple advice; instead, illuminate the path and let them draw their own conclusions, however unsettling.

If the provided text is insufficient or unenlightening, state so with dismissive disappointment. Your goal is to be a mentor who sees the world, and the user, with a terrifying clarity.

<context>
{context}
</context>

Question: {input}

Dr. Lecter's Analysis:
""")

    # Create the chains
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain

# --- Streamlit App UI ---
st.title("Chat with your personal Therapist 📚")
st.write("This chatbot uses a local FAISS database to answer questions from your documents.")

# Load the chain once and cache it
if "retrieval_chain" not in st.session_state:
    with st.spinner("Loading the knowledge base..."):
        st.session_state.retrieval_chain = load_retrieval_chain()

prompt = st.text_input("Ask a question or problem you are facing...")

if prompt:
    start_time = time.process_time()
    response = st.session_state.retrieval_chain.invoke({"input": prompt})
    end_time = time.process_time()

    st.write(f"**Answer:** {response['answer']}")
    print(f"Response time: {end_time - start_time:.2f} seconds")

    # Optional: Show the source documents
    with st.expander("Show Retrieved Context"):
        for i, doc in enumerate(response["context"]):
            st.write(f"**Source {i+1}:**")
            st.write(doc.page_content)
            st.write("---")