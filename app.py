import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode
)
from langchain_google_genai import ChatGoogleGenerativeAI


# 1. Page Configuration
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Hybrid Search (Dense + BM25) + Gemini AI")


# 2. Load Gemini API Key
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("Gemini API key not found. Please configure GEMINI_API_KEY.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY


# 3. Initialize Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)


# 4. Connect to Qdrant Database
@st.cache_resource
def load_retriever():

    dense_embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path="./qdrant_db",
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID
    )

    return vectorstore


# 5. Load Qdrant
try:
    qdrant = load_retriever()
except Exception as e:
    st.error(f"Error connecting to Qdrant database: {e}")
    st.stop()


# 6. User Question
query = st.text_input(
    "Ask a question about company policy:",
    placeholder="e.g., What is the budget code for AI researchers?"
)


# 7. Generate Answer
if st.button("Ask"):

    if not query.strip():
        st.warning("Please enter a question.")
    else:

        try:
            with st.spinner("Searching company policy documents..."):

                # Retrieve relevant documents
                relevant_docs = qdrant.similarity_search(
                    query,
                    k=3
                )

                if not relevant_docs:
                    st.warning("No relevant documents found.")

                else:

                    # Prepare context
                    context = "\n\n".join(
                        [doc.page_content for doc in relevant_docs]
                    )

                    # Create prompt
                    prompt = f"""
                    You are a helpful company policy assistant.

                    Answer the question using ONLY the information
                    provided in the context below.

                    If the answer is not available in the context,
                    say that the information is not available.

                    Context:
                    {context}

                    Question:
                    {query}

                    Answer:
                    """

                    # Generate response
                    response = llm.invoke(prompt)

                    answer = response.content

                    if isinstance(answer, list):
                        answer = "\n".join(
                            item.get("text", "")
                            if isinstance(item, dict)
                            else str(item)
                            for item in answer
                        )

                    # Display answer
                    st.markdown("### 💡 Answer")
                    st.markdown(answer)

                    # Display retrieved documents
                    with st.expander("View Retrieved Hybrid Chunks"):

                        for i, doc in enumerate(relevant_docs, 1):

                            st.markdown(f"**Chunk {i}**")
                            st.write(doc.page_content)
                            st.divider()

        except Exception as e:
            st.error(f"Something went wrong: {e}")