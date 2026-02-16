import streamlit as st
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from app.rag_engine import get_rag_chain, query
from app.config import DATA_DIR, VECTORSTORE_DIR

# Page config
st.set_page_config(
    page_title="Fraud Investigation RAG Chatbot",
    page_icon="🔍",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
    .stChatMessage { padding: 0.8rem; }
    .source-box {
        background-color: #f0f2f6;
        border-left: 3px solid #1f77b4;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
        border-radius: 0 4px 4px 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("Fraud Investigation RAG")
    st.markdown("---")

    st.subheader("About")
    st.markdown(
        "AI-powered chatbot for querying fraud investigation documents, "
        "policies, and case files using Retrieval-Augmented Generation (RAG)."
    )

    st.markdown("---")
    st.subheader("Loaded Documents")
    if DATA_DIR.exists():
        docs = sorted(DATA_DIR.glob("*.txt"))
        for doc in docs:
            name = doc.stem.replace("_", " ").title()
            st.markdown(f"- {name}")
        st.caption(f"{len(docs)} documents loaded")
    else:
        st.warning("No documents found. Run `python ingest.py` first.")

    st.markdown("---")
    st.subheader("Tech Stack")
    st.markdown(
        "- **LLM**: OpenAI GPT-4\n"
        "- **Embeddings**: text-embedding-3-small\n"
        "- **Vector Store**: ChromaDB\n"
        "- **Framework**: LangChain\n"
        "- **UI**: Streamlit"
    )

    st.markdown("---")
    st.caption("Built by Faheem Ahmad")


# Check prerequisites
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OpenAI API key not found. Please set the `OPENAI_API_KEY` environment variable "
        "or add it to a `.env` file in the project root."
    )
    st.stop()

if not VECTORSTORE_DIR.exists() or not any(VECTORSTORE_DIR.iterdir()):
    st.warning(
        "Vector store not found. Please run `python ingest.py` to ingest documents first."
    )
    st.stop()


# Initialize RAG chain
@st.cache_resource
def init_chain():
    return get_rag_chain()


chain = init_chain()

# Header
st.title("Fraud Investigation Assistant")
st.markdown("Ask questions about fraud cases, investigation procedures, compliance policies, and more.")

# Example questions
EXAMPLE_QUESTIONS = [
    "What are the steps for filing a SAR?",
    "Summarize the findings of Case #2024-001",
    "What is our AML/KYC policy for high-risk customers?",
    "What transaction monitoring rules detect account takeover?",
    "What were the total losses from the synthetic identity fraud ring?",
    "How does the fraud risk scoring model work?",
    "What are the chargeback reason codes for Visa?",
    "What are the top CNP fraud patterns identified in 2023?",
]

with st.expander("Example Questions", expanded=False):
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        col = cols[i % 2]
        if col.button(q, key=f"example_{i}", use_container_width=True):
            st.session_state.pending_question = q

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources", expanded=False):
                for src in message["sources"]:
                    source_name = Path(src["source"]).stem.replace("_", " ").title()
                    st.markdown(
                        f'<div class="source-box"><strong>{source_name}</strong><br>{src["content"]}</div>',
                        unsafe_allow_html=True,
                    )

# Handle input
user_input = st.chat_input("Ask about fraud investigations, policies, or cases...")

# Check for pending question from example buttons
if "pending_question" in st.session_state:
    user_input = st.session_state.pending_question
    del st.session_state.pending_question

if user_input:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching fraud investigation documents..."):
            result = query(chain, user_input)

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("Sources", expanded=False):
                for src in result["sources"]:
                    source_name = Path(src["source"]).stem.replace("_", " ").title()
                    st.markdown(
                        f'<div class="source-box"><strong>{source_name}</strong><br>{src["content"]}</div>',
                        unsafe_allow_html=True,
                    )

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
