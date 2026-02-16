from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from app.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHAT_MODEL,
    VECTORSTORE_DIR,
    COLLECTION_NAME,
    RETRIEVAL_K,
)

SYSTEM_TEMPLATE = """You are a Fraud Investigation Assistant — an AI analyst that helps fraud investigators, compliance officers, and analysts query investigation documents, policies, and case files.

Use the following retrieved context to answer the user's question. Be specific, cite document names or case numbers when available, and provide actionable information.

If the answer is not found in the context, clearly state that the information is not available in the loaded documents and suggest what type of document might contain the answer.

Context:
{context}"""


def get_embeddings():
    """Create OpenAI embeddings instance."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )


def get_vectorstore():
    """Load the persisted ChromaDB vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(VECTORSTORE_DIR),
    )


def create_vectorstore(chunks):
    """Create a new ChromaDB vector store from document chunks."""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_DIR),
    )
    print(f"Created vector store with {len(chunks)} chunks at {VECTORSTORE_DIR}")
    return vectorstore


class RAGChain:
    """Conversational RAG chain with message history and source tracking."""

    def __init__(self):
        self.vectorstore = get_vectorstore()
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVAL_K},
        )
        self.llm = ChatOpenAI(
            model_name=CHAT_MODEL,
            temperature=0,
            openai_api_key=OPENAI_API_KEY,
        )
        self.chat_history: list = []
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_TEMPLATE),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def invoke(self, inputs: dict) -> dict:
        question = inputs["question"]

        # Retrieve relevant documents
        docs = self.retriever.invoke(question)

        # Format context from retrieved docs
        context = "\n\n---\n\n".join(doc.page_content for doc in docs)

        # Run the chain
        answer = self.chain.invoke({
            "context": context,
            "chat_history": self.chat_history[-10:],  # last 5 exchanges
            "question": question,
        })

        # Update chat history
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        return {
            "answer": answer,
            "source_documents": docs,
        }


def get_rag_chain():
    """Build the conversational RAG chain."""
    return RAGChain()


def query(chain, question: str) -> dict:
    """Run a query against the RAG chain and return answer + sources."""
    result = chain.invoke({"question": question})
    sources = []
    for doc in result.get("source_documents", []):
        source_name = doc.metadata.get("source", "Unknown")
        sources.append({
            "source": source_name,
            "content": doc.page_content[:300] + "...",
        })
    return {
        "answer": result["answer"],
        "sources": sources,
    }
