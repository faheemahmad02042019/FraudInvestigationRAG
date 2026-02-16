import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "documents"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ChromaDB
COLLECTION_NAME = "fraud_documents"

# Retrieval
RETRIEVAL_K = 4
