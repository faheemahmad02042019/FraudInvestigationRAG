"""
Document Ingestion Script
Run this once to load fraud investigation documents into ChromaDB.

Usage:
    python ingest.py
"""

import os
import shutil
from dotenv import load_dotenv

load_dotenv()

from app.config import VECTORSTORE_DIR
from app.document_loader import load_and_split
from app.rag_engine import create_vectorstore


def main():
    # Clear existing vector store
    if VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)
        print(f"Cleared existing vector store at {VECTORSTORE_DIR}")

    # Load and split documents
    chunks = load_and_split()

    # Create vector store
    vectorstore = create_vectorstore(chunks)

    # Verify
    count = vectorstore._collection.count()
    print(f"\nIngestion complete! {count} chunks stored in ChromaDB.")
    print(f"Vector store location: {VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
