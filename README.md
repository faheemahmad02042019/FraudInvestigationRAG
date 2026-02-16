# Fraud Investigation RAG Chatbot

An AI-powered chatbot that enables fraud analysts, compliance officers, and investigators to query fraud investigation documents, policies, and case files using natural language. Built with Retrieval-Augmented Generation (RAG) to provide accurate, source-grounded answers.

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│   Streamlit  │────▶│   LangChain RAG  │────▶│   OpenAI    │
│   Chat UI    │◀────│   Pipeline       │◀────│   GPT-4     │
└──────────────┘     └────────┬─────────┘     └─────────────┘
                              │
                     ┌────────▼─────────┐     ┌─────────────┐
                     │    ChromaDB      │◀────│   OpenAI    │
                     │  Vector Store    │     │  Embeddings │
                     └──────────────────┘     └─────────────┘
```

**How it works:**
1. Fraud investigation documents are chunked and embedded into a ChromaDB vector store
2. User questions are embedded and used to retrieve the most relevant document chunks
3. Retrieved context is passed to GPT-4 along with the question
4. GPT-4 generates a grounded answer with source attribution

## Features

- **Natural Language Querying** — Ask questions about fraud cases, policies, and procedures in plain English
- **Source Attribution** — Every answer includes the source documents used, so analysts can verify and trace information
- **Conversational Memory** — Follow-up questions maintain context from the conversation
- **10 Fraud Domain Documents** — Investigation reports, compliance policies, SAR guidelines, transaction monitoring rules, and more
- **RAG Validation Suite** — Automated tests verify factual accuracy, source attribution, and hallucination resistance

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | OpenAI GPT-4 |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | ChromaDB (local, persistent) |
| RAG Framework | LangChain |
| UI | Streamlit |
| Containerization | Docker + docker-compose |
| Testing | pytest |

## Document Corpus

The system includes 10 synthetic fraud investigation documents:

| # | Document | Description |
|---|----------|-------------|
| 1 | Credit Card Fraud Case 2024-001 | CNP fraud investigation — $47.8K loss via phishing |
| 2 | Account Takeover Case 2024-002 | ATO via credential stuffing + SIM swap — $128K attempted |
| 3 | Synthetic Identity Fraud Case 2024-003 | Fraud ring with 12 synthetic identities — $892K total losses |
| 4 | Fraud Investigation Procedures | Standardized investigation process and documentation standards |
| 5 | SAR Filing Guidelines | Suspicious Activity Report thresholds, process, and templates |
| 6 | AML/KYC Compliance Policy | Customer identification, due diligence, and risk rating |
| 7 | Transaction Monitoring Rules | Real-time fraud detection and batch AML monitoring rules |
| 8 | CNP Fraud Pattern Analysis | Card-not-present fraud trends and attack vectors for FY2023 |
| 9 | Chargeback Management Procedures | Dispute lifecycle, reason codes, and liability shift rules |
| 10 | Fraud Risk Scoring Model | ML model documentation — XGBoost, 127 features, 0.967 AUC |

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key

### Installation

```bash
git clone https://github.com/faheemahmad/FraudInvestigationRAG.git
cd FraudInvestigationRAG

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Ingest Documents

```bash
python ingest.py
```

This loads, chunks, and embeds all fraud documents into the ChromaDB vector store.

### Run the Chatbot

```bash
streamlit run app/chatbot.py
```

Open http://localhost:8501 in your browser.

### Docker

```bash
# Set your API key
export OPENAI_API_KEY=sk-your-key-here

# Build and run
docker-compose up --build
```

## Example Queries

| Query | What It Demonstrates |
|-------|---------------------|
| "What are the steps for filing a SAR?" | Policy retrieval |
| "Summarize the findings of Case #2024-001" | Case investigation lookup |
| "What is our AML policy for high-risk customers?" | Compliance policy querying |
| "What transaction monitoring rules detect account takeover?" | Technical rule lookup |
| "What were the total losses from the synthetic identity fraud ring?" | Quantitative fact extraction |
| "How does the fraud risk scoring model work?" | Model documentation querying |
| "What are the chargeback reason codes for Visa?" | Reference data lookup |

## RAG Validation

The test suite (`tests/test_rag.py`) validates the RAG pipeline across three dimensions:

### 1. Factual Accuracy
Tests verify that answers contain correct facts from source documents:
- Dollar amounts (e.g., "$47,892.31" for Case 2024-001)
- Thresholds (e.g., "$5,000" SAR filing threshold)
- Model metrics (e.g., "0.967" AUC-ROC)
- Fraud types and attack vectors

### 2. Source Attribution
Tests confirm the correct source documents are retrieved for each query type:
- Case-specific queries retrieve the matching investigation report
- Policy questions retrieve the relevant policy document
- SAR queries retrieve the SAR guidelines

### 3. Hallucination Resistance
Tests verify the model does not fabricate information:
- Queries about non-existent cases (e.g., "Case 2024-099") produce "not found" responses
- Out-of-scope questions (e.g., "IT infrastructure vendor") are handled gracefully

### Running Tests

```bash
# Unit tests (no API key needed)
pytest tests/test_rag.py -v -k "not RAGValidation"

# Full suite including live RAG validation (requires API key + ingested vector store)
pytest tests/test_rag.py -v
```

## Project Structure

```
FraudInvestigationRAG/
├── app/
│   ├── chatbot.py           # Streamlit chat interface
│   ├── rag_engine.py        # LangChain RAG pipeline + ChromaDB
│   ├── document_loader.py   # Document loading and chunking
│   └── config.py            # Configuration constants
├── data/documents/          # 10 synthetic fraud documents
├── vectorstore/             # ChromaDB persistent storage (gitignored)
├── tests/test_rag.py        # Unit + RAG validation tests
├── ingest.py                # Document ingestion script
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Faheem Ahmad**
