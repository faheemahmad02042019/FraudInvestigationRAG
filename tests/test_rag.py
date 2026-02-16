"""
Tests for the Fraud Investigation RAG Chatbot.

Includes:
- Unit tests for document loading and chunking
- Integration tests for the RAG pipeline
- RAG validation tests to verify response correctness against known ground truth
"""

import os
import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from app.document_loader import load_documents, split_documents, load_and_split


# ============================================================
# Document Loading Tests
# ============================================================

class TestDocumentLoader:
    def test_data_directory_exists(self):
        assert DATA_DIR.exists(), f"Data directory not found: {DATA_DIR}"

    def test_documents_present(self):
        docs = list(DATA_DIR.glob("*.txt"))
        assert len(docs) == 10, f"Expected 10 documents, found {len(docs)}"

    def test_load_documents(self):
        docs = load_documents()
        assert len(docs) == 10
        for doc in docs:
            assert doc.page_content, "Document content should not be empty"
            assert "source" in doc.metadata

    def test_document_filenames(self):
        expected_prefixes = [f"{i:02d}_" for i in range(1, 11)]
        files = sorted([f.name for f in DATA_DIR.glob("*.txt")])
        for prefix in expected_prefixes:
            assert any(f.startswith(prefix) for f in files), f"Missing document with prefix {prefix}"

    def test_split_documents(self):
        docs = load_documents()
        chunks = split_documents(docs)
        assert len(chunks) > len(docs), "Chunking should produce more chunks than documents"
        for chunk in chunks:
            assert len(chunk.page_content) <= CHUNK_SIZE + 50  # small tolerance for split boundaries

    def test_chunk_overlap(self):
        docs = load_documents()
        chunks = split_documents(docs, chunk_size=500, chunk_overlap=100)
        # Verify chunks from the same document have overlapping content
        doc_chunks = [c for c in chunks if "01_credit_card" in c.metadata.get("source", "")]
        if len(doc_chunks) >= 2:
            # Adjacent chunks should share some content due to overlap
            c1_end = doc_chunks[0].page_content[-100:]
            c2_start = doc_chunks[1].page_content[:200]
            # At least some overlap text should appear in next chunk
            overlap_words = set(c1_end.split()) & set(c2_start.split())
            assert len(overlap_words) > 0, "Adjacent chunks should have overlapping content"

    def test_load_and_split(self):
        chunks = load_and_split()
        assert len(chunks) > 0


# ============================================================
# Document Content Tests
# ============================================================

class TestDocumentContent:
    """Verify that key content exists in the source documents."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.docs = {doc.metadata["source"]: doc.page_content for doc in load_documents()}

    def test_case_2024_001_content(self):
        doc = [v for k, v in self.docs.items() if "01_credit_card" in k][0]
        assert "2024-001" in doc
        assert "Robert" in doc and "Kinsley" in doc
        assert "$47,892.31" in doc
        assert "phishing" in doc.lower()

    def test_case_2024_002_content(self):
        doc = [v for k, v in self.docs.items() if "02_account_takeover" in k][0]
        assert "2024-002" in doc
        assert "Angela" in doc and "Torres" in doc
        assert "$128,450" in doc
        assert "SIM swap" in doc

    def test_case_2024_003_content(self):
        doc = [v for k, v in self.docs.items() if "03_synthetic_identity" in k][0]
        assert "2024-003" in doc
        assert "$892,000" in doc
        assert "bust-out" in doc.lower() or "bust out" in doc.lower()

    def test_sar_guidelines_content(self):
        doc = [v for k, v in self.docs.items() if "05_sar" in k][0]
        assert "FinCEN" in doc
        assert "$5,000" in doc
        assert "30 calendar days" in doc

    def test_aml_policy_content(self):
        doc = [v for k, v in self.docs.items() if "06_aml" in k][0]
        assert "Know Your Customer" in doc or "KYC" in doc
        assert "Enhanced Due Diligence" in doc or "EDD" in doc


# ============================================================
# RAG Validation Tests — Ground Truth Correctness
# ============================================================

@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — skipping live RAG tests",
)
class TestRAGValidation:
    """
    Validate that the RAG pipeline returns correct, grounded answers
    by comparing responses against known ground truth from the documents.

    These tests verify:
    1. Factual accuracy — answers contain correct facts from source documents
    2. Source attribution — relevant source documents are retrieved
    3. No hallucination — answers don't fabricate information not in documents
    """

    @pytest.fixture(autouse=True, scope="class")
    def setup_chain(self, request):
        from app.rag_engine import get_rag_chain
        request.cls.chain = get_rag_chain()

    def _query(self, question):
        from app.rag_engine import query
        return query(self.chain, question)

    # --- Factual Accuracy Tests ---

    def test_case_001_total_loss(self):
        """Verify correct dollar amount for Case 2024-001."""
        result = self._query("What was the total unauthorized amount in case 2024-001?")
        assert "$47,892" in result["answer"], \
            f"Expected $47,892.31 in answer, got: {result['answer'][:200]}"

    def test_case_001_fraud_type(self):
        """Verify correct fraud type identification."""
        result = self._query("What type of fraud was case 2024-001?")
        answer_lower = result["answer"].lower()
        assert "credit card" in answer_lower or "card-not-present" in answer_lower or "cnp" in answer_lower, \
            f"Expected credit card / CNP fraud, got: {result['answer'][:200]}"

    def test_case_002_attack_vector(self):
        """Verify correct attack vector for Case 2024-002."""
        result = self._query("How did the attacker gain access in case 2024-002?")
        answer_lower = result["answer"].lower()
        assert "credential stuffing" in answer_lower or "sim swap" in answer_lower, \
            f"Expected credential stuffing/SIM swap, got: {result['answer'][:200]}"

    def test_case_003_total_ring_losses(self):
        """Verify correct total losses for the synthetic identity fraud ring."""
        result = self._query("What were the total losses from the synthetic identity fraud ring in case 2024-003?")
        assert "$892,000" in result["answer"] or "892,000" in result["answer"], \
            f"Expected $892,000 in answer, got: {result['answer'][:200]}"

    def test_sar_filing_threshold(self):
        """Verify correct SAR filing threshold."""
        result = self._query("What is the dollar threshold for filing a SAR?")
        assert "$5,000" in result["answer"], \
            f"Expected $5,000 threshold in answer, got: {result['answer'][:200]}"

    def test_sar_filing_deadline(self):
        """Verify correct SAR filing deadline."""
        result = self._query("What is the deadline for filing a SAR after detection?")
        assert "30" in result["answer"] and "day" in result["answer"].lower(), \
            f"Expected 30 days in answer, got: {result['answer'][:200]}"

    def test_fraud_model_auc(self):
        """Verify correct model performance metric."""
        result = self._query("What is the AUC-ROC of the fraud risk scoring model?")
        assert "0.967" in result["answer"] or "96.7" in result["answer"], \
            f"Expected AUC 0.967 in answer, got: {result['answer'][:200]}"

    def test_edd_triggers(self):
        """Verify Enhanced Due Diligence triggers are correctly identified."""
        result = self._query("When is Enhanced Due Diligence required under our AML policy?")
        answer_lower = result["answer"].lower()
        assert "pep" in answer_lower or "politically exposed" in answer_lower, \
            f"Expected PEP mention in EDD answer, got: {result['answer'][:200]}"

    # --- Source Attribution Tests ---

    def test_source_attribution_case_001(self):
        """Verify correct source document is retrieved for Case 2024-001 queries."""
        result = self._query("Tell me about case 2024-001")
        source_files = [s["source"] for s in result["sources"]]
        assert any("01_credit_card" in s for s in source_files), \
            f"Expected 01_credit_card in sources, got: {source_files}"

    def test_source_attribution_sar(self):
        """Verify SAR document is retrieved for SAR-related queries."""
        result = self._query("How do I file a SAR?")
        source_files = [s["source"] for s in result["sources"]]
        assert any("05_sar" in s for s in source_files), \
            f"Expected 05_sar in sources, got: {source_files}"

    def test_source_attribution_aml(self):
        """Verify AML policy document is retrieved for AML queries."""
        result = self._query("What is our KYC policy?")
        source_files = [s["source"] for s in result["sources"]]
        assert any("06_aml" in s for s in source_files), \
            f"Expected 06_aml in sources, got: {source_files}"

    # --- Hallucination Guard Tests ---

    def test_no_hallucination_unknown_case(self):
        """Verify the model doesn't fabricate details for a non-existent case."""
        result = self._query("What happened in case 2024-099?")
        answer_lower = result["answer"].lower()
        assert any(phrase in answer_lower for phrase in [
            "not found", "not available", "no information", "don't have",
            "do not have", "no case", "not in", "cannot find", "no record",
        ]), f"Expected 'not found' response for non-existent case, got: {result['answer'][:200]}"

    def test_no_hallucination_unrelated_topic(self):
        """Verify the model doesn't fabricate answers for out-of-scope questions."""
        result = self._query("What is the institution's IT infrastructure vendor?")
        answer_lower = result["answer"].lower()
        assert any(phrase in answer_lower for phrase in [
            "not found", "not available", "no information", "don't have",
            "do not have", "not in", "cannot find", "not mentioned",
            "does not contain", "not covered",
        ]), f"Expected 'not available' for out-of-scope question, got: {result['answer'][:200]}"


# ============================================================
# Config Tests
# ============================================================

class TestConfig:
    def test_chunk_size_reasonable(self):
        assert 500 <= CHUNK_SIZE <= 2000

    def test_chunk_overlap_less_than_size(self):
        assert CHUNK_OVERLAP < CHUNK_SIZE

    def test_data_dir_path(self):
        assert DATA_DIR.name == "documents"
