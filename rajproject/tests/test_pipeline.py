from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.loaders import load_document
from src.chunkers import fixed_size_chunk, header_based_chunk
from src.indexing import reciprocal_rank_fusion, sparse_retrieve, build_bm25_index
from src.llm_utils import get_provider, get_default_model, parse_json_response
from src.verification import verify_citations
from src.pipeline import answer_with_confidence


SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def test_load_all_sample_formats():
    for filename in ["sample1.txt", "sample2.md", "sample3.pdf", "sample4.html"]:
        docs = load_document(str(SAMPLE_DIR / filename))
        assert len(docs) > 0
        assert all("text" in d and d["source"] == filename for d in docs)


def test_unsupported_extension_raises():
    with pytest.raises(ValueError):
        load_document("example.docx")


def test_header_and_fixed_chunking():
    docs = load_document(str(SAMPLE_DIR / "sample2.md"))
    header_chunks = header_based_chunk(docs)
    fixed_chunks = fixed_size_chunk(docs, chunk_size=200, overlap=20)
    assert len(header_chunks) >= 10
    assert all(c["strategy"] == "header_based" for c in header_chunks)
    assert len(fixed_chunks) > len(header_chunks)
    assert all(c["strategy"] == "fixed_size" for c in fixed_chunks)


def test_sparse_retrieve_and_rrf_fusion():
    chunks = [
        {"text": "Predictive maintenance reduces unplanned machine downtime.", "source": "a.txt", "section": "7"},
        {"text": "Barcodes track materials, batches, and serial numbers.", "source": "b.txt", "section": "6"},
        {"text": "Audit trail logs actor, action, and timestamp.", "source": "c.txt", "section": "11"},
    ]
    bm25, indexed = build_bm25_index(chunks)
    sparse = sparse_retrieve("predictive maintenance downtime", bm25, indexed, top_k=2)
    assert sparse[0]["text"].startswith("Predictive maintenance")

    dense = [{"text": chunks[1]["text"], "metadata": chunks[1], "score": 0.1}]
    fused = reciprocal_rank_fusion(dense, sparse)
    assert len(fused) >= 2
    assert fused[0]["rrf_score"] > 0


def test_llm_provider_defaults(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert get_provider() == "gemini"
    assert get_default_model("primary") == "gemini-4-hydrogen"
    assert get_default_model("fast") == "gemini-3.5-flash-lite"


def test_parse_json_response_strips_fences():
    raw = "```json\n{\"verdicts\": [{\"claim_index\": 0, \"verdict\": \"supported\"}]}\n```"
    parsed = parse_json_response(raw)
    assert parsed["verdicts"][0]["verdict"] == "supported"


def test_verify_citations_supports_fullwidth_brackets():
    sources = [{"text": "Predictive maintenance anticipates failures before breakdown."}]
    with patch("src.verification.generate_text") as mock_gen:
        mock_gen.return_value = '{"verdicts": [{"claim_index": 0, "verdict": "supported", "reason": "Direct match"}]}'
        result = verify_citations("Predictive maintenance anticipates failures【1】.", sources)
    assert result["all_supported"] is True
    assert result["claims"][0]["citations"] == [1]


def test_answer_with_confidence_declined():
    chunks = [{"text": "The platform tracks production metrics.", "metadata": {"source": "s.txt", "section": "5"}}]
    with patch("src.generation.generate_text", return_value="The sources do not specify the CEO's name."), \
         patch("src.pipeline.generate_text", return_value="DECLINED"):
        res = answer_with_confidence("Who is the CEO?", chunks)
    assert res["confidence"] == "not_applicable"
    assert res["verification"] is None


def test_answer_with_confidence_high():
    chunks = [{"text": "The platform supports descriptive, diagnostic, predictive, and prescriptive analytics.", "metadata": {"source": "s.txt", "section": "12"}}]
    with patch("src.generation.generate_text", return_value="The platform supports descriptive, diagnostic, predictive, and prescriptive analytics [1]."), \
         patch("src.pipeline.generate_text", return_value="ATTEMPTED"), \
         patch("src.verification.generate_text", return_value='{"verdicts": [{"claim_index": 0, "verdict": "supported", "reason": "Explicitly stated"}]}'):
        res = answer_with_confidence("What four types of analytics are supported?", chunks)
    assert res["confidence"] == "high"
    assert res["verification"]["all_supported"] is True


def test_api_health_and_documents_endpoints():
    import api
    client = TestClient(api.app)
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["app"] == "Hybrid RAG Studio"
    assert body["status"] == "ok"

    docs = client.get("/v1/documents")
    assert docs.status_code == 200
    assert docs.json()["count"] >= 4
