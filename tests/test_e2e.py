"""
End-to-end integration test — calls the live /query endpoint.

Usage:
    export LLM_API_KEY="sk-..."
    export LLM_BASE_URL="https://api.openai.com/v1"
    export LLM_MODEL="gpt-4o-mini"
    pytest tests/test_e2e.py -v -s

Requires a running server:
    python main.py
"""

import os
import pytest
import httpx

BASE_URL = os.getenv("TEST_BASE_URL", "http://localhost:8000")


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=BASE_URL, timeout=180) as c:
        yield c


def _skip_if_no_key():
    if not os.getenv("LLM_API_KEY"):
        pytest.skip("LLM_API_KEY not set — skipping live integration test")


class TestHealth:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "model" in data


class TestQuery:
    def test_query_returns_report(self, client):
        """Full pipeline: search → read → analyze → report."""
        _skip_if_no_key()

        r = client.post("/query", json={
            "query": "recent advances in mixture of experts (MoE) for LLMs",
            "max_papers": 3,
        })
        assert r.status_code == 200
        data = r.json()

        # Structural checks
        assert data["query"] == "recent advances in mixture of experts (MoE) for LLMs"
        assert len(data["report"]) > 200, "Report seems too short"

        # Content quality checks
        report = data["report"].lower()
        assert any(kw in report for kw in ["moe", "mixture", "expert", "sparse"]), \
            "Report doesn't seem to be about MoE"

        # Print for manual inspection
        print(f"\n{'='*60}")
        print(f"QUERY: {data['query']}")
        print(f"REPORT ({len(data['report'])} chars):")
        print(data["report"][:2000])
        print(f"{'='*60}\n")

    def test_query_with_model_override(self, client):
        """Model override via request."""
        _skip_if_no_key()

        r = client.post("/query", json={
            "query": "transformer attention mechanisms survey",
            "max_papers": 2,
            "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        })
        assert r.status_code == 200
        assert len(r.json()["report"]) > 100


class TestStream:
    def test_stream_returns_chunks(self, client):
        """Streaming endpoint yields incremental updates."""
        _skip_if_no_key()

        with client.stream("POST", "/query/stream", json={
            "query": "RLHF for large language models",
            "max_papers": 2,
        }) as r:
            assert r.status_code == 200
            chunks = []
            for line in r.iter_lines():
                if line.startswith("data: "):
                    chunk = line[6:]
                    if chunk == "[DONE]":
                        break
                    chunks.append(chunk)
                    print(f"  CHUNK: {chunk[:80]}...")

            assert len(chunks) > 1, "Should receive multiple status updates"
            # Last chunk should contain the report
            assert len(chunks[-1]) > 200, "Final chunk should contain the report"


class TestErrorHandling:
    def test_short_query(self, client):
        """Query too short should 422."""
        r = client.post("/query", json={"query": "hi"})
        assert r.status_code == 422

    def test_empty_query(self, client):
        r = client.post("/query", json={"query": ""})
        assert r.status_code == 422

    def test_invalid_max_papers(self, client):
        r = client.post("/query", json={"query": "test", "max_papers": 0})
        assert r.status_code == 422
