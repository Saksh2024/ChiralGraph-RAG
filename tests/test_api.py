"""
tests/test_api.py
─────────────────
Integration tests for FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_root_ui_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "ChiralGraph-RAG" in response.text
    assert "3Dmol" in response.text


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["project"] == "ChiralGraph-RAG"


def test_cheminformatics_analyze():
    response = client.post(
        "/api/v1/cheminformatics/analyze",
        json={"smiles": "O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1", "generate_3d": True, "num_conformers": 4},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["molecular_formula"] == "C13H10N2O4"
    assert data["total_stereocenters"] == 1
    assert data["conformer_count"] > 0


def test_graph_drug_endpoint():
    response = client.get("/api/v1/graph/drug/Thalidomide")
    assert response.status_code == 200
    data = response.json()
    assert data["isomer_count"] == 2


def test_rag_query_endpoint():
    response = client.post(
        "/api/v1/rag/query",
        json={"query": "Is (S)-thalidomide safe for sedation?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["compound_name"] == "Thalidomide"
    assert data["verification_guardrail_passed"] is True
    assert all(data["guardrail_checks"].values())
    assert data["literature_evidence"]


def test_rag_query_for_unknown_drug_is_not_verified():
    response = client.post("/api/v1/rag/query", json={"query": "What does zorbanil do to (R) receptors?", "chirality": "R"})
    assert response.status_code == 200
    data = response.json()
    assert data["verification_guardrail_passed"] is False
    assert data["guardrail_checks"]["compound_named_in_query"] is False


def test_evaluation_benchmark_endpoint():
    response = client.get("/api/v1/evaluation/benchmark")
    assert response.status_code == 200
    data = response.json()
    assert data["total_benchmark_queries"] > 0
    assert "metrics" in data


def test_presets_cover_every_benchmark_drug():
    response = client.get("/api/v1/presets")
    assert response.status_code == 200
    presets = response.json()
    assert len(presets) >= 12
    keys = {p["key"] for p in presets}
    assert {"thalidomide", "fluoxetine", "bupivacaine", "amisulpride"} <= keys
    for p in presets:
        assert p["queryR"] and p["queryS"] and p["smilesR"] and p["smilesS"], p["key"]
