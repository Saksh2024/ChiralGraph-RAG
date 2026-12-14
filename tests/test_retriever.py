"""
tests/test_retriever.py
───────────────────────
Tests for the Think-on-Graph hybrid retriever and pharmacological reasoner.
"""

import pytest
from src.engine import ThinkOnGraphRetriever, PharmacologicalReasoner


@pytest.fixture
def retriever():
    return ThinkOnGraphRetriever()


@pytest.fixture
def reasoner():
    return PharmacologicalReasoner(llm_provider="mock")


def test_retriever_thalidomide_dossier(retriever):
    dossier = retriever.retrieve(query="What is the teratogenic risk of (S)-thalidomide?")
    assert dossier.resolved_compound == "Thalidomide"
    assert dossier.target_chirality == "S"
    assert len(dossier.literature_evidence) > 0
    assert dossier.guardrail.passed is True
    assert dossier.stereochemical_guardrail_status.startswith("VERIFIED")


def test_reasoner_sar_report_generation(retriever, reasoner):
    dossier = retriever.retrieve(query="Evaluate citalopram enantiomer binding profiles and hERG cardiac liabilities.")
    report = reasoner.generate_dossier(dossier)
    assert report.compound_name == "Citalopram"
    assert len(report.target_affinity_breakdown) > 0
    assert report.verification_guardrail_passed is True   # computed from the evidence, see tests below
    assert len(report.medicinal_chemistry_recommendations) >= 2


# ── The guardrail result is computed from the evidence, not a constant ──────

def test_racemate_chunks_are_kept_but_flagged(retriever):
    dossier = retriever.retrieve(query="What is the teratogenic risk of (S)-thalidomide?", top_k_lit=4)
    by_id = {c.chunk.chunk_id: c for c in dossier.literature_evidence}
    assert by_id["LIT_THAL_001"].isomer_match == "exact"
    assert by_id["LIT_THAL_003"].isomer_match == "racemate"      # RS chunk is returned, not dropped
    assert dossier.guardrail.passed is True                       # a flag does not fail the dossier
    assert any("LIT_THAL_003" in f and "racemate" in f for f in dossier.guardrail.flags)
    assert "LIT_THAL_002" not in by_id                            # the (R) chunk is still filtered out


def test_flags_reach_the_report_and_literature_list(retriever, reasoner):
    report = reasoner.generate_dossier(retriever.retrieve("Is (S)-thalidomide safe for sedation?"))
    assert report.guardrail_flags
    assert {e["isomer_match"] for e in report.literature_evidence} >= {"exact", "racemate"}


def test_query_naming_no_known_drug_fails_the_guardrail(retriever, reasoner):
    dossier = retriever.retrieve("What does the mystery compound zorbanil do to (R) receptors?", chirality="R")
    assert dossier.guardrail.passed is False
    assert "compound_named_in_query" in dossier.guardrail.failed
    assert dossier.stereochemical_guardrail_status.startswith("NOT VERIFIED")
    assert reasoner.generate_dossier(dossier).verification_guardrail_passed is False


def test_reasoner_rechecks_a_dossier_whose_evidence_was_altered(retriever, reasoner):
    from src.vector import ScoredChunk, get_default_literature_corpus
    dossier = retriever.retrieve("Is (S)-ketamine more potent at NMDA receptors?")
    assert reasoner.generate_dossier(dossier).verification_guardrail_passed is True

    corpus = {c.chunk_id: c for c in get_default_literature_corpus()}
    dossier.literature_evidence = [ScoredChunk(chunk=corpus["LIT_CET_001"], score=1.0)]   # other drug, (R) tag
    report = reasoner.generate_dossier(dossier)
    assert report.verification_guardrail_passed is False
    assert report.guardrail_checks["literature_same_compound"] is False
    assert report.guardrail_checks["literature_isomer_ok"] is False


def test_empty_evidence_does_not_count_as_verified(retriever):
    dossier = retriever.retrieve("Is (S)-ketamine more potent at NMDA receptors?")
    dossier.literature_evidence = []
    from src.engine import evaluate_guardrails
    result = evaluate_guardrails(dossier)
    assert result.passed is False and result.failed == ["evidence_present"]
