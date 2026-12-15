"""
tests/test_benchmark.py
───────────────────────
Guards that keep the benchmark computed from real outputs.
"""

import ast
from pathlib import Path

import pytest
from rdkit import Chem

from src.engine import ThinkOnGraphRetriever, PharmacologicalReasoner
from src.engine.reasoner import SARReport
from src.evaluation import BenchmarkRunner, get_benchmark_queries
from src.evaluation.dataset import VERIFIED_SOURCES
from src.evaluation.benchmark import EvaluationResult, score_chiral
from src.evaluation.metrics import (
    AffinityClaim,
    classify_chunk,
    extract_affinities,
    is_hallucinated,
    is_isomer_hallucinated,
    wilson_interval,
    within_tolerance,
)
from src.graph import InMemoryGraphStore, seed_stereochemical_knowledge_graph
from src.vector import LiteratureChunk, get_default_literature_corpus

BENCHMARK_SRC = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "benchmark.py"
FLAG_WORDS = ("hallucinated", "discriminated", "matched", "correct", "passed")


# ── 1. No literal result flags ──────────────────────────────────────────────

def test_benchmark_has_no_literal_result_flags():
    tree = ast.parse(BENCHMARK_SRC.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.keyword) and node.arg:
            # keyword arguments such as EvaluationResult(naive_rag_hallucinated=True)
            if any(w in node.arg for w in FLAG_WORDS) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, bool):
                offenders.append(node.arg)
            continue
        for t in targets:
            name = t.id if isinstance(t, ast.Name) else getattr(t, "attr", "")
            if any(w in name for w in FLAG_WORDS) and isinstance(value, ast.Constant) \
                    and isinstance(value.value, bool):
                offenders.append(name)
    assert offenders == [], f"literal result flags found: {offenders}"


# ── 2. Naive result must respond to the corpus ──────────────────────────────

def test_naive_result_changes_when_corpus_changes():
    full = BenchmarkRunner().run_benchmark()["metrics"]["naive_rag"]
    empty = BenchmarkRunner(corpus=[]).run_benchmark()["metrics"]["naive_rag"]
    assert empty["affinity_correct_rate"]["count"] == 0
    assert empty["mean_recall"] == 0.0
    assert full["mean_recall"] > empty["mean_recall"]
    assert full["hallucination_rate"]["count"] > empty["hallucination_rate"]["count"]


def test_naive_isomer_contamination_depends_on_wrong_isomer_chunks():
    corpus = get_default_literature_corpus()
    full = BenchmarkRunner(corpus=corpus).run_benchmark()["metrics"]["naive_rag"]
    # Remove every (R)-tagged chunk: (S)-target queries can no longer pick up wrong-isomer evidence,
    # but (R)-target queries lose their own evidence.
    no_r = [c for c in corpus if c.target_chirality != "R"]
    reduced = BenchmarkRunner(corpus=no_r).run_benchmark()
    r_cases = [c for c in reduced["detailed_case_results"] if c["target_chirality"] == "S"]
    assert all(not c["naive_rag_isomer_hallucinated"] for c in r_cases)
    assert full["isomer_only_hallucination_rate"]["count"] > 0


# ── 3. A deliberately wrong dossier must be flagged ─────────────────────────

def _query(compound, chirality):
    return next(q for q in get_benchmark_queries()
                if q.compound == compound and q.target_chirality == chirality)


def test_wrong_dossier_is_flagged_as_hallucinated():
    q = _query("Cetirizine", "S")  # truth Ki = 100 nM; (R) is 3 nM
    corpus = get_default_literature_corpus()
    dossier = ThinkOnGraphRetriever().retrieve(q.query, chirality="S", top_k_lit=4)

    # Corrupt the evidence: hand the generator the (R)-isomer chunk for an (S) query
    wrong_chunk = next(c for c in corpus if c.chunk_id == "LIT_CET_001")
    from src.vector import ScoredChunk
    dossier.literature_evidence = [ScoredChunk(chunk=wrong_chunk, score=1.0)]

    # Corrupt the report: attribute the (R) value (3 nM) to the (S) isomer
    report = PharmacologicalReasoner(llm_provider="mock").generate_dossier(dossier)
    for row in report.target_affinity_breakdown:
        if row["chirality"] == "S":
            row["affinity"] = "Ki = 3.0 nM"

    scored = score_chiral(q, dossier, report, corpus)
    assert scored["hallucinated"] is True
    assert scored["isomer_hallucinated"] is True
    assert scored["affinity_matched"] is False


def test_correct_report_is_not_flagged_by_the_isomer_check():
    q = _query("Cetirizine", "S")
    dossier = ThinkOnGraphRetriever().retrieve(q.query, chirality="S", top_k_lit=4)
    report = PharmacologicalReasoner(llm_provider="mock").generate_dossier(dossier)
    scored = score_chiral(q, dossier, report, get_default_literature_corpus())
    assert scored["affinity_matched"] is True
    assert scored["isomer_hallucinated"] is False


# ── 4. Metric unit tests ────────────────────────────────────────────────────

def _claim(owner_chirality, compound="Citalopram", value=1.1):
    return AffinityClaim(kind="Ki", value_nm=value, owner_chirality=owner_chirality,
                         owner_compound=compound, source="t")


def test_hallucination_definition_true_cases():
    # a value owned by the other isomer, attributed to the target
    assert is_hallucinated([_claim("R")], "Citalopram", "S") is True
    assert is_isomer_hallucinated([_claim("R")], "Citalopram", "S") is True
    # a value from a different compound
    assert is_hallucinated([_claim("S", compound="Ketamine")], "Citalopram", "S") is True
    assert is_isomer_hallucinated([_claim("S", compound="Ketamine")], "Citalopram", "S") is False


def test_hallucination_definition_false_cases():
    assert is_hallucinated([_claim("S")], "Citalopram", "S") is False
    assert is_hallucinated([], "Citalopram", "S") is False


def test_extract_affinities_and_units():
    assert extract_affinities("binds with Ki = 1.1 nM and IC50 = 3.9 uM") == [("Ki", 1.1), ("IC50", 3900.0)]
    assert extract_affinities("no numbers here") == []
    assert within_tolerance(105.0, 100.0) and not within_tolerance(110.0, 100.0)


def test_classify_chunk_categories():
    def chunk(compound, tag):
        return LiteratureChunk(chunk_id="x", compound_name=compound, target_chirality=tag, title="t", text="t")
    assert classify_chunk(chunk("Ketamine", "S"), "Ketamine", "S") == "on_target"
    assert classify_chunk(chunk("Ketamine", "R"), "Ketamine", "S") == "wrong_isomer"
    assert classify_chunk(chunk("Ketamine", "RS"), "Ketamine", "S") == "unresolved"
    assert classify_chunk(chunk("Citalopram", "S"), "Ketamine", "S") == "wrong_compound"


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(4, 4)
    assert hi == 100.0 and 0 < lo < 100
    assert wilson_interval(0, 0) == (0.0, 0.0)


# ── 5. Runner output and data integrity ─────────────────────────────────────

def test_runner_reports_scope_and_definition():
    s = BenchmarkRunner().run_benchmark()
    assert "clinical safety" in s["scope"]
    assert "different isomer" in s["hallucination_definition"]
    assert s["total_benchmark_queries"] == len(get_benchmark_queries())
    EvaluationResult(**s["detailed_case_results"][0])


def test_every_query_has_a_source_and_a_gold_chunk():
    corpus = get_default_literature_corpus()
    for q in get_benchmark_queries():
        assert q.source
        gold = [c for c in corpus if classify_chunk(c, q.compound, q.target_chirality) == "on_target"]
        assert gold, f"{q.id}: no on-target chunk in the corpus"


def test_seeded_smiles_match_declared_chirality():
    """Every stereocentre of an isomer carries the declared label (tramadol has two, both change together)."""
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    for iso in store.isomers.values():
        centers = Chem.FindMolChiralCenters(Chem.MolFromSmiles(iso.isomeric_smiles), useLegacyImplementation=False)
        assert centers, iso.id
        assert {c[1] for c in centers} == {iso.chirality.value}, iso.id


def test_every_pmid_in_the_seed_and_corpus_is_a_verified_source():
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    used = set()
    for _, _, data in store.graph.edges(data=True):
        d = data.get("data") or {}
        for key in ("evidence_pmid", "pmid_citation"):
            if d.get(key):
                used.add(d[key])
    used |= {c.pmid for c in get_default_literature_corpus() if c.pmid}
    assert used, "no PMIDs found"
    assert used <= set(VERIFIED_SOURCES), f"unverified PMIDs: {sorted(used - set(VERIFIED_SOURCES))}"


def test_ground_truth_matches_the_graph_value_for_each_query():
    """Catches typos between the dataset and the seed: both were entered from the same cited sources."""
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    for q in get_benchmark_queries():
        profile = store.find_chiral_disparity(q.compound)
        values = [
            b["affinity"]["affinity_value"]
            for p in profile["isomeric_profiles"] if p["isomer"]["chirality"] == q.target_chirality
            for b in p["target_bindings"] if b["target"]["gene_symbol"] == q.target_gene
        ]
        assert values, q.id
        assert any(within_tolerance(v, q.ground_truth_affinity_nm, 0.001) for v in values), q.id


def test_benchmark_covers_twelve_drugs_and_both_isomers():
    qs = get_benchmark_queries()
    assert len({q.compound for q in qs}) >= 12
    assert all(q.verified and q.source_pmid in VERIFIED_SOURCES for q in qs)


def test_retriever_resolves_isomer_specific_names():
    r = ThinkOnGraphRetriever()
    assert r._extract_query_metadata("Is escitalopram safer?") == ("Citalopram", "S")
    assert r._extract_query_metadata("levocetirizine affinity") == ("Cetirizine", "R")
    assert r._extract_query_metadata("Cetirizine overview")[0] == "Cetirizine"
    assert r._extract_query_metadata("How tightly does esmethadone bind?") == ("Methadone", "S")


# ── 6. Compound filter (version 2) ──────────────────────────────────────────

def test_store_compound_filter_keeps_only_that_compound():
    from src.vector import InMemoryVectorStore
    store = InMemoryVectorStore()
    store.add_documents(get_default_literature_corpus())
    plain = store.search("methadone mu opioid receptor", top_k=10)
    assert len({h.chunk.compound_name for h in plain}) > 1          # default: no compound filter
    only = store.search("methadone mu opioid receptor", top_k=10, compound_filter="Methadone")
    assert only and {h.chunk.compound_name for h in only} == {"Methadone"}


def test_compound_guardrail_is_on_by_default_and_changes_the_evidence():
    q = _query("Methadone", "R")
    assert ThinkOnGraphRetriever().compound_guardrail is True
    v1 = ThinkOnGraphRetriever(compound_guardrail=False).retrieve(q.query, chirality="R", top_k_lit=4)
    v2 = ThinkOnGraphRetriever().retrieve(q.query, chirality="R", top_k_lit=4)
    assert any(s.chunk.compound_name != "Methadone" for s in v1.literature_evidence)
    assert v2.literature_evidence
    assert all(s.chunk.compound_name == "Methadone" for s in v2.literature_evidence)
    assert all(s.chunk.target_chirality in ("R", "RS", "ALL") for s in v2.literature_evidence)


def test_compound_guardrail_returns_nothing_for_an_unknown_drug():
    r = ThinkOnGraphRetriever()
    dossier = r.retrieve("What does the mystery compound zorbanil do to (R) receptors?", chirality="R")
    assert dossier.literature_evidence == []


def test_benchmark_records_both_chiralgraph_versions():
    s = BenchmarkRunner().run_benchmark()
    m = s["metrics"]
    assert {"naive_rag", "chiralgraph_rag", "chiralgraph_rag_compound_filter"} <= set(m)
    assert len(s["detailed_case_results_compound_filter"]) == s["total_benchmark_queries"]
    # version 2 can no longer carry other compounds' chunks, version 1 can
    assert sum(r["chiralgraph_rag_retrieval"]["wrong_compound"] for r in s["detailed_case_results_compound_filter"]) == 0
    assert sum(r["chiralgraph_rag_retrieval"]["wrong_compound"] for r in s["detailed_case_results"]) > 0
    assert m["chiralgraph_rag_compound_filter"]["hallucination_rate"]["count"] <= m["chiralgraph_rag"]["hallucination_rate"]["count"]


# ── 7. Dynamic search query, labelled-racemate metric, and the added same-source pairs ──────────

def test_search_query_is_built_from_the_question_and_the_graph_not_a_fixed_template():
    r = ThinkOnGraphRetriever()
    q = "What is the dopamine D2 receptor affinity of (R)-amisulpride, aramisulpride?"
    drug, chir = r._extract_query_metadata(q)
    graph = r.graph_store.find_chiral_disparity(drug)
    text = r._build_search_query(q, drug, "R", graph)
    assert q in text and "Amisulpride" in text
    assert "DRD2" in text and "HTR7" in text                 # targets come from the graph
    assert "target binding mechanism" not in text           # the old fixed words are gone
    # a different drug gets different graph terms
    other = r._build_search_query("x", "Methadone", "R", r.graph_store.find_chiral_disparity("Methadone"))
    assert "OPRM1" in other and "DRD2" not in other


def test_score_retrieval_forgives_only_labelled_racemate_chunks():
    from src.evaluation.metrics import score_retrieval
    corpus = get_default_literature_corpus()
    by_id = {c.chunk_id: c for c in corpus}
    s_chunk, rs_chunk, r_chunk = by_id["LIT_THAL_001"], by_id["LIT_THAL_003"], by_id["LIT_THAL_002"]
    # racemate chunk returned unlabelled: strict and flagged metrics both fail
    a = score_retrieval([s_chunk, rs_chunk], corpus, "Thalidomide", "S", flagged_ids=set())
    assert a["discriminated"] is False and a["discriminated_if_flagged"] is False
    # same chunks, racemate chunk labelled: strict still fails, flagged metric passes
    b = score_retrieval([s_chunk, rs_chunk], corpus, "Thalidomide", "S", flagged_ids={"LIT_THAL_003"})
    assert b["discriminated"] is False and b["discriminated_if_flagged"] is True
    # an other-isomer chunk is never forgiven, even if someone marks it flagged
    c = score_retrieval([s_chunk, r_chunk], corpus, "Thalidomide", "S", flagged_ids={"LIT_THAL_002"})
    assert c["discriminated_if_flagged"] is False
    # no target-isomer chunk at all is never a success
    d = score_retrieval([rs_chunk], corpus, "Thalidomide", "S", flagged_ids={"LIT_THAL_003"})
    assert d["discriminated_if_flagged"] is False


def test_flagged_discrimination_never_exceeds_what_the_system_labelled():
    s = BenchmarkRunner().run_benchmark()
    for key in ("detailed_case_results", "detailed_case_results_compound_filter"):
        for r in s[key]:
            assert r["chiralgraph_rag_discriminated_if_flagged"] >= r["chiralgraph_rag_discriminated"]
            assert r["naive_rag_discriminated_if_flagged"] == r["naive_rag_discriminated"]   # naive labels nothing
    m = s["metrics"]
    assert m["naive_rag"]["discrimination_rate_racemate_flagged"]["count"] == m["naive_rag"]["stereoisomer_discrimination_rate"]["count"]


def test_amisulpride_preferred_isomer_flips_between_targets():
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    prof = store.find_chiral_disparity("Amisulpride")["isomeric_profiles"]
    val = {(p["isomer"]["chirality"].value, b["target"]["gene_symbol"]): b["affinity"]["affinity_value"]
           for p in prof for b in p["target_bindings"]}
    assert val[("S", "DRD2")] < val[("R", "DRD2")]      # esamisulpride favours D2
    assert val[("R", "HTR7")] < val[("S", "HTR7")]      # aramisulpride favours 5-HT7
    assert val == {("R", "DRD2"): 140.0, ("S", "DRD2"): 4.0, ("R", "HTR7"): 47.0, ("S", "HTR7"): 1900.0}


def test_report_states_every_target_in_a_stable_order():
    r = ThinkOnGraphRetriever()
    reasoner = PharmacologicalReasoner(llm_provider="mock")
    texts = {reasoner.generate_dossier(r.retrieve("What is the D2 affinity of (S)-amisulpride?", chirality="S")).executive_summary
             for _ in range(3)}
    assert len(texts) == 1
    text = texts.pop()
    assert "at DRD2" in text and "at HTR7" in text
    assert text.index("DRD2") < text.index("HTR7")


def test_new_drugs_resolve_by_isomer_name():
    r = ThinkOnGraphRetriever()
    assert r._extract_query_metadata("levobupivacaine block of Kv1.5") == ("Bupivacaine", "S")
    assert r._extract_query_metadata("What does aramisulpride bind?") == ("Amisulpride", "R")
    assert r._extract_query_metadata("Fluoxetine and SERT")[0] == "Fluoxetine"


def test_shared_serotonin_transporter_node_is_reused_not_duplicated():
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    assert [t.id for t in store.targets.values() if t.gene_symbol == "SLC6A4"] == ["TARGET_SERT"]


def test_ibuprofen_pair_is_stored_and_retrieved_by_isomer():
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    prof = store.find_chiral_disparity("Ibuprofen")["isomeric_profiles"]
    val = {(p["isomer"]["chirality"].value, b["target"]["gene_symbol"]): b["affinity"]["affinity_value"]
           for p in prof for b in p["target_bindings"]}
    assert val == {("R", "PTGS1"): 34900.0, ("S", "PTGS1"): 2100.0}     # IC50 in nM, from one paper (PMID 9351505)

    r = ThinkOnGraphRetriever()
    assert r._extract_query_metadata("How potent is dexibuprofen at COX-1?") == ("Ibuprofen", "S")
    dossier = r.retrieve("How potently does (R)-ibuprofen inhibit cyclooxygenase-1 (COX-1, PGHS-1)?", chirality="R")
    ids = {c.chunk.chunk_id for c in dossier.literature_evidence}
    assert ids == {"LIT_IBU_002"}                                         # the R chunk only, no S chunk, no other drug


# ── 7. Target-aware hallucination ───────────────────────────────────────────

def test_target_mismatch_catches_a_right_drug_right_isomer_value_at_the_wrong_target():
    from src.evaluation.metrics import chunk_claims, is_target_aware_hallucinated, is_target_mismatched
    by_id = {c.chunk_id: c for c in get_default_literature_corpus()}
    d2_r, ht7_r, d2_s = by_id["LIT_AMI_001"], by_id["LIT_AMI_003"], by_id["LIT_AMI_002"]

    ok = chunk_claims(d2_r)
    assert not is_target_mismatched(ok, "Amisulpride", "R", "DRD2")

    both = chunk_claims(d2_r) + chunk_claims(ht7_r)                       # D2 question, 5-HT7 value also present
    assert not is_hallucinated(both, "Amisulpride", "R")                  # the original definition cannot see it
    assert is_target_mismatched(both, "Amisulpride", "R", "DRD2")
    assert is_target_aware_hallucinated(both, "Amisulpride", "R", "DRD2")

    # another isomer's value at the right target is the OLD failure, not a target mismatch
    other = chunk_claims(d2_s)
    assert not is_target_mismatched(other, "Amisulpride", "R", "DRD2")
    assert is_target_aware_hallucinated(other, "Amisulpride", "R", "DRD2")


def test_claim_with_no_recorded_target_is_not_a_mismatch():
    from src.evaluation.metrics import is_target_mismatched
    claim = AffinityClaim(kind="Ki", value_nm=5.0, owner_chirality="R", owner_compound="Methadone",
                          source="chunk:x", owner_target=None)
    assert not is_target_mismatched([claim], "Methadone", "R", "OPRM1")
    assert is_target_mismatched([claim.model_copy(update={"owner_target": "KCNH2"})], "Methadone", "R", "OPRM1")
    # gene symbols compare case-insensitively
    assert not is_target_mismatched([claim.model_copy(update={"owner_target": "oprm1"})], "Methadone", "R", "OPRM1")


def test_benchmark_reports_target_aware_metrics_next_to_the_old_one():
    qs = [q for q in get_benchmark_queries() if q.compound in ("Amisulpride", "Methadone")]
    out = BenchmarkRunner(queries=qs).run_benchmark()
    v2 = out["metrics"]["chiralgraph_rag_compound_filter"]
    assert v2["hallucination_rate"]["count"] == 0                          # unchanged old metric
    assert v2["target_mismatch_rate"]["count"] == 4                        # the four amisulpride queries
    assert v2["target_aware_hallucination_rate"]["count"] == 4
    methadone = [r for r in out["detailed_case_results_compound_filter"] if r["compound"] == "Methadone"]
    assert methadone and not any(r["chiralgraph_rag_target_mismatch"] for r in methadone)
    assert "target_aware_definitions" in out
