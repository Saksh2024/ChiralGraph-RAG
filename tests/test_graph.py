"""
tests/test_graph.py
───────────────────
Tests for the stereochemical Knowledge Graph store.
"""

import pytest
from src.graph import InMemoryGraphStore, seed_stereochemical_knowledge_graph


@pytest.fixture
def graph_store():
    store = InMemoryGraphStore()
    seed_stereochemical_knowledge_graph(store)
    return store


def test_seed_graph_stats(graph_store):
    stats = graph_store.stats()
    assert stats["drugs"] >= 9
    assert stats["stereoisomers"] >= 18
    assert stats["targets"] >= 8
    assert stats["clinical_liabilities"] >= 1


def test_thalidomide_disparity(graph_store):
    disparity = graph_store.find_chiral_disparity("Thalidomide")
    assert disparity["isomer_count"] == 2
    profiles = disparity["isomeric_profiles"]
    
    # Check that (S)-isomer has teratogenicity liability
    s_prof = next(p for p in profiles if p["isomer"]["chirality"] == "S")
    assert any(l["liability"]["id"] == "LIAB_TERATOGENICITY" for l in s_prof["clinical_liabilities"])

    # Check that (R)-isomer does NOT trigger the critical teratogenicity liability
    r_prof = next(p for p in profiles if p["isomer"]["chirality"] == "R")
    assert len(r_prof["clinical_liabilities"]) == 0


def test_citalopram_disparity(graph_store):
    disparity = graph_store.find_chiral_disparity("Citalopram")
    assert disparity["isomer_count"] == 2
    profiles = disparity["isomeric_profiles"]

    # (S)-citalopram has high affinity for SERT
    s_prof = next(p for p in profiles if p["isomer"]["chirality"] == "S")
    sert_binding = next(b for b in s_prof["target_bindings"] if b["target"]["gene_symbol"] == "SLC6A4")
    assert sert_binding["affinity"]["affinity_value"] == 1.1

    # No checked source gives a numeric (R)-citalopram Ki or shows (R) is the stronger hERG blocker
    # (Owens 2001 gives only "about 30-fold weaker"), so the graph stores neither.
    r_prof = next(p for p in profiles if p["isomer"]["chirality"] == "R")
    assert r_prof["target_bindings"] == []
    assert r_prof["clinical_liabilities"] == []


def test_ketamine_disparity(graph_store):
    disparity = graph_store.find_chiral_disparity("Ketamine")
    assert disparity["isomer_count"] == 2
    profiles = disparity["isomeric_profiles"]

    s_prof = next(p for p in profiles if p["isomer"]["chirality"] == "S")
    r_prof = next(p for p in profiles if p["isomer"]["chirality"] == "R")

    # (S)-ketamine has higher affinity (300 nM) than (R)-ketamine (1400 nM)
    s_aff = s_prof["target_bindings"][0]["affinity"]["affinity_value"]
    r_aff = r_prof["target_bindings"][0]["affinity"]["affinity_value"]
    assert s_aff < r_aff
    assert s_aff == 300.0
    assert r_aff == 1400.0


def test_ofloxacin_disparity(graph_store):
    disparity = graph_store.find_chiral_disparity("Ofloxacin")
    assert disparity["isomer_count"] == 2
    profiles = disparity["isomeric_profiles"]

    s_prof = next(p for p in profiles if p["isomer"]["chirality"] == "S")
    r_prof = next(p for p in profiles if p["isomer"]["chirality"] == "R")

    # Imamura 1987, E. coli gyrase IC50: (S) 0.78 ug/mL vs (R) 7.24 ug/mL (about 9-fold),
    # stored in nM using MW 361.37
    s_ic50 = s_prof["target_bindings"][0]["affinity"]["affinity_value"]
    r_ic50 = r_prof["target_bindings"][0]["affinity"]["affinity_value"]
    assert s_ic50 == 2158.4
    assert r_ic50 == 20034.9
    assert 9.0 < r_ic50 / s_ic50 < 9.5

