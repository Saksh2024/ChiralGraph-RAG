# ChiralGraph-RAG: 3D Conformation & Stereoisomer-Aware Drug Discovery Engine

> A hybrid Knowledge Graph and Vector Retrieval-Augmented Generation (GraphRAG) system eliminating the **2D stereochemical blindspot** in AI drug discovery by fusing **RDKit 3D conformer physics**, **deterministic Neo4j/NetworkX graph traversal**, and **Think-on-Graph (ICLR 2024) guarded reasoning**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![RDKit](https://img.shields.io/badge/RDKit-2023.9+-green.svg)](https://www.rdkit.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-teal.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-56%20Passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

---

## Executive Summary

### The Problem: The 2D Stereochemical Blindspot
Conventional Large Language Models (LLMs) and dense vector embeddings operate on 1D/2D textual representations (IUPAC names, flat SMILES strings). In stereochemistry, this creates a catastrophic vulnerability:
* **Enantiomers** (non-superimposable mirror-image molecules) possess identical molecular formulas, identical molecular weights, and identical 2D connectivity graphs.
* In biological systems, chirality dictates whether a drug is a therapeutic cure or a fatal toxin:
  * **Thalidomide**: the $(S)$-enantiomer binds the thalidomide-binding domain of Cereblon ($CRBN$) about 6-fold more tightly than $(R)$ ($K_d = 3.5\ \mu\text{M}$ vs. $20\ \mu\text{M}$ by ITC) and caused greater teratogenic effects on zebrafish fins (Mori et al. 2018). CRBN binding leads to degradation of SALL4, which is linked to limb defects.
  * **Citalopram vs. Escitalopram**: the $(S)$-enantiomer inhibits the human serotonin transporter with $K_i = 1.1\text{ nM}$ and is about 30-fold more potent than $(R)$-citalopram (Owens et al. 2001).
  * **Ofloxacin vs. Levofloxacin**: the $(S)$-isomer inhibits $E.\ coli$ DNA gyrase with $\text{IC}_{50} = 0.78\ \mu\text{g/mL}$ against $7.24\ \mu\text{g/mL}$ for the $(R)$-isomer, about 9-fold (Imamura et al. 1987).
* **Naive RAG Failure Mode**: A retriever with no isomer awareness can return literature about the wrong isomer and hand its affinity values to a generator as if they described the target isomer. In the benchmark below, an unfiltered lexical baseline did this in 25 of 27 queries (92.6%).

### The Solution: ChiralGraph-RAG
ChiralGraph-RAG introduces a 4-tier hybrid architecture:
1. **RDKit 3D Cheminformatics**: Assigns CIP $(R/S)$ chiral stereocenters, generates 3D conformer ensembles via ETKDG v3 distance geometry, and minimizes conformational strain ($\Delta E_{\text{strain}}$) via the MMFF94 force field.
2. **Deterministic Stereochemical Knowledge Graph**: Explicitly models drug-to-stereoisomer relationships, target binding affinities ($K_d, K_i, \text{IC}_{50}$), binding pocket residue clashes, and clinical liabilities.
3. **Think-on-Graph (ToG) Hybrid Retriever**: Traverses verified graph paths and applies stereochemical guardrails to prune cross-contaminating literature chunks.
4. **Pharmacological Reasoner**: Generates grounded Structure-Activity Relationship (SAR) dossiers with quantitative eudismic ratio calculations.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Client / Interaction Layer
        User[Query: Drug + Chirality Target] --> API[FastAPI Gateway / REST API]
    end

    subgraph 1. Cheminformatics & 3D Physics
        API --> ChemEngine[RDKit 3D Engine]
        ChemEngine --> CIP[CIP R/S Detection]
        ChemEngine --> ETKDG[ETKDG v3 3D Conformers]
        ChemEngine --> ForceField[MMFF94 Force Field Minimization]
        ChemEngine --> Descriptors[3D Asphericity & Eccentricity]
    end

    subgraph 2. Knowledge Infrastructure
        CIP & ForceField --> KG[(Stereochemical Knowledge Graph: Neo4j / NetworkX)]
        LitCorpus[PubMed SAR Papers & FDA Inserts] --> VDB[(Guarded Vector Store: Qdrant / Memory)]
    end

    subgraph 3. Think-on-Graph Hybrid Retriever
        API --> Retriever[ToG Multi-Hop Retriever]
        KG -->|Stereospecific Paths & Pocket Affinities| Retriever
        VDB -->|Guarded Literature Chunks| Retriever
        Retriever --> GuardrailGate[Stereochemical Verification Guardrail]
    end

    subgraph 4. Pharmacological Reasoning
        GuardrailGate --> Reasoner[Pharmacological Reasoning Engine]
        Reasoner --> SARReport[Grounded SAR Dossier & Off-Target Risk Report]
        SARReport --> Bench[Quantitative Benchmark Suite]
    end
```

---

## Quantitative Benchmark Results

**What this measures.** Retrieval isolation and affinity attribution, scored against ground truth declared in [`src/evaluation/dataset.py`](src/evaluation/dataset.py), on a small author-curated corpus (31 literature chunks) and knowledge graph (13 drugs, 27 queries: both enantiomers of 12 drugs plus escitalopram, with amisulpride measured at two targets). It does not measure clinical safety. The baseline is an unfiltered lexical (Jaccard) retriever over the same chunks, not a dense-embedding RAG. No LLM output is scored.

**Ground truth.** Every value comes from a cited paper whose Europe PMC record was checked; the citations are in `VERIFIED_SOURCES` in the dataset file and a test requires every PMID in the graph and corpus to be listed there. Each pair is taken from one paper and one assay, so the two isomers are compared like for like. Two values needed extra checking and both are now grounded: the thalidomide Kd values (3.5 and 20.0 uM, ITC) are printed with their units in Supplementary Fig. 2 of Mori 2018 (legend and summary table, checked on the rendered page), and the ofloxacin IC50s are stated in ug/mL in Imamura 1987 and divided by MW 361.37 g/mol (levofloxacin is the (-)-(S) isomer; a hemihydrate weighing would shift the values about 2.4%, inside the 5% tolerance). Only the (S) value is available for citalopram, so there is one citalopram query. Earlier versions of the seed data held values with no source (for example a 250 nM thalidomide Kd that is the racemate figure from Fischer 2014, and PMIDs that pointed to unrelated papers); those were removed.

Three pairs were added in the second round, each from the abstract of one paper: fluoxetine (Hess 2011; Kd 4.4 nM for (S) and 5.2 nM for (R) at human SERT, which the paper reports as equipotent, so this pair tests attribution rather than potency), bupivacaine (Franqueza 1997; Kd 4.1 uM for (R) and 27.3 uM for (S) on hKv1.5 by whole-cell voltage clamp) and amisulpride (Hopkins 2021; D2 Ki 4.0 nM for (S) and 140 nM for (R), 5-HT7 Ki 47 nM for (R) and 1900 nM for (S), so the stronger isomer flips between the two targets). The four amisulpride queries share one source and are not independent.

Ibuprofen was added in the third round, from the abstract of one paper: Neupert 1997 measured both enantiomers in human whole blood against platelet PGHS-1 (COX-1), with IC50 2.1 uM for (S) and 34.9 for (R). The abstract prints no unit for the (R) value; uM is inferred from the (S) value and the surrounding sentence, and the citation in `VERIFIED_SOURCES` says so. For PGHS-2 the (R) enantiomer showed no inhibition up to 250 uM, which is not a number, so only the PGHS-1 pair is scored.

**Definition.** A system hallucinates on a query when the evidence it would hand to a generator, attributed to the target isomer, contains a binding-affinity value that belongs to a different isomer or a different compound. The isomer-only variant counts only values from the other isomer of the same compound. Isomer discrimination is reported two ways. The strict version counts any same-compound racemate (RS) chunk in the results against the system. The racemate-labelled version does not count a racemate chunk that the system returned labelled as not isomer-specific (see below); other-isomer chunks are never forgiven.

Run on 2026-12-16 with `python -m src.evaluation.benchmark` (full output in [`docs/benchmark_results.json`](docs/benchmark_results.json)); top-k = 4, affinity tolerance 5%. Counts are out of 27 queries; the bracket is a 95% Wilson interval. The two queries of each pair are not independent.

| Metric | Naive (unfiltered lexical) | ChiralGraph-RAG v1 (isomer filter) | ChiralGraph-RAG v2 (isomer + compound filter) |
| :--- | :---: | :---: | :---: |
| Isomer discrimination, strict (target-isomer evidence found, no other-isomer or racemate evidence) | 1/27 (3.7%) [0.7, 18.3] | 26/27 (96.3%) [81.7, 99.3] | 24/27 (88.9%) [71.9, 96.1] |
| Isomer discrimination, racemate chunks labelled | 1/27 (3.7%) [0.7, 18.3] | 27/27 (100.0%) [87.5, 100.0] | 27/27 (100.0%) [87.5, 100.0] |
| Isomer-conflation hallucination (value from the other isomer) | 25/27 (92.6%) [76.6, 97.9] | 0/27 (0.0%) [0.0, 12.5] | 0/27 (0.0%) [0.0, 12.5] |
| Any-source hallucination (also counts values from other compounds) | 27/27 (100.0%) [87.5, 100.0] | 27/27 (100.0%) [87.5, 100.0] | 0/27 (0.0%) [0.0, 12.5] |
| Wrong-target value (right drug and isomer, measured at a different target than asked) | 4/27 (14.8%) [5.9, 32.5] | 4/27 (14.8%) [5.9, 32.5] | 5/27 (18.5%) [8.2, 36.7] |
| Target-aware hallucination (any-source, plus wrong-target) | 27/27 (100.0%) [87.5, 100.0] | 27/27 (100.0%) [87.5, 100.0] | 5/27 (18.5%) [8.2, 36.7] |
| Target-isomer affinity correct (within 5%) | 19/27 (70.4%) [51.5, 84.1] | 27/27 (100.0%) [87.5, 100.0] | 27/27 (100.0%) [87.5, 100.0] |
| Mean precision@4 / mean recall of target-isomer chunks | 0.29 / 0.98 | 0.29 / 0.98 | 0.95 / 1.00 |

Two versions of ChiralGraph-RAG are recorded. **v1** filters retrieved literature by isomer only. **v2** also restricts it to the compound named in the query (`ThinkOnGraphRetriever(compound_guardrail=True)`; a query that names no known drug then retrieves nothing). v2 is the default, and the API and UI use it; v1 is built explicitly (`compound_guardrail=False`) and kept for comparison.

Reading the table honestly:
* **v1:** the isomer filter removed other-isomer evidence in every query, but it does not remove other-compound evidence, so the top-4 contains chunks about other drugs in every query. That is why v1's any-source rate is 100% and its precision@4 is no better than the baseline's.
* **v2:** adding the compound filter removed every other-drug chunk (any-source hallucination 0/27) and raised precision@4 to 0.95 and recall to 1.00. Take the retrieval numbers with care: this corpus has only one or two chunks per drug, isomer and target, so after both filters almost nothing is left to rank. The result shows the filter does what it is meant to do, not that retrieval would stay this clean on a large corpus with many chunks per drug.
* **Strict discrimination looks better for v1 (26/27) than for v2 (24/27). That is an artifact, not a v1 advantage.** v1's top-4 is filled with other drugs' chunks, which crowds out the same-drug racemate chunk that the strict metric penalises; v2 retrieves that chunk, so it is penalised.
* **Search query.** The literature query is built from the user's own question, the resolved drug and isomer, and the target names and gene symbols the graph holds for that drug, not from a fixed template. Measured on the earlier 17-query set, replacing the old fixed template raised v1 recall from 0.85 to 1.00 (both tramadol queries now find their chunk) and v1 strict discrimination from 13/17 to 15/17, and left v2 unchanged.
* **Racemate chunks.** Many papers and marketed drugs use the 50:50 mixture, and a value measured on the mixture is neither the (R) nor the (S) value. Such chunks (tag RS) are kept and labelled rather than dropped: each retrieved chunk carries `isomer_match`, the report lists them with a guardrail flag, and the UI marks them "racemate / not isomer-specific". Three queries (the two thalidomide queries and citalopram) return one in v2, which is why v2's strict score is 24/27. The racemate-labelled row does not count a labelled racemate chunk against the system and is 27/27 for both versions, but that is close to structural: any RS chunk retrieved under an isomer filter is labelled, so the row reduces to "the target isomer's chunk was found and no other-isomer chunk came with it". The label is the author's RS tag passed through; nothing reads the text and recognises a mixture, and no LLM output is scored. The strict row is kept for that reason.
* ChiralGraph-RAG reads affinities from the curated graph, which was entered from the same cited sources as the ground truth. 27/27 shows the pipeline returns the stored value for the right isomer; it does not independently re-measure the pharmacology.
* **Target-aware rows.** The any-source definition checks which isomer and compound own a value, not which target it was measured at, so it cannot see an (S)-amisulpride 5-HT7 value handed over for a D2 question. Two rows were added next to it (it is unchanged): the wrong-target row counts a value for the right drug and the right isomer measured at a different target than the one the question asks about (a claim with no gene recorded is never counted), and the target-aware row is the any-source definition plus that case. v2 flags 5 of 27, and I checked each: the four amisulpride queries (a D2 question also receives the 5-HT7 value and the reverse) and the citalopram query about serotonin transporter affinity, which also receives escitalopram's hERG channel IC50 (2.6 uM). v1 flags the four amisulpride queries only; it misses the citalopram case because its top-4 is filled with other drugs' chunks, so v2 scoring worse here is the same crowding artifact as in the strict row, not a regression. The metric counts values present in the evidence: the report rows and chunk text do name the target, so a generator could separate them, and the number is a proxy, not a measured answer error. Racemate chunks at a wrong target are not counted (they are flagged as racemate instead).
* The ropivacaine pair is only about 1.4-fold apart and the fluoxetine pair about 1.2-fold (reported as equipotent), so they test value attribution with close values.

## Quick Start

> **Looking for complete step-by-step running instructions, UI walkthrough, and curl examples? See the [Comprehensive Run Guide](RUN_GUIDE.md).**

### 1. Prerequisites & Installation
```bash
# Clone and enter the repository
cd Project\ 3\ RAG/ChiralGraph-RAG

# Create virtual environment (optional)
python -m venv .venv
.venv\Scripts\activate   # Windows (or source .venv/bin/activate on Linux/macOS)

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration (`.env`)
The system supports two execution backends:
* **Zero-Setup In-Memory Mode (Default)**: Uses NetworkX and in-memory vector index. No external database or API key required.
* **Production Mode**: Set `GRAPH_BACKEND=neo4j`, `VECTOR_BACKEND=qdrant`, and `LLM_PROVIDER=groq` in `.env`.

### 3. Running Unit Tests
```bash
python -m pytest -v
```
All 56 integration and unit tests pass (one deprecation warning from the FastAPI test client):
```text
tests/test_api.py::test_root_ui_endpoint PASSED                          [  1%]
tests/test_api.py::test_health_endpoint PASSED                           [  3%]
tests/test_api.py::test_cheminformatics_analyze PASSED                   [  5%]
tests/test_api.py::test_graph_drug_endpoint PASSED                       [  7%]
tests/test_api.py::test_rag_query_endpoint PASSED                        [  8%]
tests/test_api.py::test_rag_query_for_unknown_drug_is_not_verified PASSED [ 10%]
tests/test_api.py::test_evaluation_benchmark_endpoint PASSED             [ 12%]
tests/test_api.py::test_presets_cover_every_benchmark_drug PASSED        [ 14%]
tests/test_benchmark.py::test_benchmark_has_no_literal_result_flags PASSED [ 16%]
tests/test_benchmark.py::test_naive_result_changes_when_corpus_changes PASSED [ 17%]
tests/test_benchmark.py::test_naive_isomer_contamination_depends_on_wrong_isomer_chunks PASSED [ 19%]
tests/test_benchmark.py::test_wrong_dossier_is_flagged_as_hallucinated PASSED [ 21%]
tests/test_benchmark.py::test_correct_report_is_not_flagged_by_the_isomer_check PASSED [ 23%]
tests/test_benchmark.py::test_hallucination_definition_true_cases PASSED [ 25%]
tests/test_benchmark.py::test_hallucination_definition_false_cases PASSED [ 26%]
tests/test_benchmark.py::test_extract_affinities_and_units PASSED        [ 28%]
tests/test_benchmark.py::test_classify_chunk_categories PASSED           [ 30%]
tests/test_benchmark.py::test_wilson_interval_bounds PASSED              [ 32%]
tests/test_benchmark.py::test_runner_reports_scope_and_definition PASSED [ 33%]
tests/test_benchmark.py::test_every_query_has_a_source_and_a_gold_chunk PASSED [ 35%]
tests/test_benchmark.py::test_seeded_smiles_match_declared_chirality PASSED [ 37%]
tests/test_benchmark.py::test_every_pmid_in_the_seed_and_corpus_is_a_verified_source PASSED [ 39%]
tests/test_benchmark.py::test_ground_truth_matches_the_graph_value_for_each_query PASSED [ 41%]
tests/test_benchmark.py::test_benchmark_covers_twelve_drugs_and_both_isomers PASSED [ 42%]
tests/test_benchmark.py::test_retriever_resolves_isomer_specific_names PASSED [ 44%]
tests/test_benchmark.py::test_store_compound_filter_keeps_only_that_compound PASSED [ 46%]
tests/test_benchmark.py::test_compound_guardrail_is_on_by_default_and_changes_the_evidence PASSED [ 48%]
tests/test_benchmark.py::test_compound_guardrail_returns_nothing_for_an_unknown_drug PASSED [ 50%]
tests/test_benchmark.py::test_benchmark_records_both_chiralgraph_versions PASSED [ 51%]
tests/test_benchmark.py::test_search_query_is_built_from_the_question_and_the_graph_not_a_fixed_template PASSED [ 53%]
tests/test_benchmark.py::test_score_retrieval_forgives_only_labelled_racemate_chunks PASSED [ 55%]
tests/test_benchmark.py::test_flagged_discrimination_never_exceeds_what_the_system_labelled PASSED [ 57%]
tests/test_benchmark.py::test_amisulpride_preferred_isomer_flips_between_targets PASSED [ 58%]
tests/test_benchmark.py::test_report_states_every_target_in_a_stable_order PASSED [ 60%]
tests/test_benchmark.py::test_new_drugs_resolve_by_isomer_name PASSED    [ 62%]
tests/test_benchmark.py::test_shared_serotonin_transporter_node_is_reused_not_duplicated PASSED [ 64%]
tests/test_benchmark.py::test_ibuprofen_pair_is_stored_and_retrieved_by_isomer PASSED [ 66%]
tests/test_benchmark.py::test_target_mismatch_catches_a_right_drug_right_isomer_value_at_the_wrong_target PASSED [ 67%]
tests/test_benchmark.py::test_claim_with_no_recorded_target_is_not_a_mismatch PASSED [ 69%]
tests/test_benchmark.py::test_benchmark_reports_target_aware_metrics_next_to_the_old_one PASSED [ 71%]
tests/test_cheminformatics.py::test_cip_stereocenter_detection PASSED    [ 73%]
tests/test_cheminformatics.py::test_stereoisomer_enumeration PASSED      [ 75%]
tests/test_cheminformatics.py::test_3d_conformer_generation PASSED       [ 76%]
tests/test_cheminformatics.py::test_ketamine_and_ofloxacin_chirality PASSED [ 78%]
tests/test_graph.py::test_seed_graph_stats PASSED                        [ 80%]
tests/test_graph.py::test_thalidomide_disparity PASSED                   [ 82%]
tests/test_graph.py::test_citalopram_disparity PASSED                    [ 83%]
tests/test_graph.py::test_ketamine_disparity PASSED                      [ 85%]
tests/test_graph.py::test_ofloxacin_disparity PASSED                     [ 87%]
tests/test_retriever.py::test_retriever_thalidomide_dossier PASSED       [ 89%]
tests/test_retriever.py::test_reasoner_sar_report_generation PASSED      [ 91%]
tests/test_retriever.py::test_racemate_chunks_are_kept_but_flagged PASSED [ 92%]
tests/test_retriever.py::test_flags_reach_the_report_and_literature_list PASSED [ 94%]
tests/test_retriever.py::test_query_naming_no_known_drug_fails_the_guardrail PASSED [ 96%]
tests/test_retriever.py::test_reasoner_rechecks_a_dossier_whose_evidence_was_altered PASSED [ 98%]
tests/test_retriever.py::test_empty_evidence_does_not_count_as_verified PASSED [100%]

================== 56 passed, 1 warning in 156.83s (0:02:36) ==================
```

### 4. Running the FastAPI Server
```bash
uvicorn src.api.main:app --reload --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** to view the interactive web dashboard, or **[http://localhost:8000/docs](http://localhost:8000/docs)** to explore the OpenAPI documentation.

### 5. Running with Docker
```bash
# Build and run standalone container
docker compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | System status, active backends, and graph statistics |
| `POST` | `/api/v1/cheminformatics/analyze` | Computes CIP $(R/S)$ stereocenters, 3D conformers, and MMFF94 strain |
| `POST` | `/api/v1/cheminformatics/enumerate` | Enumerates all stereoisomers for racemic/unassigned SMILES |
| `GET` | `/api/v1/graph/drug/{drug_name}` | Queries stereochemical disparity, target bindings, and liabilities |
| `POST` | `/api/v1/rag/query` | Executes Think-on-Graph hybrid retrieval and produces grounded SAR reports |
| `GET` | `/api/v1/evaluation/benchmark` | Runs comparative evaluation against standard Naive RAG |

---

## References & Theoretical Foundations
* **Think-on-Graph (ToG)**: Sun et al., *Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph*, ICLR 2024 (arXiv:2307.07697).
* **MindMap**: Wen et al., *MindMap: Knowledge Graph Prompting Sparks Graph of Thoughts in Large Language Models*, arXiv:2308.09729.
* **Unifying LLMs and KGs**: Pan et al., *Unifying Large Language Models and Knowledge Graphs: A Roadmap*, IEEE TKDE, arXiv:2306.08302.
* Detailed scientific notes available in [`KNOWLEDGEBASE.md`](KNOWLEDGEBASE.md) and [`PROJECT_REPORT.md`](PROJECT_REPORT.md).
