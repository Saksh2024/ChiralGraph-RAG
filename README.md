# ChiralGraph-RAG: 3D Conformation & Stereoisomer-Aware Drug Discovery Engine

> A hybrid Knowledge Graph and Vector Retrieval-Augmented Generation (GraphRAG) system eliminating the **2D stereochemical blindspot** in AI drug discovery by fusing **RDKit 3D conformer physics**, **deterministic Neo4j/NetworkX graph traversal**, and **Think-on-Graph (ICLR 2024) guarded reasoning**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![RDKit](https://img.shields.io/badge/RDKit-2023.9+-green.svg)](https://www.rdkit.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-teal.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-44%20Passed-brightgreen.svg)]()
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
* **Naive RAG Failure Mode**: A retriever with no isomer awareness can return literature about the wrong isomer and hand its affinity values to a generator as if they described the target isomer. In the benchmark below, an unfiltered lexical baseline did this in 15 of 17 queries (88.2%).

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

**What this measures.** Retrieval isolation and affinity attribution, scored against ground truth declared in [`src/evaluation/dataset.py`](src/evaluation/dataset.py), on a small author-curated corpus (21 literature chunks) and knowledge graph (9 drugs, 17 queries: both enantiomers of 8 drugs plus escitalopram). It does not measure clinical safety. The baseline is an unfiltered lexical (Jaccard) retriever over the same chunks, not a dense-embedding RAG. No LLM output is scored.

**Ground truth.** Every value comes from a cited paper whose Europe PMC record was checked; the citations are in `VERIFIED_SOURCES` in the dataset file and a test requires every PMID in the graph and corpus to be listed there. Two values needed extra checking and both are now grounded: the thalidomide Kd values (3.5 and 20.0 uM, ITC) are printed with their units in Supplementary Fig. 2 of Mori 2018 (legend and summary table, checked on the rendered page), and the ofloxacin IC50s are stated in ug/mL in Imamura 1987 and divided by MW 361.37 g/mol (levofloxacin is the (-)-(S) isomer; a hemihydrate weighing would shift the values about 2.4%, inside the 5% tolerance). Only the (S) value is available for citalopram, so there is one citalopram query. Earlier versions of the seed data held values with no source (for example a 250 nM thalidomide Kd that is the racemate figure from Fischer 2014, and PMIDs that pointed to unrelated papers); those were removed.

**Definition.** A system hallucinates on a query when the evidence it would hand to a generator, attributed to the target isomer, contains a binding-affinity value that belongs to a different isomer or a different compound. The isomer-only variant counts only values from the other isomer of the same compound.

Run on 2026-12-14 with `python -m src.evaluation.benchmark` (full output in [`docs/benchmark_results.json`](docs/benchmark_results.json)); top-k = 4, affinity tolerance 5%. Counts are out of 17 queries; the bracket is a 95% Wilson interval. The two queries of each pair are not independent.

| Metric | Naive (unfiltered lexical) | ChiralGraph-RAG v1 (isomer filter) | ChiralGraph-RAG v2 (isomer + compound filter) |
| :--- | :---: | :---: | :---: |
| Isomer discrimination (target-isomer evidence found, no other-isomer or unseparated evidence) | 1/17 (5.9%) [1.0, 27.0] | 13/17 (76.5%) [52.7, 90.4] | 14/17 (82.4%) [59.0, 93.8] |
| Isomer-conflation hallucination (value from the other isomer) | 15/17 (88.2%) [65.7, 96.7] | 0/17 (0.0%) [0.0, 18.4] | 0/17 (0.0%) [0.0, 18.4] |
| Any-source hallucination (also counts values from other compounds) | 17/17 (100.0%) [81.6, 100.0] | 17/17 (100.0%) [81.6, 100.0] | 0/17 (0.0%) [0.0, 18.4] |
| Target-isomer affinity correct (within 5%) | 13/17 (76.5%) [52.7, 90.4] | 17/17 (100.0%) [81.6, 100.0] | 17/17 (100.0%) [81.6, 100.0] |
| Mean precision@4 / mean recall of target-isomer chunks | 0.25 / 0.97 | 0.22 / 0.85 | 0.92 / 1.00 |

Two versions of ChiralGraph-RAG are recorded. **v1** filters retrieved literature by isomer only. **v2** also restricts it to the compound named in the query (`ThinkOnGraphRetriever(compound_guardrail=True)`; a query that names no known drug then retrieves nothing). v2 is the default, and the API and UI use it; v1 is built explicitly (`compound_guardrail=False`) and kept for comparison.

Reading the table honestly:
* **v1:** the isomer filter removed other-isomer evidence in every query, but it does not remove other-compound evidence, so the top-4 contains chunks about other drugs in every query. That is why v1's any-source rate is 100% and its precision@4 is no better than the baseline's. Its recall is also lower than the baseline's (0.85 vs 0.97): both tramadol queries retrieved no tramadol chunk, because the fixed query template shares words such as "binding" with other drugs' chunks and the lexical scorer favours them.
* **v2:** adding the compound filter removed every other-drug chunk (any-source hallucination 0/17), raised precision@4 to 0.92 and recall to 1.00. Take the retrieval numbers with care: this corpus has only one or two chunks per drug and isomer, so after both filters almost nothing is left to rank. The result shows the filter does what it is meant to do, not that retrieval would stay this clean on a large corpus with many chunks per drug.
* **What neither version fixes:** three queries (the two thalidomide queries and citalopram) were still not discriminated in v2, because a chunk tagged RS (a racemate or an unseparated mixture) is the right compound and passes the isomer filter.
* ChiralGraph-RAG reads affinities from the curated graph, which was entered from the same cited sources as the ground truth. 17/17 shows the pipeline returns the stored value for the right isomer; it does not independently re-measure the pharmacology.
* The ropivacaine pair is only about 1.4-fold apart, so it tests value attribution with close values.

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
All 44 integration and unit tests pass (one deprecation warning from the FastAPI test client):
```text
tests/test_api.py::test_root_ui_endpoint PASSED                          [  2%]
tests/test_api.py::test_health_endpoint PASSED                           [  4%]
tests/test_api.py::test_cheminformatics_analyze PASSED                   [  6%]
tests/test_api.py::test_graph_drug_endpoint PASSED                       [  9%]
tests/test_api.py::test_rag_query_endpoint PASSED                        [ 11%]
tests/test_api.py::test_rag_query_for_unknown_drug_is_not_verified PASSED [ 13%]
tests/test_api.py::test_evaluation_benchmark_endpoint PASSED             [ 15%]
tests/test_benchmark.py::test_benchmark_has_no_literal_result_flags PASSED [ 18%]
tests/test_benchmark.py::test_naive_result_changes_when_corpus_changes PASSED [ 20%]
tests/test_benchmark.py::test_naive_isomer_contamination_depends_on_wrong_isomer_chunks PASSED [ 22%]
tests/test_benchmark.py::test_wrong_dossier_is_flagged_as_hallucinated PASSED [ 25%]
tests/test_benchmark.py::test_correct_report_is_not_flagged_by_the_isomer_check PASSED [ 27%]
tests/test_benchmark.py::test_hallucination_definition_true_cases PASSED [ 29%]
tests/test_benchmark.py::test_hallucination_definition_false_cases PASSED [ 31%]
tests/test_benchmark.py::test_extract_affinities_and_units PASSED        [ 34%]
tests/test_benchmark.py::test_classify_chunk_categories PASSED           [ 36%]
tests/test_benchmark.py::test_wilson_interval_bounds PASSED              [ 38%]
tests/test_benchmark.py::test_runner_reports_scope_and_definition PASSED [ 40%]
tests/test_benchmark.py::test_every_query_has_a_source_and_a_gold_chunk PASSED [ 43%]
tests/test_benchmark.py::test_seeded_smiles_match_declared_chirality PASSED [ 45%]
tests/test_benchmark.py::test_every_pmid_in_the_seed_and_corpus_is_a_verified_source PASSED [ 47%]
tests/test_benchmark.py::test_ground_truth_matches_the_graph_value_for_each_query PASSED [ 50%]
tests/test_benchmark.py::test_benchmark_covers_nine_drugs_and_both_isomers PASSED [ 52%]
tests/test_benchmark.py::test_retriever_resolves_isomer_specific_names PASSED [ 54%]
tests/test_benchmark.py::test_store_compound_filter_keeps_only_that_compound PASSED [ 56%]
tests/test_benchmark.py::test_compound_guardrail_is_on_by_default_and_changes_the_evidence PASSED [ 59%]
tests/test_benchmark.py::test_compound_guardrail_returns_nothing_for_an_unknown_drug PASSED [ 61%]
tests/test_benchmark.py::test_benchmark_records_both_chiralgraph_versions PASSED [ 63%]
tests/test_cheminformatics.py::test_cip_stereocenter_detection PASSED    [ 65%]
tests/test_cheminformatics.py::test_stereoisomer_enumeration PASSED      [ 68%]
tests/test_cheminformatics.py::test_3d_conformer_generation PASSED       [ 70%]
tests/test_cheminformatics.py::test_ketamine_and_ofloxacin_chirality PASSED [ 72%]
tests/test_graph.py::test_seed_graph_stats PASSED                        [ 75%]
tests/test_graph.py::test_thalidomide_disparity PASSED                   [ 77%]
tests/test_graph.py::test_citalopram_disparity PASSED                    [ 79%]
tests/test_graph.py::test_ketamine_disparity PASSED                      [ 81%]
tests/test_graph.py::test_ofloxacin_disparity PASSED                     [ 84%]
tests/test_retriever.py::test_retriever_thalidomide_dossier PASSED       [ 86%]
tests/test_retriever.py::test_reasoner_sar_report_generation PASSED      [ 88%]
tests/test_retriever.py::test_racemate_chunks_are_kept_but_flagged PASSED [ 90%]
tests/test_retriever.py::test_flags_reach_the_report_and_literature_list PASSED [ 93%]
tests/test_retriever.py::test_query_naming_no_known_drug_fails_the_guardrail PASSED [ 95%]
tests/test_retriever.py::test_reasoner_rechecks_a_dossier_whose_evidence_was_altered PASSED [ 97%]
tests/test_retriever.py::test_empty_evidence_does_not_count_as_verified PASSED [100%]

================== 44 passed, 1 warning in 72.36s (0:01:12) ===================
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
