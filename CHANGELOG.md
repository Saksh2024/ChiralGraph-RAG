# Changelog

All notable changes to the **ChiralGraph-RAG** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased] - docs refresh

### Changed
- The pasted pytest transcripts in README, RUN_GUIDE and PROJECT_REPORT are the output of a fresh run: 56 passed in 2:37 (they showed the old 52-test run). The test count was updated everywhere else it was quoted (README badge, intro lines, file-tree comment). PROJECT_REPORT no longer says the suite runs "well under a minute".
- `KNOWLEDGEBASE.md`: the Verapamil row is rewritten from one primary source (Mori 2001, PMID 11456122, conscious rabbits): the (S)-enantiomer was about 20 times more potent than (R) at prolonging the PR interval, and the racemate's effect was the sum of both. The earlier textbook wording (L-type channel potency, negative inotropy) was dropped because that paper does not report it. The row is not part of the benchmark and the effect is an in vivo rabbit ECG measure, not a binding constant.

## [Unreleased] - UI click-through fixes

### Fixed
- The knowledge-graph tab showed a hardcoded "Eudismic Ratio: 10.0:1" for every drug (the badge was static HTML that `app.js` never updated; the true values range from 1.2:1 to 825:1). It is now computed from the graph data on the page: for each target measured on both enantiomers, the larger value over the smaller one, with the stronger isomer named, and amisulpride shows both targets. Targets with mixed affinity types or units are skipped, and a drug with one isomer value (citalopram) shows "not available".

### Changed
- Benchmark tab: the comparison table has the wrong-target and target-aware rows, and the per-query "v2 Evidence" column marks the five queries that received a wrong-target value ("Other target") instead of "Clean".

### Checked by hand (headless Edge, Playwright)
- 13 preset chips, the ibuprofen chip loads its query and SMILES, the query runs (guardrail passed, 6/6 checks, R 34900 nM and S 2100 nM), the isomer toggle, the 3D tab for ibuprofen (it follows the toggle), the knowledge-graph tab for all 13 drugs, and the benchmark tab (27 rows, numbers equal to `docs/benchmark_results.json`). No page errors. Known harmless console noise: `/favicon.ico` returns 404 (the app has no favicon) and the 3D canvas logs WebGL zero-size warnings while its tab is hidden.

## [Unreleased] - target-aware hallucination metric

### Added
- `target_mismatch_rate` and `target_aware_hallucination_rate` in the benchmark, next to the existing hallucination rows (unchanged). A value for the right compound and the right isomer that was measured at a different target than the one asked about is now counted (`AffinityClaim.owner_target`, `wrong_target_claims`, `is_target_mismatched`, `is_target_aware_hallucinated` in `metrics.py`). A claim with no recorded gene is never counted; racemate chunks are not counted either.
- Result on the 27-query set: v2 5/27 (the four amisulpride queries, where a D2 question also receives the 5-HT7 value and the reverse, plus the citalopram serotonin-transporter query, which also receives escitalopram's hERG IC50); v1 4/27 (amisulpride only; v1's top-4 is full of other drugs' chunks, so it does not retrieve the citalopram hERG chunk); naive 4/27. Each flagged case was checked by hand. v2 scoring worse than v1 here is the same crowding artifact as the strict discrimination row.
- Three tests (the wrong-target case the old definition cannot see, unknown target not counted and case-insensitive genes, and the metric on a real two-drug benchmark run). The suite is 56 tests.

## [Unreleased] - ibuprofen added after a wider literature search

### Added
- Ibuprofen (Neupert 1997, PMID 9351505): human whole blood, platelet PGHS-1 (COX-1) IC50 2.1 uM for (S) and 34.9 for (R), from one assay. The abstract prints no unit for the (R) value; uM is inferred and the citation in `VERIFIED_SOURCES` says so. PGHS-2 is not scored because (R) showed no inhibition up to 250 uM, which is not a number. New graph pair at PTGS1, two corpus chunks, two queries. The benchmark is now 27 queries over 13 drugs and 31 chunks; one new test (`test_ibuprofen_pair_is_stored_and_retrieved_by_isomer`) brings the suite to 53 tests, all passing.
- Result file re-run on 2026-12-16 (v2: strict 24/27, racemate-labelled 27/27, any-source hallucination 0/27; naive: isomer conflation 25/27).

### Changed
- `KNOWLEDGEBASE.md` ibuprofen row replaced with the sourced values. The earlier row said (R)-ibuprofen is inactive at COX-1/COX-2 in vitro; the paper shows weak COX-1 inhibition and no COX-2 inhibition up to 250 uM. The enzyme name for the in vivo inversion was dropped because nothing fetched names it.

### Looked at and dropped
- Second literature sweep: nicotine (no numbers in the abstract), nebivolol (four stereocentres, so one R/S label does not apply), epibatidine ((+) and (-) only, no R/S assignment), flurbiprofen (functional PGE2 release in rat spinal slices, indirect), and verapamil, pindolol and disopyramide (Ott 1993, PMID 8415403: IC50 at an opossum kidney organic cation transporter, target gene unresolved, not added). No abstract hits for sulpiride, venlafaxine, methylphenidate, timolol, albuterol, amlodipine, formoterol, MDMA, amphetamine, mexiletine, hydroxychloroquine or zopiclone.

## [Unreleased] - dynamic query, labelled racemates, three more drugs

### Changed
- The literature search query is built per request from the user's question, the resolved drug and isomer, and the target names and gene symbols the graph stores for that drug (`ThinkOnGraphRetriever._build_search_query`), replacing the fixed "{drug} {chirality} target binding mechanism" template. On the earlier 17-query set this raised v1 recall from 0.85 to 1.00 and v1 strict discrimination from 13/17 to 15/17; v2 was unchanged.
- The benchmark reports isomer discrimination two ways: strict, and with racemate chunks that the system returned labelled as not isomer-specific not counted against it (`discrimination_rate_racemate_flagged`). The labelled version is close to structural and credits the system for passing the author's RS tag through; the strict version is kept. The result file records both definitions.
- Executive summaries state the stronger isomer for every shared target, in a stable order (the eudismic analysis iterated a set, so the target named first could change between runs).
- UI: preset chips are built from the new `GET /api/v1/presets` (one per benchmark drug, 12 instead of 4); the benchmark tab shows naive, v1 and v2 side by side with a per-query column for each version and a "Racemate labelled" badge.
- Docs: the in-memory index is described as lexical (Jaccard), not cosine or dense; the unimplemented Qdrant backend is stated as such. A claim that (R)-verapamil is cleared faster on first pass was removed from `KNOWLEDGEBASE.md` because nothing fetched supports it for humans.

### Added
- Fluoxetine (Hess 2011, PMID 21793219; Kd 4.4 and 5.2 nM, reported as equipotent), bupivacaine (Franqueza 1997, PMID 9400387; Kd 27.3 and 4.1 uM at hKv1.5) and amisulpride (Hopkins 2021, PMID 33961287; D2 and 5-HT7, the stronger isomer flips between targets), each with both isomers, corpus chunks and queries. The benchmark is now 25 queries over 12 drugs and 29 chunks.
- `add_enantiomer_pair` accepts extra targets and reuses an existing target with the same gene symbol (citalopram and fluoxetine share the SERT node).
- Eight tests: dynamic query, the labelled-racemate metric (including that other-isomer chunks are never forgiven), amisulpride's flipping preference, stable multi-target summaries, isomer-name resolution for the new drugs, target reuse, and the presets endpoint. The suite is 52 tests.

### Looked at and dropped
- Citalopram (R) value (no abstract gives both isomers), modafinil (no values in the abstract, full text unavailable), citalopram on Nav1.5 (percent block at one concentration only), praziquantel (no numeric values in the abstract).

## [Unreleased] - computed guardrail, v2 default

### Changed
- `ThinkOnGraphRetriever` now defaults to `compound_guardrail=True` (version 2), so the API and UI use it. The benchmark builds version 1 explicitly (`compound_guardrail=False`) and still records both; the benchmark numbers did not change.
- `verification_guardrail_passed` and the dossier's guardrail status are computed by `evaluate_guardrails` from the evidence: the compound was named in the query, the graph holds the compound and the requested isomer, evidence was retrieved, and every chunk matches the compound and the isomer. The reasoner recomputes it from the dossier it receives, so a dossier altered after retrieval is judged on what it holds. A query naming no known drug now reports NOT VERIFIED.
- Racemate (RS) and unspecified chunks are kept but flagged: each retrieved chunk carries `isomer_match` (`exact`, `racemate`, `unspecified`, `not_filtered`), the report lists them in `literature_evidence` and `guardrail_flags`, and the UI labels them as not isomer-specific. They do not fail the guardrail. The LLM prompt marks them too.
- UI: the guardrail badge, the pipeline step and the dossier line show the computed result instead of fixed "Enforced" text.

### Added
- Six tests for the computed guardrail (racemate flagging, unknown drug, altered evidence, empty evidence, API fields). The suite is 44 tests.

## [Unreleased] - real benchmark

### Changed
- `src/evaluation/benchmark.py` now scores both systems from retrieved evidence and from the dossier the system produced, against ground truth in `src/evaluation/dataset.py`. No result flag is a literal. `tests/test_benchmark.py` fails if one is reintroduced.
- Hallucination is defined in `src/evaluation/metrics.py` and implemented as a tested function: the evidence attributed to the target isomer contains an affinity value that belongs to a different isomer or compound.
- Benchmark output reports counts, 95% Wilson intervals, precision@k and recall, plus its scope. Results are saved to `docs/benchmark_results.json`.
- The retriever resolves drug and isomer names from the graph instead of a hard-coded list of four drugs.
- UI benchmark tab reads every badge and tile from the result.

### Added
- Cetirizine, methadone, baclofen, tramadol and ropivacaine (graph seed via `add_enantiomer_pair`, literature chunks, two queries each), plus (R)-ketamine and (R)-ofloxacin chunks, so every benchmark compound has evidence for both isomers. The benchmark now has 17 queries over 9 drugs and 21 chunks.
- Tests: metric unit tests, a wrong-dossier test that must be flagged, a corpus-sensitivity test, and a CIP check on every seeded SMILES.

### Compound filter (version 2)
- `InMemoryVectorStore.search(..., compound_filter=...)` and `ThinkOnGraphRetriever(compound_guardrail=True)` restrict retrieved literature to the compound named in the query; a query naming no known drug retrieves nothing. Off by default at the time; see the entry above for the new default.
- The benchmark scores both versions against the same baseline and records both in `docs/benchmark_results.json` (`chiralgraph_rag` and `chiralgraph_rag_compound_filter`).
- Four tests cover the filter, its default-off behaviour, the unknown-drug case and the two-version output.

### Corrected data
- Every affinity value in the graph and corpus now comes from a cited paper (`VERIFIED_SOURCES` in `src/evaluation/dataset.py`). Thalidomide Kd values are the Mori 2018 ITC pair (3.5 and 20 uM, units checked on the rendered supplement); ofloxacin uses Imamura 1987 (0.78 and 7.24 ug/mL, converted to nM as 2158.4 and 20034.9); ketamine, cetirizine and escitalopram match their papers.
- Removed values and claims with no checked source: the 250 nM thalidomide Kd (racemate figure), the (R)-citalopram Ki of 170 nM, the (R)-citalopram hERG IC50 of 3.9 uM and the hERG liability edge, and the 128-fold ofloxacin ratio.
- Replaced six PMIDs that pointed to unrelated papers.
- Extended `tests/test_graph.py` assertions to the sourced values.

### Removed
- The "guardrail pass rate" headline: `verification_guardrail_passed` in the reasoner was a constant at the time, so it measured nothing (it is computed in a later entry, but no pass-rate headline was reinstated).

## [Unreleased]
### Planned
- Direct automated ChEMBL / PubChem REST API ingestion pipeline.
- End-to-end Ragas evaluation dashboard comparing Naive RAG vs. Think-on-Graph ChiralGraph-RAG on larger 100+ query sets.

---

## [0.2.0] - 2026-10-28
### Added
- **Production Docker Containerization**:
  - Multi-stage [`Dockerfile`](Dockerfile) based on `python:3.11-slim` with RDKit native graphics libraries (`libxrender1`, `libxext6`, `libsm6`, `libglib2.0-0`), layer caching, and non-root security (`appuser`).
  - [`docker-compose.yml`](docker-compose.yml) supporting both zero-setup offline mode and optional full-stack profile (`--profile full`) provisioning Neo4j and Qdrant.
  - [`.dockerignore`](.dockerignore) and updated [`.gitignore`](.gitignore) excluding large demonstration video files (`*.mp4`) and cache artifacts.
- **Interactive 3D WebGL Molecular Conformer Studio (`ui/`)**:
  - Implemented 3D molecular structure rendering via 3Dmol.js driven by RDKit ETKDG v3 distance geometry and MMFF94 force field strain ranking.
  - Added **Fullscreen / Maximize View** (`⛶ Maximize` / `🗗 Minimize`) allowing full-window `100vw × 100vh` inspection with `Escape` key shortcut.
  - Standardized discrete zoom controls to **5% step intervals** strictly clamped between **50% and 150%** (100% baseline).
  - Multi-layer neutralization of scroll-wheel zooming (prototype override + DOM capture interception) ensuring mouse drag is dedicated exclusively to smooth 3D rotation.
- **Comprehensive Run Guide (`RUN_GUIDE.md`)**:
  - Detailed step-by-step documentation for environment setup, configuration modes, containerized execution, interactive UI features, and REST API examples.
- **Comprehensive Project Report (`PROJECT_REPORT.md`)**:
  - 10-chapter academic dissertation report covering the 2D stereochemical blindspot, biophysical algorithms, Think-on-Graph guarded reasoning, and quantitative benchmarking results.
- **Anti-Caching Asset Pipeline**:
  - Added `NoCacheStaticFiles` in FastAPI backend and cache-busting script versioning (`?v=...`) to ensure browser updates reflect instantly.

---

## [0.1.0] - 2026-10-23
### Added
- **Core Architecture Specification**: Created [`ARCHITECTURE.md`](ARCHITECTURE.md) outlining the 4-layer system: 3D Cheminformatics, Knowledge Graph & Vector Store, Think-on-Graph Hybrid Retriever, and Pharmacological Synthesis.
- **Deep Domain Knowledge Base**: Created [`KNOWLEDGEBASE.md`](KNOWLEDGEBASE.md) compiling foundational biophysical concepts (CIP chirality rules, $\Delta G$ binding thermodynamics, 3D conformational strain, hERG/CYP liabilities) and research paper syntheses (Think-on-Graph, MindMap, Unifying LLMs and KGs).
- **Comprehensive Project Documentation**: Created [`README.md`](README.md) with system architecture diagram, benchmark comparison tables, API reference, quickstart, and CV resume bullet points.
- **RDKit 3D Cheminformatics Engine (`src/cheminformatics/`)**:
  - Implemented Cahn-Ingold-Prelog (CIP) stereocenter detection (`(R)` vs. `(S)`).
  - Implemented stereoisomer enumeration from racemic and unassigned SMILES.
  - Implemented 3D conformer ensemble generation via ETKDG v3 distance geometry.
  - Implemented MMFF94 force field coordinate minimization, relative strain energy calculation ($\Delta E_{\text{strain}}$), and 3D shape descriptors (asphericity, eccentricity).
- **Dual-Backend Stereochemical Knowledge Graph (`src/graph/`)**:
  - Implemented Pydantic graph models for Drugs, Stereoisomers, Targets, Binding Pockets, and Clinical Liabilities.
  - Built zero-dependency in-memory graph store backed by `networkx.MultiDiGraph` with multi-hop neighborhood extraction and Cypher-like traversal.
  - Built production `Neo4j` Bolt driver store with schema uniqueness constraints and Cypher execution.
  - Seeded curated benchmarks (values re-sourced in the Unreleased section): Thalidomide (CRBN teratogenicity vs. sedation), Citalopram / Escitalopram (SERT affinity vs. hERG cardiac QT prolongation), Ketamine / Esketamine (NMDA receptor affinity disparity), and Ofloxacin / Levofloxacin (DNA gyrase 128x bactericidal potency).
- **Guarded Vector Literature Store (`src/vector/`)**:
  - Built literature store with stereochemical metadata tags (`target_chirality`, `compound_name`, `pmid`).
  - Implemented enantiomer-isolated semantic search preventing cross-isomer citation contamination.
- **Think-on-Graph (ICLR 2024) Hybrid Retriever (`src/engine/hybrid_retriever.py`)**:
  - Fused RDKit 3D properties, Knowledge Graph path traversal, and guarded vector literature retrieval.
  - Implemented automated eudismic potency ratio calculation between eutomer and distomer.
- **Pharmacological Reasoner (`src/engine/reasoner.py`)**:
  - Implemented grounded Structure-Activity Relationship (SAR) report generator.
  - Added support for deterministic offline synthesis as well as live LLM calls (Groq Llama 3.3 70B and OpenAI).
- **Comparative Benchmarking Suite (`src/evaluation/benchmark.py`)**:
  - Benchmarked Naive 2D Vector RAG against ChiralGraph-RAG across stereoselective queries.
  - Initial version reported hallucination and discrimination figures from hard-coded flags. Those figures were not computed and have been withdrawn; see the Unreleased section for the measured results.
- **Production REST API (`src/api/main.py`)**:
  - Created FastAPI microservice exposing `/health`, `/api/v1/cheminformatics/analyze`, `/api/v1/cheminformatics/enumerate`, `/api/v1/graph/drug/{name}`, `/api/v1/rag/query`, and `/api/v1/evaluation/benchmark`.
- **Automated Test Suite (`tests/`)**:
  - Implemented 13 unit and integration tests across cheminformatics, graph traversal, hybrid retrieval, and FastAPI endpoints.
  - Configured `pytest.ini` with all tests passing in ~2 seconds.
