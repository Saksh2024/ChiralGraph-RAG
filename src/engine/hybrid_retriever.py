"""
src/engine/hybrid_retriever.py
──────────────────────────────
Think-on-Graph (ToG) Inspired Hybrid Retriever.
Synthesizes:
1. RDKit 3D Cheminformatics (stereocenters, 3D conformers, steric energy).
2. Knowledge Graph Traversal (deterministic receptor binding Kd/Ki, clinical liabilities).
3. Guarded Vector Literature Search (enantiomer-isolated citation retrieval).
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field

from ..cheminformatics import StereochemistryEngine, MolecularProfile
from ..graph import InMemoryGraphStore, get_graph_store, seed_stereochemical_knowledge_graph
from ..vector import InMemoryVectorStore, get_vector_store, ScoredChunk


class GuardrailResult(BaseModel):
    """Outcome of checking a dossier against its own evidence. Computed, never a constant."""
    passed: bool
    checks: Dict[str, bool]   # every check must be True for the dossier to pass
    flags: List[str]          # things the reader should know that do not fail the dossier

    @property
    def failed(self) -> List[str]:
        return [name for name, ok in self.checks.items() if not ok]

    @property
    def status(self) -> str:
        if self.passed:
            return f"VERIFIED: {len(self.checks)}/{len(self.checks)} evidence checks passed"
        return "NOT VERIFIED: failed " + ", ".join(self.failed)


class ChiralEvidenceDossier(BaseModel):
    query: str
    resolved_compound: str
    compound_named_in_query: bool = False
    target_chirality: Optional[str] = None
    molecular_profile: Optional[MolecularProfile] = None
    graph_disparity: Dict[str, Any]
    literature_evidence: List[ScoredChunk]
    stereochemical_guardrail_status: str = ""
    guardrail: Optional[GuardrailResult] = None
    eudismic_ratio_analysis: Dict[str, Any]


def evaluate_guardrails(dossier: ChiralEvidenceDossier) -> GuardrailResult:
    """
    Checks a dossier against the evidence it carries. Used by the retriever and again by the reasoner,
    so a dossier whose evidence was altered after retrieval is judged on what it holds now.

    Checks (all must hold):
      compound_named_in_query   the compound was found in the query text, not assumed
      compound_in_graph         the graph holds isomers for the resolved compound
      target_isomer_in_graph    a requested isomer exists for that compound in the graph
      evidence_present          at least one literature chunk was retrieved
      literature_same_compound  every chunk is about the resolved compound
      literature_isomer_ok      every chunk is tagged with the requested isomer, or RS / ALL
    Flags (reported, do not fail): racemate or unspecified chunks, and no isomer requested.
    """
    chir = dossier.target_chirality
    isomers = dossier.graph_disparity.get("isomeric_profiles", [])
    lit = dossier.literature_evidence

    checks = {
        "compound_named_in_query": dossier.compound_named_in_query,
        "compound_in_graph": dossier.graph_disparity.get("isomer_count", 0) > 0,
        "target_isomer_in_graph": chir is None or any(p.get("isomer", {}).get("chirality") == chir for p in isomers),
        "evidence_present": len(lit) > 0,
        "literature_same_compound": all(c.chunk.compound_name == dossier.resolved_compound for c in lit),
        "literature_isomer_ok": chir is None or all(c.chunk.target_chirality in (chir, "RS", "ALL") for c in lit),
    }

    flags: List[str] = []
    mixed = [c.chunk.chunk_id for c in lit if chir and c.chunk.target_chirality in ("RS", "ALL")]
    if mixed:
        flags.append(
            f"{len(mixed)} of {len(lit)} literature chunks report racemate or unspecified-isomer data "
            f"({', '.join(mixed)}); their values are not specific to the ({chir}) isomer"
        )
    if chir is None:
        flags.append("no isomer was requested, so the isomer filter was not applied")
    return GuardrailResult(passed=all(checks.values()), checks=checks, flags=flags)


# A compound name that no chunk has: with the compound guardrail on, a query that names no
# known drug retrieves no literature instead of silently falling back to Thalidomide.
NO_KNOWN_COMPOUND = "\x00no-known-compound"


class ThinkOnGraphRetriever:
    """
    Executes multi-hop stereochemical graph reasoning and guarded retrieval.

    compound_guardrail=True (default, version 2): literature is filtered by isomer and restricted to the
    compound named in the query; a query that names no known drug retrieves nothing.
    compound_guardrail=False (version 1): literature is filtered by isomer only. Kept for comparison.
    """

    def __init__(
        self,
        graph_store: Optional[InMemoryGraphStore] = None,
        vector_store: Optional[InMemoryVectorStore] = None,
        chem_engine: Optional[StereochemistryEngine] = None,
        compound_guardrail: bool = True,
    ):
        self.compound_guardrail = compound_guardrail
        self.graph_store = graph_store or get_graph_store()
        # Ensure default seed data exists
        if self.graph_store.stats()["drugs"] == 0:
            seed_stereochemical_knowledge_graph(self.graph_store)

        self.vector_store = vector_store or get_vector_store()
        self.chem_engine = chem_engine or StereochemistryEngine()

    def _match_drug(self, q_lower: str) -> tuple[Optional[str], Optional[str]]:
        """
        Find a drug named in the (lower-cased) query using names from the graph.
        Isomer-specific names such as "Escitalopram ((S)-Citalopram)" resolve to (drug, chirality);
        plain drug names resolve to (drug, None); no match gives (None, None).
        Aliases are tried first, longest first, so "escitalopram" is not read as "citalopram".
        """
        aliases = []
        for iso in self.graph_store.isomers.values():
            parent = self.graph_store.drugs.get(iso.parent_drug_id)
            alias = iso.name.split(" (")[0].strip().lower()
            if parent and alias and not alias.startswith("(") and alias != parent.name.lower():
                aliases.append((alias, parent.name, iso.chirality.value))
        for alias, drug, chir in sorted(aliases, key=lambda a: -len(a[0])):
            if alias in q_lower:
                return drug, chir
        for name in sorted((d.name for d in self.graph_store.drugs.values()), key=len, reverse=True):
            if name.lower() in q_lower:
                return name, None
        return None, None

    def _extract_query_metadata(self, query: str) -> tuple[str, Optional[str]]:
        """Identify compound name and target stereocenter if present in the text."""
        q_lower = query.lower()
        drug, alias_chirality = self._match_drug(q_lower)
        if drug and alias_chirality:
            return drug, alias_chirality
        matched_drug = drug or "Thalidomide"  # default fallback (kept for backward compatibility)

        target_chirality = None
        if "(r)" in q_lower or " r " in q_lower or "r-enantiomer" in q_lower or "r-isomer" in q_lower:
            target_chirality = "R"
        elif "(s)" in q_lower or " s " in q_lower or "s-enantiomer" in q_lower or "s-isomer" in q_lower:
            target_chirality = "S"

        return matched_drug, target_chirality

    @staticmethod
    def _build_search_query(query: str, drug_name: str, chirality: Optional[str], graph_data: Dict[str, Any]) -> str:
        """
        Search text for the literature step: the user's own question, the resolved drug and isomer, and
        the target names and gene symbols the graph holds for that drug (for the requested isomer when
        one was given). The graph hop therefore steers the literature search; nothing is a fixed template.
        """
        terms: List[str] = [query, drug_name]
        if chirality:
            terms.append(f"({chirality})")
        seen = set()
        for prof in graph_data.get("isomeric_profiles", []):
            if chirality and prof.get("isomer", {}).get("chirality") != chirality:
                continue
            for b in prof.get("target_bindings", []):
                tgt = b.get("target", {})
                for text in (tgt.get("gene_symbol"), tgt.get("name")):
                    if text and text not in seen:
                        seen.add(text)
                        terms.append(text)
        return " ".join(terms)

    def retrieve(
        self,
        query: str,
        smiles: Optional[str] = None,
        chirality: Optional[str] = None,
        top_k_lit: int = 4,
    ) -> ChiralEvidenceDossier:
        """
        Main Think-on-Graph retrieval pipeline:
        1. Resolve chemistry & 3D conformers via RDKit (if SMILES provided).
        2. Traverse Knowledge Graph for stereochemical disparity.
        3. Query Vector Store with stereochemical guardrails.
        4. Calculate eudismic ratio and assemble evidence dossier.
        """
        drug_name, detected_chirality = self._extract_query_metadata(query)
        final_chirality = chirality or detected_chirality

        # 1. 3D Cheminformatics
        mol_profile: Optional[MolecularProfile] = None
        if smiles:
            try:
                mol_profile = self.chem_engine.analyze_molecule(smiles, generate_3d=True)
            except Exception:
                pass

        # 2. Knowledge Graph Traversal
        graph_data = self.graph_store.find_chiral_disparity(drug_name)

        # If a specific chirality was requested, locate its specific isomer SMILES for cheminformatics
        if not mol_profile and graph_data.get("isomeric_profiles"):
            for prof in graph_data["isomeric_profiles"]:
                iso = prof.get("isomer", {})
                if final_chirality and iso.get("chirality") == final_chirality:
                    iso_smiles = iso.get("isomeric_smiles")
                    if iso_smiles:
                        try:
                            mol_profile = self.chem_engine.analyze_molecule(iso_smiles, generate_3d=True)
                        except Exception:
                            pass
                        break

        # 3. Guarded Vector Literature Search
        # The stereochemical guardrail gate prevents attributing wrong-isomer liabilities
        known_drug, _ = self._match_drug(query.lower())
        compound_filter = None
        if self.compound_guardrail:
            compound_filter = known_drug or NO_KNOWN_COMPOUND
        lit_results = self.vector_store.search(
            query=self._build_search_query(query, drug_name, final_chirality, graph_data),
            chirality_filter=final_chirality,
            top_k=top_k_lit,
            compound_filter=compound_filter,
        )

        # 4. Eudismic Ratio & Quantitative Disparity Analysis
        eudismic_analysis = self._compute_eudismic_analysis(graph_data)

        dossier = ChiralEvidenceDossier(
            query=query,
            resolved_compound=drug_name,
            compound_named_in_query=known_drug is not None,
            target_chirality=final_chirality,
            molecular_profile=mol_profile,
            graph_disparity=graph_data,
            literature_evidence=lit_results,
            eudismic_ratio_analysis=eudismic_analysis,
        )
        dossier.guardrail = evaluate_guardrails(dossier)
        dossier.stereochemical_guardrail_status = dossier.guardrail.status
        return dossier

    def _compute_eudismic_analysis(self, graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates eudismic potency ratios between eutomer and distomer."""
        profiles = graph_data.get("isomeric_profiles", [])
        if len(profiles) < 2:
            return {"status": "INSUFFICIENT_ISOMERS"}

        r_profile = next((p for p in profiles if p.get("isomer", {}).get("chirality") == "R"), None)
        s_profile = next((p for p in profiles if p.get("isomer", {}).get("chirality") == "S"), None)

        if not r_profile or not s_profile:
            return {"status": "COMPARISON_UNAVAILABLE"}

        r_bindings = {b["target"]["gene_symbol"]: b["affinity"] for b in r_profile.get("target_bindings", [])}
        s_bindings = {b["target"]["gene_symbol"]: b["affinity"] for b in s_profile.get("target_bindings", [])}

        common_targets = sorted(set(r_bindings.keys()).intersection(set(s_bindings.keys())))  # sorted: stable order
        comparisons = []

        for target in common_targets:
            r_aff = r_bindings[target]
            s_aff = s_bindings[target]
            val_r = r_aff.get("affinity_value", 1.0)
            val_s = s_aff.get("affinity_value", 1.0)

            # Lower value = higher affinity
            ratio = round(val_r / val_s, 2) if val_s > 0 else 1.0
            comparisons.append({
                "target": target,
                "r_value": f"{val_r} {r_aff.get('affinity_unit', 'nM')}",
                "s_value": f"{val_s} {s_aff.get('affinity_unit', 'nM')}",
                "eudismic_ratio_s_over_r": ratio,
                "higher_affinity_isomer": "(S)" if val_s < val_r else "(R)",
            })

        return {
            "compound": graph_data.get("query_drug"),
            "target_comparisons": comparisons,
            "r_liabilities": len(r_profile.get("clinical_liabilities", [])),
            "s_liabilities": len(s_profile.get("clinical_liabilities", [])),
        }
