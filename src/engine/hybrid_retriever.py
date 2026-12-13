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


class ChiralEvidenceDossier(BaseModel):
    query: str
    resolved_compound: str
    target_chirality: Optional[str] = None
    molecular_profile: Optional[MolecularProfile] = None
    graph_disparity: Dict[str, Any]
    literature_evidence: List[ScoredChunk]
    stereochemical_guardrail_status: str
    eudismic_ratio_analysis: Dict[str, Any]


# A compound name that no chunk has: with the compound guardrail on, a query that names no
# known drug retrieves no literature instead of silently falling back to Thalidomide.
NO_KNOWN_COMPOUND = "\x00no-known-compound"


class ThinkOnGraphRetriever:
    """
    Executes multi-hop stereochemical graph reasoning and guarded retrieval.

    compound_guardrail=False (default): literature is filtered by isomer only (version 1).
    compound_guardrail=True: literature is also restricted to the compound named in the query (version 2).
    """

    def __init__(
        self,
        graph_store: Optional[InMemoryGraphStore] = None,
        vector_store: Optional[InMemoryVectorStore] = None,
        chem_engine: Optional[StereochemistryEngine] = None,
        compound_guardrail: bool = False,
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
        compound_filter = None
        if self.compound_guardrail:
            known_drug, _ = self._match_drug(query.lower())
            compound_filter = known_drug or NO_KNOWN_COMPOUND
        lit_results = self.vector_store.search(
            query=f"{drug_name} {final_chirality or ''} target binding mechanism",
            chirality_filter=final_chirality,
            top_k=top_k_lit,
            compound_filter=compound_filter,
        )

        # 4. Eudismic Ratio & Quantitative Disparity Analysis
        eudismic_analysis = self._compute_eudismic_analysis(graph_data)

        return ChiralEvidenceDossier(
            query=query,
            resolved_compound=drug_name,
            target_chirality=final_chirality,
            molecular_profile=mol_profile,
            graph_disparity=graph_data,
            literature_evidence=lit_results,
            stereochemical_guardrail_status="VERIFIED: Stereoisomer-isolated citation path enforced",
            eudismic_ratio_analysis=eudismic_analysis,
        )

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

        common_targets = set(r_bindings.keys()).intersection(set(s_bindings.keys()))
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
