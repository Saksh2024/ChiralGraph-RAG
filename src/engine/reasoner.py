"""
src/engine/reasoner.py
──────────────────────
Pharmacological Reasoning Agent and SAR Dossier Generator.
Produces grounded, stereochemically verified pharmacological reports.
Supports:
1. Deterministic Rule-Based Synthesis (Offline Zero-Cost Mode).
2. Live LLM API via Groq (Llama 3.3 70B) or OpenAI (GPT-4o).
"""

import json
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field

from .hybrid_retriever import ChiralEvidenceDossier, evaluate_guardrails
from ..config import settings


class SARReport(BaseModel):
    compound_name: str
    target_chirality: Optional[str]
    executive_summary: str
    conformational_profile: Dict[str, Any]
    target_affinity_breakdown: List[Dict[str, Any]]
    chiral_safety_assessment: Dict[str, Any]
    standard_rag_failure_analysis: str
    medicinal_chemistry_recommendations: List[str]
    verification_guardrail_passed: bool
    guardrail_checks: Dict[str, bool] = Field(default_factory=dict)
    guardrail_flags: List[str] = Field(default_factory=list)
    literature_evidence: List[Dict[str, Any]] = Field(default_factory=list)


class PharmacologicalReasoner:
    """Pharmacological reasoning engine synthesizing multi-hop graph and literature evidence."""

    def __init__(self, llm_provider: Optional[str] = None):
        self.llm_provider = llm_provider or settings.LLM_PROVIDER

    def generate_dossier(self, dossier: ChiralEvidenceDossier) -> SARReport:
        """Generates a complete Structure-Activity Relationship (SAR) dossier."""
        if self.llm_provider == "mock":
            return self._generate_deterministic_dossier(dossier)
        elif self.llm_provider == "groq" and settings.GROQ_API_KEY:
            return self._generate_groq_dossier(dossier)
        elif self.llm_provider == "openai" and settings.OPENAI_API_KEY:
            return self._generate_openai_dossier(dossier)
        else:
            return self._generate_deterministic_dossier(dossier)

    def _generate_deterministic_dossier(self, dossier: ChiralEvidenceDossier) -> SARReport:
        """Deterministic, grounded synthesis using physical formulas and graph paths."""
        compound = dossier.resolved_compound
        target_chirality = dossier.target_chirality
        mol_prof = dossier.molecular_profile
        graph_data = dossier.graph_disparity
        eudismic = dossier.eudismic_ratio_analysis

        # 1. Conformational Profile
        conf_summary = {}
        if mol_prof:
            conf_summary = {
                "formula": mol_prof.molecular_formula,
                "molecular_weight": mol_prof.molecular_weight,
                "stereocenters_detected": mol_prof.total_stereocenters,
                "lowest_energy_kcal_mol": mol_prof.lowest_energy_kcal_mol,
                "conformer_count": mol_prof.conformer_count,
                "3d_asphericity": mol_prof.asphericity,
                "3d_eccentricity": mol_prof.eccentricity,
            }

        # 2. Target Affinity Breakdown
        target_rows = []
        for prof in graph_data.get("isomeric_profiles", []):
            iso = prof.get("isomer", {})
            for b in prof.get("target_bindings", []):
                aff = b.get("affinity", {})
                target_rows.append({
                    "isomer_name": iso.get("name"),
                    "chirality": iso.get("chirality"),
                    "target_gene": b.get("target", {}).get("gene_symbol"),
                    "target_name": b.get("target", {}).get("name"),
                    "affinity": f"{aff.get('affinity_type')} = {aff.get('affinity_value')} {aff.get('affinity_unit')}",
                    "steric_clash_in_pocket": aff.get("steric_clash_observed", False),
                    "evidence_pmid": aff.get("evidence_pmid"),
                })

        # 3. Chiral Safety & Liability Assessment
        liabilities = []
        for prof in graph_data.get("isomeric_profiles", []):
            iso = prof.get("isomer", {})
            for l in prof.get("clinical_liabilities", []):
                liab_info = l.get("liability", {})
                liabilities.append({
                    "isomer_name": iso.get("name"),
                    "chirality": iso.get("chirality"),
                    "hazard": liab_info.get("name"),
                    "severity": liab_info.get("severity"),
                    "molecular_mechanism": liab_info.get("mechanism"),
                    "clinical_evidence": l.get("details", {}).get("clinical_evidence"),
                })

        # 4. Standard RAG Failure Analysis
        blindspot_text = (
            f"A retriever with no isomer awareness can fail on {compound}: literature describing the (R)- and "
            f"(S)-enantiomers can be returned together, so one enantiomer's affinity or liability may be "
            f"attributed to the other."
        )

        # 5. Executive Summary
        exec_summary = (
            f"Comprehensive stereochemical analysis for {compound}."
        )
        # One sentence per target: the stronger isomer can differ between targets (amisulpride: D2 vs 5-HT7)
        for comp in eudismic.get("target_comparisons", []):
            exec_summary += (
                f" The {comp['higher_affinity_isomer']}-enantiomer has the higher stored affinity "
                f"at {comp['target']} (R value / S value = {comp['eudismic_ratio_s_over_r']})."
            )

        # 6. Recommendations
        recommendations = [
            f"Prioritize pure chiral synthesis of the active eutomer to eliminate distomer-mediated liabilities.",
            f"Enforce stereochemical guardrails on all in silico screening pipelines to prevent racemic averaging.",
            f"Verify in vivo racemization rates (e.g. keto-enol tautomerism or enzymatic inversion) before clinical trial formulations.",
        ]

        # Recomputed from the evidence the dossier holds now, not copied from the retriever.
        guardrail = evaluate_guardrails(dossier)
        literature = [
            {
                "chunk_id": c.chunk.chunk_id,
                "pmid": c.chunk.pmid,
                "title": c.chunk.title,
                "isomer_tag": c.chunk.target_chirality,
                "isomer_match": c.isomer_match,
                "score": c.score,
            }
            for c in dossier.literature_evidence
        ]

        return SARReport(
            compound_name=compound,
            target_chirality=target_chirality,
            executive_summary=exec_summary,
            conformational_profile=conf_summary,
            target_affinity_breakdown=target_rows,
            chiral_safety_assessment={"liabilities": liabilities, "critical_alerts": len([l for l in liabilities if l["severity"] == "CRITICAL"])},
            standard_rag_failure_analysis=blindspot_text,
            medicinal_chemistry_recommendations=recommendations,
            verification_guardrail_passed=guardrail.passed,
            guardrail_checks=guardrail.checks,
            guardrail_flags=guardrail.flags,
            literature_evidence=literature,
        )

    def _generate_groq_dossier(self, dossier: ChiralEvidenceDossier) -> SARReport:
        """Call Groq API using Llama 3.3 70B for synthesis."""
        import httpx
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        prompt = self._build_prompt(dossier)
        payload = {
            "model": settings.GROQ_MODEL,
            "messages": [
                {"role": "system", "content": "You are an expert computational chemist and structural pharmacologist."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=30.0)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                # Parse or wrap LLM output
                base_report = self._generate_deterministic_dossier(dossier)
                base_report.executive_summary = content[:500]
                return base_report
        except Exception:
            pass
        return self._generate_deterministic_dossier(dossier)

    def _generate_openai_dossier(self, dossier: ChiralEvidenceDossier) -> SARReport:
        """Call OpenAI API for synthesis."""
        import httpx
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        prompt = self._build_prompt(dossier)
        payload = {
            "model": settings.OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": "You are an expert computational chemist and structural pharmacologist."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=30.0)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                base_report = self._generate_deterministic_dossier(dossier)
                base_report.executive_summary = content[:500]
                return base_report
        except Exception:
            pass
        return self._generate_deterministic_dossier(dossier)

    def _build_prompt(self, dossier: ChiralEvidenceDossier) -> str:
        return (
            f"Analyze the pharmacological SAR and chiral profile for {dossier.resolved_compound}.\n"
            f"Graph Evidence: {json.dumps(dossier.graph_disparity, default=str)}\n"
            f"Literature Context: {[(c.chunk.text + ' [racemate or unspecified isomer: not isomer-specific]') if c.isomer_match in ('racemate', 'unspecified') else c.chunk.text for c in dossier.literature_evidence]}\n"
            f"Explain how a retriever with no isomer awareness could misattribute this evidence, and recommend stereospecific optimization."
        )
