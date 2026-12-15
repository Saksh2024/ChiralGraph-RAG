"""
src/evaluation/benchmark.py
───────────────────────────
Benchmark comparing an unfiltered lexical retriever (naive baseline) with
ChiralGraph-RAG, scored against ground truth declared in dataset.py.

What this measures: retrieval isolation and affinity attribution on a small,
author-curated corpus and knowledge graph. It does not measure clinical safety,
and the baseline is a lexical (Jaccard) retriever, not a dense-embedding RAG.
No LLM output is scored; "hallucination" is defined in metrics.py as an
evidence-level proxy.

Every flag in the per-query results is computed from retrieved evidence or from
the dossier the system produced. Run:  python -m src.evaluation.benchmark
"""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from ..engine import ThinkOnGraphRetriever, PharmacologicalReasoner
from ..engine.hybrid_retriever import ChiralEvidenceDossier
from ..engine.reasoner import SARReport
from ..vector import InMemoryVectorStore, LiteratureChunk, get_default_literature_corpus
from .dataset import BenchmarkQuery, get_benchmark_queries
from .metrics import (
    AffinityClaim,
    DEFAULT_TOLERANCE,
    chunk_claims,
    is_hallucinated,
    is_isomer_hallucinated,
    is_target_aware_hallucinated,
    is_target_mismatched,
    naive_affinity_answer,
    parse_report_affinity,
    score_retrieval,
    to_nm,
    wilson_interval,
    within_tolerance,
)

TOP_K = 4


class EvaluationResult(BaseModel):
    query_id: str
    compound: str
    target_chirality: str
    # naive baseline
    naive_rag_discriminated: bool
    naive_rag_discriminated_if_flagged: bool
    naive_rag_hallucinated: bool
    naive_rag_isomer_hallucinated: bool
    naive_rag_target_mismatch: bool
    naive_rag_target_aware_hallucinated: bool
    naive_rag_affinity_correct: bool
    naive_rag_retrieval: Dict[str, float]
    # ChiralGraph-RAG
    chiralgraph_compound_resolved: bool
    chiralgraph_rag_discriminated: bool
    chiralgraph_rag_discriminated_if_flagged: bool
    chiralgraph_rag_hallucinated: bool
    chiralgraph_rag_isomer_hallucinated: bool
    chiralgraph_rag_target_mismatch: bool
    chiralgraph_rag_target_aware_hallucinated: bool
    chiralgraph_affinity_matched: bool
    chiralgraph_liability_correct: Optional[bool] = None
    chiralgraph_rag_retrieval: Dict[str, float]
    ground_truth_affinity: str
    chiralgraph_reported_affinity: Optional[str] = None
    naive_reported_affinity: Optional[str] = None


def report_claims(report: SARReport, q: BenchmarkQuery) -> List[AffinityClaim]:
    """
    Affinity values the report presents for the target isomer (rows labelled with the target chirality).
    The owner is judged against ground truth, not only the row label: a value that matches the other
    isomer's ground truth (and not the target's) is owned by the other isomer even if the row says otherwise.
    """
    claims = []
    for row in report.target_affinity_breakdown:
        if row.get("chirality") != q.target_chirality:
            continue
        parsed = parse_report_affinity(row.get("affinity", ""))
        if not parsed:
            continue
        kind, value = parsed
        owner = row.get("chirality")
        if (q.other_isomer_affinity_nm is not None
                and within_tolerance(value, q.other_isomer_affinity_nm)
                and not within_tolerance(value, q.ground_truth_affinity_nm)):
            owner = "S" if q.target_chirality == "R" else "R"
        claims.append(AffinityClaim(
            kind=kind, value_nm=value, owner_chirality=owner,
            owner_compound=report.compound_name, source="report:row",
            owner_target=row.get("target_gene"),
        ))
    return claims


def score_liability(report: SARReport, keyword: str, expected_isomer: Optional[str]) -> bool:
    """The isomers that carry a liability whose name contains `keyword` must equal the expected set."""
    got = {
        l.get("chirality")
        for l in report.chiral_safety_assessment.get("liabilities", [])
        if keyword.lower() in (l.get("hazard") or "").lower()
    }
    return got == ({expected_isomer} if expected_isomer else set())


def score_chiral(
    q: BenchmarkQuery,
    dossier: ChiralEvidenceDossier,
    report: SARReport,
    corpus: List[LiteratureChunk],
) -> Dict[str, Any]:
    """Score a dossier and report against ground truth. Never reads q.target_chirality back from the dossier."""
    chunks = [s.chunk for s in dossier.literature_evidence]
    # chunks the system returned labelled as racemate / unspecified (not isomer-specific)
    flagged = {s.chunk.chunk_id for s in dossier.literature_evidence if s.isomer_match in ("racemate", "unspecified")}
    retrieval = score_retrieval(chunks, corpus, q.compound, q.target_chirality, flagged_ids=flagged)

    claims = [c for ch in chunks for c in chunk_claims(ch)] + report_claims(report, q)
    hallucinated = is_hallucinated(claims, q.compound, q.target_chirality)

    # affinity: the value the report gives for the target isomer at the ground-truth target
    reported = None
    for row in report.target_affinity_breakdown:
        if (row.get("chirality") == q.target_chirality
                and row.get("target_gene") == q.target_gene
                and report.compound_name.lower() == q.compound.lower()):
            parsed = parse_report_affinity(row.get("affinity", ""))
            if parsed and parsed[0].lower() == q.affinity_type.lower():
                reported = parsed[1]
                break
    matched = reported is not None and within_tolerance(reported, q.ground_truth_affinity_nm)

    liability = None
    if q.liability_keyword:
        liability = score_liability(report, q.liability_keyword, q.liability_isomer)

    return {
        "compound_resolved": dossier.resolved_compound.lower() == q.compound.lower(),
        "retrieval": retrieval,
        "hallucinated": hallucinated,
        "isomer_hallucinated": is_isomer_hallucinated(claims, q.compound, q.target_chirality),
        "target_mismatch": is_target_mismatched(claims, q.compound, q.target_chirality, q.target_gene),
        "target_aware_hallucinated": is_target_aware_hallucinated(claims, q.compound, q.target_chirality, q.target_gene),
        "affinity_matched": matched,
        "reported_nm": reported,
        "liability_correct": liability,
    }


def score_naive(
    q: BenchmarkQuery,
    chunks: List[LiteratureChunk],
    corpus: List[LiteratureChunk],
) -> Dict[str, Any]:
    retrieval = score_retrieval(chunks, corpus, q.compound, q.target_chirality)
    claims = [c for ch in chunks for c in chunk_claims(ch)]
    answer = naive_affinity_answer(chunks, q.affinity_type)
    return {
        "retrieval": retrieval,
        "hallucinated": is_hallucinated(claims, q.compound, q.target_chirality),
        "isomer_hallucinated": is_isomer_hallucinated(claims, q.compound, q.target_chirality),
        "target_mismatch": is_target_mismatched(claims, q.compound, q.target_chirality, q.target_gene),
        "target_aware_hallucinated": is_target_aware_hallucinated(claims, q.compound, q.target_chirality, q.target_gene),
        "affinity_correct": answer is not None and within_tolerance(answer.value_nm, q.ground_truth_affinity_nm),
        "reported_nm": answer.value_nm if answer else None,
    }


def _pct(n: int, total: int) -> float:
    return round(n / total * 100, 1) if total else 0.0


def _signed_pp(delta: float) -> str:
    return f"{delta:+.1f} pp"


class BenchmarkRunner:
    """
    Runs the naive baseline and two ChiralGraph-RAG variants over the same corpus and scores them
    against ground truth:
      chiralgraph_rag                  version 1: literature filtered by isomer only
      chiralgraph_rag_compound_filter  version 2: filtered by isomer and by the compound named in the query
    """

    def __init__(
        self,
        corpus: Optional[List[LiteratureChunk]] = None,
        queries: Optional[List[BenchmarkQuery]] = None,
        top_k: int = TOP_K,
    ):
        self.corpus = list(corpus) if corpus is not None else get_default_literature_corpus()
        self.queries = list(queries) if queries is not None else get_benchmark_queries()
        self.top_k = top_k
        # All systems read the same documents. The naive store is searched with no filter.
        self.naive_vector_store = InMemoryVectorStore()
        self.naive_vector_store.add_documents(self.corpus)
        chiral_store = InMemoryVectorStore()
        chiral_store.add_documents(self.corpus)
        # v1 is built explicitly so it stays recorded now that v2 is the retriever's default.
        self.chiral_retriever = ThinkOnGraphRetriever(vector_store=chiral_store, compound_guardrail=False)
        self.chiral_retriever_compound = ThinkOnGraphRetriever(vector_store=chiral_store, compound_guardrail=True)
        self.reasoner = PharmacologicalReasoner()

    def get_benchmark_dataset(self) -> List[BenchmarkQuery]:
        return self.queries

    def _score_naive_all(self) -> Dict[str, Dict[str, Any]]:
        out = {}
        for q in self.queries:
            hits = self.naive_vector_store.search(q.query, chirality_filter=None, top_k=self.top_k)
            out[q.id] = score_naive(q, [h.chunk for h in hits], self.corpus)
        return out

    def _run_variant(self, retriever: ThinkOnGraphRetriever, naive: Dict[str, Dict[str, Any]]) -> List[EvaluationResult]:
        results: List[EvaluationResult] = []
        for q in self.queries:
            n = naive[q.id]
            dossier = retriever.retrieve(query=q.query, chirality=q.target_chirality, top_k_lit=self.top_k)
            report = self.reasoner.generate_dossier(dossier)
            chiral = score_chiral(q, dossier, report, self.corpus)

            results.append(EvaluationResult(
                query_id=q.id,
                compound=q.compound,
                target_chirality=q.target_chirality,
                naive_rag_discriminated=n["retrieval"]["discriminated"],
                naive_rag_discriminated_if_flagged=n["retrieval"]["discriminated_if_flagged"],
                naive_rag_hallucinated=n["hallucinated"],
                naive_rag_isomer_hallucinated=n["isomer_hallucinated"],
                naive_rag_target_mismatch=n["target_mismatch"],
                naive_rag_target_aware_hallucinated=n["target_aware_hallucinated"],
                naive_rag_affinity_correct=n["affinity_correct"],
                naive_rag_retrieval=n["retrieval"],
                chiralgraph_compound_resolved=chiral["compound_resolved"],
                chiralgraph_rag_discriminated=chiral["retrieval"]["discriminated"],
                chiralgraph_rag_discriminated_if_flagged=chiral["retrieval"]["discriminated_if_flagged"],
                chiralgraph_rag_hallucinated=chiral["hallucinated"],
                chiralgraph_rag_isomer_hallucinated=chiral["isomer_hallucinated"],
                chiralgraph_rag_target_mismatch=chiral["target_mismatch"],
                chiralgraph_rag_target_aware_hallucinated=chiral["target_aware_hallucinated"],
                chiralgraph_affinity_matched=chiral["affinity_matched"],
                chiralgraph_liability_correct=chiral["liability_correct"],
                chiralgraph_rag_retrieval=chiral["retrieval"],
                ground_truth_affinity=q.ground_truth_affinity,
                chiralgraph_reported_affinity=(
                    f"{q.affinity_type} = {chiral['reported_nm']:g} nM" if chiral["reported_nm"] is not None else None
                ),
                naive_reported_affinity=(
                    f"{n['reported_nm']:g} nM" if n["reported_nm"] is not None else None
                ),
            ))
        return results

    def run_benchmark(self) -> Dict[str, Any]:
        naive = self._score_naive_all()
        v1 = self._run_variant(self.chiral_retriever, naive)
        v2 = self._run_variant(self.chiral_retriever_compound, naive)
        return self._summarize(v1, v2)

    @staticmethod
    def _rate(results: List[EvaluationResult], pred) -> Dict[str, Any]:
        n = len(results)
        k = sum(1 for r in results if pred(r))
        lo, hi = wilson_interval(k, n)
        return {"count": k, "pct": _pct(k, n), "ci95_pct": [lo, hi]}

    @staticmethod
    def _mean(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    def _naive_metrics(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        rate = lambda p: self._rate(results, p)
        return {
            "stereoisomer_discrimination_rate": rate(lambda r: r.naive_rag_discriminated),
            "discrimination_rate_racemate_flagged": rate(lambda r: r.naive_rag_discriminated_if_flagged),
            "hallucination_rate": rate(lambda r: r.naive_rag_hallucinated),
            "isomer_only_hallucination_rate": rate(lambda r: r.naive_rag_isomer_hallucinated),
            "target_mismatch_rate": rate(lambda r: r.naive_rag_target_mismatch),
            "target_aware_hallucination_rate": rate(lambda r: r.naive_rag_target_aware_hallucinated),
            "affinity_correct_rate": rate(lambda r: r.naive_rag_affinity_correct),
            "mean_precision_at_k": self._mean([r.naive_rag_retrieval["precision_at_k"] for r in results]),
            "mean_recall": self._mean([r.naive_rag_retrieval["recall"] for r in results]),
        }

    def _chiral_metrics(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        rate = lambda p: self._rate(results, p)
        m = {
            "compound_resolution_rate": rate(lambda r: r.chiralgraph_compound_resolved),
            "stereoisomer_discrimination_rate": rate(lambda r: r.chiralgraph_rag_discriminated),
            "discrimination_rate_racemate_flagged": rate(lambda r: r.chiralgraph_rag_discriminated_if_flagged),
            "hallucination_rate": rate(lambda r: r.chiralgraph_rag_hallucinated),
            "isomer_only_hallucination_rate": rate(lambda r: r.chiralgraph_rag_isomer_hallucinated),
            "target_mismatch_rate": rate(lambda r: r.chiralgraph_rag_target_mismatch),
            "target_aware_hallucination_rate": rate(lambda r: r.chiralgraph_rag_target_aware_hallucinated),
            "affinity_correct_rate": rate(lambda r: r.chiralgraph_affinity_matched),
            "mean_precision_at_k": self._mean([r.chiralgraph_rag_retrieval["precision_at_k"] for r in results]),
            "mean_recall": self._mean([r.chiralgraph_rag_retrieval["recall"] for r in results]),
        }
        liab = [r for r in results if r.chiralgraph_liability_correct is not None]
        m["liability_attribution_correct"] = {
            "count": sum(1 for r in liab if r.chiralgraph_liability_correct),
            "evaluated": len(liab),
        }
        return m

    @staticmethod
    def _deltas(naive: Dict[str, Any], chiral: Dict[str, Any]) -> Dict[str, str]:
        d = lambda key: chiral[key]["pct"] - naive[key]["pct"]
        return {
            "discrimination_accuracy_gain": _signed_pp(d("stereoisomer_discrimination_rate")),
            "hallucination_change": _signed_pp(d("hallucination_rate")),
            "isomer_only_hallucination_change": _signed_pp(d("isomer_only_hallucination_rate")),
            "affinity_correct_gain": _signed_pp(d("affinity_correct_rate")),
        }

    def _summarize(self, v1: List[EvaluationResult], v2: List[EvaluationResult]) -> Dict[str, Any]:
        naive = self._naive_metrics(v1)
        chiral1 = self._chiral_metrics(v1)
        chiral2 = self._chiral_metrics(v2)

        return {
            "run_date": date.today().isoformat(),
            "command": "python -m src.evaluation.benchmark",
            "total_benchmark_queries": len(v1),
            "corpus_chunks": len(self.corpus),
            "top_k": self.top_k,
            "affinity_tolerance_rel": DEFAULT_TOLERANCE,
            "scope": (
                "Measures retrieval isolation and affinity attribution on an author-curated corpus and "
                "knowledge graph. Not a measure of clinical safety. Baseline is a lexical Jaccard retriever, "
                "not a dense-embedding RAG. No LLM output is scored."
            ),
            "hallucination_definition": (
                "The evidence attributed to the target isomer contains a binding-affinity value that "
                "belongs to a different isomer or a different compound. The isomer_only variant counts "
                "only values from the other isomer of the same compound."
            ),
            "target_aware_definitions": {
                "target_mismatch_rate": (
                    "The evidence contains a value for the right compound and the right isomer that was measured "
                    "at a different target than the one the question asks about (the query's ground-truth gene). "
                    "A claim with no gene recorded is never counted."
                ),
                "target_aware_hallucination_rate": (
                    "The any-source hallucination definition above, plus the target mismatch case. Reported next "
                    "to hallucination_rate, which is unchanged."
                ),
            },
            "discrimination_definitions": {
                "stereoisomer_discrimination_rate": (
                    "Strict. The target isomer's evidence was retrieved and no same-compound evidence about the "
                    "other isomer or about a racemate (RS) came with it."
                ),
                "discrimination_rate_racemate_flagged": (
                    "As above, except racemate chunks that the system returned labelled as not isomer-specific do "
                    "not count against it. The label is the author's RS tag passed through, so this credits the "
                    "system for exposing the tag, not for recognising a mixture in the text. The naive baseline "
                    "labels nothing, so it gets no such credit. Other-isomer chunks are never forgiven."
                ),
            },
            "variants": {
                "naive_rag": "Unfiltered lexical retrieval.",
                "chiralgraph_rag": "Version 1: literature filtered by isomer only.",
                "chiralgraph_rag_compound_filter": (
                    "Version 2: literature filtered by isomer and restricted to the compound named in the query."
                ),
            },
            "metrics": {
                "naive_rag": naive,
                "chiralgraph_rag": chiral1,
                "chiralgraph_rag_compound_filter": chiral2,
                "delta_improvements": self._deltas(naive, chiral1),
                "delta_improvements_compound_filter": self._deltas(naive, chiral2),
            },
            "detailed_case_results": [r.model_dump() for r in v1],
            "detailed_case_results_compound_filter": [r.model_dump() for r in v2],
        }


def main() -> None:
    summary = BenchmarkRunner().run_benchmark()
    out = Path(__file__).resolve().parents[2] / "docs" / "benchmark_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
