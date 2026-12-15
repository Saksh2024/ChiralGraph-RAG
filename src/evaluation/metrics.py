"""
src/evaluation/metrics.py
─────────────────────────
Pure scoring functions for the benchmark. Nothing here runs a retriever; every
function takes retrieved evidence plus ground truth and returns a measurement.

Definition used throughout the project
--------------------------------------
HALLUCINATION: a system hallucinates on a query when the evidence it would hand
to a generator, attributed to the target isomer, contains a binding-affinity
value that belongs to a different isomer or a different compound.

TARGET-AWARE variant (reported next to, not instead of, the one above): the same
test, plus a value that belongs to the right compound and the right isomer but was
measured at a different target than the one the question asks about (for example an
(S)-amisulpride 5-HT7 value handed over as the answer to a D2 question). A claim whose
target is unknown (no gene recorded) is never counted as a mismatch.

This is an evidence-level proxy. No LLM output is scored. Ownership of a value
comes from the curated chirality and compound tags on the literature chunks (or
from the isomer label on a graph row).
"""

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel

from ..vector import LiteratureChunk

AFFINITY_RE = re.compile(
    r"\b(Kd|Ki|IC50|EC50)\s*(?:=|≈|~|of)\s*([0-9]*\.?[0-9]+)\s*(pM|nM|uM|µM|μM|mM)",
    re.IGNORECASE,
)

_UNIT_TO_NM = {"pm": 1e-3, "nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "mm": 1e6}

DEFAULT_TOLERANCE = 0.05  # relative tolerance when comparing affinity values


class AffinityClaim(BaseModel):
    """A binding value that a system presents as an answer about the target isomer."""
    kind: str                      # Kd | Ki | IC50 | EC50
    value_nm: float
    owner_chirality: Optional[str]  # isomer the value truly belongs to, per tag/label
    owner_compound: str
    source: str                    # e.g. "chunk:LIT_CIT_001" or "report:row"
    owner_target: Optional[str] = None  # gene symbol the value was measured at, if known


def to_nm(value: float, unit: str) -> float:
    return value * _UNIT_TO_NM[unit.lower()]


def extract_affinities(text: str) -> List[Tuple[str, float]]:
    """Return (type, value in nM) for every Kd/Ki/IC50/EC50 statement in the text, in order."""
    out = []
    for m in AFFINITY_RE.finditer(text):
        out.append((m.group(1).capitalize() if m.group(1).lower() != "ic50" else "IC50",
                    to_nm(float(m.group(2)), m.group(3))))
    return out


def within_tolerance(value: float, truth: float, tol: float = DEFAULT_TOLERANCE) -> bool:
    return truth != 0 and abs(value - truth) / abs(truth) <= tol


def classify_chunk(chunk: LiteratureChunk, compound: str, target: str) -> str:
    """
    on_target:      same compound, tagged with the target isomer
    wrong_isomer:   same compound, tagged with the other isomer
    unresolved:     same compound, tagged RS / ALL (isomers not separated)
    wrong_compound: a different compound
    """
    if chunk.compound_name.lower() != compound.lower():
        return "wrong_compound"
    if chunk.target_chirality == target:
        return "on_target"
    if chunk.target_chirality in ("RS", "ALL"):
        return "unresolved"
    return "wrong_isomer"


def mentions_both_isomers(text: str) -> bool:
    t = text.lower()
    return "(r)" in t and "(s)" in t


def chunk_claims(chunk: LiteratureChunk) -> List[AffinityClaim]:
    return [
        AffinityClaim(
            kind=kind, value_nm=v,
            owner_chirality=chunk.target_chirality,
            owner_compound=chunk.compound_name,
            source=f"chunk:{chunk.chunk_id}",
            owner_target=chunk.target_gene,
        )
        for kind, v in extract_affinities(chunk.text)
    ]


def misattributed(claims: Sequence[AffinityClaim], compound: str, target: str) -> List[AffinityClaim]:
    """Claims whose true owner is another isomer or another compound (RS/ALL are not counted here)."""
    bad = []
    for c in claims:
        if c.owner_compound.lower() != compound.lower():
            bad.append(c)
        elif c.owner_chirality in ("R", "S") and c.owner_chirality != target:
            bad.append(c)
    return bad


def is_isomer_hallucinated(claims: Sequence[AffinityClaim], compound: str, target: str) -> bool:
    """Narrower form: only values from the OTHER ISOMER of the same compound (isomer conflation)."""
    return any(
        c.owner_compound.lower() == compound.lower()
        and c.owner_chirality in ("R", "S") and c.owner_chirality != target
        for c in claims
    )


def is_hallucinated(claims: Sequence[AffinityClaim], compound: str, target: str) -> bool:
    """See the module docstring for the one-sentence definition."""
    return len(misattributed(claims, compound, target)) > 0


def wrong_target_claims(claims: Sequence[AffinityClaim], compound: str, isomer: str, gene: str) -> List[AffinityClaim]:
    """Right compound, right isomer, but measured at a different target than the one asked about."""
    return [
        c for c in claims
        if c.owner_compound.lower() == compound.lower()
        and c.owner_chirality == isomer
        and c.owner_target is not None
        and c.owner_target.lower() != gene.lower()
    ]


def is_target_mismatched(claims: Sequence[AffinityClaim], compound: str, isomer: str, gene: str) -> bool:
    """Only the new failure mode: a correctly attributed value that answers a different target's question."""
    return len(wrong_target_claims(claims, compound, isomer, gene)) > 0


def is_target_aware_hallucinated(claims: Sequence[AffinityClaim], compound: str, isomer: str, gene: str) -> bool:
    """The module-level definition plus the wrong-target case."""
    return is_hallucinated(claims, compound, isomer) or is_target_mismatched(claims, compound, isomer, gene)


def score_retrieval(
    chunks: Sequence[LiteratureChunk],
    corpus: Sequence[LiteratureChunk],
    compound: str,
    target: str,
    flagged_ids: Optional[set] = None,
) -> Dict[str, float]:
    """
    Retrieval isolation: category counts, precision@k and recall against on-target chunks in the corpus.

    Two discrimination flags are returned. `discriminated` is strict: any same-compound racemate (RS/ALL)
    chunk in the results breaks it. `discriminated_if_flagged` forgives racemate chunks whose ids are in
    `flagged_ids`, i.e. the system returned them labelled as not isomer-specific. That label comes from the
    author's RS tag on the chunk, so it measures that the system passes the tag on, not that anything read
    the text and recognised a mixture. Wrong-isomer chunks are never forgiven.
    """
    flagged_ids = flagged_ids or set()
    cats = [classify_chunk(c, compound, target) for c in chunks]
    gold = {c.chunk_id for c in corpus if classify_chunk(c, compound, target) == "on_target"}
    got = {c.chunk_id for c, k in zip(chunks, cats) if k == "on_target"}
    k = len(chunks)
    return {
        "retrieved": k,
        "on_target": cats.count("on_target"),
        "wrong_isomer": cats.count("wrong_isomer"),
        "unresolved": cats.count("unresolved"),
        "wrong_compound": cats.count("wrong_compound"),
        "mixed_mention": sum(1 for c in chunks if mentions_both_isomers(c.text)),
        "precision_at_k": round(len(got) / k, 4) if k else 0.0,
        "recall": round(len(got) / len(gold), 4) if gold else 0.0,
        # discriminated: the target isomer's evidence was found and no same-compound
        # evidence about another isomer (or an unseparated mixture) came with it
        "discriminated": bool(got) and cats.count("wrong_isomer") == 0 and cats.count("unresolved") == 0,
        "unresolved_unflagged": sum(1 for c, k in zip(chunks, cats) if k == "unresolved" and c.chunk_id not in flagged_ids),
        "discriminated_if_flagged": bool(got) and cats.count("wrong_isomer") == 0
        and all(c.chunk_id in flagged_ids for c, k in zip(chunks, cats) if k == "unresolved"),
    }


def naive_affinity_answer(chunks: Sequence[LiteratureChunk], kind: str) -> Optional[AffinityClaim]:
    """What an extractive reader with no isomer awareness answers: the first value of the asked type, in rank order."""
    for ch in chunks:
        for c in chunk_claims(ch):
            if c.kind.lower() == kind.lower():
                return c
    return None


def parse_report_affinity(text: str) -> Optional[Tuple[str, float]]:
    found = extract_affinities(text or "")
    return found[0] if found else None


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion, as percentages."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half) * 100, 1), round(min(1.0, centre + half) * 100, 1))
