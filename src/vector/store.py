"""
src/vector/store.py
───────────────────
Vector store for pharmacological literature, SAR abstracts, and FDA drug inserts.
Supports:
1. In-memory lexical (Jaccard) similarity search with optional isomer and compound filters
   (zero external dependencies). This is what the retriever and the benchmark use.
2. A Qdrant backend is named in settings but is not implemented in this module.
Includes pre-seeded literature corpus tagged with stereochemical metadata.
"""

import math
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from ..config import settings

logger = logging.getLogger(__name__)


class LiteratureChunk(BaseModel):
    chunk_id: str
    compound_name: str
    target_chirality: str = Field(..., description="'R', 'S', 'RS', or 'ALL'")
    target_gene: Optional[str] = None
    pmid: Optional[str] = None
    title: str
    text: str
    evidence_level: str = "Peer-Reviewed In Vitro / In Vivo"


class ScoredChunk(BaseModel):
    chunk: LiteratureChunk
    score: float
    # How the chunk's isomer tag relates to the requested isomer:
    # "exact" (tag equals the request), "racemate" (RS: a mixture or isomers not separated, so the
    # numbers are not isomer-specific), "unspecified" (ALL), or "not_filtered" (no isomer requested).
    isomer_match: str = "not_filtered"


class InMemoryVectorStore:
    """Fast, zero-dependency in-memory vector & keyword similarity index."""

    def __init__(self):
        self.documents: List[LiteratureChunk] = []

    def add_documents(self, docs: List[LiteratureChunk]):
        self.documents.extend(docs)

    def _tokenize(self, text: str) -> set:
        return set(text.lower().replace("-", " ").replace("(", " ").replace(")", " ").split())

    @staticmethod
    def _isomer_match(doc: LiteratureChunk, chirality_filter: Optional[str]) -> str:
        if not chirality_filter or chirality_filter == "ALL":
            return "not_filtered"
        if doc.target_chirality == chirality_filter:
            return "exact"
        return {"RS": "racemate", "ALL": "unspecified"}.get(doc.target_chirality, "exact")

    def search(
        self,
        query: str,
        chirality_filter: Optional[str] = None,
        top_k: int = 4,
        compound_filter: Optional[str] = None,
    ) -> List[ScoredChunk]:
        """
        Calculates lexical relevance scores with optional filters:
        chirality_filter keeps chunks tagged with that isomer (or RS / ALL) and marks each hit's isomer_match;
        compound_filter keeps only chunks about that compound (off by default).
        """
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        results: List[ScoredChunk] = []

        for doc in self.documents:
            if compound_filter and doc.compound_name.lower() != compound_filter.lower():
                continue
            # Check chirality filter if specified (e.g. only S-isomer papers)
            if chirality_filter and chirality_filter != "ALL":
                if doc.target_chirality not in (chirality_filter, "RS", "ALL"):
                    continue

            doc_text = f"{doc.title} {doc.compound_name} {doc.target_gene or ''} {doc.text}"
            doc_tokens = self._tokenize(doc_text)

            # Jaccard + Term Match Score
            intersection = query_tokens.intersection(doc_tokens)
            union = query_tokens.union(doc_tokens)
            jaccard = len(intersection) / len(union) if union else 0.0

            # Boost if exact chemical name or chirality token matches
            boost = 1.0
            if doc.compound_name.lower() in query.lower():
                boost += 0.5
            if chirality_filter and chirality_filter.lower() in doc_tokens:
                boost += 0.3

            score = round(jaccard * boost, 4)
            if score > 0.0:
                results.append(ScoredChunk(chunk=doc, score=score, isomer_match=self._isomer_match(doc, chirality_filter)))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


def get_default_literature_corpus() -> List[LiteratureChunk]:
    """
    Benchmark corpus. Each chunk paraphrases what one cited paper reports and carries that paper's
    PMID (checked against Europe PMC). Values given in other units in the source are converted and
    the original is stated. Chunks tagged "RS" report a racemate or do not separate the isomers.
    """
    def chunk(cid, compound, chirality, gene, pmid, title, text):
        return LiteratureChunk(chunk_id=cid, compound_name=compound, target_chirality=chirality,
                               target_gene=gene, pmid=pmid, title=title, text=text)

    return [
        # Thalidomide: Mori et al. 2018 (ITC on the CRBN thalidomide-binding domain)
        chunk("LIT_THAL_001", "Thalidomide", "S", "CRBN", "29358579",
              "Structural basis of thalidomide enantiomer binding to cereblon: (S)-thalidomide",
              "(S)-thalidomide binds the thalidomide-binding domain of human cereblon (CRBN) with Kd = 3.5 uM by isothermal titration calorimetry, about 6-fold more tightly than (R)-thalidomide. Competitive elution with deuterium-stabilized enantiomers gave about 10-fold stronger CRBN binding for the (S)-enantiomer, and (S)-thalidomide caused greater teratogenic effects on zebrafish fins."),
        chunk("LIT_THAL_002", "Thalidomide", "R", "CRBN", "29358579",
              "Structural basis of thalidomide enantiomer binding to cereblon: (R)-thalidomide",
              "(R)-thalidomide binds the thalidomide-binding domain of human cereblon (CRBN) with Kd = 20 uM by isothermal titration calorimetry, weaker than (S)-thalidomide, although crystal structures show both enantiomers occupy the tri-Trp pocket. Its teratogenic effect on zebrafish fins was smaller than that of the (S)-enantiomer."),
        chunk("LIT_THAL_003", "Thalidomide", "RS", "CRBN", "32071327",
              "Thalidomide inhibits human iPSC mesendoderm differentiation by CRBN-dependent degradation of SALL4",
              "Thalidomide binding to CRBN triggers ubiquitination and proteasomal degradation of neosubstrates including SALL4, a transcription factor whose polymorphisms phenocopy thalidomide-induced limb defects in humans. The study used thalidomide without separating the enantiomers."),
        # Citalopram: Owens 2001, Storustovu 2004, Chae 2014, Witchel 2002
        chunk("LIT_CIT_001", "Citalopram", "S", "SLC6A4", "11543737",
              "Second-generation SSRIs: human monoamine transporter binding profile of escitalopram",
              "Escitalopram, the (S)-enantiomer of citalopram, inhibits the human serotonin transporter with Ki = 1.1 nM and is approximately 30-fold more potent than R-citalopram."),
        chunk("LIT_CIT_002", "Citalopram", "R", "SLC6A4", "11543737",
              "R-citalopram at the human serotonin transporter",
              "R-citalopram is a weaker inhibitor of the human serotonin transporter than escitalopram: escitalopram was approximately 30-fold more potent. A numeric Ki for R-citalopram is not given in the abstract."),
        chunk("LIT_CIT_003", "Citalopram", "S", "KCNH2", "24045971",
              "Escitalopram block of hERG potassium channels",
              "Escitalopram blocked hERG currents in HEK cells in a concentration-dependent manner with IC50 = 2.6 uM."),
        chunk("LIT_CIT_004", "Citalopram", "RS", "KCNH2", "11852052",
              "Inhibition of HERG potassium channels by the SSRI citalopram",
              "Racemic citalopram blocks HERG with IC50 = 3.97 uM. The study did not test the enantiomers separately."),
        # Ketamine: Ebert et al. 1997
        chunk("LIT_KET_001", "Ketamine", "S", "GRIN1", "9311667",
              "Norketamine, the main metabolite of ketamine, is a non-competitive NMDA receptor antagonist (S-ketamine)",
              "(S)-ketamine has Ki = 0.3 uM for the NMDA receptor complex in [3H]MK-801 homogenate binding in rat, 5 times higher affinity than (R)-ketamine."),
        chunk("LIT_KET_002", "Ketamine", "R", "GRIN1", "9311667",
              "Norketamine, the main metabolite of ketamine, is a non-competitive NMDA receptor antagonist (R-ketamine)",
              "(R)-ketamine has Ki = 1.4 uM for the NMDA receptor complex in [3H]MK-801 homogenate binding in rat, about 5 times lower affinity than (S)-ketamine."),
        # Ofloxacin: Imamura et al. 1987 (E. coli gyrase supercoiling; ug/mL converted with MW 361.37)
        chunk("LIT_OFLOX_001", "Ofloxacin", "S", "gyrA", "3032098",
              "Inhibition of DNA gyrase by optically active ofloxacin: (S)-(-)-ofloxacin",
              "(S)-(-)-ofloxacin (levofloxacin) inhibited the supercoiling activity of Escherichia coli DNA gyrase with IC50 = 2.16 uM (0.78 ug/mL), more effectively than the (R)-(+)-isomer."),
        chunk("LIT_OFLOX_002", "Ofloxacin", "R", "gyrA", "3032098",
              "Inhibition of DNA gyrase by optically active ofloxacin: (R)-(+)-ofloxacin",
              "(R)-(+)-ofloxacin inhibited the supercoiling activity of Escherichia coli DNA gyrase with IC50 = 20.0 uM (7.24 ug/mL), weaker than (S)-(-)-ofloxacin."),
        # Cetirizine: Gillard et al. 2002
        chunk("LIT_CET_001", "Cetirizine", "R", "HRH1", "11809864",
              "Binding characteristics of cetirizine and levocetirizine to human H1 histamine receptors: levocetirizine",
              "Levocetirizine, the (R)-enantiomer of cetirizine, binds human H1 receptors with Ki = 3 nM in [3H]mepyramine competition and dissociates slowly, with a half-time of about 142 minutes."),
        chunk("LIT_CET_002", "Cetirizine", "S", "HRH1", "11809864",
              "Binding characteristics of cetirizine and levocetirizine to human H1 histamine receptors: (S)-cetirizine",
              "(S)-cetirizine binds human H1 receptors with Ki = 100 nM in [3H]mepyramine competition and dissociates quickly, with a half-time of about 6 minutes."),
        # Methadone: Levinstein et al. 2024; hERG comparison from Eap et al. 2007 (PMID 17329992)
        chunk("LIT_MTD_001", "Methadone", "R", "OPRM1", "38145984",
              "Unique pharmacodynamic properties and low abuse liability of (S)-methadone: (R)-methadone",
              "(R)-methadone (levomethadone) binds the mu-opioid receptor with Ki = 7.5 nM in rat brain tissue ([3H]DAMGO competition), about 8-fold higher affinity than (S)-methadone."),
        chunk("LIT_MTD_002", "Methadone", "S", "OPRM1", "38145984",
              "Unique pharmacodynamic properties and low abuse liability of (S)-methadone: (S)-methadone",
              "(S)-methadone (esmethadone) binds the mu-opioid receptor with Ki = 60.5 nM in rat brain tissue ([3H]DAMGO competition). In patch-clamp experiments (S)-methadone blocked the hERG current 3.5-fold more potently than (R)-methadone (Eap et al. 2007)."),
        # Baclofen: Bowery et al. (rat brain synaptic membranes)
        chunk("LIT_BAC_001", "Baclofen", "R", "GABBR1", "9142424",
              "Characteristics of GABAB receptor binding sites on rat whole brain synaptic membranes: (-)-baclofen",
              "(-)-baclofen, the (R)-enantiomer, displaced saturable [3H]baclofen binding to rat brain synaptic membranes with IC50 = 0.04 uM."),
        chunk("LIT_BAC_002", "Baclofen", "S", "GABBR1", "9142424",
              "Characteristics of GABAB receptor binding sites on rat whole brain synaptic membranes: (+)-baclofen",
              "(+)-baclofen, the (S)-enantiomer, displaced saturable [3H]baclofen binding to rat brain synaptic membranes only to a much lesser extent, with IC50 = 33 uM."),
        # Tramadol: Raffa et al. 1993 ((+) = (1R,2R); (-) = (1S,2S))
        chunk("LIT_TRAM_001", "Tramadol", "R", "OPRM1", "8229760",
              "Complementary and synergistic antinociceptive interaction between the enantiomers of tramadol: (+)-tramadol",
              "(+)-tramadol, the (1R,2R)-enantiomer, binds the mu-opioid receptor with Ki = 1.33 uM, higher affinity than (-)-tramadol, and is the more potent inhibitor of serotonin uptake."),
        chunk("LIT_TRAM_002", "Tramadol", "S", "OPRM1", "8229760",
              "Complementary and synergistic antinociceptive interaction between the enantiomers of tramadol: (-)-tramadol",
              "(-)-tramadol, the (1S,2S)-enantiomer, binds the mu-opioid receptor with Ki = 24.8 uM, lower affinity than (+)-tramadol, and is the more potent inhibitor of norepinephrine uptake."),
        # Ropivacaine: Wang et al. 2026 (CHO cells, human Nav1.5)
        chunk("LIT_ROP_001", "Ropivacaine", "S", "SCN5A", "43176854",
              "Inhibitory effects of ropivacaine hydrochloride and its dextroisomer on human Nav1.5: ropivacaine",
              "Ropivacaine, the pure S(-)-enantiomer, inhibits human Nav1.5 channels expressed in CHO cells with IC50 = 4.59 uM by whole-cell patch clamp, a stronger inhibition than its dextroisomer."),
        chunk("LIT_ROP_002", "Ropivacaine", "R", "SCN5A", "43176854",
              "Inhibitory effects of ropivacaine hydrochloride and its dextroisomer on human Nav1.5: R-ropivacaine",
              "R-ropivacaine, the dextroisomer, inhibits human Nav1.5 channels expressed in CHO cells with IC50 = 6.39 uM by whole-cell patch clamp, less than ropivacaine."),
        # Fluoxetine: Hess et al. 2011 (saturation MS binding assays, human SERT; reported as equipotent)
        chunk("LIT_FLX_001", "Fluoxetine", "S", "SLC6A4", "21793219",
              "(S)- and (R)-fluoxetine as native markers in MS binding assays addressing the serotonin transporter: (S)-fluoxetine",
              "(S)-fluoxetine binds the human serotonin transporter (hSERT) with Kd = 4.4 nM in saturation mass spectrometry (MS) binding assays. Statistical analysis found the two enantiomers equipotent."),
        chunk("LIT_FLX_002", "Fluoxetine", "R", "SLC6A4", "21793219",
              "(S)- and (R)-fluoxetine as native markers in MS binding assays addressing the serotonin transporter: (R)-fluoxetine",
              "(R)-fluoxetine binds the human serotonin transporter (hSERT) with Kd = 5.2 nM in saturation mass spectrometry (MS) binding assays, equipotent with (S)-fluoxetine by statistical analysis."),
        # Bupivacaine: Franqueza et al. 1997 (hKv1.5 in Ltk- cells, whole-cell voltage clamp; Kd in umol/L)
        chunk("LIT_BUP_001", "Bupivacaine", "R", "KCNA5", "9400387",
              "Molecular determinants of stereoselective bupivacaine block of hKv1.5 channels: R(+)-bupivacaine",
              "R(+)-bupivacaine blocks open human Kv1.5 (hKv1.5) channels expressed in Ltk- cells with Kd = 4.1 uM by whole-cell voltage clamp, about 7-fold more potently than the S(-)-enantiomer. Block of the open channel is stereoselective."),
        chunk("LIT_BUP_002", "Bupivacaine", "S", "KCNA5", "9400387",
              "Molecular determinants of stereoselective bupivacaine block of hKv1.5 channels: S(-)-bupivacaine",
              "S(-)-bupivacaine (levobupivacaine) blocks open human Kv1.5 (hKv1.5) channels expressed in Ltk- cells with Kd = 27.3 uM by whole-cell voltage clamp, about 7-fold less potently than the R(+)-enantiomer."),
        # Amisulpride: Hopkins et al. 2021 (esamisulpride = S, aramisulpride = R; D2 and 5-HT7 receptors)
        chunk("LIT_AMI_001", "Amisulpride", "R", "DRD2", "33961287",
              "Discovery of nonracemic amisulpride: aramisulpride at the D2 receptor",
              "Aramisulpride, the (R)-enantiomer of amisulpride, binds the dopamine D2 receptor with Ki = 140 nM, weaker than esamisulpride at the same receptor."),
        chunk("LIT_AMI_002", "Amisulpride", "S", "DRD2", "33961287",
              "Discovery of nonracemic amisulpride: esamisulpride at the D2 receptor",
              "Esamisulpride, the (S)-enantiomer of amisulpride, binds the dopamine D2 receptor with Ki = 4.0 nM, more potent than aramisulpride at the same receptor."),
        chunk("LIT_AMI_003", "Amisulpride", "R", "HTR7", "33961287",
              "Discovery of nonracemic amisulpride: aramisulpride at the 5-HT7 receptor",
              "Aramisulpride, the (R)-enantiomer of amisulpride, binds the serotonin 5-HT7 receptor with Ki = 47 nM, more potent than esamisulpride at the same receptor."),
        chunk("LIT_AMI_004", "Amisulpride", "S", "HTR7", "33961287",
              "Discovery of nonracemic amisulpride: esamisulpride at the 5-HT7 receptor",
              "Esamisulpride, the (S)-enantiomer of amisulpride, binds the serotonin 5-HT7 receptor with Ki = 1900 nM, weaker than aramisulpride at the same receptor."),
        # Ibuprofen: Neupert et al. 1997 (human whole blood, platelet PGHS-1 / COX-1; the R value has no unit in the abstract)
        chunk("LIT_IBU_001", "Ibuprofen", "S", "PTGS1", "9351505",
              "Effects of ibuprofen enantiomers and its coenzyme A thioesters on human prostaglandin endoperoxide synthases: S-ibuprofen",
              "S-ibuprofen (dexibuprofen) inhibits human platelet prostaglandin endoperoxide synthase-1 (PGHS-1, COX-1) in whole blood with IC50 = 2.1 uM, and PGHS-2 with IC50 = 1.6 uM. S-ibuprofen is the active entity in the racemate with respect to cyclo-oxygenase activity."),
        chunk("LIT_IBU_002", "Ibuprofen", "R", "PTGS1", "9351505",
              "Effects of ibuprofen enantiomers and its coenzyme A thioesters on human prostaglandin endoperoxide synthases: R-ibuprofen",
              "R-ibuprofen inhibits human platelet prostaglandin endoperoxide synthase-1 (PGHS-1, COX-1) in whole blood with IC50 = 34.9 uM, less potently than S-ibuprofen, and shows no inhibition of PGHS-2 up to 250 uM."),
    ]


_GLOBAL_VECTOR_STORE: Optional[InMemoryVectorStore] = None


def get_vector_store() -> InMemoryVectorStore:
    """Singleton getter for the literature vector store."""
    global _GLOBAL_VECTOR_STORE
    if _GLOBAL_VECTOR_STORE is None:
        _GLOBAL_VECTOR_STORE = InMemoryVectorStore()
        _GLOBAL_VECTOR_STORE.add_documents(get_default_literature_corpus())
    return _GLOBAL_VECTOR_STORE
