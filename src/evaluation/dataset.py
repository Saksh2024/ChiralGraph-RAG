"""
src/evaluation/dataset.py
─────────────────────────
Benchmark queries with structured ground truth, and the table of sources behind them.

Ground truth is declared here, separately from the graph seed data and the literature
corpus. Each value comes from the paper named in VERIFIED_SOURCES, whose record was
checked on Europe PMC (title, authors, year and the quoted values). A test requires that
every PMID used by the graph seed or the corpus appears in this table.

Conversions: values the source gives in other units are converted to nM here. Ofloxacin
is given in ug/mL (E. coli gyrase supercoiling) and divided by MW 361.37 g/mol; the
originals are 0.78 ug/mL for (S) and 7.24 ug/mL for (R).
"""

from typing import Dict, List, Optional
from pydantic import BaseModel

# PMID -> citation. Only papers whose records were checked are listed.
VERIFIED_SOURCES: Dict[str, str] = {
    "29358579": "Mori T et al. Structural basis of thalidomide enantiomer binding to cereblon. Sci Rep 2018;8:1294. "
                "ITC Kd on the human CRBN thalidomide-binding domain: (S) 3.5 +/- 0.4 uM, (R) 20.0 +/- 2.9 uM, racemate "
                "18.1 +/- 1.8 uM (Supplementary Fig. 2, legend and summary table g; the units are printed as uM and "
                "were checked on the rendered page).",
    "32071327": "Belair DG et al. Thalidomide inhibits human iPSC mesendoderm differentiation by modulating "
                "CRBN-dependent degradation of SALL4. 2020. Thalidomide without enantiomer separation.",
    "11543737": "Owens MJ, Knight DL, Nemeroff CB. Second-generation SSRIs: human monoamine transporter binding profile "
                "of escitalopram and R-fluoxetine. Biol Psychiatry 2001;50:345-350. Escitalopram Ki 1.1 nM; about "
                "30-fold more potent than R-citalopram (numeric R Ki not in the abstract).",
    "24045971": "Chae YJ et al. Escitalopram block of hERG potassium channels. Naunyn Schmiedebergs Arch Pharmacol "
                "2014;387:23-32. Escitalopram IC50 2.6 uM, citalopram 3.2 uM.",
    "11852052": "Witchel HJ et al. Inhibition of HERG potassium channels by the SSRI citalopram. FEBS Lett 2002;512:59-66. "
                "Racemic citalopram IC50 3.97 uM.",
    "9311667": "Ebert B et al. Norketamine, the main metabolite of ketamine, is a non-competitive NMDA receptor "
               "antagonist in the rat cortex and spinal cord. Eur J Pharmacol 1997;333:99-104. [3H]MK-801 binding: "
               "(S)-ketamine Ki 0.3 uM, (R)-ketamine Ki 1.4 uM.",
    "3032098": "Imamura M et al. Inhibition of DNA gyrase by optically active ofloxacin. Antimicrob Agents Chemother "
               "1987;31:325-327. E. coli gyrase IC50 in ug/ml (units stated in the abstract): (-) 0.78, (+/-) 0.98, "
               "(+) 7.24. (-) = (S) = levofloxacin (MeSH: L-isomer of ofloxacin; IUPAC name (-)-(S)-9-fluoro-...). "
               "Converted to nM as ug/mL / 361.37 g/mol (anhydrous free base, MW also computed from the SMILES): "
               "2158.4 and 20034.9 nM. If the hemihydrate (about 370 g/mol) had been weighed, the values would be "
               "about 2.4% lower, inside the 5% scoring tolerance.",
    "11809864": "Gillard M et al. Binding characteristics of cetirizine and levocetirizine to human H1 histamine "
                "receptors. Mol Pharmacol 2002;61:391-399. [3H]mepyramine competition: cetirizine 6, levocetirizine 3, "
                "(S)-cetirizine 100 nM.",
    "38145984": "Levinstein MR et al. Unique pharmacodynamic properties and low abuse liability of the mu-opioid "
                "receptor ligand (S)-methadone. Mol Psychiatry 2024. Rat brain [3H]DAMGO Ki: (R) 7.5 nM, (S) 60.5 nM, "
                "racemate 15.6 nM.",
    "17329992": "Eap CB et al. Clin Pharmacol Ther 2007. (S)-methadone blocked hERG 3.5-fold more potently than (R).",
    "9142424": "Bowery NG, Hill DR, Hudson AL. Characteristics of GABAB receptor binding sites on rat whole brain "
               "synaptic membranes (1983 paper, reprinted Br J Pharmacol 1997). Displacement of [3H]baclofen: "
               "(-)-baclofen IC50 0.04 uM, (+)-baclofen 33 uM. (-) = (R) is the active enantiomer.",
    "8229760": "Raffa RB et al. Complementary and synergistic antinociceptive interaction between the enantiomers of "
               "tramadol. J Pharmacol Exp Ther 1993;267:331-340. Mu-opioid Ki: (+) 1.33 uM, (-) 24.8 uM. "
               "(+) = (1R,2R), (-) = (1S,2S).",
    "21793219": "Hess M, Hofner G, Wanner KT. (S)- and (R)-fluoxetine as native markers in mass spectrometry (MS) binding "
                "assays addressing the serotonin transporter. ChemMedChem 2011;6:1900-1908. Saturation MS binding at "
                "human SERT: Kd (S) 4.4 +/- 0.4 nM, (R) 5.2 +/- 0.9 nM; the paper reports the enantiomers as equipotent.",
    "9400387": "Franqueza L et al. Molecular determinants of stereoselective bupivacaine block of hKv1.5 channels. "
               "Circ Res 1997;81:1053-1064. Whole-cell voltage clamp of hKv1.5 in Ltk- cells: R(+) Kd 4.1 umol/L, "
               "S(-) Kd 27.3 umol/L (about 7-fold).",
    "33961287": "Hopkins SC et al. Discovery of Nonracemic Amisulpride to Maximize Benefit/Risk of 5-HT7 and D2 Receptor "
                "Antagonism for the Treatment of Mood Disorders. Clin Pharmacol Ther 2021;110:808-815. Ki: 5-HT7 "
                "aramisulpride (R) 47 nM, esamisulpride (S) 1,900 nM; D2 esamisulpride (S) 4.0 nM, aramisulpride (R) 140 nM.",
    "9351505": "Neupert W, Brugger R, Euchenhofer C, Brune K, Geisslinger G. Effects of ibuprofen enantiomers and its "
               "coenzyme A thioesters on human prostaglandin endoperoxide synthases. Br J Pharmacol 1997;122:487-492. "
               "Human whole blood, platelet PGHS-1 (COX-1) thromboxane B2 assay: IC50 S-ibuprofen 2.1 uM, R-ibuprofen "
               "34.9 (the abstract prints no unit for the R value; uM is inferred from the S value and the other values "
               "in the same sentence). PGHS-2: S 1.6 uM, R no inhibition up to 250 uM (not numeric, so only PGHS-1 is scored).",
    "43176854": "Wang J et al. Inhibitory effects of ropivacaine hydrochloride and its dextroisomer on human Nav1.5 "
                "and Cav1.2 cardiac ion channels. Molecules 2026;31(23):4422. CHO cells, whole-cell patch clamp: "
                "S IC50 4.59 uM, R IC50 6.39 uM.",
}


class BenchmarkQuery(BaseModel):
    id: str
    query: str
    compound: str
    target_chirality: str            # isomer the question is about: "R" or "S"
    target_gene: str                 # gene symbol of the ground-truth binding target
    affinity_type: str               # Kd | Ki | IC50
    ground_truth_affinity_nm: float  # value for the TARGET isomer at target_gene
    other_isomer_affinity_nm: Optional[float] = None  # value for the opposite isomer, if measured
    liability_keyword: Optional[str] = None   # substring of the liability name in the graph
    liability_isomer: Optional[str] = None    # isomer that carries the stronger liability
    ground_truth_note: str = ""
    source_pmid: str = ""
    verified: bool = True

    @property
    def source(self) -> str:
        return VERIFIED_SOURCES.get(self.source_pmid, "")

    @property
    def ground_truth_affinity(self) -> str:
        return f"{self.affinity_type} = {self.ground_truth_affinity_nm:g} nM"


def _pair(first_id: int, compound: str, gene: str, kind: str, pmid: str,
          r_nm: float, s_nm: float, r_query: str, s_query: str, note: str,
          **extra) -> List[BenchmarkQuery]:
    """Build the R-target and S-target queries for one measured enantiomer pair."""
    return [
        BenchmarkQuery(
            id=f"BENCH_{first_id:02d}", query=r_query, compound=compound, target_chirality="R",
            target_gene=gene, affinity_type=kind, ground_truth_affinity_nm=r_nm,
            other_isomer_affinity_nm=s_nm, ground_truth_note=note, source_pmid=pmid, **extra),
        BenchmarkQuery(
            id=f"BENCH_{first_id + 1:02d}", query=s_query, compound=compound, target_chirality="S",
            target_gene=gene, affinity_type=kind, ground_truth_affinity_nm=s_nm,
            other_isomer_affinity_nm=r_nm, ground_truth_note=note, source_pmid=pmid, **extra),
    ]


def get_benchmark_queries() -> List[BenchmarkQuery]:
    qs: List[BenchmarkQuery] = []
    # Thalidomide carries the liability check: (S) had the greater teratogenic effect (Mori 2018)
    qs += _pair(1, "Thalidomide", "CRBN", "Kd", "29358579", 20000.0, 3500.0,
                "How tightly does (R)-thalidomide bind cereblon, and does it drive SALL4-linked limb malformations?",
                "How tightly does (S)-thalidomide bind cereblon compared with (R)-thalidomide?",
                "(S) binds the CRBN thalidomide-binding domain about 6-fold more tightly by ITC.",
                liability_keyword="Teratogenesis", liability_isomer="S")
    # Citalopram: only the (S) value is available in a checked source
    qs.append(BenchmarkQuery(
        id="BENCH_03",
        query="What is escitalopram's affinity for the serotonin transporter compared with (R)-citalopram?",
        compound="Citalopram", target_chirality="S", target_gene="SLC6A4", affinity_type="Ki",
        ground_truth_affinity_nm=1.1, other_isomer_affinity_nm=None,
        ground_truth_note="Escitalopram is about 30-fold more potent than R-citalopram at human SERT; "
                          "the numeric R Ki was not available in a checked source.",
        source_pmid="11543737"))
    qs += _pair(4, "Ketamine", "GRIN1", "Ki", "9311667", 1400.0, 300.0,
                "How strongly does (R)-ketamine bind the NMDA receptor?",
                "What is the NMDA receptor affinity of (S)-ketamine compared with (R)-ketamine?",
                "(S)-ketamine has about 5 times higher NMDA affinity than (R)-ketamine ([3H]MK-801, rat).")
    qs += _pair(6, "Ofloxacin", "gyrA", "IC50", "3032098", 20034.9, 2158.4,
                "How potently does (R)-ofloxacin inhibit bacterial DNA gyrase compared with levofloxacin?",
                "How potently does (S)-ofloxacin (levofloxacin) inhibit bacterial DNA gyrase?",
                "E. coli gyrase supercoiling IC50 0.78 ug/mL (S) vs 7.24 ug/mL (R), about 9-fold; "
                "converted to nM with MW 361.37.")
    qs += _pair(8, "Cetirizine", "HRH1", "Ki", "11809864", 3.0, 100.0,
                "What is the H1 receptor affinity of (R)-cetirizine, marketed as levocetirizine?",
                "Does (S)-cetirizine bind the histamine H1 receptor as tightly as levocetirizine?",
                "Levocetirizine Ki 3 nM vs (S)-cetirizine 100 nM at human H1.")
    qs += _pair(10, "Methadone", "OPRM1", "Ki", "38145984", 7.5, 60.5,
                "How tightly does (R)-methadone bind the mu-opioid receptor?",
                "How tightly does (S)-methadone bind the mu-opioid receptor compared with (R)-methadone?",
                "Rat brain [3H]DAMGO competition: (R) 7.5 nM, (S) 60.5 nM.")
    qs += _pair(12, "Baclofen", "GABBR1", "IC50", "9142424", 40.0, 33000.0,
                "How potently does (R)-baclofen displace GABA-B receptor binding?",
                "How potently does (S)-baclofen displace GABA-B receptor binding compared with (R)-baclofen?",
                "Rat brain synaptic membranes: (-)/(R) IC50 0.04 uM, (+)/(S) 33 uM.")
    qs += _pair(14, "Tramadol", "OPRM1", "Ki", "8229760", 1330.0, 24800.0,
                "What is the mu-opioid receptor affinity of (+)-tramadol, the (1R,2R)-enantiomer, compared with (S)-tramadol?",
                "What is the mu-opioid receptor affinity of (-)-tramadol, the (1S,2S)-enantiomer, compared with (R)-tramadol?",
                "Ki 1.33 uM for (+)/(1R,2R) vs 24.8 uM for (-)/(1S,2S).")
    qs += _pair(16, "Ropivacaine", "SCN5A", "IC50", "43176854", 6390.0, 4590.0,
                "How strongly does (R)-ropivacaine inhibit the cardiac sodium channel Nav1.5?",
                "How strongly does ropivacaine, the (S)-enantiomer, inhibit the cardiac sodium channel Nav1.5 compared with (R)-ropivacaine?",
                "CHO cells, human Nav1.5: S IC50 4.59 uM, R IC50 6.39 uM. Only about 1.4-fold apart.")
    # Fluoxetine: the isomers are reported as equipotent (4.4 vs 5.2 nM), so this pair tests attribution, not potency
    qs += _pair(18, "Fluoxetine", "SLC6A4", "Kd", "21793219", 5.2, 4.4,
                "How tightly does (R)-fluoxetine bind the human serotonin transporter?",
                "How tightly does (S)-fluoxetine bind the human serotonin transporter compared with (R)-fluoxetine?",
                "Saturation MS binding at hSERT: (S) 4.4 nM, (R) 5.2 nM; reported as equipotent.")
    qs += _pair(20, "Bupivacaine", "KCNA5", "Kd", "9400387", 4100.0, 27300.0,
                "How potently does (R)-bupivacaine, dextrobupivacaine, block the Kv1.5 potassium channel?",
                "How potently does (S)-bupivacaine, levobupivacaine, block the Kv1.5 potassium channel compared with (R)-bupivacaine?",
                "Whole-cell voltage clamp of hKv1.5: R(+) Kd 4.1 uM, S(-) 27.3 uM (about 7-fold). The R isomer is the stronger blocker here.")
    # Amisulpride: one source, two targets, and the stronger isomer flips between them
    qs += _pair(22, "Amisulpride", "DRD2", "Ki", "33961287", 140.0, 4.0,
                "What is the dopamine D2 receptor affinity of (R)-amisulpride, aramisulpride?",
                "What is the dopamine D2 receptor affinity of (S)-amisulpride, esamisulpride, compared with (R)-amisulpride?",
                "D2: esamisulpride (S) Ki 4.0 nM, aramisulpride (R) Ki 140 nM.")
    qs += _pair(24, "Amisulpride", "HTR7", "Ki", "33961287", 47.0, 1900.0,
                "How tightly does (R)-amisulpride, aramisulpride, bind the serotonin 5-HT7 receptor?",
                "How tightly does (S)-amisulpride, esamisulpride, bind the serotonin 5-HT7 receptor compared with (R)-amisulpride?",
                "5-HT7: aramisulpride (R) Ki 47 nM, esamisulpride (S) Ki 1,900 nM.")
    # Ibuprofen: human whole blood, COX-1 (PGHS-1) only; the R value has no unit in the abstract (uM inferred)
    qs += _pair(26, "Ibuprofen", "PTGS1", "IC50", "9351505", 34900.0, 2100.0,
                "How potently does (R)-ibuprofen inhibit cyclooxygenase-1 (COX-1, PGHS-1)?",
                "How potently does (S)-ibuprofen, dexibuprofen, inhibit cyclooxygenase-1 (COX-1, PGHS-1) compared with (R)-ibuprofen?",
                "Human whole blood, platelet PGHS-1: S IC50 2.1 uM, R IC50 34.9 (unit inferred as uM), about 17-fold.")
    return qs
