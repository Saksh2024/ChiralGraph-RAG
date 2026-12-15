"""
src/graph/seed_data.py
──────────────────────
Populates the Stereochemical Knowledge Graph with enantiomer pairs whose
affinity values are taken from cited primary sources. Every `evidence_pmid`
below was checked against the Europe PMC record for that paper; see
VERIFIED_SOURCES in src/evaluation/dataset.py for the citation behind each one.
Where a source reports a value in other units (ug/mL, uM) the conversion is noted.
"""

from typing import Optional

from .schema import (
    DrugNode,
    StereoisomerNode,
    TargetNode,
    BindingPocketNode,
    ClinicalLiabilityNode,
    BindingRelation,
    LiabilityRelation,
    ChiralityType,
    LiabilitySeverity,
)
from .store import InMemoryGraphStore


def add_enantiomer_pair(
    store: InMemoryGraphStore,
    key: str,
    name: str,
    cas_number: str,
    indication: str,
    description: str,
    isomers: dict,
    target: dict,
    bindings: dict,
    extra_targets: Optional[list] = None,
):
    """
    Add a drug with its two enantiomers, a primary target, and one sourced affinity per enantiomer.

    isomers:  {"R": {"name", "smiles", "role"}, "S": {...}}
    target:   {"id", "name", "gene", "uniprot", "class", "organism"}   (organism optional)
    bindings: {"R": {"type", "value", "unit", "pmid", "primary"}, "S": {...}}   (pmid optional)
    extra_targets: optional list of {"target": {...}, "bindings": {"R": {...}, "S": {...}}} for further
                   targets measured for the same pair (for example amisulpride at D2 and 5-HT7).
    A target whose gene symbol is already in the graph is reused rather than duplicated.
    Molecular formula and weight are computed from the SMILES with RDKit.
    """
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit.Chem.Descriptors import MolWt

    drug_id = f"DRUG_{key}"
    store.add_drug(DrugNode(
        id=drug_id, name=name, generic_name=name, cas_number=cas_number,
        indication=indication, description=description,
    ))
    def ensure_target(t: dict) -> str:
        for existing in store.targets.values():
            if existing.gene_symbol.lower() == t["gene"].lower():
                return existing.id
        tid = f"TARGET_{t['gene'].upper()}"
        store.add_target(TargetNode(
            id=tid, name=t["name"], gene_symbol=t["gene"],
            uniprot_id=t.get("uniprot"), target_class=t["class"],
            organism=t.get("organism", "Homo sapiens"),
        ))
        return tid

    for chir, iso in isomers.items():
        mol = Chem.MolFromSmiles(iso["smiles"])
        store.add_stereoisomer(StereoisomerNode(
            id=f"ISO_{chir}_{key}", parent_drug_id=drug_id, name=iso["name"],
            chirality=ChiralityType.R_ENANTIOMER if chir == "R" else ChiralityType.S_ENANTIOMER,
            isomeric_smiles=iso["smiles"], molecular_formula=CalcMolFormula(mol),
            molecular_weight=round(MolWt(mol), 2), eudismic_role=iso.get("role"),
        ))

    for t, b_by_chir in [(target, bindings)] + [(e["target"], e["bindings"]) for e in (extra_targets or [])]:
        target_id = ensure_target(t)
        for chir in isomers:
            b = b_by_chir[chir]
            store.add_binding_relation(BindingRelation(
                source_isomer_id=f"ISO_{chir}_{key}", target_id=target_id,
                affinity_value=b["value"], affinity_type=b["type"], affinity_unit=b.get("unit", "nM"),
                is_primary_therapeutic=b.get("primary", False), evidence_pmid=b.get("pmid"),
            ))


def seed_stereochemical_knowledge_graph(store: InMemoryGraphStore):
    """Seed benchmark stereoisomer relationships into the graph store."""

    # =========================================================================
    # 1. THALIDOMIDE
    # =========================================================================
    thalidomide = DrugNode(
        id="DRUG_THALIDOMIDE",
        name="Thalidomide",
        generic_name="Thalidomide",
        cas_number="50-35-1",
        indication="Multiple myeloma, erythema nodosum leprosum; historically prescribed as anti-emetic/sedative",
        description="Classical chiral tragedy. Racemizes rapidly in vivo via keto-enol tautomerism.",
    )
    store.add_drug(thalidomide)

    iso_r_thal = StereoisomerNode(
        id="ISO_R_THALIDOMIDE",
        parent_drug_id="DRUG_THALIDOMIDE",
        name="(R)-Thalidomide",
        chirality=ChiralityType.R_ENANTIOMER,
        isomeric_smiles="O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1",
        molecular_formula="C13H10N2O4",
        molecular_weight=258.23,
        lowest_energy_kcal_mol=-43.16,
        eudismic_role="Weaker CRBN binder (about 6-fold by ITC)",
    )
    iso_s_thal = StereoisomerNode(
        id="ISO_S_THALIDOMIDE",
        parent_drug_id="DRUG_THALIDOMIDE",
        name="(S)-Thalidomide",
        chirality=ChiralityType.S_ENANTIOMER,
        isomeric_smiles="O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1",
        molecular_formula="C13H10N2O4",
        molecular_weight=258.23,
        lowest_energy_kcal_mol=-43.16,
        eudismic_role="Tighter CRBN binder; greater teratogenic effect in zebrafish fins",
    )
    store.add_stereoisomer(iso_r_thal)
    store.add_stereoisomer(iso_s_thal)

    crbn_target = TargetNode(
        id="TARGET_CRBN",
        name="Cereblon E3 Ubiquitin Ligase Substrate Receptor",
        gene_symbol="CRBN",
        uniprot_id="Q96SW2",
        target_class="E3 Ubiquitin Ligase",
    )
    store.add_target(crbn_target)

    crbn_triad_pocket = BindingPocketNode(
        id="POCKET_CRBN_TRIAD",
        target_id="TARGET_CRBN",
        name="Tri-tryptophan hydrophobic binding pocket",
        pocket_type="Orthosteric",
        key_residues=["Trp380", "Trp386", "Trp400", "His378"],
    )
    store.add_binding_pocket(crbn_triad_pocket)

    teratogenicity_liability = ClinicalLiabilityNode(
        id="LIAB_TERATOGENICITY",
        name="Phocomelia & Severe Teratogenesis",
        severity=LiabilitySeverity.CRITICAL,
        mechanism="SALL4 and p63 transcription factor polyubiquitination and proteasomal degradation",
        description="Failure of embryonic limb bud outgrowth, amelia, phocomelia, and internal organ malformations.",
    )
    store.add_liability(teratogenicity_liability)

    # Mori et al., Sci Rep 2018 (PMID 29358579), isothermal titration calorimetry on the human
    # CRBN thalidomide-binding domain: Kd (S) = 3.5 uM, Kd (R) = 20.0 uM (Supplementary Fig. 2;
    # units (uM) printed in the legend and in summary table g of the supplement; also consistent with
    # the 6-fold difference stated in the main text).
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_S_THALIDOMIDE",
            target_id="TARGET_CRBN",
            pocket_id="POCKET_CRBN_TRIAD",
            affinity_value=3500.0,
            affinity_type="Kd",
            affinity_unit="nM",
            is_primary_therapeutic=False,
            steric_clash_observed=False,
            evidence_pmid="29358579",
        )
    )
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_R_THALIDOMIDE",
            target_id="TARGET_CRBN",
            pocket_id="POCKET_CRBN_TRIAD",
            affinity_value=20000.0,
            affinity_type="Kd",
            affinity_unit="nM",
            is_primary_therapeutic=False,
            steric_clash_observed=False,
            evidence_pmid="29358579",
        )
    )
    store.add_liability_relation(
        LiabilityRelation(
            source_isomer_id="ISO_S_THALIDOMIDE",
            liability_id="LIAB_TERATOGENICITY",
            severity=LiabilitySeverity.CRITICAL,
            clinical_evidence="(S)-thalidomide induced greater teratogenic effects on zebrafish fins than (R)-thalidomide (Mori et al. 2018). Thalidomide-induced SALL4 degradation via CRBN is linked to limb defects (Belair et al. 2020, PMID 32071327).",
            pmid_citation="29358579",
        )
    )

    # =========================================================================
    # 2. CITALOPRAM / ESCITALOPRAM
    # =========================================================================
    citalopram = DrugNode(
        id="DRUG_CITALOPRAM",
        name="Citalopram",
        generic_name="Citalopram",
        cas_number="59729-33-8",
        indication="Major depressive disorder, generalized anxiety disorder",
        description="Selective serotonin reuptake inhibitor (SSRI) marketed as racemic mixture and as purified (S)-enantiomer (Escitalopram).",
    )
    store.add_drug(citalopram)

    iso_s_cit = StereoisomerNode(
        id="ISO_S_CITALOPRAM",
        parent_drug_id="DRUG_CITALOPRAM",
        name="Escitalopram ((S)-Citalopram)",
        chirality=ChiralityType.S_ENANTIOMER,
        isomeric_smiles="CN(C)CCC[C@@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",
        molecular_formula="C20H21FN2O",
        molecular_weight=324.39,
        eudismic_role="Higher-affinity isomer at SERT",
    )
    iso_r_cit = StereoisomerNode(
        id="ISO_R_CITALOPRAM",
        parent_drug_id="DRUG_CITALOPRAM",
        name="(R)-Citalopram",
        chirality=ChiralityType.R_ENANTIOMER,
        isomeric_smiles="CN(C)CCC[C@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21",
        molecular_formula="C20H21FN2O",
        molecular_weight=324.39,
        eudismic_role="Lower-affinity isomer at SERT (about 30-fold weaker, Owens 2001)",
    )
    store.add_stereoisomer(iso_s_cit)
    store.add_stereoisomer(iso_r_cit)

    sert_target = TargetNode(
        id="TARGET_SERT",
        name="Sodium-dependent Serotonin Transporter",
        gene_symbol="SLC6A4",
        uniprot_id="P31645",
        target_class="Monoamine Transporter",
    )
    store.add_target(sert_target)

    # Owens et al., Biol Psychiatry 2001 (PMID 11543737): escitalopram Ki = 1.1 nM at human SERT,
    # approximately 30-fold more potent than R-citalopram. The numeric R-citalopram Ki is not in the
    # abstract, so no R binding edge is stored. No source was found showing (R)-citalopram is the
    # more potent hERG blocker (escitalopram IC50 2.6 uM, racemate 3.2 uM: Chae 2014), so no
    # hERG liability edge is stored either.
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_S_CITALOPRAM",
            target_id="TARGET_SERT",
            affinity_value=1.1,
            affinity_type="Ki",
            affinity_unit="nM",
            is_primary_therapeutic=True,
            evidence_pmid="11543737",
        )
    )

    # =========================================================================
    # 3. KETAMINE / ESKETAMINE
    # =========================================================================
    ketamine = DrugNode(
        id="DRUG_KETAMINE",
        name="Ketamine",
        generic_name="Ketamine",
        cas_number="6740-88-1",
        indication="General anesthesia, treatment-resistant depression",
        description="Dissociative anesthetic acting as non-competitive NMDA receptor pore blocker.",
    )
    store.add_drug(ketamine)

    iso_s_ket = StereoisomerNode(
        id="ISO_S_KETAMINE",
        parent_drug_id="DRUG_KETAMINE",
        name="Esketamine ((S)-Ketamine)",
        chirality=ChiralityType.S_ENANTIOMER,
        isomeric_smiles="CN[C@]1(c2ccccc2Cl)CCCC1=O",
        molecular_formula="C13H16ClNO",
        molecular_weight=237.72,
        eudismic_role="Higher-affinity isomer at the NMDA channel (about 5-fold, Ebert 1997)",
    )
    iso_r_ket = StereoisomerNode(
        id="ISO_R_KETAMINE",
        parent_drug_id="DRUG_KETAMINE",
        name="Arketamine ((R)-Ketamine)",
        chirality=ChiralityType.R_ENANTIOMER,
        isomeric_smiles="CN[C@@]1(c2ccccc2Cl)CCCC1=O",
        molecular_formula="C13H16ClNO",
        molecular_weight=237.72,
        eudismic_role="Lower-affinity isomer at the NMDA channel",
    )
    store.add_stereoisomer(iso_s_ket)
    store.add_stereoisomer(iso_r_ket)

    nmda_target = TargetNode(
        id="TARGET_NMDAR",
        name="Glutamate Ionotropic Receptor NMDA Type Subunit 1",
        gene_symbol="GRIN1",
        uniprot_id="Q05586",
        target_class="Ligand-Gated Ion Channel",
    )
    store.add_target(nmda_target)

    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_S_KETAMINE",
            target_id="TARGET_NMDAR",
            affinity_value=300.0,
            affinity_type="Ki",
            affinity_unit="nM",
            is_primary_therapeutic=True,
            evidence_pmid="9311667",
        )
    )
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_R_KETAMINE",
            target_id="TARGET_NMDAR",
            affinity_value=1400.0,
            affinity_type="Ki",
            affinity_unit="nM",
            is_primary_therapeutic=True,
            evidence_pmid="9311667",
        )
    )

    # =========================================================================
    # 4. OFLOXACIN / LEVOFLOXACIN
    # =========================================================================
    ofloxacin = DrugNode(
        id="DRUG_OFLOXACIN",
        name="Ofloxacin",
        generic_name="Ofloxacin",
        cas_number="82419-36-1",
        indication="Broad-spectrum fluoroquinolone antibiotic",
        description="Inhibitor of bacterial DNA gyrase and topoisomerase IV.",
    )
    store.add_drug(ofloxacin)

    iso_s_oflox = StereoisomerNode(
        id="ISO_S_OFLOXACIN",
        parent_drug_id="DRUG_OFLOXACIN",
        name="Levofloxacin ((S)-Ofloxacin)",
        chirality=ChiralityType.S_ENANTIOMER,
        isomeric_smiles="C[C@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23",
        molecular_formula="C18H20FN3O4",
        molecular_weight=361.37,
        eudismic_role="More potent gyrase inhibitor (about 9-fold, Imamura 1987)",
    )
    iso_r_oflox = StereoisomerNode(
        id="ISO_R_OFLOXACIN",
        parent_drug_id="DRUG_OFLOXACIN",
        name="(R)-Ofloxacin",
        chirality=ChiralityType.R_ENANTIOMER,
        isomeric_smiles="C[C@@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23",
        molecular_formula="C18H20FN3O4",
        molecular_weight=361.37,
        eudismic_role="Less potent gyrase inhibitor",
    )
    store.add_stereoisomer(iso_s_oflox)
    store.add_stereoisomer(iso_r_oflox)

    dna_gyrase_target = TargetNode(
        id="TARGET_GYRA",
        name="Bacterial DNA Gyrase Subunit A",
        gene_symbol="gyrA",
        target_class="Type II Topoisomerase",
        organism="Escherichia coli",
    )
    store.add_target(dna_gyrase_target)

    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_S_OFLOXACIN",
            target_id="TARGET_GYRA",
            affinity_value=2158.4,   # 0.78 ug/mL (E. coli gyrase supercoiling) / 361.37 g/mol
            affinity_type="IC50",
            affinity_unit="nM",
            is_primary_therapeutic=True,
            evidence_pmid="3032098",
        )
    )
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_R_OFLOXACIN",
            target_id="TARGET_GYRA",
            affinity_value=20034.9,  # 7.24 ug/mL (E. coli gyrase supercoiling) / 361.37 g/mol
            affinity_type="IC50",
            affinity_unit="nM",
            is_primary_therapeutic=False,
            steric_clash_observed=False,
            evidence_pmid="3032098",
        )
    )

    # =========================================================================
    # 5. CETIRIZINE / LEVOCETIRIZINE
    # Source: Gillard et al., Mol Pharmacol 2002, 61:391, PMID 11809864 (human H1, [3H]mepyramine
    # competition): levocetirizine Ki = 3 nM, (S)-cetirizine Ki = 100 nM.
    # =========================================================================
    cetirizine = DrugNode(
        id="DRUG_CETIRIZINE",
        name="Cetirizine",
        generic_name="Cetirizine",
        cas_number="83881-51-0",
        indication="Allergic rhinitis, urticaria",
        description="Second-generation H1 antihistamine marketed as a racemate and as the (R)-enantiomer levocetirizine.",
    )
    store.add_drug(cetirizine)

    iso_r_cet = StereoisomerNode(
        id="ISO_R_CETIRIZINE",
        parent_drug_id="DRUG_CETIRIZINE",
        name="Levocetirizine ((R)-Cetirizine)",
        chirality=ChiralityType.R_ENANTIOMER,
        isomeric_smiles="OC(=O)COCCN1CCN(CC1)[C@H](c1ccccc1)c1ccc(Cl)cc1",
        molecular_formula="C21H25ClN2O3",
        molecular_weight=388.9,
        eudismic_role="Higher-affinity isomer at H1 (Ki 3 nM)",
    )
    iso_s_cet = StereoisomerNode(
        id="ISO_S_CETIRIZINE",
        parent_drug_id="DRUG_CETIRIZINE",
        name="Dextrocetirizine ((S)-Cetirizine)",
        chirality=ChiralityType.S_ENANTIOMER,
        isomeric_smiles="OC(=O)COCCN1CCN(CC1)[C@@H](c1ccccc1)c1ccc(Cl)cc1",
        molecular_formula="C21H25ClN2O3",
        molecular_weight=388.9,
        eudismic_role="Lower-affinity isomer at H1 (Ki 100 nM)",
    )
    store.add_stereoisomer(iso_r_cet)
    store.add_stereoisomer(iso_s_cet)

    h1_target = TargetNode(
        id="TARGET_H1",
        name="Histamine H1 Receptor",
        gene_symbol="HRH1",
        uniprot_id="P35367",
        target_class="G-Protein Coupled Receptor",
    )
    store.add_target(h1_target)

    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_R_CETIRIZINE",
            target_id="TARGET_H1",
            affinity_value=3.0,
            affinity_type="Ki",
            affinity_unit="nM",
            is_primary_therapeutic=True,
            evidence_pmid="11809864",
        )
    )
    store.add_binding_relation(
        BindingRelation(
            source_isomer_id="ISO_S_CETIRIZINE",
            target_id="TARGET_H1",
            affinity_value=100.0,
            affinity_type="Ki",
            affinity_unit="nM",
            is_primary_therapeutic=False,
            evidence_pmid="11809864",
        )
    )

    # =========================================================================
    # 6. METHADONE  (Levinstein et al., Mol Psychiatry 2024, PMID 38145984:
    #    rat brain, [3H]DAMGO competition at the mu-opioid receptor)
    # =========================================================================
    add_enantiomer_pair(
        store, "METHADONE", "Methadone", "76-99-3",
        "Opioid use disorder, chronic pain",
        "Opioid analgesic marketed as a racemate; (R)-methadone is levomethadone and (S)-methadone is esmethadone.",
        isomers={
            "R": {"name": "Levomethadone ((R)-Methadone)", "smiles": "CCC(=O)C(C[C@@H](C)N(C)C)(c1ccccc1)c1ccccc1",
                  "role": "Higher-affinity isomer at the mu-opioid receptor (Ki 7.5 nM)"},
            "S": {"name": "Esmethadone ((S)-Methadone)", "smiles": "CCC(=O)C(C[C@H](C)N(C)C)(c1ccccc1)c1ccccc1",
                  "role": "Lower-affinity isomer at the mu-opioid receptor (Ki 60.5 nM)"},
        },
        target={"id": "OPRM1", "name": "Mu-type opioid receptor", "gene": "OPRM1", "uniprot": "P35372",
                "class": "G-Protein Coupled Receptor"},
        bindings={
            "R": {"type": "Ki", "value": 7.5, "pmid": "38145984", "primary": True},
            "S": {"type": "Ki", "value": 60.5, "pmid": "38145984"},
        },
    )

    # =========================================================================
    # 7. BACLOFEN  (Bowery et al., Br J Pharmacol, PMID 9142424: displacement of saturable
    #    [3H]baclofen binding, rat brain synaptic membranes; (-) = R, (+) = S)
    # =========================================================================
    add_enantiomer_pair(
        store, "BACLOFEN", "Baclofen", "1134-47-0",
        "Spasticity",
        "GABA-B receptor agonist marketed as a racemate; the (R)-enantiomer is arbaclofen.",
        isomers={
            "R": {"name": "Arbaclofen ((R)-Baclofen)", "smiles": "NC[C@H](CC(=O)O)c1ccc(Cl)cc1",
                  "role": "Higher-affinity isomer at GABA-B (IC50 0.04 uM)"},
            "S": {"name": "(S)-Baclofen", "smiles": "NC[C@@H](CC(=O)O)c1ccc(Cl)cc1",
                  "role": "Lower-affinity isomer at GABA-B (IC50 33 uM)"},
        },
        target={"id": "GABBR1", "name": "Gamma-aminobutyric acid type B receptor subunit 1", "gene": "GABBR1",
                "uniprot": "Q9UBS5", "class": "G-Protein Coupled Receptor"},
        bindings={
            "R": {"type": "IC50", "value": 40.0, "pmid": "9142424", "primary": True},
            "S": {"type": "IC50", "value": 33000.0, "pmid": "9142424"},
        },
    )

    # =========================================================================
    # 8. TRAMADOL  (Raffa et al., J Pharmacol Exp Ther 1993, PMID 8229760: Ki at the mu receptor;
    #    (+) = (1R,2R), (-) = (1S,2S))
    # =========================================================================
    add_enantiomer_pair(
        store, "TRAMADOL", "Tramadol", "27203-92-5",
        "Moderate to moderately severe pain",
        "Analgesic marketed as a racemate of the (1R,2R) and (1S,2S) enantiomers. Both stereocentres change together, so 'R' means (1R,2R) and 'S' means (1S,2S).",
        isomers={
            "R": {"name": "(+)-Tramadol ((1R,2R)-Tramadol)", "smiles": "COc1cccc(c1)[C@@]1(O)CCCC[C@@H]1CN(C)C",
                  "role": "Higher-affinity isomer at the mu-opioid receptor (Ki 1.33 uM)"},
            "S": {"name": "(-)-Tramadol ((1S,2S)-Tramadol)", "smiles": "COc1cccc(c1)[C@]1(O)CCCC[C@H]1CN(C)C",
                  "role": "Lower-affinity isomer at the mu-opioid receptor (Ki 24.8 uM)"},
        },
        target={"id": "OPRM1", "name": "Mu-type opioid receptor", "gene": "OPRM1", "uniprot": "P35372",
                "class": "G-Protein Coupled Receptor"},
        bindings={
            "R": {"type": "Ki", "value": 1330.0, "pmid": "8229760", "primary": True},
            "S": {"type": "Ki", "value": 24800.0, "pmid": "8229760"},
        },
    )

    # =========================================================================
    # 9. ROPIVACAINE  (Wang et al., Molecules 2026, PMID 43176854: whole-cell patch clamp,
    #    CHO cells expressing human Nav1.5). Small enantioselectivity (about 1.4-fold).
    # =========================================================================
    add_enantiomer_pair(
        store, "ROPIVACAINE", "Ropivacaine", "84057-95-4",
        "Local and regional anesthesia",
        "Amide local anesthetic developed as the pure (S)-enantiomer.",
        isomers={
            "S": {"name": "Ropivacaine ((S)-Ropivacaine)", "smiles": "CCCN1CCCC[C@H]1C(=O)Nc1c(C)cccc1C",
                  "role": "Marketed isomer; stronger Nav1.5 inhibitor (IC50 4.59 uM)"},
            "R": {"name": "(R)-Ropivacaine (dextroisomer)", "smiles": "CCCN1CCCC[C@@H]1C(=O)Nc1c(C)cccc1C",
                  "role": "Weaker Nav1.5 inhibitor (IC50 6.39 uM)"},
        },
        target={"id": "SCN5A", "name": "Sodium channel protein type 5 subunit alpha (Nav1.5)", "gene": "SCN5A",
                "uniprot": "Q14524", "class": "Voltage-Gated Sodium Channel"},
        bindings={
            "S": {"type": "IC50", "value": 4590.0, "pmid": "43176854", "primary": True},
            "R": {"type": "IC50", "value": 6390.0, "pmid": "43176854"},
        },
    )

    # =========================================================================
    # 10. FLUOXETINE  (Hess et al., ChemMedChem 2011, PMID 21793219: saturation MS binding assays at
    #     human SERT; the paper reports the two enantiomers as equipotent)
    # =========================================================================
    add_enantiomer_pair(
        store, "FLUOXETINE", "Fluoxetine", "54910-89-3",
        "Major depressive disorder",
        "SSRI marketed as a racemate. The two enantiomers bind human SERT with about the same affinity (an example where the isomers do not differ much).",
        isomers={
            "R": {"name": "(R)-Fluoxetine", "smiles": "CNCC[C@@H](Oc1ccc(cc1)C(F)(F)F)c1ccccc1",
                  "role": "Binds hSERT with Kd 5.2 nM (equipotent with (S) in the source)"},
            "S": {"name": "(S)-Fluoxetine", "smiles": "CNCC[C@H](Oc1ccc(cc1)C(F)(F)F)c1ccccc1",
                  "role": "Binds hSERT with Kd 4.4 nM (equipotent with (R) in the source)"},
        },
        target={"id": "SLC6A4", "name": "Sodium-dependent serotonin transporter", "gene": "SLC6A4",
                "uniprot": "P31645", "class": "Transporter"},
        bindings={
            "R": {"type": "Kd", "value": 5.2, "pmid": "21793219", "primary": True},
            "S": {"type": "Kd", "value": 4.4, "pmid": "21793219", "primary": True},
        },
    )

    # =========================================================================
    # 11. BUPIVACAINE  (Franqueza et al., Circ Res 1997, PMID 9400387: whole-cell voltage clamp of
    #     hKv1.5 in Ltk- cells, Kd for open-channel block; R(+) is dextrobupivacaine, S(-) is levobupivacaine)
    # =========================================================================
    add_enantiomer_pair(
        store, "BUPIVACAINE", "Bupivacaine", "2180-92-9",
        "Local and regional anesthesia",
        "Amide local anesthetic marketed as a racemate; the (S)-enantiomer is levobupivacaine. At hKv1.5 the R(+) enantiomer is the more potent blocker.",
        isomers={
            "R": {"name": "Dextrobupivacaine ((R)-Bupivacaine)", "smiles": "CCCCN1CCCC[C@@H]1C(=O)Nc1c(C)cccc1C",
                  "role": "Stronger hKv1.5 blocker (Kd 4.1 uM)"},
            "S": {"name": "Levobupivacaine ((S)-Bupivacaine)", "smiles": "CCCCN1CCCC[C@H]1C(=O)Nc1c(C)cccc1C",
                  "role": "Weaker hKv1.5 blocker (Kd 27.3 uM)"},
        },
        target={"id": "KCNA5", "name": "Potassium voltage-gated channel subfamily A member 5 (Kv1.5)", "gene": "KCNA5",
                "uniprot": "P22460", "class": "Voltage-Gated Potassium Channel"},
        bindings={
            "R": {"type": "Kd", "value": 4100.0, "pmid": "9400387", "primary": False},
            "S": {"type": "Kd", "value": 27300.0, "pmid": "9400387", "primary": False},
        },
    )

    # =========================================================================
    # 12. AMISULPRIDE  (Hopkins et al., Clin Pharmacol Ther 2021, PMID 33961287; esamisulpride = (S),
    #     aramisulpride = (R)). One pair, two targets, and the preferred isomer differs by target.
    # =========================================================================
    add_enantiomer_pair(
        store, "AMISULPRIDE", "Amisulpride", "71675-85-9",
        "Schizophrenia; investigated for bipolar depression",
        "Benzamide antipsychotic marketed as a racemate. The (S)-enantiomer favours D2 and the (R)-enantiomer favours 5-HT7.",
        isomers={
            "R": {"name": "Aramisulpride ((R)-Amisulpride)", "smiles": "CCN1CCC[C@@H]1CNC(=O)c1cc(S(=O)(=O)CC)c(N)cc1OC",
                  "role": "Higher affinity at 5-HT7 (Ki 47 nM); lower at D2 (Ki 140 nM)"},
            "S": {"name": "Esamisulpride ((S)-Amisulpride)", "smiles": "CCN1CCC[C@H]1CNC(=O)c1cc(S(=O)(=O)CC)c(N)cc1OC",
                  "role": "Higher affinity at D2 (Ki 4.0 nM); lower at 5-HT7 (Ki 1,900 nM)"},
        },
        target={"id": "DRD2", "name": "D(2) dopamine receptor", "gene": "DRD2", "uniprot": "P14416",
                "class": "G-Protein Coupled Receptor"},
        bindings={
            "R": {"type": "Ki", "value": 140.0, "pmid": "33961287", "primary": True},
            "S": {"type": "Ki", "value": 4.0, "pmid": "33961287", "primary": True},
        },
        extra_targets=[{
            "target": {"id": "HTR7", "name": "5-hydroxytryptamine receptor 7", "gene": "HTR7", "uniprot": "P34969",
                       "class": "G-Protein Coupled Receptor"},
            "bindings": {
                "R": {"type": "Ki", "value": 47.0, "pmid": "33961287"},
                "S": {"type": "Ki", "value": 1900.0, "pmid": "33961287"},
            },
        }],
    )

    # =========================================================================
    # 13. IBUPROFEN  (Neupert et al., Br J Pharmacol 1997, PMID 9351505: human whole blood, platelet
    #     PGHS-1 (COX-1) IC50; S 2.1 uM, R 34.9 with no unit printed in the abstract, uM inferred)
    # =========================================================================
    add_enantiomer_pair(
        store, "IBUPROFEN", "Ibuprofen", "15687-27-1",
        "Pain, fever and inflammation (NSAID)",
        "Propionic-acid NSAID marketed as a racemate; the (S)-enantiomer (dexibuprofen) carries the cyclooxygenase inhibition. "
        "The (R)-enantiomer is partly converted to (S) in vivo.",
        isomers={
            "R": {"name": "(R)-Ibuprofen", "smiles": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
                  "role": "Weak COX-1 inhibitor (IC50 34.9 uM)"},
            "S": {"name": "Dexibuprofen ((S)-Ibuprofen)", "smiles": "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",
                  "role": "Active COX-1 inhibitor (IC50 2.1 uM)"},
        },
        target={"id": "PTGS1", "name": "Prostaglandin G/H synthase 1 (COX-1, PGHS-1)", "gene": "PTGS1",
                "uniprot": "P23219", "class": "Enzyme (Cyclooxygenase)"},
        bindings={
            "R": {"type": "IC50", "value": 34900.0, "pmid": "9351505", "primary": False},
            "S": {"type": "IC50", "value": 2100.0, "pmid": "9351505", "primary": True},
        },
    )

    return store
