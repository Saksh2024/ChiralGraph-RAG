 # ChiralGraph-RAG: Domain Knowledge Base & Theoretical Reference

This knowledge base serves as the foundational scientific and algorithmic reference for **ChiralGraph-RAG**. It synthesizes concepts from computational biophysics, stereochemistry, clinical pharmacology, and modern Graph-Augmented LLM architectures.

---

## 1. Biophysical & Stereochemical Foundations

### 1.1 Stereoisomerism and Chirality
* **Chirality**: A molecule is chiral if it cannot be superimposed on its mirror image by any combination of rotations and translations. This asymmetry typically arises from a $sp^3$-hybridized carbon atom bonded to four chemically distinct substituents (**stereocenter**).
* **Enantiomers**: Non-superimposable mirror-image stereoisomers. Enantiomers exhibit identical physical and chemical properties in an achiral environment (e.g., identical boiling points, molecular weights, 2D connectivity, NMR spectra in achiral solvents), but rotate plane-polarized light in opposite directions ($+ / -$) and interact with chiral biological macromolecules with completely different affinities.
* **Diastereomers**: Stereoisomers that are not mirror images of each other. They contain two or more stereocenters and have different thermodynamic stabilities, dipole moments, and physical properties.
* **Conformational Isomers (Conformers / Rotamers)**: Spatial arrangements of atoms arising from rotation about formal single ($\sigma$) bonds without breaking covalent linkages.

```
       Mirror Plane
          |
    W     |     W
    |     |     |
  C---X   |   X---C
 / \      |      / \
Y   Z     |     Z   Y
(R)-form  |   (S)-form
```

### 1.2 The Cahn-Ingold-Prelog (CIP) Priority Rules
The CIP priority system assigns an absolute stereochemical configuration ($(R)$ for *Rectus* / clockwise, $(S)$ for *Sinister* / counter-clockwise) to each chiral center:
1. **Atomic Number Priority**: Atoms directly bonded to the stereocenter are ranked by atomic number ($Z$). Higher $Z$ receives higher priority ($-\text{I} > -\text{Br} > -\text{Cl} > -\text{S} > -\text{P} > -\text{F} > -\text{O} > -\text{N} > -\text{C} > -\text{H} > \text{lone pair}$).
2. **Tie-Breaking Along the Chain**: If atoms bonded to the center have identical atomic numbers, explore substituents outward atom-by-atom along the path of highest priority until the first point of difference is discovered.
3. **Multiple Bonds**: Double and triple bonds are treated as equivalent to duplicate single bonds to phantom duplicate atoms (e.g., $-\text{CH}=\text{O}$ is treated as carbon bonded to two oxygens).
4. **Spatial Orientation**: The lowest priority group (typically hydrogen, priority 4) is oriented pointing away from the observer. If the sequence $1 \to 2 \to 3$ is clockwise, the descriptor is **$(R)$**; if counter-clockwise, the descriptor is **$(S)$**.

### 1.3 3D Conformation Generation & Force Fields
* **ETKDG (Experimental-Torsion Knowledge Distance Geometry)**: Developed by Riniker & Landrum, ETKDG combines traditional distance geometry constraints with experimentally mined torsion angle preferences from small-molecule crystal structures in the Cambridge Structural Database (CSD). Version 3 includes macrocycle-specific ring sampling and improved small-ring planarization.
* **MMFF94 (Merck Molecular Force Field)**: Parameterized specifically for organic drug-like molecules to calculate potential energy $E_{\text{potential}}$:
  $$E_{\text{total}} = E_{\text{stretch}} + E_{\text{bend}} + E_{\text{stretch-bend}} + E_{\text{torsion}} + E_{\text{van der Waals}} + E_{\text{electrostatic}}$$
* **Conformational Strain Energy ($\Delta E_{\text{strain}}$)**: The energetic penalty a molecule incurs to adopt a bio-active binding conformation relative to its global minimum energy in solution:
  $$\Delta E_{\text{strain}} = E_{\text{bioactive}} - E_{\text{global minimum}}$$
  Conformations with $\Delta E_{\text{strain}} > 4.0\text{ kcal/mol}$ rarely participate effectively in target binding due to the thermodynamic penalty.

### 1.4 Thermodynamics of Drug-Receptor Binding
The interaction between a ligand ($L$) and target receptor ($R$) to form a complex ($RL$) is governed by equilibrium thermodynamics:
$$R + L \rightleftharpoons RL$$

* **Equilibrium Dissociation Constant ($K_d$)**:
  $$K_d = \frac{[R][L]}{[RL]} = \frac{k_{\text{off}}}{k_{\text{on}}}$$
  A smaller $K_d$ denotes higher binding affinity (e.g., sub-nanomolar affinity $K_d < 10^{-9}\text{ M}$).
* **Gibbs Free Energy of Binding ($\Delta G^\circ$)**:
  $$\Delta G^\circ = \Delta H^\circ - T \Delta S^\circ = -RT \ln K_a = RT \ln K_d$$
  where $R = 1.987\text{ cal/(mol}\cdot\text{K)}$ and $T = 310.15\text{ K}$ (physiological temperature).
* **Inhibition Constant ($K_i$) and Cheng-Prusoff Relationship**:
  For competitive enzyme inhibition, the $\text{IC}_{50}$ (concentration giving 50% inhibition) relates to $K_i$ via:
  $$K_i = \frac{\text{IC}_{50}}{1 + \frac{[S]}{K_m}}$$
* **Eudismic Ratio**:
  $$\text{Eudismic Ratio} = \frac{\text{Potency of Eutomer}}{\text{Potency of Distomer}} = \frac{K_d(\text{Distomer})}{K_d(\text{Eutomer})}$$
  A eudismic ratio $\gg 1$ reflects high stereoselective discrimination by the receptor binding pocket.

---

## 2. Clinical Pharmacology & Stereochemical Liabilities

### 2.1 Eutomer vs. Distomer
* **Eutomer**: The stereoisomer that possesses the desired therapeutic pharmacological activity.
* **Distomer**: The stereoisomer with lower target affinity, no efficacy, or undesirable adverse effects / toxicity.

### 2.2 Landmark Stereoisomeric Case Studies

| Compound | $(R)$-Enantiomer Profile | $(S)$-Enantiomer Profile | Biophysical & Clinical Mechanism |
| :--- | :--- | :--- | :--- |
| **Thalidomide** | Weaker CRBN binder: ITC $K_d = 20\ \mu\text{M}$ (Mori 2018) | Tighter CRBN binder ($K_d = 3.5\ \mu\text{M}$); greater teratogenic effect on zebrafish fins | CRBN binding leads to ubiquitination and degradation of neosubstrates including SALL4, linked to limb defects (Belair 2020). Enantiomers interconvert in vivo, so isomer-specific effects are hard to separate clinically. |
| **Citalopram / Escitalopram** | About 30-fold weaker at human SERT (Owens 2001) | $K_i = 1.1\text{ nM}$ at human SERT | Racemic citalopram blocks hERG with $\text{IC}_{50} = 3.97\ \mu\text{M}$; escitalopram $2.6\ \mu\text{M}$ (Chae 2014). No checked source gives a separate $(R)$ hERG value. |
| **Ofloxacin / Levofloxacin** | $\text{IC}_{50} = 7.24\ \mu\text{g/mL}$ on $E.\ coli$ gyrase | $0.78\ \mu\text{g/mL}$ (about 9-fold more potent; Imamura 1987) | $(S)$-ofloxacin is levofloxacin. |
| **Ketamine / Esketamine** | $K_i = 1.4\ \mu\text{M}$ ($[^3H]$MK-801, rat) | $K_i = 0.3\ \mu\text{M}$, about 5-fold higher affinity (Ebert 1997) | NMDA channel binding. |
| **Cetirizine / Levocetirizine** | Levocetirizine $K_i = 3\text{ nM}$ at human H1 | $(S)$-cetirizine $K_i = 100\text{ nM}$ (Gillard 2002) | $[^3H]$mepyramine competition. |
| **Methadone** | $K_i = 7.5\text{ nM}$ at the mu-opioid receptor (rat brain) | $K_i = 60.5\text{ nM}$ (Levinstein 2024) | $(S)$-methadone blocked hERG 3.5-fold more potently than $(R)$ (Eap 2007). |
| **Baclofen** | $\text{IC}_{50} = 0.04\ \mu\text{M}$ for GABA-B binding | $33\ \mu\text{M}$ (Bowery et al.) | The $(R)$-enantiomer is the active one. |
| **Tramadol** | $(+)$/(1R,2R): $K_i = 1.33\ \mu\text{M}$ at the mu receptor | $(-)$/(1S,2S): $24.8\ \mu\text{M}$ (Raffa 1993) | Parent-drug mu affinity is low; the opioid effect is mostly attributed to the metabolite. |
| **Ropivacaine** | $\text{IC}_{50} = 6.39\ \mu\text{M}$ at Nav1.5 | $4.59\ \mu\text{M}$ (Wang 2026) | Only about 1.4-fold apart. |
| **Fluoxetine** | $K_d = 5.2\text{ nM}$ at human SERT | $K_d = 4.4\text{ nM}$ (Hess 2011) | Reported as equipotent, so this pair shows that enantiomers do not always differ. |
| **Bupivacaine** | Dextrobupivacaine: $K_d = 4.1\ \mu\text{M}$ at hKv1.5 | Levobupivacaine: $K_d = 27.3\ \mu\text{M}$ (Franqueza 1997) | $(R)$ is the stronger blocker of hKv1.5 (about 7-fold); whole-cell voltage clamp. |
| **Amisulpride** | Aramisulpride: 5-HT7 $K_i = 47\text{ nM}$; D2 $140\text{ nM}$ | Esamisulpride: D2 $K_i = 4.0\text{ nM}$; 5-HT7 $1900\text{ nM}$ (Hopkins 2021) | The stronger isomer flips between the two targets. |
| **Ibuprofen** | $\text{IC}_{50} = 34.9$ at platelet COX-1 (PGHS-1) in human whole blood (unit not printed in the abstract; $\mu\text{M}$ inferred); no inhibition of COX-2 up to $250\ \mu\text{M}$ | $\text{IC}_{50} = 2.1\ \mu\text{M}$ at COX-1 and $1.6\ \mu\text{M}$ at COX-2 (Neupert 1997) | $(S)$ is the active cyclooxygenase inhibitor (about 17-fold more potent at COX-1). The same abstract reports chiral inversion of $(R)$ to $(S)$ and that the $(R)$-CoA thioester inhibits PGE2 production, so $(R)$ may still contribute in vivo. |
| **Verapamil** | About 20-fold less potent than $(S)$ in prolonging the PR interval (conscious rabbits, Mori 2001) | About 20-fold more potent than $(R)$ in prolonging the PR interval (conscious rabbits, Mori 2001) | $(S)$ is the more potent enantiomer for this in vivo effect, an index of antiarrhythmic action; effect of the racemate was the simple sum of both enantiomers. Rabbit ECG study, not a binding constant and not human. |

*The first thirteen rows are sourced as cited and match the benchmark. The Verapamil row is sourced to one primary paper (Mori 2001, PMID 11456122, abstract read in full) and is not part of the benchmark; its earlier textbook wording (L-type channel potency, negative inotropy) was dropped because that paper does not report it. A claim that $(R)$-verapamil is cleared faster on first pass was removed from the Verapamil row: the one source checked (a rat study, Hanada 2008) found stereoselectivity that differs between intestine and liver, and nothing fetched supports it for humans.*

### 2.3 Off-Target Liabilities

#### 1. Cardiac hERG Potassium Channel Liability ($I_{Kr}$)
* The human Ether-à-go-go-Related Gene (hERG / KCNH2) encodes the inward-rectifying potassium channel responsible for cardiac repolarization ($I_{Kr}$).
* Drug blockade of hERG active cavity (lined with aromatic residues Tyr652 and Phe656) prolongs the cardiac action potential, manifesting as **QT interval prolongation** on ECG and lethal **Torsades de Pointes** arrhythmias.
* Stereoisomers frequently show distinct hERG blockade potentials due to differing steric interactions with Tyr652 / Phe656 side chains.

#### 2. Cytochrome P450 (CYP) Stereoselective Metabolism
* Major hepatic enzymes (**CYP3A4, CYP2D6, CYP2C9, CYP2C19**) exhibit stereoselective substrate oxidation.
* If one enantiomer selectively inactivates a CYP isozyme (mechanism-based inhibition), co-administered medications can accumulate to toxic concentrations.

---

## 3. Literature Synthesis: Foundational GraphRAG Papers

ChiralGraph-RAG incorporates paradigms from the three primary literature pillars stored in `Project 3 RAG`:

### 3.1 Unifying Large Language Models and Knowledge Graphs: A Roadmap
* **Authors**: Shirui Pan, Linhao Luo, Yufei Wang, Chen Chen, Jiapu Wang, Xindong Wu (IEEE TKDE, arXiv:2306.08302).
* **Core Insight**: Identifies three primary paradigms:
  1. *KG-enhanced LLM*: Grounding LLMs with structured factual triples to curb hallucinations and provide up-to-date reasoning.
  2. *LLM-augmented KG*: Using LLMs for relation extraction, entity alignment, and graph completion.
  3. *Synergized LLMs + KGs*: Bidirectional interaction where LLMs provide semantic common sense and KGs provide deterministic truth constraints.
* **Application to ChiralGraph-RAG**: We adopt the **KG-enhanced LLM** framework. The Knowledge Graph enforces physical and chemical constraints (stereocenter assignments, pocket $K_d$ values, validated chiral liabilities) that the LLM cannot hallucinate away.

### 3.2 Think-on-Graph (ToG): Deep and Responsible Reasoning of LLMs on KGs
* **Authors**: Jiashuo Sun, Chengjin Xu, Lumingyuan Tang, Saizhuo Wang, Chen Lin, Yeyun Gong, Lionel M. Ni, Heung-Yeung Shum, Jian Guo (ICLR 2024, arXiv:2307.07697).
* **Core Insight**: Replaces unguided multi-hop LLM generation with an explicit beam search across graph relation paths. At each hop:
  * The LLM identifies candidate relation paths.
  * The graph database validates physical existence of the edges.
  * Unviable or hallucinatory reasoning paths are pruned before prompt synthesis.
* **Application to ChiralGraph-RAG**: When querying a compound, the retriever conducts a Think-on-Graph exploration:
  $$\text{Query} \to \text{Resolve Stereoisomer } (R/S) \to \text{Traverse Target Edges} \to \text{Check Liability Edges}$$
  Any path claiming an enantiomer binds an affinity pocket without an explicit edge or verified assay is immediately flagged as unverified.

### 3.3 MindMap: Knowledge Graph Prompting Sparks Graph of Thoughts in LLMs
* **Authors**: Yilin Wen, Zifeng Wang, Jimeng Sun (arXiv:2308.09729).
* **Core Insight**: Formulates Knowledge Graph extraction as sub-graph prompt induction that stimulates Graph of Thoughts (GoT) reasoning in LLMs, especially in specialized clinical and scientific QA.
* **Application to ChiralGraph-RAG**: Sub-graphs containing conformer energy metrics, stereocenter configurations, and receptor interactions are linearized into structured graph prompts passed to the reasoning agent.
