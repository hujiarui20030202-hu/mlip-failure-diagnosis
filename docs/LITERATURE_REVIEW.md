# Literature Review: Foundation MLIP Failure Modes and Diagnostic Pathways

This document synthesizes the published literature supporting our study of foundation machine-learnt interatomic potentials (**uMLIPs**). It is organized into four parts:
1. **Comparative Matrix of Documented MLIP Pathologies** (and the Collateral-Damage Audit);
2. **Pathway 1 Literature**: Benchmark suites and what they do and do not distinguish;
3. **Pathway 2 Literature**: Editing trained network parameters without retraining;
4. **Pathway 3 Literature**: Methodology for evaluating scientific LLM diagnostic agents.

---

## 1. Foundation MLIPs & Comparative Pathology Matrix

Pre-trained universal potentials such as **MACE-MP-0** (Batatia et al., 2024), **CHGNet**, **M3GNet**, **MatterSim**, **SevenNet**, and **Orb** predict near-DFT energies, forces, and stresses across most of the periodic table. However, molecular dynamics (MD), geometry optimization, and phonon calculations fail on rare, out-of-distribution, or physically sensitive configurations rather than average equilibrium crystals.

| Pathology | Observable Symptom | Exposing Benchmark / System | Proposed Mechanism | Community Correction | Collateral Damage Checked? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Short-range core collapse** | Unphysical energy drops (negative holes) or explosions at $r \ll r_{\text{eq}}$; radial force flips; MD crashes | Homonuclear diatomics (`MLIP Arena`, `ML-PEG`), high-pressure compression, RSS | Sparse compressed training configurations; unconstrained high-body-order GNN extrapolation | ZBL repulsive pair potential (`MACE-MP-0b`/`0b3`), short-range data augmentation | **Partial**: Near-equilibrium bulk crystals checked, but mid-range force flips and molecular crystal regressions rarely audited together. |
| **2. Systematic PES softening** | Systematic underprediction of energies, forces, defect/surface energies, migration barriers, and PES curvature | Surfaces, vacancies, ion diffusion, harmonic phonons (`M3GNet`, `CHGNet`, `MACE-MP-0`; Deng et al., 2025) | Pre-training datasets (`MPtrj`) heavily skewed toward low-energy, near-equilibrium relaxed structures | Targeted fine-tuning on distorted/high-energy states; expanding training data (`sAlex`) | **Rarely**: Local fine-tuning and dataset expansion are seldom checked for catastrophic forgetting or molecular-crystal overbinding. |
| **3. Spurious phonon features & anharmonic drift** | Imaginary modes, dispersion ripples, broken acoustic sum rules, large thermal conductivity ($\kappa_L$) errors | `MDR` 10k-phonon benchmark (Loew et al., 2025), Wigner $\kappa_L$ (Póta et al., 2024), `phonons_diamond` | Cutoff ($R_{\text{cut}}$) switching discontinuities, Hessian noise, missing long-range electrostatics | Smoother radial envelopes, expanded inorganic corpora (`MACE-MPA-0`), anharmonic fine-tuning | **Limited**: Bulk phonon gains are rarely cross-checked against bulk lattice constants or non-covalent molecular crystals. |
| **4. Isolated-atom & fragment-energy drift** | Erroneous dissociation limits; relaxed adsorbate predicted *higher* in energy than infinitely separated fragments | Dissociation curves; O/F adsorbate–surface complexes on `MACE-MPA-0` (`MLIP Detective`, 2026) | Inconsistent DFT reference $E_0$ or spin-polarization conventions; lack of zero-coordination configurations | Explicit $E_0$ pinning, isolated-atom/dimer data, retraining | **Seldom**: Pinning $E_0$ can shift relative formation enthalpies across oxidation/spin states without cross-domain audits. |
| **5. Non-conservative force drift** | Continuous NVE energy/temperature drift; oscillating or non-convergent geometry relaxations | Long NVE MD, tight geometry optimization, `jacobian_symmetry` (`Orb` direct variants; Bigi et al., 2025) | Direct force prediction lacks zero-curl constraint ($\nabla \times \mathbf{F} \neq \mathbf{0}$) | Conservative gradient head ($\mathbf{F} = -\nabla E$); hybrid multi-time-step correction | **Explicitly quantified**: Eliminates energy drift at a well-documented ~2–3× inference slowdown. |
| **6. Weak dispersion & D3 mismatch** | Severe overbinding or underbinding in molecular crystals; wrong-sign sublimation/lattice energies | `X23` (Reilly & Tkatchenko, 2013; Della Pia et al., 2024), `DMC_ICE13` (Della Pia et al., 2022), `S66×8` | Semi-local GNN cutoffs omit $1/r^6$ dispersion; PBE reference calculations lack van der Waals physics | Post-hoc empirical D3(BJ) calculator stacked onto bare MLIP | **Under-audited**: Stacking D3 blindly via a binary flag (`trained_on_dispersion: false`) amplifies intrinsic MLIP overbinding. |

### Core Takeaway from the Pathology Survey
Across the literature, **workarounds are routinely validated locally rather than globally**. Fixing one pathology (e.g., adding ZBL for short-range repulsion or expanding inorganic corpora for phonons) rarely triggers a systematic cross-domain regression check, allowing severe collateral damage to propagate unnoticed into downstream workflows.

---

## 2. Pathway 1 Literature: Benchmark Suites and Their Blind Spots

### Foundational Validation Critiques
* **Morrow, Gardner & Deringer (*J. Chem. Phys.* 158, 121501, 2023) — *How to validate machine-learned interatomic potentials***: Established a rigorous tutorial for physically guided validation beyond global RMSE: separate energy/force/stress diagnostics, rotational/translational invariance checks, random structure searching (RSS), hot MD stress testing, and **SOAP structural similarity analysis** to distinguish interpolation from extrapolation.
* **Fu et al. (*TMLR*, 2023) — *Forces are not Enough***: Demonstrated across water, organic molecules, peptides, and LiPS electrolytes that low static force RMSE fails to predict dynamic MD stability, establishing simulation stability as a first-class evaluation metric.

### Five Major Modern Benchmarking Ecosystems

| Suite | Primary Domain | Strengths (What It Distinguishes) | Key Blind Spots (What It Misses) |
| :--- | :--- | :--- | :--- |
| **`Matbench Discovery`** (Riebesell et al., *Nat. Mach. Intell.* 2025) | High-throughput inorganic crystal discovery (WBM) | Classification metrics near the convex hull ($0\,\text{eV/atom}$): F1, false-positive crisis, discovery acceleration | Non-covalent molecular crystals, short-range core repulsion, long-rollout MD stability, transition states |
| **`MLIP Arena`** (Chiang et al., arXiv:2509.20630, 2025) | Extreme $T/P$, diatomics, reactivity, physical consistency | Diatomic force flips, NVE energy conservation, high-$T/P$ MD survival, vacancy/EOS physics | Fine polymorph ordering in molecular crystals, bare-vs.-D3 composite error attribution, biomolecular dynamics |
| **`ML-PEG`** (Kasoar, Hart, Batatia, Elena & Csányi, 2025–2026) | Broad multi-domain (bulk, molecular crystals, interfaces, physicality) | Cross-domain trade-offs, rank inversions, interactive error-to-chemistry mapping, symmetry invariants | Implicit D3 wrapping conflates bare MLIP vs. D3 error; ceiling saturation on physicality tests; floor clipping at `Score = 0.0` |
| **`MLIPAudit`** (InstaDeep, 2025–2026) | Organic small molecules, molecular liquids, peptides/proteins | Conformational ranking, liquid transport/densities, flexible biomolecular dynamics | Inorganic phase stability, alloys/defects, extreme high-pressure repulsion |
| **`MDR` Phonons & Wigner $\kappa_L$** (Loew et al., 2025; Póta et al., 2024) | Inorganic harmonic & anharmonic lattice dynamics | PES softening, Hessian/third-order force-constant noise, imaginary modes, thermal conductivity | Chemical bond breaking/forming, non-covalent dispersion, isolated-fragment consistency |

---

## 3. Pathway 2 Literature: Zero-Retraining Model / Weight Editing

### Key Methods & Evaluation Metrics
* **ROME (Meng et al., *NeurIPS* 2022) & MEMIT (Meng et al., *ICLR* 2023)**: Introduced the *locate-then-edit* paradigm, viewing feed-forward layers as linear key-value memories ($W \mathbf{k} = \mathbf{v}$) and applying closed-form rank-one (or multi-layer batched) weight updates $\Delta W$ without gradient retraining.
* **MEND (Mitchell et al., *ICLR* 2022)**: Trains lightweight hypernetworks to map raw fine-tuning gradients into low-rank, localized parameter updates.
* **Yao et al. (*EMNLP* 2023) — *Editing Large Language Models: Problems, Methods, and Opportunities***: Formalized the standard evaluation triad: **Reliability** (target fix), **Generalization** (paraphrase/neighborhood transfer), and **Locality** (unrelated outputs unchanged).
* **RECT (Gu et al., *EMNLP* 2024) — *Model Editing Harms General Abilities of Large Language Models***: Demonstrated that even edits scoring $>95\%$ on Locality quietly degrade general reasoning abilities due to excessive weight shifts; proposed regularizing relative weight changes ($|\Delta w / w|$).
* **AlphaEdit (Fang et al., *ICLR* 2025 Outstanding Paper) — *Null-Space Constrained Knowledge Editing***: Projects $\Delta W$ into the **null space** of preserved knowledge keys $K_0$ ($\Delta W K_0 = 0$), mathematically guaranteeing exact zero perturbation on preserved inputs and drastically reducing forgetting under sequential edits.
* **Equivariant LoRA & Multihead Replay in MACE (2025–2026)**: Standard low-rank updates break $O(3)$ equivariance; MACE enforces equivariant bottlenecks inside `o3.Linear` layers (mergeable with zero inference overhead) alongside multihead replay as the practical baseline against catastrophic forgetting.

### Why Porting NLP Weight Editing to MLIPs Is Fundamentally Harder
1. **Energy–Force–Phonon Derivative Coupling**: In conservative MLIPs, forces are gradients $\mathbf{F} = -\nabla_{\mathbf{R}} E$. An edit $\Delta \mathbf{w}$ projected strictly onto the null space of preserved *energy* features ($\Delta \mathbf{w}^T H_E = 0$) is **not** guaranteed to lie in the null space of the *force Jacobian* ($\nabla_{\mathbf{R}} H_E$), causing severe collateral damage in forces and phonons even when energy locality appears perfect.
2. **Strict Geometric Symmetries**: Any parameter edit must preserve $O(3)$ equivariance, translational/permutational invariance, and zero-curl force conservativeness—restricting direct closed-form edits to scalar (`0e`) readout weights, atomic reference energies $E_0$, or symmetry-respecting tensor subspaces.
3. **Continuous Potential Energy Manifolds**: Unlike discrete factual triples, atomic environments vary smoothly across continuous 3D space, creating a hard capacity ceiling when constraining both energies and forces inside a finite-dimensional readout subspace.

---

## 4. Pathway 3 Literature: Methodology for Evaluating Scientific LLM Agents

* **Kapoor, Stroebl, Siegel, Nadgir & Narayanan (Princeton, 2024) — *AI Agents That Matter***: Critiques accuracy-only agent leaderboards and establishes four methodological pillars: (1) joint **cost–accuracy Pareto frontiers**, (2) **decoupling base LLM capability from agent scaffolding**, (3) strict **holdout/contamination controls**, and (4) **reproducible execution traces and run-to-run variance reporting**.
* **ScienceAgentBench (Chen et al., *ICLR* 2025)**: Evaluates agents on 102 expert-vetted tasks from 44 peer-reviewed papers via self-contained executable Python programs, output verification, and API cost (showing SOTA independent success around 32–42% with $>10\times$ cost blow-ups under inference scaling).
* **DiscoveryBench (Majumder et al., 2024)**: Evaluates autonomous data-driven hypothesis discovery via faceted **Hypothesis Matching Scores (HMS)** (context, variables, relationships), reporting baseline end-to-end discovery rates near ~25%.
* **MLIP Detective (arXiv:2609.08399, 2026)**: Introduces active failure-mode discovery for MLIPs—generating falsifiable physical hypotheses from benchmark evidence, screening them via inexpensive simulations, and escalating verified anomalies (uncovering O/F adsorbate fragment-energy violations in `MACE-MPA-0`).

### Four Evaluation Hazards Specific to MLIP Diagnostic Agents
1. **Model-Name Prior Leakage**: LLMs memorize published papers (`MACE-MP-0`, `Matbench Discovery`); rigorous evaluation requires **anonymized** and **counterfactually swapped** model-name controls.
2. **Numerical & Sign-Flip Hallucinations**: Direct text reading of large JSON arrays leads to silent counting errors and inverted signs, even when headline metrics are quoted accurately.
3. **Coarse Automated Grading Blind Spots**: Substring matching and ungrounded LLM-as-a-judge rubrics systematically miss subtle quantitative errors unless replaced by strict programmatic auditing.
4. **Abstention Calibration**: Static summary benchmarks are often mechanistically underdetermined; agents must be tested on unanswerable traps where the only valid response is to abstain and propose a falsifiable ablation.

---

## References
1. Batatia, I., et al. (2024). *A foundation model for atomistic materials chemistry*. arXiv:2401.00096.
2. Bigi, F., Langer, M. F., & Ceriotti, M. (2025). *The dark side of the forces: assessing non-conservative force models for atomistic machine learning*. ICML 2025.
3. Chen, Z., et al. (2025). *ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery*. ICLR 2025.
4. Chiang, Y., et al. (2025). *MLIP Arena: Advancing Fairness and Transparency in Machine Learning Interatomic Potentials*. arXiv:2509.20630.
5. Della Pia, F., Zen, A., Alfè, D., & Michaelides, A. (2022). *DMC-ICE13: Ambient and high pressure polymorphs of ice from DMC and DFT*. J. Chem. Phys. 157, 134701.
6. Della Pia, F., Zen, A., Alfè, D., & Michaelides, A. (2024). *How Accurate Are Simulations and Experiments for the Lattice Energies of Molecular Crystals?* Phys. Rev. Lett. 133, 046401.
7. Deng, B., et al. (2025). *Systematic softening in universal machine learning interatomic potentials*. npj Comput. Mater. 11, 9.
8. Fang, J., et al. (2025). *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*. ICLR 2025 (Outstanding Paper).
9. Fu, X., et al. (2023). *Forces are not Enough: Benchmark and Critical Evaluation for Machine Learning Force Fields with Molecular Simulations*. TMLR.
10. Gu, J.-C., et al. (2024). *Model Editing Harms General Abilities of Large Language Models: Regularization to the Rescue (RECT)*. EMNLP 2024.
11. Kapoor, S., Stroebl, B., Siegel, Z. S., Nadgir, N., & Narayanan, A. (2024). *AI Agents That Matter*. arXiv:2407.01502.
12. Kasoar, E., Hart, J., Batatia, I., Elena, A. M., & Csányi, G. (2025–2026). *ML-PEG: Machine Learning Performance and Extrapolation Guide (v0.8.0)*. `https://github.com/ddmms/ml-peg`.
13. Kovács, D. P., et al. (2025). *MACE-OFF: Short-Range Transferable Machine Learning Force Fields for Organic Molecules*. J. Am. Chem. Soc.
14. Loew, A., et al. (2025). *Universal machine learning interatomic potentials are ready for phonons*. npj Comput. Mater. 11.
15. Majumder, B. P., et al. (2024). *DiscoveryBench: Towards Data-Driven Discovery with Large Language Models*. arXiv:2407.01725.
16. Meng, K., et al. (2022). *Locating and Editing Factual Associations in GPT (ROME)*. NeurIPS 2022.
17. Meng, K., et al. (2023). *Mass-Editing Memory in a Transformer (MEMIT)*. ICLR 2023.
18. Mitchell, E., et al. (2022). *Fast Model Editing at Scale (MEND)*. ICLR 2022.
19. MLIP Detective Authors (2026). *MLIP Detective: Active Failure Mode Discovery Beyond Benchmark Scores for Machine-Learning Interatomic Potentials*. arXiv:2609.08399.
20. Morrow, J. D., Gardner, J. L. A., & Deringer, V. L. (2023). *How to validate machine-learned interatomic potentials*. J. Chem. Phys. 158, 121501.
21. Póta, B., Ahlawat, P., Csányi, G., & Simoncelli, M. (2024). *Thermal conductivity predictions with foundation atomistic models*. arXiv:2408.00755.
22. Reilly, A. M., & Tkatchenko, A. (2013). *Understanding the role of vibrations, exact exchange, and many-body van der Waals interactions in molecular crystals*. J. Chem. Phys. 139, 024705.
23. Riebesell, J., et al. (2025). *A framework to evaluate machine learning crystal stability predictions (Matbench Discovery)*. Nature Machine Intelligence 7, 836–847.
24. Yao, Y., et al. (2023). *Editing Large Language Models: Problems, Methods, and Opportunities*. EMNLP 2023.
