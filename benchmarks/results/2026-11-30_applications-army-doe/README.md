# Application directions for ed-compiler: problems Army (ARO/ARL) and DOE may care about (2026-11-30)

Background: the PI suggested applying ed-compiler to 2–3 concrete problems, and mentioned that Army and DOE may be interested in "fast computation" plus certain specific topics.
This document is survey and recommendation only; no one was contacted. Which problems to pick is your decision.

## 1. What the PI probably meant

Funding agencies do not pay for "a fast ED program" by itself. They fund the scientific problems written in their own solicitations.
So the PI most likely means: first use the package to produce 2–3 concrete results the agencies care about, so that a proposal can show "our group has a numerical capability that others do not have".

For an experimental group, this year's DOE document has exactly one matching requirement (Section 2): experimental proposals must show that they can obtain theoretical or numerical support.

## 2. Which programs fit (by degree of match)

### DOE Office of Science, FY2027 general solicitation DE-FOA-0003665 (released 2026-09-30, open until 2027-09-30)

I checked the two items below against the original text of the document (pp. 26–30).

**Experimental Condensed Matter Physics (ECMP, contact Claudia Cantoni)**: for an experimental group with its own exact numerical tools, this is the best-fitting item.
- Focus of this round: quantitative measurement of many-body correlations and collective states in quantum materials. The listed phenomena include unconventional superconductivity and "frustrated magnetism".
- One of the encouraged project types: "rigorous frameworks" that link thermodynamic measurements to collective quantum states. Another uses multiple measurements to "constrain competing microscopic models".
- Hard requirement: the proposal must include, or show access to, the corresponding theoretical capability. The first example given in the text is "numerical many-body methods".
- Explicitly not accepted: projects that only build instruments or only do phenomenological characterization without answering a many-body physics question.
- Proposals submitted before 2027-02-01 enter the FY2027 review. The document strongly recommends first sending a white paper or pre-application by email.

**Theoretical Condensed Matter Physics (TCMP, contact Matthias Graf et al.)**
- Funded topics include quantum magnetism (including altermagnetism) and "spin liquids", with emphasis on developing new theory and new methods.
- Directions with reduced support: quantum phase transitions. Directions not funded include cold atoms, so the Rydberg-atom direction is not suitable for submission here.
- Correction to the subagent's claim: the sentence in the document "proposals mainly aimed at generating data are not accepted" applies in the original only to proposals using SI/AI; it is not a restriction on all numerical computation.
- White papers were recommended by 2026-11-30 (that is today, already too late). Proposals submitted before 2027-02-01 still enter the FY2027 review. This item needs a PI or co-PI on the theory side.

**Other DOE channels (found by the subagent; I did not check them item by item)**
- National QIS Research Centers (renewed 2025-11): QSC (Oak Ridge: quantum magnets, neutrons, quantum–classical workflows) and QSA (Berkeley: atom arrays, ion traps). No open external solicitation; only through collaboration.
- ASCR: "Algorithms for Large-Scale Sparse Linear Algebra", pre-application deadline 2027-02-19. Must be mainly applied mathematics, funds at most 2 projects; a long shot.
- Compute resources: NERSC Exploratory can be applied for at any time, but the amount is small. INCITE/ALCC is closed this round; the next round is probably in spring 2027.
- What students can apply for themselves: SCGSR 2027 (opens in 2027, month 2; deadline month 5). Requires finding a collaborator at Oak Ridge or Berkeley, and US citizenship or permanent residency.

### Army (ARO is external funding, ARL is the Army's own laboratory)

Weak to moderate match. The Army's current solicitations do not name frustrated magnets, nor do they name verifying quantum simulators with classical computation.
- The single entry point is ARL's BAA W911NF-23-S-0001, open until 2027-11-20. The procedure is to first talk with the program officer of the relevant topic, then submit a white paper at any time.
- Relevant topics (from the 2024-12 version of the list that the subagent read; names may have changed):
  - Solid State Physics: strong correlations and new quantum phases. Current emphasis on cavity-controlled materials; spin liquids are not mentioned.
  - Atomic and Molecular Physics: quantum simulators, verification of many-body theory; only suitable as the theory side for an atomic experimental group.
  - Computational Mathematics: new algorithms that exploit symmetries and conserved quantities. This is the entry on the Army side closest to "fast computation"; it has to be written as an algorithm project.
- Funding mechanisms: STIR up to 6×10^4 USD, 9 months, exactly the right size for "trying 2–3 problems". Early Career is only for faculty within the first 5 years of tenure track.
- None of the FY2027 MURI topics fit (from a third-party summary), and the white-paper deadline already passed on 11-20.

**The easiest route**: if the PI already has an ARO or DOE grant, first ask that grant's program manager whether a supplement can be added, or under which grant a given result fits best.

## 3. What our package can and cannot do now (parts relevant to these problems)

| Capability | Status |
|---|---|
| Spin 1/2, arbitrary bonds (exchange, zz, magnetic field), XXZ, J1–J2 | yes (edc.py, arbitrary bond list, so long-range couplings can also be written as a bond table, only slower with many bonds) |
| Finite temperature (FTLM: specific heat, entropy, susceptibility) | yes (bench/ftlm*.py, test_thermo.py); kagome 36 already has thermodynamic results ((internal)) |
| Magnetization curve and plateaus | yes; for kagome 36 the 1/9 plateau has been computed (2026-11-22_kagome-plateaus) |
| Dynamical structure factor S(q,ω) / spectral function | yes (edc_dsf, edc_uprobe) |
| Translation + point group + S_z; SU(2) × momentum for kagome (su2ed, 36d verified, 48 under way) | yes |
| Fermi-Hubbard (with symmetry) | yes, but small site counts |
| Cylinder DMRG (incl. GPU) | yes |
| Off-diagonal anisotropies such as Dzyaloshinskii–Moriya and Kitaev/Γ, and transverse field | no; these terms break S_z conservation; only small-scale full-basis checks |
| Real-time evolution | only used internally in the Chebyshev spectral method; no external interface |

## 4. Candidate problems (ranked by: agency interest × our advantage × feasibility within a few weeks)

**A. Thermodynamics, magnetocaloric effect and spectra of triangular-lattice spin-1/2 XXZ magnets (recommended)**
- Materials: Na2BaCo(PO4)2 and K2Co(SeO3)2, both easy-axis XXZ triangular-lattice supersolid candidates; the former has been used for adiabatic demagnetization cooling without He-3 (Xiang et al., Nature 625, 270, 2024). Another class of candidates is KYbSe2 and NaYbSe2 (J1–J2, close to a spin liquid).
- What to compute: at 36 sites and above, exact specific heat C(T,H), entropy S(T,H), magnetization curve (1/3 plateau) and S(q,ω), scanning Jz/Jxy and J2/J1, for fitting experiments.
- Fit: DOE ECMP (thermodynamic measurements ↔ collective states, used to discriminate between microscopic models), TCMP, and neutron users of SNS/QSC.
- Selling point: the field mostly fits spectra with linear spin-wave or classical methods; exact finite-temperature data are rare. The He-3 shortage is a concern for both DOE and defense, and adiabatic demagnetization can be an additional selling point, but I found no directly corresponding solicitation item.
- Gap: the realistic models of the Yb compounds have off-diagonal anisotropy terms, which we do not have; the Co compounds are closer to XXZ, so the Co compounds come first.
- Cost: all features already exist; only the workflow for triangular 36/42 clusters needs to be built. FTLM has to cover all S_z and all momenta, and I will count exactly before starting; a rough estimate for 36 sites is a dozen to several dozen H100-hours.

**B. Exact reference dataset for the kagome Heisenberg model (recommended)**
- Content: levels, gaps and S(q) resolved by (momentum, irrep, total spin), at 36–42 sites (S_z × space group) and 48 sites (su2ed, SU(2) × momentum × point group).
- Fit: benchmarks for quantum hardware and quantum algorithms; interested parties include QSC, ASCR and ARO Computational Mathematics. Hardware experiments now run kagome VQE at more than 100 sites and Krylov on 56 qubits; exact references are missing at these sizes.
- Advantage: other programs cannot do this. The literature considers SU(2) plus space group not yet feasible at this scale (see the novelty section of the 2026-11-29_su2ed report).
- Cost: 36/42 are ready; 48 still needs an efficient version of the point-group product (the follow-up work in Section 6).
- Nature: mainly a bargaining chip for collaborations and material for a code paper; not a grant topic by itself.

**C. kagome 1/9 magnetization plateau (YCu3(OH)6Br2-type materials)**
- Experiment: Jeon et al., Nat. Phys. 20, 435 (2024). The debate is valence-bond crystal vs Z3 spin liquid.
- We already have the 36-site plateau results; they can be written up directly, at the lowest cost.
- Gap: DM terms. Comparison with Raman data also requires adding a Raman operator.

**D. Thermometry of Rydberg-atom kagome simulators (not recommended for now)**
- Experiment: a 114-atom dipolar XY kagome array (arXiv:2602.14323). The high-temperature expansion gives T≈0.55J; our FTLM could push this to lower temperatures as a check.
- Problems:
  - 1/r³ long-range couplings make the number of bonds explode and the speed drop; this has to be measured first;
  - the experiment has open boundaries, we use a torus;
  - DOE TCMP explicitly does not fund cold atoms; only ARO AMO or QSA are possible, and a collaboration with an atomic experimental group is required.

**Weaker matches** (listed by the subagent):
- Fitting Kitaev materials: needs the Γ term.
- Testing quantum-advantage dynamics: the transverse-field Ising model has no U(1) conservation, and real-time evolution is needed.
- altermagnet MURI.
- Uranium-based heavy fermions: outside what a spin-1/2 Heisenberg model can handle.

## 5. Decisions for you

**First confirm three things with the PI** (I can draft an English message):
1. Does he mean a specific proposal (e.g. DOE ECMP 2027-02-01, ARO STIR), or a general wish to show capability?
2. Does the group have, or plan to measure, a frustrated spin-1/2 magnet (growing crystals in-house, or samples from collaborators)? The ECMP route requires the experiment itself to measure this kind of material.
3. Does he have an ARO or DOE grant to which a supplement could be added?

**Pick 2–3 problems**; options and costs below:
- **A + B** (recommended): A is a new connection to experiment and fits the requirements written in the DOE document most closely; B is our unique capability. Both use only existing features. A takes about one to two weeks of engineering plus a dozen to several dozen H100-hours; B's 36/42 part takes a few days, 48 has to wait for the point-group product.
- **A + B + C**: adding C costs almost no new computation and makes up a full three problems. Downside: without DM terms, the conclusions will be weaker.
- **Replace B with D**: worthwhile only if the PI already collaborates with an atomic experimental group. D first needs a measurement of the speed with long-range couplings and has the most engineering work.

## 6. Sources and verification status
- DOE DE-FOA-0003665 Part 1: I checked the original text of the ECMP and TCMP sections (pp. 26–30); quotes and dates are taken from the original.
- ARO/ARL topics, MURI, QIS centers, compute resources, SCGSR: from the subagent's survey. It read the original text of the ARL topics; the FY2027 MURI list comes from a third-party summary; fetching the QSA/QSC web pages failed, and only press releases were read. I did not re-check any of these item by item.
- Literature: the subagent read only abstracts or search snippets, not the full texts.
