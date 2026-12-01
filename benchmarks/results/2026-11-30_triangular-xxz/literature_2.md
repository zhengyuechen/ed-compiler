# Easy-axis spin-1/2 triangular antiferromagnets: what our U(1) ED/FTLM library could be compared with

Compiled 2026-11-30 by a literature subagent; saved verbatim from its hand-back (it could not write files).
Scope: Na2BaCo(PO4)2 (NBCP), K2Co(SeO3)2 (KCSO), and a brief check of other near-XXZ compounds.

Our model: H = Σ_<ij> [Jz Sz Sz + Jxy (Sx Sx + Sy Sy)] (+ J2, J3 shells of the same form) − h Σ Sz, with α = Jxy/Jz and h = g_c μB B.

"Full" = the full text was read: arXiv HTML or the PDF text layer, via a fetch-and-summarise tool, with the key numbers checked against quoted passages. "Abstract" = only the abstract or metadata was read.

Corrections to the brief:
- There is no "Gao et al. Nature 611, 51 (2022)" for NBCP. The Gao supersolid paper is npj Quantum Mater. 7, 89 (2022).
- Zhu et al. arXiv:2412.19693 is npj Quantum Mater. 10, 74 (2025), not Nature.

## Summary
1. **NBCP parameters.** Four fits broadly agree on Jz≈1.42–1.48 K and Jxy≈0.88–0.90 K (Jz/Jxy≈1.57–1.68); most come from one model family. The Curie-Weiss estimate is higher: 1.73/1.00 K.
   - The newest fit is Woodland et al., PRB 112, 104413 (2025): Jz=0.1225 meV, Jxy=0.0779 meV, g_c=4.716, g_ab=4.200. It rules out a Kitaev term.
2. **NBCP disagreements.** g_c ranges from 4.645 to 4.89. The measured saturation field ranges from 1.62 to 1.80 T between groups.
3. **K2Co(SeO3)2 parameters.**
   - Jz=2.96(2) meV (Chen, Nat Commun 2026) or 3.1 meV (Zhu).
   - J⊥=0.21–0.25 meV, α=0.07–0.08.
   - g_z=7.8–7.9; g⊥=2.75 (ESR, 2026).
   - J2 is consistent with zero.
4. **K2Co(SeO3)2 mismatches.**
   - Plateau onset: 0.51 T (Chen) vs 0.8 T (Zhu).
   - Saturation: measured near 22 T, but both parameter sets give 20.4–21.0 T (the agent's own arithmetic).
   - High-field phase: observed at 17–21 T, while LSWT gives 19.9–20.7 T.
5. **No QMC for the real model.** QMC has a sign problem: antiferromagnetic Jxy on the non-bipartite triangular lattice is frustrated hopping, and a field along z does not change that. The only QMC (Zhu 2025) uses a first-order Wannier projection with the sign of Jxy flipped.
6. **No exact finite-T theory for K2Co(SeO3)2.** No unprojected finite-T calculation has been compared with data. Searches for XTRG, FTLM and TPQ on this compound found nothing.
7. **NBCP theory so far.** Thermodynamics has been compared only with XTRG/DMRG on YC6 cylinders. No ED on periodic clusters was found.
8. **Closest ED competitor: the Prelovšek group (Ulaga 2024/2025/2026).** They did FTLM at N=36 for zero-field c, s and χ, plus T=0 ED/DMRG for m(h) and the DSSF. They made no finite-T, in-field comparison with data.
9. **Data available without digitising.** Xiang, Nature 2024 has Source Data XLSX files (MCE curves, C/T). Chen, Nat Commun 2026 has magnetization, specific-heat and elastic data on Figshare. Everything else must be digitised or requested.
10. **Energy scales.**
    - NBCP: Jz≈1.45 K; experiments cover T/Jz≈0.04–14.
    - K2Co(SeO3)2: Jz≈35 K; experiments cover T/Jz≈0.001–8 and fields up to h≈4.5 Jz.
11. **Rank 1: K2Co(SeO3)2 C, S and M over the T–H plane, H∥c** (0.3–60 K, 0–30 T).
    - Data: the Figshare set, Zhu Figs. 3/4/16/17, and PRL Fig. 2a.
    - It is a one-parameter-set test.
    - It can test whether the 17–21 T window is a finite-T entropy effect near h=3Jz (the agent's hypothesis).
12. **Rank 2: NBCP adiabatic-demagnetisation isentropes and C(T,B∥c)**, against the Xiang Source Data, for three parameter sets.
    - It is an independent periodic-cluster check of XTRG, reliable above about 0.15–0.2 K.
    - Rough estimate of the isentrope entropies: 0.08–0.28 k_B per site.
13. **Rank 3: K2Co(SeO3)2 S(q,ω) in the 1/3 plateau** (1.5 T, 7 T). This tests the "renormalised" LSWT fit at 1.5 T (J̃zz=0.68 meV), which its authors call incompatible with the magnetisation.
14. **Out of reach at 27–42 sites:** the BKT temperatures (≤0.35 K), and the zero-field transverse-order controversy in K2Co(SeO3)2 (measured m⊥/mz≈11%; ED and iPEPS give ≈0, DMRG about 5%).
15. **Other compounds.**
    - Ba3CoSb2O9 fits only for H∥c and without its interlayer coupling.
    - The KYbSe2 J1–J2 Heisenberg model fits fully, in-plane field included.
    - NaYbSe2 (J1–J2, easy-plane XXZ) fits for H∥c.

## 1. Published Hamiltonians

| Compound / paper | Read | Jz | Jxy | α | J2, others | g_c / g_ab | Fitted to |
|---|---|---|---|---|---|---|---|
| NBCP: Gao et al., npj QM 7, 89 (2022), arXiv:2202.05242 | full | 1.48 K | 0.88 K | 0.595 (Δ=1.68) | J2 ~0.1 K "negligible"; J_PD, J_Γ negligible; interlayer ~0.05 K (DFT) | 4.89 / 4.24 (ESR: g_c=4.83) | C_m (T≥1 K, B=0), χ (T≥3 K, both directions), M(B) checked by DMRG; XTRG on YC4×6 and YC6×9 |
| NBCP: Sheng et al., PNAS 119, e2211193119 (2022), no arXiv | full (PDF) | 1.451(9) K | 0.882(7) K | 0.608 | none | Curie-Weiss: g_c=4.79(1), g_ab=4.17(1); Curie-Weiss Jz/Jxy=1.73/1.00 K | LSWT fit to polarized-phase INS at 3.5 T ∥ c |
| NBCP: Sheng et al., arXiv:2402.07730 (The Innovation 6, 100769 (2025) per a reference list, unverified) | full (v1) | J·Δ=0.125 meV | J=0.076(1) meV | 0.608 (Δ=1.645(1)) | interlayer >10× smaller; off-diagonal "negligible" | g_c=4.645(22) | FP-phase dispersion and K-point gap vs field (2.7 and 3.7 T ∥ c) |
| NBCP: Xiang et al., Nature 625, 270 (2024), arXiv:2504.11298 | full | 1.48 K | 0.88 K | 0.595 | J_PD, J_Γ ≲ 50 mK (cited) | 4.89 / – | adopts Gao; neutron check 0.882(77)/1.451(99) K |
| NBCP: Woodland et al., PRB 112, 104413 (2025), arXiv:2505.06398 | full | 0.1225(10) meV = 1.42 K | 0.0779(7) meV = 0.90 K | 0.636 | Kitaev K or J3 at most ~5% of Jz; Heisenberg-Kitaev ruled out; interlayer J_b ≲ 0.003 meV | 4.716(7) / 4.200(7) | joint fit of polarized INS (B∥b*, 3.5 and 7 T) and B∥c data digitised from PNAS 2022 |
| NBCP: Wellm et al., arXiv:2106.02437 (2021) | abstract | – | – | – | DFT: substantial ferromagnetic Kitaev K1 | – | DFT + ESR; contradicted by Gao 2022 and Woodland 2025 |
| KCSO: Zhu et al., PRL 133, 186704 (2024), arXiv:2401.16581 | full | 3.1(3) meV | ≈0.25 meV | 0.08(1) | – | 7.9 (from saturated moment) | two transition fields, H_c≈0.8(1) T and H_sat≈22 T |
| KCSO: Zhu et al., npj QM 10, 74 (2025), arXiv:2412.19693 | full | 3.1 meV | 0.217 meV | 0.07 | none; interlayer not excluded | 7.9; g_c/g_ab≈4 ("crude", Curie-Weiss) | Jxy refined against C(T,H) and M(H) with QMC of a projected model |
| KCSO: Chen et al., Nat. Commun. 17, 2914 (2026), arXiv:2402.15869 | full (SI partly) | 2.96(2) meV | 0.21(3) meV | 0.071 (Jz/J⊥=14(2)) | J2z=0.02(4), J2⊥=0.00(5) meV | g_z=7.8 | pixel-by-pixel LSWT fit of INS at 7 T ∥ c, 0.1 K; phase-boundary check gives Jz≈3.0, J⊥≈0.23 meV |
| KCSO: Zhu et al., arXiv:2607.13635 (2026) | full (~90%) | 3.1 meV | – | 0.07 | – | g_zz=7.9; g⊥=2.75 (ESR, H∥a) | adopts Zhu 2025 |
| Rb2Co(SeO3)2: Cui et al., npj QM 11, 52 (2026), arXiv:2509.26151 | full | (KCSO values borrowed) | – | – | none fitted | g≈8.8 (saturated moment 4.4 μB) | no fit exists |

**Disagreements between groups**
- NBCP Jz/Jxy: the fits agree within about 4% (1.57–1.68).
- NBCP g_c: 4.645 to 4.89, a 5% spread. This sets the h/J scale of every field comparison.
- NBCP measured Bc3: 1.62 T (Gao experiment), 1.65 T (NMR), 1.69 T (Xiang), 1.8 T (Sheng 2024).
- NBCP model Bc3: 1.71 T (Gao, DMRG); 1.77 T for the Woodland set (the agent's arithmetic).
- NBCP C(T): two datasets disagree below 1 K (noted by Gao 2022).
- KCSO Jz: 2.96 vs 3.1 meV; α 0.07 vs 0.08; g 7.8 vs 7.9.
- KCSO plateau onset: 0.51(3) T (Chen, ~0.5 K) vs 0.8(1) T (Zhu, 0.19 K).
- KCSO saturation: measured near 22 T, but h_sat = 3Jz + 1.5Jxy gives 20.4–21.0 T for both parameter sets (the agent's arithmetic).
- KCSO high-field phase: observed at 17–21 T, while LSWT gives 19.9–20.7 T (Chen; not reconciled in the paper).

## 2. Datasets for direct comparison (field ∥ c unless stated)

**NBCP**
- Energy scale: Jz≈1.45 K, Jxy≈0.89 K.
- Data span 24 mK to 20 K, i.e. T/Jz≈0.02–14.
- Fields run from 0 to 7 T; h_sat≈1.7 T.

| Paper | Data | T / B range | Availability |
|---|---|---|---|
| Xiang, Nature 2024 | Fig. 2a quasi-adiabatic T(B) from T0=2 K at B0=3/3.5/4 T (minimum 94 mK measured, 71 mK corrected/simulated); Fig. 2c C_m/T at several B down to ~60 mK; Fig. 2b Grüneisen; Fig. 3a T(B) from T0≤300 mK at B0=3 T (reaching ~50 mK); Fig. 3b phase diagram; Fig. 4 neutron diffraction (30–300 mK, 95 mK in field); ED Fig. 4 entropy; ED Fig. 7 Grüneisen fans | 50 mK–2 K; 0–4 T | Source Data XLSX for Figs. 2–4 and ED Figs. 1, 4, 6–9 (open access) |
| Sheng, PNAS 2022 | Fig. 2B M(B) at 60 mK; Fig. 2D MCE field sweep (~60 mK); Fig. 2F dM/dB at several T; Fig. 3A–B C(T) at B=0 to 70 mK and entropy integrated over 0.07–20 K; Fig. 3 C(T,B) and phase diagram; Fig. 4B FP magnons at 3.5 T | 50 mK–20 K; 0–6 T | "all data in article/SI": digitise |
| Gao, npj 2022 | C_m(T) (Zhong 2019 and Li 2020 data), χ ∥ c and ⊥ c, M(B) ∥ c and ∥ a | ≥0.1 K | on request |
| Sheng, arXiv:2402.07730 | INS at 60 mK: 0 T (Y), 0.75 T (UUD), 1.2 T (V), 1.55, 2.7, 3.7 T; at 450 mK: 0 and 0.75 T; E_i=2.63 meV, resolution ≈0.047 meV | 60–450 mK | not stated: digitise |
| Woodland, PRB 2025 | INS with B∥b* (outside our Hamiltonian) and B∥c; continua at 0 and 0.25 T | <80 mK | Oxford ORA doi:10.5287/ora-qrd6mzojz |
| Xu, arXiv:2504.08570 (NMR; PRB 112, 125163) | boundaries Y–UUD 0.37 T, UUD–V 1.12 T, V–FP 1.65 T; T_N(B) 0.1–0.33 K; UUD gap 0.66 K at 0.7 T and 0.44 K at 1.0 T | 24 mK–0.3 K | none stated |
| Zhang et al., arXiv:2411.04755 (Newton 2025) | susceptibility map down to ~30 mK | abstract only | – |

**KCSO**
- Energy scale: Jz≈34–36 K, Jxy≈2.4–2.9 K.
- Data span 35 mK to 300 K, i.e. T/Jz≈0.001–8.
- Fields run from 0 to 30 T, i.e. g_z μB B/Jz up to ≈4.5.

| Paper | Data | T / B range | Availability |
|---|---|---|---|
| Chen, Nat. Commun. 2026 | Fig. 2a C_p(T) at fields up to 14 T; Fig. 2b–c M(T) and dM/dT at DC fields up to 30 T, with a double peak at 17.5 T; Fig. 2d entropy map ΔS_m(T,H) (Maxwell relation plus C); Fig. 3a–b M(H) and dM/dH down to 0.5 K; Fig. 3c–e C(H) up to 14 T and C_m(T,H) map, with a Potts line ending at (4.5 K, 1.1 T); Fig. 4 INS at 7 T, 0.1 K; Figs. 5–6 zero-field INS at 0.1 and 0.29 K | 0.3–15 K; 0–30 T | Figshare (magnetization, C, elastic): figshare.com/s/9771e9a4e5a2cac62fb8; raw INS: SNS IPTS-29655 |
| Zhu, npj 2025 | Fig. 3 C(T) at B=0, 0.12–300 K (transitions at 11 K, 0.8 K, 0.35 K); Fig. 4 entropy with a Wannier plateau of 0.323R near 2.5 K; Figs. 16–17 C and S at 0, 0.25, 0.5 T (0.16–3.27 K) vs QMC; Fig. 12 M(H) at 0.19 K; Figs. 5–11 INS at 0–0.75 T, 50–70 mK, resolution 23 μeV | 0.05–300 K; 0–0.75 T | LET raw data doi:10.5286/ISIS.E.RB2320138; the rest on request |
| Zhu, PRL 2024 | Fig. 2a pulsed M(H) at 1.3 K to saturation (~22 T) plus Faraday balance at 190 mK; Fig. 2b C/T map (ordering up to 11 K at 9 T); Fig. 4 INS at 0 and 1.5 T | 0.07–13 K; 0–~25 T | none stated: digitise |
| Zhu, arXiv:2607.13635 | polarised neutrons: m⊥/mz≈11(1)% at 35 mK; longitudinal onset ≈10 K, transverse onset ≈0.35 K | zero field | – |
| Rb2Co(SeO3)2 (Cui 2026) | M(H) pulsed to 35 T (1.3–15 K); pulsed-field MCE T(H) to 38 T; Grüneisen ratio and a νz≈1 collapse at 2–6 K; plateau to 15.8 T, supersolid 15.8–18.5 T, QCP 19.5 T | 1.3–15 K | not public |

## 3. Theory used so far; the sign problem

**QMC sign problem.**
- Antiferromagnetic Jxy on the non-bipartite triangular lattice is frustrated hopping for hard-core bosons, so worldline/SSE QMC has a sign problem. A field along z is diagonal and does not change that.
- The only QMC for these materials (Zhu 2025, 36×36 and 72×72) projects onto the Wannier (Ising ground-state) manifold. A unitary map flips the sign of Jxy, and the resulting unfrustrated model is solved, neglecting O(Jxy²).
- This holds only for T ≪ Jz and h well below 3Jz. It went down to 0.16 K and computed S^zz only.
- No exact finite-T simulation of the full KCSO model exists (searched XTRG / FTLM / TPQ + KCSO).

**NBCP theory.**
- XTRG on YC6 cylinders: W=6, L≤15, D≤2000 (Xiang 2024); YC4×6 and YC6×9 at D=400 (Gao 2022).
- DMRG on YC6×15 for T=0 magnetization and order parameters; correction-vector S(q,ω) on L_y=6 (Sheng 2024).
- DMRG S(q,ω) by Gao et al., PRB 110, 214408 (2024) (abstract read).
- LSWT, and classical MC on 48×48.
- No periodic-cluster ED was found.

**Closest competitor: ED on the model itself (Prelovšek group).**
- Ulaga et al., PRB 109, 035110 (2024), arXiv:2307.03545 (full):
  - FTLM at N=36, α=0–1, zero field: c(T), s(T), χ_zz, S(q); m(h) only at T=0.1J.
  - No data comparison; motivated by NdTa7O19.
  - Stated reliability: T ≳ 0.1αJ, with an entropy floor s_min≈0.07 at N=36.
  - The N=36 Ising residual entropy is 0.345 vs 0.323 exact.
- Ulaga et al., PRB 111, 174442 (2025), arXiv:2408.05034 (full): T=0 ED at N≤36 at α=0.1, a DSSF compared qualitatively with KCSO INS. Concludes a gapped solid (m⊥→0) at h=0 for α≲0.2–0.3.
- Ulaga et al., PRB 114, 034411 (2026), arXiv:2510.12667 (full): T=0 ED and DMRG m(h) up to N=72, compared only with the 0.19 K KCSO M(H). No finite T, no specific heat.

**Tensor networks / iPEPS for KCSO dynamics** (cited from Zhu 2025, not read):
- Chi et al., PRB 110, L180404 (2024);
- Xu, Hasik, Ponsioen, Nevidomskyy, PRB 111, L060402 (2025);
- Hu et al., arXiv:2608.02473 (2026; abstract claims quantitative INS agreement);
- Dirac-spin-liquid precursor: Jia et al., PRR 6, 033031 (2024).

**Open questions stated by the authors that 27–36-site finite-T data can address.**
- KCSO: does one parameter set fit C, M and INS? The QMC M(H) has a nonlinearity that is absent in the data, attributed to O(Jxy²).
- KCSO: are the 17–21 T phase window, the measured ~22 T saturation, and the 0.51 vs 0.8 T plateau onset consistent with α≈0.07?
- KCSO: does the Potts-line endpoint at (4.5 K, 1.1 T) "may represent the vanishing of entropy" rather than a critical endpoint?
- KCSO: the 1.5 T INS needed renormalised LSWT parameters (J̃zz=0.68 meV) that are "entirely incompatible with magnetization" (Zhu 2024).
- NBCP: the disagreement between the C(T) datasets, the g_c spread, and whether the Woodland 2025 INS set also reproduces the MCE and C data.

**Not addressable by 27–42-site ED.**
- The BKT temperatures (NBCP ≈50–150 mK; KCSO 0.35 K).
- The T=0 zero-field m⊥ controversy in KCSO: experiment 11%, ED and iPEPS ≈0, DMRG 5%. Our sizes equal Ulaga's, so we would add nothing.
- The order of the UUD–V transition: NMR finds first order, 2D theory predicts second order.

## 4. Energy scales and the window our method reaches

**NBCP**
- Jz≈1.42–1.48 K, Jxy≈0.88–0.90 K, so α≈0.6. This is close to Heisenberg, so finite-size effects are larger.
- Experiments go from 2 K down to 50–60 mK, i.e. T/Jz from 1.4 down to 0.04.
- For α≈0.6–1, FTLM at N=36 is reliable roughly for T ≳ 0.1–0.15 J ≈ 0.15–0.2 K (Ulaga's estimate).
- A rough free-magnon estimate puts the Xiang isentropes from (2 K; 3, 3.5, 4 T) at s≈0.28, 0.15, 0.08 k_B per site.
- The first two lie well above the N=36 entropy floor. The B0=4 T curve, the one reaching 71–94 mK, is marginal.

**KCSO**
- Jz≈34–36 K, Jxy≈2.4–2.9 K, so α≈0.07. This is nearly classical: finite-size effects are small except at the lowest T.
- Data cover T/Jz≈0.01–3 above 0.3 K, and fields up to h≈4.5 Jz.
- Ulaga's rule of thumb gives reliability down to ≈0.25 K. The agent would trust about 0.3–0.5 K and check with N=27/36/42.
- That window covers:
  - the high-T peak of C;
  - the 10–11 K longitudinal onset;
  - the Wannier plateau (2.5 K);
  - the low-T peak (~1 K);
  - the in-field Potts line (up to 11.4 K);
  - the whole 17–22 T region at T ≥ 0.5 K.

## 5. The three best comparisons, ranked

**1. KCSO: one-parameter-set thermodynamics across the full T–H plane, H ∥ c (strongest).**
- **What we compute:**
  - FTLM in every S^z sector on N=27, 36 (and 42), for the full XXZ model with no projection;
  - from that, C(T,H), S(T,H), M(T,H) and dM/dT for 0.3–60 K and 0–30 T;
  - T=0 M(H) from the lowest state in each sector.

  Do this for the Chen set (2.96/0.21 meV, g=7.8) and the Zhu set (3.1/0.217 meV, g=7.9). Fit the small J2 the LSWT allows if needed.
- **Data:**
  - Chen 2026 Figs. 2a–d and 3a–e (Figshare, no digitising);
  - Zhu npj 2025 Figs. 3, 4, 16, 17 (B ≤ 0.5 T, the 2–300 K zero-field C, the Wannier entropy plateau);
  - Zhu PRL 2024 Fig. 2a (M(H) at 1.3 K to saturation).
- **Why new:**
  - No exact or unprojected finite-T theory has been compared with these data: the QMC is first-order projected, the LSWT is T=0, and the FTLM is zero-field without data.
  - QMC of the full model is sign-blocked.
  - It addresses the inconsistencies stated by the authors (Section 3). One of them: is the 17–21 T double-peak window an entropy (finite-T) effect of the Ising degeneracy at h≈3Jz rather than a T=0 phase? This is the agent's hypothesis, to be tested.
  - It is a one-set test in a material where Jz/k_B≈35 K puts almost every measurement inside the reliable ED window.
- **Caveat:** we cannot follow below ~0.3 K (the transverse BKT at 0.35 K).

**2. NBCP: isentropes and C(T,B ∥ c) against the giant-MCE data, testing three published parameter sets.**
- **What we compute:** S(T,B) and C(T,B) on N=27/36/42, which give:
  - isentropes T(B) from (2 K; 3/3.5/4 T) and from T0 ≤ 0.3 K at 3 T;
  - the Grüneisen ratio Γ_B;
  - M(B).

  Do this for the Gao, Sheng/PNAS and Woodland 2025 sets, including the g_c spread of 4.65–4.89.
- **Data:** Xiang Nature 2024 Source Data XLSX (Figs. 2a, 2c, 3a; ED Figs. 4, 6, 7); Sheng PNAS 2022 Figs. 2–3 (digitise).
- **Why new:**
  - So far only XTRG on open YC6 cylinders has been compared with these data. This would be an independent periodic-boundary check covering all S^z sectors at once, with explicit finite-size control.
  - The Woodland 2025 INS set has never been tested against thermodynamics.
  - The measured Bc3 spread (1.62–1.8 T) and the g_c spread can be tested directly.
- **Caveats:**
  - Less new than option 1, because XTRG already matches.
  - Reliable only above ≈0.15–0.2 K; the 71–94 mK minimum and the ≤150 mK BKT physics are at or below the N=36 edge.

**3. KCSO: S(q,ω) in the 1/3 plateau and at weak field, H ∥ c.**
- **What we compute:** T=0 spectra on N=27/36:
  - S^zz within a sector and S^{+-} between adjacent S^z sectors;
  - at 1.5 T and 7 T (UUD plateau, gapped, short correlation length, so ED should be close to the bulk);
  - and at 0–0.75 T.
- **Data:**
  - Chen 2026 Fig. 4 (7 T, 0.1 K; the source of the 2.96/0.21 meV fit);
  - Zhu PRL 2024 Fig. 4 (1.5 T);
  - Zhu npj 2025 Figs. 10–11 (0–0.75 T).

  The raw INS data are public at SNS and ISIS but would need reduction; otherwise digitise.
- **Why new:**
  - No exact plateau spectrum exists: only LSWT, QMC S^zz up to 0.75 T in the projected model, and zero-field iPEPS/ED.
  - It tests whether the bare parameters reproduce the 1.5 T spectrum that LSWT could fit only with J̃zz=0.68 meV.
  - It gives an LSWT-free determination of Jz and J⊥, and of the multi-magnon bands near 3 and 6 meV.
- **Caveat:** the zero-field continuum at N≤36 overlaps Ulaga 2025.

**Not ranked**
- Rb2Co(SeO3)2: fitting Jz, Jxy and g to its M(H) and MCE at 1.3–15 K would be new, since no Hamiltonian exists, but the data are not public.
- NBCP INS in the UUD and V phases: already done by DMRG on L_y=6 cylinders.

## 6. Other compounds: is the published model inside our Hamiltonian?

**Ba3CoSb2O9 (easy-plane).**
- The 2D part fits: J≈1.66 meV, Δ=Jz/Jxy=0.937, with in-plane fits agreeing within about 5% (from arXiv:2201.13369, full; the original fits by Ito 2017, Kamiya 2018 and Macdougal 2020 were not read).
- The interlayer coupling Jc=0.05–0.08 J matters for the in-field phases and is outside our 2D clusters.
- Only a field ∥ c fits; in-plane fields break U(1).

**KYbSe2.**
- The published model is within our Hamiltonian: isotropic J1–J2 Heisenberg.
  - J1=0.438(8) meV (weighted mean), or 0.456(13) meV from nonlinear spin waves;
  - J2/J1=0.044(5);
  - source: Scheie et al., PRB 109, 014425 (2024), arXiv:2207.14785 (full).
- Off-diagonal terms are small according to the Onsager-reaction-field analysis of arXiv:2109.11527 (search snippet only).
- Because the exchange is isotropic, in-plane-field data also map onto our z-field code with g_ab, though g_ab has a large uncertainty.

**NaYbSe2.**
- Within our Hamiltonian if the reported easy-plane Δ is used and no J±± term is added:
  - J1=0.551(10) meV, J2/J1=0.071(15) (Scheie 2024);
  - XXZ J1–J2 with an unspecified Δ<1 (Scheie et al., arXiv:2406.17773v2, full).
- Only a field ∥ c fits; no plateau is seen for B ∥ c.

**Bilayer K2Co2(SeO3)3 and Rb2Co2(SeO3)3.** Outside our Hamiltonian: dimers plus bond-dependent anisotropy (arXiv:2601.19882, abstract).

## 7. Reading status (beyond the table in Section 1)

- **Full text:** the three Ulaga papers (2024–2026), Xu NMR (2504.08570), and Cui on Rb2Co(SeO3)2 (2509.26151).
- **Captions and data statements only:** the Nature 2024 and Nat. Commun. 2026 pages.
- **Abstract only:**
  - Zhang 2411.04755 (its PDF text layer is font-encoded);
  - Gao PRB 110, 214408;
  - Wellm 2106.02437;
  - Hu 2608.02473;
  - the Huang–Yunoki–Maekawa review (arXiv:2601.01890, Adv. Mater. 2026).
- **Not read (cited from reference lists):** Chi 2024, Xu–Hasik 2025, Jia 2024, Zhong 2019/2020, Li 2020.

**Decision:** choosing among options 1–3, and which parameter set is the baseline, is a research decision for the author.

## Key sources
- arXiv abstracts (arxiv.org/abs/…): 2202.05242, 2504.11298, 2402.07730, 2505.06398, 2504.08570, 2401.16581, 2412.19693, 2402.15869, 2607.13635, 2307.03545, 2408.05034, 2510.12667, 2509.26151, 2207.14785, 2406.17773, 2201.13369.
- nature.com/articles/s41586-023-06885-w (Source Data).
- nature.com/articles/s41467-026-69661-0 (Figshare statement).
- apo.ansto.gov.au handle 10238/15856 (PNAS 2022 full text).
- Two text-extracted PDFs: scratchpad/lit_tri/pdfs/.
