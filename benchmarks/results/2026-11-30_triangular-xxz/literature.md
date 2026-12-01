# Easy-axis spin-1/2 triangular cobaltates: literature for the ED/FTLM comparison (2026-11-30)

Literature subagent's report, kept as delivered. Its claims were not re-checked one by one. Read status per paper:
F = full text, P = partial, A = abstract only.

Our Hamiltonian is H = Σ_<ij> J [S^z S^z + α (S^x S^x + S^y S^y)] (+ J2, J3 shells with the same α) − h Σ S^z, with h = g_c μ_B B.
Conversions: 1 meV = 11.6045 K; μ_B/k_B = 0.6717 K/T.

## 0. Corrections to the starting citations
- Gao et al., the Na2BaCo(PO4)2 (NBCP) supersolid paper, is **npj Quantum Mater. 7, 89 (2022), arXiv:2202.05242**. The Nature paper is Xiang et al., **Nature 625, 270 (2024)**, arXiv:2504.11298.
- Zhu et al. arXiv:2412.19693 = npj Quantum Mater. 10, 74 (2025).
- Chen et al. arXiv:2402.15869 (v3, Nov 2025):
  - v3 gives Jz = 2.96(2) meV; earlier versions gave 2.98 meV.
  - An ORNL news page lists it as Nature Communications 2026; not verified.
- The XTRG work on these compounds comes from Wei Li's group (Gao 2022, Xiang 2024) and from Cho et al. 2026.

## 1. Published Hamiltonian fits (nearest-neighbour XXZ unless stated)

| Compound | Paper | Read | Jz | Jxy | α = Jxy/Jz | J2 | g_c / g_ab | Fitted to |
|---|---|---|---|---|---|---|---|---|
| NBCP | Sheng et al., PNAS 119, e2211193119 (2022) | F | 1.73(1) K | 1.00(1) K | 0.578 | – | 4.79(1) / 4.17(1) | Curie–Weiss, 5–50 K |
| NBCP | same | F | 1.451(9) K | 0.882(7) K | 0.608 | – | – | Linear spin waves, polarized INS, 3.5 T |
| NBCP | Gao et al., npj QM 7, 89 (2022) | F | 1.48 K | 0.88 K | 0.595 | ~0.1 K, "negligible" | 4.89 / 4.24 | Bayesian search with XTRG on C_m (T > 1 K) and χ (T > 3 K) |
| NBCP | Sheng et al., The Innovation 6, 100769 (2025), 2402.07730 | F | 1.451 K | 0.882 K | 0.608 | – | 4.645(22) | Polarized-phase INS |
| NBCP | Woodland et al., PRB 112, 104413 (2025), 2505.06398 | P | 1.422 K | 0.904 K | 0.636 | J3, K ≤ 5 % of Jz | 4.716(7) / 4.200(7) | Joint spin-wave fit, B ∥ c and B ∥ b* |
| KCSO | Zhu et al., PRL 133, 186704 (2024), 2401.16581 | F | 3.1(3) meV | 0.25 meV | 0.08(1) | – | 7.9 | H_sat ≈ 22 T, H_c ≈ 0.8 T |
| KCSO | Chen et al., 2402.15869 v3 | F | 2.96(2) meV | 0.21(3) meV | 0.071 | J2z = 0.02(4), J2⊥ = 0.00(5) meV | g_z = 7.8 | Spin-wave fit to the 7 T plateau INS |
| KCSO | Zhu et al., npj QM 10, 74 (2025) | F | 3.1 meV (adopted) | α = 0.08 | 0.08 | – | 7.9 | QMC check of C and M at ≤ 0.5 T |

KCSO is K2Co(SeO3)2.

Disagreements:
- **NBCP g_c spread of 5 %**, which rescales every field axis:
  - the values are 4.645, 4.716, 4.79, 4.83 (ESR, Wellm 2021) and 4.89;
  - measured plateau edges: B_c1 = 0.30–0.45 T and B_c3 = 1.62–1.9 T;
  - a ferromagnetic Kitaev term proposed from ESR (Wellm) is ruled out by Woodland;
  - an incommensurate fan phase just below saturation (Flavián 2607.23173, A) and interlayer couplings (≲ 5 % of Jz) lie outside our model.
- **KCSO Jxy**: 0.21 meV (Chen) vs 0.25 meV (Zhu). The 1.5 T plateau spectrum needs a renormalised spin-wave fit (Zhu), while the 7 T one does not (Chen). The two groups' g⊥ differ by a factor of about 3.5.

## 2. Datasets with B ∥ c

None of these is available as numbers; all would be digitised from figures.

**NBCP**
- Sheng PNAS 2022:
  - C_m and entropy at zero field: Fig. 3A,B;
  - C in field: Figs. 3D, 5B, 5D, SI S9–S10;
  - magnetocaloric field sweeps: Fig. 2D and SI S11;
  - M(B): Fig. 2B,F,H;
  - χ: Fig. 1D.
- Xiang Nature 2024:
  - C_m/T at several fields, experiment and XTRG: Fig. 2c,d;
  - S_m(T,B): Ext. Data Fig. 4;
  - **cooling curves T(B)**: Fig. 2a (T0 = 2 K; B0 = 3, 3.5, 4 T; reaches 94 mK, where XTRG gives 71 mK) and Fig. 3a (T0 ≤ 0.3 K, about 50 mK).
- Zhang 2411.04755: M, χ and M(T) at 30 mK and above.
- Sheng Innovation 2025: INS at 0.75 T (UUD phase), 1.2 T and 0 T.

**KCSO**
- Zhu npj 2025: C and S at zero field with the Wannier plateau (Figs. 3, 4); QMC comparisons (Figs. 12, 16, 17).
- Zhu PRL 2024: C/T map (Fig. 2b), M(H) up to about 22 T (Fig. 2a), INS at 1.5 T (Fig. 4).
- Chen v3:
  - M(T) up to 30 T, dM/dT and entropy maps: Fig. 2b–d;
  - Cp up to 14 T: Fig. 2a;
  - M(H) and C_m(T,H): Fig. 3;
  - INS at 7 T: Fig. 4.
- No magnetocaloric data found for KCSO.

## 3. Prior theory
- **NBCP**: XTRG on YC6 cylinders up to length 15; DMRG for M(B); TDVP and DMRG for S(q,ω); classical Monte Carlo. No ED thermodynamics with NBCP parameters was found.
- **KCSO**: linear spin waves; iPEPS; ED S(q,ω) on 18–36 sites plus DMRG (Ulaga PRB 2025, 2026); QMC only for an approximate model (Wannier-manifold projection, sign of Jxy flipped, first order in Jxy).
- **Prior FTLM — important for the novelty claim**: Ulaga, Kokalj, Wietek, Zorko, Prelovšek, PRB 109, 035110 (2024), 2307.03545 (P).
  - FTLM on the triangular and kagome lattices up to 36 sites, mainly at h = 0.
  - Entropy floor about 0.07 k_B per site at N = 36.
  - **So FTLM of this model at 36 sites is not new in itself. A material-specific, quantitative comparison in a field is.**
- **QMC sign problem**: the model with antiferromagnetic Jxy on the triangular lattice is sign-problematic in any field along z. NBCP has no QMC route.

## 4. Energy scales
- **NBCP**: Jz ≈ 1.42–1.48 K; data cover T/Jz ≈ 0.02–10; saturation at 1.6–1.9 T. The entropy left at 150 mK (about 0.17 k_B) is above the 36-site floor.
- **KCSO**: Jz ≈ 34–36 K; data cover T/Jz ≈ 0.0015–1.2; the plateau spans about 0.8 to 17–19 T. The Wannier plateau and the 1/3 plateau are within FTLM reach; the supersolid scale is not.

## 5. Other compounds
- **Ba3CoSb2O9**: the in-plane model fits ours (α > 1, easy-plane), but its published model includes 5–9 % interlayer coupling.
- **KYbSe2, CsYbSe2**: J1–J2 Heisenberg, inside our model. Their in-plane-field data map onto our z field through g_ab.
- **NaYbSe2**: J1–J2 XXZ with the same Δ on both shells, inside our model, but its in-plane-field data are not supported.

## 6. Ranked comparisons (the subagent's recommendation; the choice is the author's)
1. **NBCP**: cooling curves T(B) together with C(T,B) and S(T,B), testing all four published parameter sets and the g_c spread against Xiang 2024 and Sheng 2022. This addresses the 94 mK (measured) vs 71 mK (simulated) gap.
2. **KCSO**: 0–30 T maps of S, M, dM/dT and C for two parameter sets (2.96/0.21 and 3.1/0.25 meV) against Chen and Zhu. It would be the first unbiased check over the whole map and would test the QMC approximation.
3. **Exact S(q,ω) in the 1/3 plateau**: KCSO at 1.5 T and 7 T, NBCP at 0.75 T. The plateau state is gapped, so finite-size effects are small; 36 sites has both K and M points.

## 7. Reading log
- **F**: Sheng PNAS 2022; Zhang 2411.04755; Gao npj 2022; Xiang Nature 2024; Sheng Innovation 2025; Zhu PRL 2024 (with SM); Chen v3; Zhu npj 2025; Ulaga PRB 2025; Cho 2611.31412.
- **P**: Gao PRB 2024; Popescu PRL 2025; Woodland 2025; Ulaga 2024 and 2026; Zhu 2607.13635; Xu PRB 2025; Scheie (KYbSe2, NaYbSe2); Xie (CsYbSe2); Kamiya 2018; Macdougal 2020.
- **A**: Li 2020; Wellm 2021; Flavián; Bippus; others listed in the original report.
- **Not read**: Zhong et al. PNAS 2019 and PRMater 2020, the origin papers of the two compounds.
