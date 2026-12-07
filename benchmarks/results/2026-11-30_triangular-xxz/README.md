# Easy-axis triangular XXZ: full-sector finite-temperature Lanczos (line A, first results, 2026-11-30)

This is line A of decision D141. The targets are easy-axis spin-1/2 triangular magnets such as Na2BaCo(PO4)2 (NBCP) and K2Co(SeO3)2 (KCSO), with the field along z (the c axis).

## 1. Model and method

$$H = J_z\sum_{\langle ij\rangle}\left[S^z_iS^z_j+\alpha\,(S^x_iS^x_j+S^y_iS^y_j)\right]-h\sum_i S^z_i,\qquad \alpha=J_{xy}/J_z,\quad h=g_c\mu_B B .$$

- **FTLM over all sectors** (bench/thermo_run.py).
  - Finite-temperature Lanczos (FTLM) runs in every $S_z$ sector and every symmetry block (translations × point group, plus spin flip at $S_z=0$).
  - Small blocks (≤ 2000 states) are diagonalised exactly. Larger blocks use R random vectors with 160 Lanczos steps each.
- **All fields from one run** (bench/thermo_xxz_report.py). With the field along z, every level of a sector only shifts by $-hM$. So one run gives $C(T,h)$, $S(T,h)$, $m(T,h)$, $\chi(T,h)$ and the isentropes $T(h)$ at every field.
- **Error estimate.** The random vectors are split into even and odd halves and each half is evaluated alone. Half the difference between the two (the "half difference") serves as the statistical error.
- **$T=0$ magnetisation curve.** Take the lowest level of every $M$; the lower convex hull gives the $M(h)$ staircase.
- **$T=0$ dynamical structure factor $S(\mathbf q,\omega)$.** Computed in one $S_z$ sector for every allowed $\mathbf q$ (bench/sqw_xxz.py, built on edc_dsf).
- **Code.** Branch thermo-xxz (worktree wt-thermo) adds odd-N support (27 is odd), the check script, the report script, the spectrum script and tests/test_thermo_xxz.py.

## 2. Checks (a test run, the cluster CPU)

| Cluster | α | J2 | Comparison | Largest deviation |
|---|---|---|---|---|
| triangular 9 (odd) | 0.6 | 0 | brute-force ED over the whole space without symmetry vs exact symmetry blocks | C 9e-13, S 8e-15, m and χ 7e-15 |
| triangular 12 | 0.6 | 0 | same | C 1.6e-12, S 1.3e-14 |
| triangular 12 | 0.1 | 0 | same | C 1.1e-11 |
| triangular 12 | 0.6 | 0.15 | same | C 2.0e-12 |

The comparison covers 4 fields × 10 temperatures. The total weight is also checked: $\ln W/N-\ln2=0$.

**Statistical error of FTLM itself**
- **9 and 12 sites, every block by Lanczos** (no exact diagonalisation): the low-temperature error is large (ΔC ≈ 0.1). This is expected, because the blocks are small and there are few random vectors. Production runs diagonalise these small blocks exactly.
- **21 sites, worst case**: every block forced to Lanczos (R = 16 random vectors and 120 steps per block), compared with the exact block-by-block result, for $T\ge0.05\,J_z$:

| Setting | Field $h/J_z$ | Largest ΔC | Largest ΔS/N | Largest Δm | Half difference of C at that point |
|---|---|---|---|---|---|
| without `--fix` | 0 / 0.75 / 1.5 / 3 | 0.011 / 0.009 / 0.035 / 0.016 | 0.003–0.012 | ≤ 0.006 | 0.003–0.013 |
| with `--fix` | 0 / 0.75 / 1.5 / 3 | 0.0033 / 0.0009 / 0.0010 / 0.0012 | ≤ 0.0013 | ≤ 0.0008 | 0.0005–0.0016 |

  - What `--fix` does: low levels that every random chain has converged to get their exact weight 1/dim. This cuts the low-temperature error by a factor of 3–35.
  - The half difference underestimates the true error, by up to about 6 times (at zero field). Errors should be quoted from this table, not from the half difference alone.
  - The 27- and 36-site blocks are larger, so their errors can only be smaller.
- **27-site production run.** It uses `--fix`; $\ln W/N-\ln2=-2\times10^{-8}$. The error bands in the figures are the half difference.

## 3. First results: 27 sites, α = 0.6 (the cluster CPU, about 25 minutes, a test run)

The 27-site torus has period vectors (3,3) and (−3,6), full $C_{6v}$ symmetry, and contains the K point.

- **$T=0$ magnetisation curve** (figure M):
  - saturation field $h_{sat}=3.900\,J_z$, equal to the one-magnon value $3J_z+\tfrac32J_{xy}$;
  - **the 1/3 plateau spans $h/J_z=0.894$ to $2.462$**;
  - outside the plateau the steps are finite-size steps.
- **Specific heat** (figure C):
  - at zero field there is a peak near $T\approx0.18\,J_z$ with $C/N\approx0.28$;
  - at $h=1.56\,J_z$ (middle of the plateau) the peak is sharpest, $C/N\approx0.55$ near $T\approx0.31\,J_z$.
- **Entropy and isentropes** (figure S): inside the plateau the entropy is very low, forming an entropy valley. The entropy is higher at the two plateau edges and near saturation. Demagnetisation cooling relies on this structure.
- **$S(\mathbf q,\omega)$**:
  - At zero field (N_up = 14, $M=1/2$) the ground state is at the K point, and the $S^{zz}$ and $S^{+-}$ weight is concentrated at K and K′.
  - On the 1/3 plateau (N_up = 18) the uud state has a quasi-degenerate pair at K with zero energy difference. It reflects the threefold translational degeneracy on a finite cluster.
  - The excitation energies across the plateau are $-0.894+h$ and $2.462-h$, exactly at the plateau edges of the magnetisation curve.

**Rough NBCP cooling illustration** (illustration only; the parameters are not chosen yet):
- With Gao 2022's $J_z=1.48$ K and $g_c=4.89$ (α = 0.595, close to the 0.6 used here), the saturation field is 1.757 T.
- **Adiabatic demagnetisation.**
  - From 2 K and 3.5 T the temperature falls to **140 mK** at its lowest, reached at 1.56 T. The experiment (Xiang, Nature 2024) gives 94 mK; XTRG gives 71 mK.
  - From 2 K and 3 T the lowest temperature is 250 mK.
- **Entropy.** At zero field and 150 mK, $S/N=0.085$.
- **Caveat.** These are 27-site numbers only. A comparison needs 36 sites and the parameters the author chooses.

Figures (no titles; the captions are here):
- `figs/tri27_a0.6_C.png`: $C/N$ vs $T/J_z$ at 6 fields from 0 to $h_{sat}$; the bands are the half difference.
- `figs/tri27_a0.6_M.png`: $M/M_{sat}$ vs $h/J_z$. The black line is the $T=0$ staircase; the coloured lines are $T/J_z=0.05$, 0.1 and 0.2; the dotted line marks 1/3.
- `figs/tri27_a0.6_S.png`: map of $S/N$ over $(h,T)$; the white lines are the isentropes $S/N=0.05\ldots0.6$. The jagged parts at low temperature come from finite-size level steps.

## 4. 36 sites

- Period vectors (6,0) and (0,6); full $C_{6v}$; contains the K and M points.
- 400 blocks; the FTLM sum of R × dimension is 2.9e10.
- **Cost measured.** Parts 4–7 ran as GPU short jobs and took 4.8–6.7 minutes each on one H100 (4794757–60), so one α at 36 sites is about 45 H100-minutes.
  - On CPU nodes the same work is about 100 times slower: one 1.0e8-state block with R = 2 took 914 s on 64 cores.
  - Parts 0–3 were therefore moved from CPU to GPU short jobs (4799208–12). They resumed from the blocks already written.
- **Done.** All 400 blocks are complete for α = 0.6. The same runs, 27 and 36 sites, were then made for α = 0.595, 0.608, 0.636, 0.071 and 0.081 as short GPU jobs (one part at 27 sites, four parts at 36 sites per α; 25 jobs).
- **Size check of the T = 0 plateau.** The 1/3 plateau edges change by less than 0.006 J_z between 27 and 36 sites for every α (for example α = 0.595: 0.8874–2.4668 at 27, 0.8874–2.4657 at 36). The plateau is gapped.

## 5. Literature and novelty (details in literature.md and literature_2.md)

- **Prior work.** Ulaga et al., PRB 109, 035110 (2024) already did FTLM on triangular and kagome lattices up to 36 sites, mostly at zero field with generic parameters. **So "FTLM at 36 sites" by itself is not new.**
- **What is new.** A quantitative, material-specific comparison in a field:
  - The model has a QMC sign problem, so NBCP has no QMC route. The KCSO QMC is an approximation: it flips the sign of $J_{xy}$ and keeps only first order.
  - Previous simulations are mostly XTRG and DMRG on open cylinders.
- **Published parameters** (α = $J_{xy}/J_z$):
  - NBCP, four sets: Sheng 2022 Curie–Weiss 0.578; Gao 2022 0.595; Sheng 2022/2025 0.608; Woodland 2025 0.636.
  - The five published $g_c$ values spread by about 5 % (4.645–4.89).
  - KCSO, two sets: Chen 0.071 ($J_z=2.96$ meV); Zhu 0.08 ($J_z=3.1$ meV).
  - $J_z$ and $g$ only set the units of the axes. So each α needs one run, which then serves every parameter set with that α.
- **Experimental data.** The two literature surveys disagree; the second one (`literature_2.md`) is taken as correct here (the first is `literature.md`).
  - Xiang, Nature 2024: open access, with Source Data XLSX files for the cooling curves $T(B)$, $C_m/T$ and the entropy.
  - Chen, Nat. Commun. 2026 (K2Co(SeO3)2): magnetisation, specific heat and the entropy map up to 30 T on Figshare.
  - Everything else must be digitised from figures.
  - Neither dataset has been downloaded. Downloading needs approval.

## 6. For the author to decide: what to compare with, and which parameter sets

| Option | What | Cost | What it gives | Risk |
|---|---|---|---|---|
| ① NBCP demagnetisation cooling + C, S | α ∈ {0.595, 0.608, 0.636} (Gao, Sheng, Woodland), 27 and 36 sites; compare with the Xiang 2024 Source Data (Figs. 2a, 2c, 3a, Ext. Data Fig. 4); Sheng 2022 figures need digitising | 3 α × about 45 H100-minutes at 36 sites | whether one parameter set explains the specific heat, the entropy and the cooling curves together; tests the 94 mK vs 71 mK gap; compares the 4 parameter sets and the $g_c$ spread | the fan phase near saturation and the interlayer couplings are outside the model |
| ② KCSO full 0–30 T map | α ∈ {0.071, 0.081}; compare with the Chen 2026 Figshare data (Figs. 2, 3) and Zhu's C, S, M | 2 α × about 45 H100-minutes | the first map without approximations; measures the error of the QMC approximation; separates $J_{xy}$ = 0.21 from 0.25 meV | KCSO's $J_z$ is large: the data reach $T/J_z$ = 0.0015, while FTLM reaches only $T\approx0.5$ K |
| ③ $S(\mathbf q,\omega)$ in the 1/3 plateau | KCSO at 1.5 T and 7 T, NBCP at 0.75 T, 36 sites (K and M points) | a few GPU hours per field at most | tests whether the bare couplings explain the 1.5 T spectrum (linear spin waves need $J_{zz}$ 4× smaller to fit) | the measured spectra need digitising and g-tensor weighting |

- **The two surveys rank differently.** The first puts ① first. The second puts ② first, because no calculation without approximations at finite temperature has been compared with data for the full KCSO model.
- **Recommendation: do both ① and ②.** Their main data can be downloaded without digitising, and together they need only 5 α values. Use ③ with the NBCP 0.75 T spectrum as a cross-check.
- **If only one:** ②. It gives the first exact map where QMC cannot, and its data are the most complete.
- **Approval needed.** Once the choice is made, download the Xiang 2024 Source Data (nature.com) and/or the Chen 2026 Figshare data.
- **Either way.** The 36-site α = 0.6 run continues, since it is also the middle point of ①.
