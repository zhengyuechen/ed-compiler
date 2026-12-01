# A three-spin probe above the ground state of the 36-site kagome torus (2026-12-01)

Spin-1/2 nearest-neighbour Heisenberg model on the kagome torus 36d, periodic vectors (2,2), (-2,4), $J=1$, sector
$S_z=0$, momentum Γ (all 12 translations; 756,273,594 states). Ground state $E_0=-15.7815551190$ (trivial irrep of the
space group, residual $1.2\times10^{-8}$), the vector of the 2026-11-23 probe run
([2026-11-23_kagome36-probes](../2026-11-23_kagome36-probes/README.md)).

Question: does a three-site rank-1 probe see the Γ level at $E-E_0=0.174680855$ that an A2 combination of triangle vector
chiralities reaches with only 0.27 % of its weight, and that ordinary spin probes cannot reach at all (at Γ the three
sublattice spins span A1 ⊕ E2 only)?

## 1. Probe

$$B^z_{\mathbf R}=S^z_{A,\mathbf R}\Big(\tfrac14-\mathbf S_{B,\mathbf R}\cdot\mathbf S_{C,\mathbf R+\mathbf a_1}\Big),\qquad
O=\frac{1}{\sqrt{N_c}}\sum_{\mathbf R}B^z_{\mathbf R},\qquad N_c=12 .$$

Sites as in `edc_parton.KTorus`: $A$ at $0$, $B$ at $\mathbf a_1/2$, $C$ at $\mathbf a_2/2$ of each cell, so the triple
$(A_{\mathbf R}, B_{\mathbf R}, C_{\mathbf R+\mathbf a_1})$ has sides 1/2 (A–B, a nearest-neighbour bond), $\sqrt3/2$ (B–C, a
second-neighbour pair) and $\sqrt7/2$ (A–C), with nearest-neighbour distance 1/2. $\tfrac14-\mathbf S_B\cdot\mathbf S_C$ is the
projector on the singlet of the pair (B, C), so $B^z$ is the spin of $A$ weighted by the singlet content of (B, C); it is a
vector operator (rank 1) and takes the singlet ground state to $S=1$ only.

Projections at Γ ($G$: the 144 space-group elements, $\chi$ the character of the point part, $d$ the dimension of the
irrep):
$$O_\Gamma = \frac{d}{12}\,\frac{1}{\sqrt{N_c}}\sum_{g\in G}\chi_\Gamma(g)\, g\big(B^z_{\mathbf 0}\big),$$
equal to $P_\Gamma O|0\rangle$ on the fully symmetric ground state. Weights are $W_n=|\langle n|O|0\rangle|^2$ (the $z$
component; the total over a triplet's three components is $3W_n$), with no normalisation of the probe beyond $1/\sqrt{N_c}$.

**Operator-level check** (number of distinct products left after the projection and the norm of their coefficients;
zero means the projected operator vanishes identically):

| sites of $B^z_{\mathbf 0}$ | sides (A–B, B–C, A–C) | A1 | A2 | B1 | B2 | E1 | E2 |
|---|---|---|---|---|---|---|---|
| cross-cell (this run) | 1/2, $\sqrt3/2$, $\sqrt7/2$ | 468 / 0.382 | 432 / 0.354 | 432 / 0.354 | 432 / 0.354 | 216 / 0.707 | 252 / 0.736 |
| same cell (elementary triangle) | 1/2, 1/2, 1/2 | 204 / 0.777 | **0 / 0** | **0 / 0** | 168 / 0.764 | 144 / 0.408 | 180 / 0.456 |
| cross-cell, `edc_lattices` basis labels | 1/2, 3/2, $\sqrt7/2$ | 468 / 0.382 | 432 / 0.354 | 432 / 0.354 | 432 / 0.354 | 216 / 0.707 | 252 / 0.736 |

Entries: products / $(\sum_t c_t^2)^{1/2}$. The last row is a different operator with the same counts (the
`edc_lattices` basis puts site 2 at $(\mathbf a_1+\mathbf a_2)/2$, so the same labels give a longer B–C pair); it was not run.

With $C$ in the same cell the three sites form an elementary triangle; the mirror of that triangle through $A$ swaps $B$
and $C$ and leaves $B^z$ unchanged, so every irrep with character −1 on that mirror (class 'sb' in `bench/corr_tools.py`: A2 and B1) vanishes identically. The cross-cell form has a non-zero
component in every irrep.

## 2. Code

- `edc_sub.SubEngine.product_operator(terms)`: applies any translation-invariant sum of products of $S^z$, $S^+$, $S^-$ on
  distinct sites in a symmetric sector (CPU or GPU). Per row the generated kernel loops over the products: the column
  state is the row state with the $\pm$ sites flipped (allowed when the $+$ sites are up and the $-$ sites down), the $z$
  factors give $2^{-n_z}(-1)^{n_\downarrow}$, and the representative search, index and phase are those of the
  Hamiltonian product. `expand_product` writes $x$ and $y$ components as $\pm$.
- Checks: `tests/test_product_operator.py` (12 sites; Γ, M and a complex sector of translations × C3; a three-spin
  product, a non-Hermitian product, the scalar chirality and a four-spin product; traces of words in $H$ and $O$ against
  the full $S_z=0$ basis, adjoints elementwise), `tests/test_probe.py` (the probe driver against explicit operators,
  including all irrep projections of the three-spin probe; the projections add up to the unprojected probe level by level).
- Driver: `bench/probe_run.py --probes three:A2,three:all,...` (`three_sites`, `three_terms`), post-processing
  `make_table.py` in this folder.

## 3. Results

Job of 28 min on one H100 (each probe: one application of the operator and 400 Lanczos steps, about 3 min). The spin
and chirality probes are run again as label checks: their first levels, 0.173283661 (spin E2, 27.51 %) and 0.174680855
(chirality A2, 0.27 %), agree with the 2026-11-23 record.

**The level 0.174680855 (reached by A2 operators):**

| probe | total weight of its channel | weight at 0.174680855 | share of the channel |
|---|---|---|---|
| three-spin, A2 projection | $3.590\times10^{-3}$ | $W=2.1586\times10^{-6}$ | 0.0601 % |
| three-spin, unprojected $O$ | $6.296\times10^{-2}$ | $2.1585\times10^{-6}$ (400 steps) | 0.0034 % |
| triangle vector chirality, A2 pattern (normalised $\sum c^2=1$) | 0.904 | $2.41\times10^{-3}$ | 0.27 % |

- The three-spin probe reaches the level, but it is almost dark for it, as is the chirality: within the A2 channel the
  three-spin probe puts 0.060 % of its weight there, the chirality 0.27 %. The absolute weights of the two probes depend
  on their normalisation and are not compared.
- The unprojected probe gives the same absolute weight ($2.1585$ against $2.1586\times10^{-6}$), which confirms that its A2
  part is the projection used here. It needs 400 steps to separate the level from the E2 level 0.0014 below it (at 300
  steps the A2 level is not yet resolved); the projected run gives the same weight after 300 and 400 steps (7 digits).
- Sum rule: the six irrep totals add up to the unprojected total ($6.2958258722$ against $6.2958258747\times10^{-2}$).

**Lowest levels of the unprojected three-spin probe** (400 steps; irrep from the projected runs, energy agreement within
$4\times10^{-7}$):

| $E-E_0$ | irrep | $W$ | share of the total |
|---|---|---|---|
| 0.173283661 | E2 | $6.279\times10^{-3}$ | 9.97 % |
| 0.174681 | A2 | $2.158\times10^{-6}$ | 0.0034 % |
| 0.191012 | B1 | $1.024\times10^{-5}$ | 0.016 % |
| 0.193227 | E2 | $4.462\times10^{-4}$ | 0.71 % |

Higher levels of the unprojected run are not converged at 400 steps (energies still move by up to $10^{-2}$) and are not
listed. Like the spin probe, the three-spin probe sees mainly the lowest Γ triplet, the E2 level 0.173283661 (it carries
2,900 times the weight of the A2 level). Lowest visible level per projected channel: A2 0.174680855 (0.060 %), B1
0.191011 (0.38 %), E2 0.173283661 (18.2 %), B2 0.226048 (0.058 %), A1 0.227027 (0.54 %; a level 0.186398 has a share
below $10^{-4}$), E1 0.233144 (0.16 %).

Convergence, largest change of the first six levels with share $>10^{-6}$ from 300 to 400 steps: three-spin A2 $1.6\times10^{-5}$
in energy and 0.7 % in share; spin E2 and chirality A2 $\le 9\times10^{-6}$ and 0.2 %.

## 4. Reproduce

```
python bench/probe_run.py three36_G.json --cluster 2,2,-2,4 --nup 18 --momentum G \
    --probes spin:E2,chir:A2,three:A2,three:all,three:A1,three:B1,three:B2,three:E1,three:E2 --steps 400 [--load-psi psi.npy]
python benchmarks/results/2026-12-01_kagome36-threebody-probe/make_table.py three36_G.json
```
One H100; `three36_G.json` in this folder holds every Lanczos coefficient.
