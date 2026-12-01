Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# Application: thermodynamics and magnetisation process of the kagome antiferromagnet on 27 and 36 sites

*Draft of a section for a methods paper. Every number is taken from `notes/2026-11-22_kagome-night-log.md` and, for the
correlations, from `notes/2026-11-22_kagome-correlation-test.md`, for the anisotropy from
`notes/2026-11-22_kagome-xxz-specific-heat.md`; notes for the author that are not part of the text are at the end.*

## Model, clusters and sectors

The spin-1/2 model on the kagome lattice is

$$
H = J_1 \sum_{\langle ij \rangle} \mathbf{S}_i \cdot \mathbf{S}_j + J_2 \sum_{\langle\langle ij \rangle\rangle} \mathbf{S}_i \cdot \mathbf{S}_j ,
$$

with $J_1 = 1$, and for the anisotropic case
$H = \sum_{\langle ij \rangle} \left( S^x_i S^x_j + S^y_i S^y_j + \Delta\, S^z_i S^z_j \right)$.
Two tori are used: 36 sites with period vectors $(2,2)$ and $(-2,4)$ (12 translations $\times$ $C_{6v}$, 144 operations;
Fig. 1) and 27 sites with period vectors $(3,0)$ and $(0,3)$ (9 translations $\times$ $C_{6v}$, 108 operations). The
36-site torus holds patterns with a 9-site ($\sqrt{3}\times\sqrt{3}$) cell and no pattern with a 27-site cell; the
27-site torus holds exactly one 27-site cell.

A block is labelled by the magnetisation $M = S^z_{\rm tot}$, the momentum, the irreducible representation of the
little group and, at $M = 0$, the spin-flip parity. The 36-site problem at one parameter point has 300 blocks for
$M \ge 0$; the largest hold $3.6 \times 10^{8}$ states.

A field enters as $-h M$, so the zero-temperature magnetisation process needs no extra run: with $E_0(M)$ the lowest
level at magnetisation $M$, the stable values of $M$ are the vertices of the lower convex hull of $E_0(M)$, and a
stable $M$ holds for $h$ between the slopes to its two neighbours. On a finite cluster every stable $M$ is a step; a
plateau is a step whose width survives the limit of large size. $m = M/M_{\rm sat}$.

![The 36-site cluster and its momenta](../results/2026-11-22_kagome-plateaus/fig_cluster36.png)

**Fig. 1.** The 36-site cluster and its twelve momenta.

## Agreement with published values

| quantity (36 sites) | this work | published |
|---|---|---|
| ground-state energy, $J_2 = 0$ | $-15.781555119$ | $-15.781555118$ (Läuchli et al., 2011) |
| spin gap, $J_2 = 0$ | $0.1641901$ | $0.164189901$ (Läuchli et al., 2011) |
| $E_0/N$ at $m = 1/9$ | $-0.42538126$ | $-0.4253813$ (Morita, 2024) |
| $E_0/N$ at $m = 1/3$ | $-0.34771148$ | $-0.347711$ (Capponi et al., 2013) |
| $E_0/N$ at $m = 5/9$ | $-0.13725079$ | $-0.137251$ (Capponi et al., 2013) |
| main maximum of $C/N$, $J_2 = 0$ | $0.18915$ at $T = 0.668$ | $0.189$ at $T = 0.67$ (Schnack et al., 2018) |

Before any large run the programs were checked on small clusters against complete spectra: all 4,096 levels of the
12-site $J_1$-$J_2$ model to $6 \times 10^{-14}$, and ${\rm Tr}\, H^p$ ($p = 1 \dots 4$) of every sector of the
18-site cluster to $6 \times 10^{-13}$.

## Thermodynamics of 36 sites

Specific heat, entropy, susceptibility and magnetisation at finite temperature follow from the finite-temperature
Lanczos method applied to every block: 160 Lanczos steps, 8 random vectors at $M = 0$, 4 at $M = 1$, 2 for
$M = 2 \dots 8$ and 8 above; the 55 blocks of at most 2,000 states are diagonalised completely. Four parameter points
were run, $J_2 = 0$, $0.12$ and $\pm 0.3$. Exact sum rules hold at every point: the total weight equals $2^{36}$ to
twelve digits, and $\langle H^2 \rangle / N$ at infinite temperature is $0.375001$ at $J_2 = 0$ (exact $3/8$) and
$0.408750$ at $J_2 = 0.3$ (exact $0.40875$).

Largest difference from the published curves, with the statistical error estimated from two halves of the random
vectors in brackets:

| curve | $0.1 \le T < 0.3$ | $0.3 \le T < 1$ | $1 \le T \le 10$ |
|---|---|---|---|
| $C/N$, Schnack et al. (2018), $N = 36$ | $8.3 \times 10^{-4}$ ($2 \times 10^{-3}$) | $2.0 \times 10^{-4}$ ($4 \times 10^{-4}$) | $9.0 \times 10^{-5}$ ($2 \times 10^{-5}$) |
| $C/N$, Morita (2023), $J_2 = 0$ | $1.1 \times 10^{-3}$ ($2 \times 10^{-3}$) | $2.1 \times 10^{-4}$ ($5 \times 10^{-4}$) | $1.4 \times 10^{-4}$ ($2 \times 10^{-5}$) |
| $S/(N \ln 2)$, Schnack et al. (2018) | $1.5 \times 10^{-3}$ ($8 \times 10^{-4}$) | $2.1 \times 10^{-5}$ ($2 \times 10^{-4}$) | $3.7 \times 10^{-5}$ ($2 \times 10^{-5}$) |
| $\chi/N$, Schnack et al. (2018) | $2.9 \times 10^{-3}$ ($2 \times 10^{-3}$) | $4.5 \times 10^{-4}$ ($9 \times 10^{-4}$) | $1.5 \times 10^{-5}$ ($4 \times 10^{-6}$) |

The two published 36-site curves differ from each other by $1.4$–$1.9 \times 10^{-4}$ for $1 \le T \le 10$, and by up
to $6 \times 10^{-3}$ below $T = 0.1$.

**Low temperature.** Below the lowest gaps a handful of levels carry the whole weight, and the weight that the
method assigns to a level, ${\rm dim} \times |\langle r | \psi \rangle|^2$, fluctuates by $1/\sqrt{R}$ for $R$ random
vectors whatever the size of the block. A Ritz value that every random vector of a block reproduces (agreement within
$10^{-7}$) is a converged level, and its weight can be replaced by its expectation, $1/{\rm dim}$. This uses the
recorded runs and costs nothing. At $J_2 = -0.3$ it brings the entropy for $0.02 \le T < 0.05$ from
$1.6 \times 10^{-2}$ to $1.9 \times 10^{-4}$ of Morita's (2023) curves, and the magnetisation at $T = 0.05$ from
$2.2 \times 10^{-2}$ to $4.6 \times 10^{-4}$. It assumes that such a level is not degenerate inside its block.

At $J_2 = 0.12$, the one value besides zero with a published $C(T)$, the low-temperature maximum is $C/N = 0.2582$ at
$T = 0.0643$, against $0.2522$ at $T = 0.0631$ read from the published figure; the difference in height, 3 % of the
peak, is four times the statistical estimate and is not resolved.

![Comparison with published thermodynamic curves](../results/2026-11-21_kagome36-thermo/compare_fix.png)

**Fig. 2.** Thermodynamics of 36 sites against the curves of Schnack et al. (2018) and Morita (2023).

## Magnetisation steps

Field ranges and widths of the steps at $J_2 = 0$ (in units of $J_1$):

| $m$ | 27 sites | width | 36 sites | width |
|---|---|---|---|---|
| lowest sector | $M = 1/2$: $[0, 0.269]$ | 0.269 | $M = 0$: $[0, 0.164]$ | 0.164 |
| 1/9 | $[0.269, 0.546]$ | 0.277 | $[0.304, 0.498]$ | 0.195 |
| 1/3 | $[0.866, 1.355]$ | 0.489 | $[0.844, 1.344]$ | 0.500 |
| 5/9 | $[2.306, 2.619]$ | 0.313 | $[2.278, 2.616]$ | 0.338 |
| 7/9 | $[2.859, 3]$ | 0.141 | $[2.888, 3]$ | 0.112 |

The magnetisation jumps from $7/9$ to saturation at $h = 3$ on both clusters. The width at $1/3$ does not move with
the size. The width at $1/9$ falls from 0.277 to 0.195 and, on 36 sites, is 1.2 to 1.4 times the widths of the two
neighbouring steps (0.139 and 0.160).

**Against $J_2$.** The width at $1/3$ has a sharp minimum at $J_2 = 0$: 0.776, 0.500 and 0.690 at $J_2 = -0.3$, 0 and
0.3 on 36 sites (0.781, 0.489, 0.724 on 27), where the lowest block of the sector changes from the K point
($J_2 < 0$) to $\Gamma$ ($J_2 \ge 0$). Linear spin-wave theory finds this plateau widest at $J_2 = 0$ (Capelo and
Andrade, 2026); Morita (2023) states its instability near $J_2 = 0$ at finite temperature.

The step at $1/9$ on 36 sites, from direct solutions of the three sectors $M = 1, 2, 3$:

| $J_2$ | $-0.10$ | $-0.05$ | $-0.03$ | $-0.02$ | $-0.01$ | 0 | 0.01 | 0.02 | 0.03 | 0.05 | 0.10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lower edge | 0.257 | 0.263 | 0.295 | 0.300 | 0.304 | 0.304 | 0.305 | 0.307 | 0.316 | 0.341 | 0.390 |
| upper edge | 0.450 | 0.459 | 0.459 | 0.466 | 0.477 | 0.498 | 0.519 | 0.539 | 0.558 | 0.581 | 0.572 |
| width | 0.193 | 0.196 | 0.164 | 0.166 | 0.174 | 0.195 | 0.214 | 0.231 | 0.242 | 0.240 | 0.182 |

The width has a minimum of 0.164 at $J_2 = -0.03$ and a maximum of 0.24 at $J_2 = 0.03$ to $0.05$; the
nearest-neighbour model lies on the slope between them. The step stays 1.3 to 2.2 times wider than its neighbours for
$|J_2| \le 0.12$ and is no wider than they are at $J_2 = \pm 0.3$.

**Against the anisotropy.** On 27 sites at $J_2 = 0$ the width at $1/9$ grows from 0.096 at $\Delta = 0$ over 0.277 at
$\Delta = 1$ to 0.396 at $\Delta = 2$ (fields in units of the in-plane coupling, saturation at $1 + 2\Delta$), with
the same lowest block throughout; the width at $1/3$ grows from 0.045 to 1.460.

![Step widths against J2](../results/2026-11-22_kagome-plateaus/fig_steps.png)

**Fig. 3.** Widths of the magnetisation steps against $J_2$ on 27 and 36 sites.

## The sector $m = 1/9$: low levels with quantum numbers

Lowest levels of the sector $M = 2$ on 36 sites at $J_2 = 0$ ($E_0 = -15.313725186$; "states" counts the momentum star
and the dimension of the representation):

| $E - E_0$ | momentum | representation | states | cumulative |
|---|---|---|---|---|
| 0 | $\Gamma$ | $A_1$ | 1 | 1 |
| 0.011635 | $\Gamma$ | $E_2$ | 2 | 3 |
| 0.023019 | K | $E$ | 4 | 7 |
| 0.025108 | $\Gamma$ | $E_2$ | 2 | 9 |
| 0.030190 | K | $E$ | 4 | 13 |
| 0.034848 | K | $A_1$ | 2 | 15 |
| 0.038599 | star of six | mirror even | 6 | 21 |
| 0.040386 | M | | 3 | 24 |

The fifteen lowest levels are at $\Gamma$ and K, and no gap separates a group of 9 or 18 states from the rest. The
higher plateaus on the same cluster do show a separated group: at $m = 1/3$ three states ($\Gamma\,A$, then K $A$ at
0.0132) below a next level at 0.0451, and at $m = 5/9$ three states below 0.1539, the threefold crystals of Capponi
et al. (2013).

Along $J_2$ the low spectrum of the sector changes on a scale of $0.01$. Lowest level of each kind above the ground
level of the sector, and the number of states within 0.035 of it:

| $J_2$ | ground level | $\Gamma\,E_2$ | K $A$ | K $E$ | other momenta | states below 0.035 |
|---|---|---|---|---|---|---|
| $-0.10$ | $\Gamma\,A$ | 0.245 | 0.017 | 0.167 | 0.165 | 3 |
| $-0.05$ | $\Gamma\,A$ | 0.061 | 0.012 | 0.055 | 0.062 | 3 |
| $-0.03$ | $\Gamma\,A$ | 0.0047 | 0.0005 | 0.011 | 0.018 | 67 |
| $-0.02$ | $\Gamma\,E_2$ | 0 | 0.0047 | 0.0079 | 0.018 | 71 |
| $-0.01$ | $\Gamma\,A$ | 0.0011 | 0.015 | 0.010 | 0.024 | 50 |
| 0 | $\Gamma\,A_1$ | 0.012 | 0.035 | 0.023 | 0.039 | 15 |
| 0.01 | $\Gamma\,A$ | 0.021 | 0.055 | 0.034 | 0.052 | 7 |
| 0.02 | $\Gamma\,A$ | 0.027 | 0.069 | 0.044 | 0.063 | 3 |
| 0.05 | $\Gamma\,A$ | 0.029 | 0.087 | 0.067 | 0.082 | 3 |
| 0.10 | $\Gamma\,A$ | 0.017 | 0.131 | 0.129 | 0.119 | 5 |

For $J_2 \le -0.05$ the levels $\Gamma\,A$ and K $A$ are low; for $J_2 \ge 0.02$ the levels $\Gamma\,A$ and
$\Gamma\,E_2$ are. Between them, at $J_2 \approx -0.02$, 71 states lie within 0.035 of the ground level, against 3 at
$J_2 = -0.05$ and at $0.02$. The step width has its minimum at the same place, and the sector below it ($M = 1$)
shows the same crowding. The nearest-neighbour model sits $0.02$ away, with 15 states below 0.035.

On the same 36-site torus an avoided crossing of the two lowest levels at zero field near $J_2 \approx -0.02 \dots 0$
is known (Changlani et al., 2018; Iqbal et al., 2021; Li, 2021). The present data show the crowding of levels at the
same $J_2$ in the sectors $M = 1$ and $M = 2$.

![Low levels of the 1/9 sector against J2](../results/2026-11-22_kagome-plateaus/fig_ninth_flow.png)

**Fig. 4.** Low levels of the sector $m = 1/9$ against $J_2$ on 27 sites (a) and 36 sites (b, c).

## Correlations in the sector $m = 1/9$

Which patterns the low states of the sector favour is read from equal-time correlations of four sets of local
operators: $S^z_i$ on the sites, $S^z_i S^z_j$ and $\mathbf S_i\cdot\mathbf S_j$ on the nearest-neighbour bonds, and the
chirality $\mathbf S_i\cdot(\mathbf S_j\times\mathbf S_k)$ on the elementary triangles. For one set the connected matrix
of a level,

$$
C_{ab} = \mathrm{Re}\,\langle O_a O_b\rangle - \langle O_a\rangle\langle O_b\rangle ,
$$

is invariant under the space group of the cluster. Its eigenvectors are patterns of weights on the sites (bonds,
triangles) with a momentum and a representation of the little group, and its eigenvalues are the variances of these
patterns. The numbers below are the largest eigenvalue of each kind divided by the mean eigenvalue: 1 for uncorrelated
operators, and proportional to the number of operators in a state with long-range order in that pattern. Besides
$\Gamma$ and K the 27-site torus has six momenta $(n_1 \mathbf b_1 + n_2 \mathbf b_2)/3$, denoted Q, which a pattern with
a 27-site ($3 \times 3$) cell needs; e and o stand for even and odd under the mirror that leaves such a momentum
unchanged.

On 27 sites the vectors are kept in the full $S_z$ basis ($1.7 \times 10^{7}$ states) and every operator is applied
directly. On 36 sites the sector is reduced by translations only ($6.1 \times 10^{8}$ states; 0.40 s per Lanczos step
on one H100). The two sets that are diagonal in the $S_z$ basis then follow at every momentum from the weights of the
representatives; bond energies and chiralities change the state, and only their sums over all translations act inside
the sector, which gives their correlations at zero momentum, the sum of the chiralities being the commutator of two
sums of bond operators. The operators were checked against explicit spin matrices on 12 sites ($10^{-12}$) and the
36-site procedure against the full basis on 27 sites ($2 \times 10^{-9}$); all vectors have residuals
$|H\psi - E\psi| \le 1.3 \times 10^{-8}$.

Bond energies $\mathbf S_i\cdot\mathbf S_j$ on 27 sites, $J_2 = 0$ unless stated ("lowest level" is the fourfold level
$\Gamma\,E_2$ + K $A_1$ of the next section for $m \le 1/3$ and a $\Gamma\,A_1$ state at $m = 5/9$):

| state | $\Gamma\,E_1$ | $\Gamma\,E_2$ | K $A_1$ | K $A_2$ | K $E$ | Q e | Q o |
|---|---|---|---|---|---|---|---|
| $m = 1/9$, $\Gamma\,A_1$ state, $J_2 = -0.02$ | 1.34 | 0.79 | 1.00 | 1.33 | 1.47 | 1.24 | 2.87 |
| $m = 1/9$, $\Gamma\,A_1$ state | 1.37 | 0.88 | 0.88 | 1.37 | 1.43 | 1.20 | 2.92 |
| $m = 1/9$, $\Gamma\,A_1$ state, $J_2 = 0.02$ | 1.33 | 0.99 | 0.79 | 1.34 | 1.46 | 1.24 | 2.91 |
| $m = 1/9$, lowest level | 2.01 | 0.92 | 0.92 | 2.01 | 1.23 | 1.41 | 2.34 |
| $m = 1/27$, lowest level | 2.07 | 0.73 | 0.73 | 2.07 | 1.37 | 1.56 | 2.47 |
| $m = 5/27$, lowest level | 1.45 | 1.49 | 1.49 | 1.45 | 1.01 | 1.62 | 1.85 |
| $m = 1/3$, lowest level | 1.18 | 2.91 | 2.91 | 1.18 | 0.84 | 1.10 | 1.63 |
| $m = 5/9$, lowest level | 0.54 | 4.18 | 4.18 | 0.54 | 1.20 | 1.56 | 1.02 |

In the fully symmetric state of the sector $m = 1/9$ the largest ratio, 2.84 to 2.92, belongs to Q o for
$-0.02 \le J_2 \le 0.05$; no pattern with a 9-site or a 3-site cell exceeds 1.7 there (1.5 for $|J_2| \le 0.02$). The plateaus $1/3$ and $5/9$ have
their largest ratio in the pattern of resonating hexagons with a 9-site cell (K $A_1$; Fig. 5c). The magnetisation
behaves differently from the bonds: in the same state the largest ratios of $S^z$ are 2.0 to 2.8 at K $A_1$
($J_2 < 0$) or $\Gamma\,E_2$ ($J_2 > 0$), and 1.6 at Q o.

A crystal with a given cell and point symmetry is a subgroup of the space group, and the representations in its
ground-state manifold are those with a vector invariant under the subgroup. On the 27-site torus the subgroups
"27-site cell with a threefold axis through a hexagon", "the same with a sixfold axis" and "threefold axis and the three
mirrors through sites of the hexagon" give the representation lists of Tables II and V of Raikos et al. (2026) for
their two crystals; all three contain Q o. The 27-site crystals with the other set of mirrors or with the full point
group, and every crystal with a 9-site cell, do not.

On 36 sites, which holds no 27-site cell, the ground state of the sector $m = 1/9$ has no pattern above 2.4, while the
$\sqrt3 \times \sqrt3$ pattern of the $1/3$ plateau reaches 5 to 7 and has doubled from 27 sites (2.5 and 3.3):

| $m$ (36 sites) | $S^z$ on sites | $S^z S^z$ on bonds | $\mathbf S\cdot\mathbf S$ on bonds, zero momentum | chirality, zero momentum |
|---|---|---|---|---|
| $1/9$ | 2.38 ($\Gamma\,E_2$) | 1.85 (M $A_2$) | 2.19 ($\Gamma\,E_1$) | 0.87 uniform, 0.91 staggered |
| $1/3$ | 5.07 (K $A_1$) | 6.98 (K $A_1$) | 0.80 ($\Gamma\,B_2$) | 0.51 uniform, 0.66 staggered |

The chirality is not enhanced at either size. With $X$ the sum of the chiralities of the $N_t$ triangles,
$\langle X^2 \rangle / N_t = 0.183$ on 27 sites and $0.151$ on 36 sites in the symmetric state of the $1/9$ sector,
which bounds a uniform chirality by $|\chi| \le 0.101$ and $0.079$ per triangle; the value 0.042 of the chiral $Z_3$
state of He, Yu and Li (2024) lies below both bounds.

![Leading bond patterns on 27 sites](../results/2026-11-22_kagome-correlations/fig_corr_patterns27.png)

**Fig. 5.** Leading bond patterns on 27 sites at $J_2 = 0$ (colours: the two signs; width: amplitude; dashed hexagon:
one period). a, b: two members of the leading eigenspace (Q o) of the fully symmetric state at $m = 1/9$, invariant
under the sixfold rotation (a) and under the threefold rotation and three mirrors (b). c: the leading pattern at
$m = 1/3$.

![Largest variance by kind on 27 sites](../results/2026-11-22_kagome-correlations/fig_corr_modes27.png)

**Fig. 6.** 27 sites, $J_2 = 0$: largest eigenvalue of each kind divided by the mean eigenvalue for $S^z$ on sites (a),
$\mathbf S_i\cdot\mathbf S_j$ on bonds (b) and the chirality (c).

![Largest variance by kind on 36 sites](../results/2026-11-22_kagome-correlations/fig_corr_modes36.png)

**Fig. 7.** 36 sites, $J_2 = 0$: the same for $S^z$ on sites (a), $S^z S^z$ on bonds (b), and at zero momentum
$\mathbf S_i\cdot\mathbf S_j$ on bonds (c) and the chirality (d).

## A symmetry of the 27-site cluster

The graph of nearest-neighbour bonds of the 27-site torus has 216 automorphisms, twice the 108 operations of its
space group; it is the line graph of the 18-vertex honeycomb torus (the Pappus graph). With second-neighbour bonds
108 remain. The 36-site torus has 144 with or without $J_2$. The extra operations make the levels $\Gamma\,E_2$ and
K $A_1$ degenerate throughout the spectrum of the 27-site nearest-neighbour model and give its $1/9$ sector a fourfold
ground level, which Morita (2024) reports without an explanation. Any $J_2$ removes the degeneracy: the lowest block
of the 27-site $1/9$ sector changes six times between $J_2 = -0.08$ and $0.10$, and the maximum of its step width
sits exactly at $J_2 = 0$ (0.277, against 0.262 and 0.271 at $J_2 = \mp 0.02$), where the 36-site cluster has none.
Conclusions about the $1/9$ plateau drawn from the 27-site nearest-neighbour cluster carry this property of the
cluster.

## Anisotropy: the low-temperature maximum of the specific heat

For the XXZ model

$$
H = \sum_{\langle ij \rangle} \left[ S^z_i S^z_j + \alpha \left( S^x_i S^x_j + S^y_i S^y_j \right) \right]
$$

(temperatures in units of the $S^z S^z$ coupling) the specific heat of 18- and 24-site clusters has, besides the main
maximum, a second one at a low temperature $T^*$ that moves in proportion to $\alpha$ (Popp, Ramirez and Syzranov,
2025; Popp et al., 2026). The same calculation on seven tori of 12 to 36 sites, with the thermodynamics procedure of
the section above (complete spectra on 12 and 18 sites; 160 Lanczos steps on one H100 otherwise), reproduces the
published positions on 18 and 24 sites ($T^* = 0.099$ and $0.084$ at $\alpha = 1$) and separates the tori into two
families by their shortest period, the length of the shortest lattice translation that maps the torus onto itself.
Height and temperature of the largest maximum of $C/N$ below the main one, and how far $C/N$ drops after it:

| sites | periods | shortest period | $\alpha = 0.4$ | $\alpha = 1$ |
|---|---|---|---|---|
| 12 | $(2,0),(0,2)$ | 2 | 0.225 at 0.053, drop 0.102 | 0.229 at 0.101, drop 0.109 |
| 18 | $(2,0),(0,3)$ | 2 | 0.174 at 0.052, drop 0.047 | 0.172 at 0.099, drop 0.046 |
| 24 | $(2,2),(-2,2)$ | 2 | 0.177 at 0.044, drop 0.049 | 0.174 at 0.084, drop 0.047 |
| 30 | $(2,0),(0,5)$ | 2 | 0.162 at 0.044, drop 0.034 | 0.159 at 0.084, drop 0.031 |
| 24 | $(2,1),(-2,3)$ | 2.65 | 0.123 at 0.042, drop 0.006 | 0.120 at 0.075, drop 0.007 |
| 30 | $(1,3),(-3,1)$ | 2.65 | 0.103 at 0.037, drop 0.000 | 0.104 at 0.072, drop 0.000 |
| 36 | $(2,2),(-2,4)$ | 3.46 | 0.097 at 0.028, drop 0.002 | 0.097 at 0.057, drop 0.001 |

Every torus with a period of two lattice constants has the separate maximum; no torus without one has it, at any
anisotropy computed ($0.25 \le \alpha \le 1$; Fig. 8): $C/N$ rises to a plateau of 0.10 to 0.12 and continues to the
main maximum. Tori of the same size fall on both sides (24 and 30 sites). The statistical error of $C/N$, from the two
halves of the random vectors, is at most 0.004, and the curves of 36 sites do not change by more than $10^{-4}$ for
$T \ge 0.02$ when only the first 80 Lanczos steps are used. The entropy per site at $T = 0.2$ and $0.3$ is the same on
all seven tori within 0.007 and 0.003 (0.310 to 0.316 and 0.363 to 0.365 at $\alpha = 1$); at $T = 0.05$ the tori without the
short period hold 0.157 to 0.177 and the others 0.061 to 0.116.

![Specific heat of the XXZ model on seven tori](../results/2026-11-22_kagome-xxz/fig_xxz.png)

**Fig. 8.** $C/N$ of the XXZ model. a–c: tori with a period of two lattice constants (18, 24, 30 sites); d–f: tori
without one (24, 30, 36 sites); colours: $\alpha$. g, h: the six tori at $\alpha = 1$ and $0.4$. i: entropy per site at
$\alpha = 1$.

## First order in the anisotropy: the lowest energy of half of the momentum sectors is raised

At $\alpha = 0$ the XXZ model of the previous section is the Ising antiferromagnet. Its ground states are the
configurations in which no triangle has three equal spins, all at the energy $-N/6$; their number grows as
$e^{0.502N}$. To first order in $\alpha$ the levels are $-N/6 + \alpha\,\epsilon$ with $\epsilon$ an eigenvalue of

$$
\mathcal T = \frac12\,P\sum_{\langle ij\rangle}\left(S^+_iS^-_j + S^-_iS^+_j\right)P ,
$$

$P$ the projector on these configurations: $\mathcal T$ exchanges an up and a down spin on a bond when the result is
again such a configuration. It has no parameter, conserves $S_z$ and commutes with the translations, and in the limit
$\alpha\to0$ at fixed $\tau = T/\alpha$ the specific heat of the model is that of $\mathcal T$, $C_1(\tau)$.
$\mathcal T$ was diagonalised in every block of $S_z$ and momentum on six of the tori of the table above (complete
spectra up to 24 sites, lowest levels of every block on 30 sites).

On a torus with a period two lattice constants long, the translation $t$ by one lattice constant along that period
has $t^2 = 1$, so every momentum sector has the phase $+1$ or $-1$ under $t$, and the two phases divide the momentum
sectors into two halves with equal numbers of states (blocks of 7,950 to 8,084 states on 24 sites). **In the half
that does not hold the ground state, the lowest energy of the sector is raised** to $0.30\alpha$ to $0.38\alpha$
above the ground state, with the one exception listed below the table; every other level of such a sector lies
higher still. Lowest level of $S_z = 0$ in every momentum sector,
above the ground state, in units of $\alpha$:

| sites | periods | half with the ground state | other half |
|---|---|---|---|
| 12 | $(2,0),(0,2)$ | 0, 0.3836 | 0.3836, 0.3836 |
| 18 | $(2,0),(0,3)$ | 0, 0.0986, 0.0986 | 0.0646 ($k = 0$), 0.3515, 0.3515 |
| 24 | $(2,2),(-2,2)$ | 0, 0.0598, 0.1600, 0.1600 | 0.3638, 0.3638, 0.3638, 0.3638 |
| 30 | $(2,0),(0,5)$ | 0, 0, 0.0097, 0.0724, 0.0724 | 0.0735 ($k = 0$), 0.3037, 0.3037, 0.3037, 0.3037 |
| 24 | $(2,1),(-2,3)$ | 0; 0.1136, 0.1136, 0.1177, 0.1184 (four times) | no such translation |
| 30 | $(1,3),(-3,1)$ | all ten within 0.0182 | no such translation |

- 24 sites: all four sectors of the other half, exactly half of the eight momentum sectors.
- 18 and 30 sites: all sectors of the other half except $k = 0$, which keeps one level low (0.0646 and 0.0735); its
  next level is at 0.3333 and 0.3037.
- 12 sites: this torus has three such translations, and the three sectors other than $k = 0$ are each odd under two
  of them; all three are raised.
- The phase of the raised half is $-1$ on 12 and 24 sites and $+1$ on 18 and 30 sites, where the ground state itself
  has the phase $-1$.
- Tori without a two-cell period: no sector is raised to this scale.

The exact levels of the full model go to these values: on the 24-site torus $(2,2),(-2,2)$ the lowest levels of the
four sectors of the other half are $0.3355\alpha$, $0.3620\alpha$, $0.3841\alpha$, $0.3821\alpha$, $0.3736\alpha$ at
$\alpha = 0.4, 0.25, 0.1, 0.05, 0.02$, against $0.3638\alpha$ at first order; the ground-state energy
$(E_0 + N/6)/\alpha$ is $-5.5415$ at $\alpha = 0.02$ against $-5.4675$.

The states of these sectors, half of those of $S_z = 0$, therefore enter only at $0.30\alpha$ to $0.38\alpha$, and
$C_1$ has a maximum where the temperature reaches a fraction of that energy (Fig. 9); without a raised half it has a
plateau:

| torus | maximum of $C_1/N$ for $\tau\ge0.06$ | full model at the same $T/\alpha$: $\alpha = 0.1$ | $0.25$ | $0.4$ |
|---|---|---|---|---|
| 12 | 0.1925 at $\tau = 0.213$ | 0.1969 | 0.1841 | 0.1652 |
| 18 | 0.1735 at 0.170 | 0.1753 | 0.1696 | 0.1609 |
| 24, $(2,2),(-2,2)$ | 0.1781 at 0.137 | 0.1742 | 0.1768 | 0.1684 |
| 24, $(2,1),(-2,3)$ | 0.1250 at 0.323, flat from 0.1 to 0.4 | | 0.1204 | 0.1190 |

At $\alpha = 0.1$ the full model (FTLM) and $C_1$ differ by at most 0.016, 0.005 and 0.003 on 12, 18 and 24 sites for
$0.02 \le T \le 0.12$. The torus $(2,1),(-2,3)$ has a maximum of its own, 0.148 at $\tau = 0.033$, from the smaller
gap between its ground state and the other seven sectors; for $\alpha \le 0.6$ it lies below $T = 0.02$, the lowest
temperature at which the FTLM curves were checked. Why $\mathcal T$ raises one half on a tube of circumference two
was not found; the raised energy is smallest on the longest tube ($0.3037\alpha$ at five cells).

![First-order specific heat against the full model](../results/2026-11-23_kagome-ising-first-order/fig_first_order.png)

**Fig. 9.** $C/N$ against $T/\alpha$: $C_1$ of the first-order Hamiltonian (black) and the full model at
$\alpha = 0.1, 0.25, 0.4$ (colours; the rise at large $T/\alpha$ is the main maximum, outside the Ising ground
states). a: 12 sites; b: 18; c: 24, $(2,2),(-2,2)$; d: 24, $(2,1),(-2,3)$.

![Lowest first-order level of every momentum sector](../results/2026-11-23_kagome-ising-first-order/fig_first_order_levels.png)

**Fig. 10.** Lowest level of $S_z = 0$ in every momentum sector above the ground state, first order. Filled: phase
$+1$ under the translation by one lattice constant along the two-cell period; open: phase $-1$; the last two tori
have no such translation.

**Reproducing it.** Inputs: the period vectors of the torus, nothing else ($\mathcal T$ has no parameter); for the
comparison the FTLM files of the previous section, which hold the Lanczos coefficients of every block and random
vector (`results/2026-11-22_kagome-xxz/`). Scripts in `bench/`, outputs in
`results/2026-11-23_kagome-ising-first-order/`; no GPU (times on a Mac mini).

```
python bench/ising_eff.py eff_small.json --full 9000 12:2,0,0,2 18:2,0,0,3 24n:2,2,-2,2 24w:2,1,-2,3      # complete spectra, 14 min
python bench/ising_eff.py eff_30.json --full 3000 --szmax 1 30n:2,0,0,5 30w:1,3,-3,1                      # lowest levels, 76 s
python bench/xxz_lowk.py lowk_24n.json --cluster 2,2,-2,2 --alphas 0.02,0.05,0.1,0.25,0.4                  # exact levels of the full model, 23 s
python bench/xxz_lowk.py lowk_24w.json --cluster 2,1,-2,3 --alphas 0.02,0.1,0.25,0.4
python bench/xxz_lowk.py lowk_18.json  --cluster 2,0,0,3  --alphas 0.02,0.1,0.4,1
python bench/ising_compare.py compare.json --fig fig_first_order.png --eff eff_small.json --lowk lowk_24n.json,lowk_24w.json,lowk_18.json \
       --panels 12,18,24n,24w 12:0.1:k12_a0.1.jsonl 12:0.25:k12_a0.25.jsonl 12:0.4:k12_a0.4.jsonl 18:0.1:k18a_a0.1.jsonl 18:0.25:k18a_a0.25.jsonl \
       18:0.4:k18a_a0.4.jsonl 24n:0.1:k24n160_a0.1.jsonl 24n:0.25:k24n160_a0.25.jsonl 24n:0.4:k24n160_a0.4.jsonl 24w:0.25:k24w_a0.25.jsonl 24w:0.4:k24w_a0.4.jsonl
python bench/fig_ising_levels.py fig_first_order_levels.png eff_small.json,eff_30.json 12@1,0 18@1,0 24n@3,1 30n@1,0 24w 30w
python bench/ising_bench.py benchmarks.json --eff eff_small.json,eff_30.json --lowk lowk_24n.json,lowk_24w.json,lowk_18.json --compare compare.json 12=1,0 18=1,0 24n=3,1 30n=1,0
python test_ising_eff.py           # momentum blocks against the full matrix; 12 sites at alpha = 0.002 against the exact spectrum
python test_ising_benchmarks.py    # recomputes the 12-, 18- and 24-site rows below (7 s) and checks the statements above
```

| torus | Ising ground states | $\epsilon_0$ | lowest level of every momentum sector, $S_z = 0$, above $\epsilon_0$ |
|---|---|---|---|
| 12 | 450 | −2.886001 | 0, 0.383610 (3) |
| 18 | 8,882 | −4.093211 | 0, 0.064564, 0.098585 (2), 0.351479 (2) |
| 24, $(2,2),(-2,2)$ | 181,122 | −5.467482 | 0, 0.059810, 0.160034 (2), 0.363763 (4) |
| 24, $(2,1),(-2,3)$ | 174,786 | −5.178862 | 0, 0.113610 (2), 0.117741, 0.118380 (4) |
| 30, $(2,0),(0,5)$ | 3,723,506 | −6.770402 | 0 (2), 0.009695, 0.072410 (2), 0.073486, 0.303706 (4) |
| 30, $(1,3),(-3,1)$ | 3,524,786 | −6.336476 | 0 (2), 0.002809, 0.007567 (2), 0.013400 (2), 0.016169, 0.018238 (2) |

(in brackets: number of sectors with that level). The three lowest levels of every sector, its phase and its number
of states are in `benchmarks.json`.

## Spectral weight of local probes above the ground state of 36 sites

For an operator $O$ and the ground state $|0\rangle$ (energy $E_0$) the spectral function, its total weight and the
share of a level $n$ are

$$
A_O(\omega) = \sum_n |\langle n|O|0\rangle|^2\,\delta\big(\omega - (E_n - E_0)\big),\qquad
W = \langle 0|O^\dagger O|0\rangle,\qquad \text{share}_n = \frac{|\langle n|O|0\rangle|^2}{W} .
$$

Two probes on the 36-site cluster of Fig. 1 ($J_2 = 0$): the site spin $O = \sum_i c_i S^z_i$, whose $A_O$ is the
dynamical structure factor of the pattern $c$, and the vector chirality of the triangles,
$O = \sum_t c_t\,(\mathbf S_i\times\mathbf S_j + \mathbf S_j\times\mathbf S_k + \mathbf S_k\times\mathbf S_i)^z$ with
$(i,j,k)$ anticlockwise around the triangle $t$. Both take the singlet ground state to triplets. The coefficients are
a pattern of one kind (a momentum and an irreducible representation of the point group at that momentum) with
$\sum c^2 = 1$; an operator of a kind reaches the levels of that kind only. Kinds at the momenta $\Gamma$ and
M $= (\pi, 0)$: site spin $\Gamma$ E2, M A1, M B1, M B2; vector chirality $\Gamma$ A2, $\Gamma$ B1, M A2, M B2.

The engine has two-spin couplings and fields. A field $D = \sum_i d_i S^z_i$ is applied as $(H + D)x - Hx$, and since
$[\mathbf S_i\cdot\mathbf S_j, S^z_i] = i(\mathbf S_i\times\mathbf S_j)^z$, a sum of bond chiralities is a commutator:
with $d = (1, 0, -1)$ on the three sublattices and $H_c = \sum_b \frac{w_b}{d_i - d_j}\mathbf S_i\cdot\mathbf S_j$ over
the directed bonds $b = (i\to j)$, $\sum_b w_b(\mathbf S_i\times\mathbf S_j)^z = -i[H_c, D]$. The operators break the
point group and the spin flip, so the sector is $S_z = 0$ with the translations that leave the pattern unchanged: all
twelve at $\Gamma$ (756,273,594 states), six at M (1,512,530,968 states), each on one H100. The ground state is found
in that sector (residual $|H\psi - E\psi| = 1.2\times10^{-8}$), then 400 Lanczos steps start from
$O|0\rangle/\sqrt W$; the eigenvalues of the tridiagonal matrix are the levels, the squared first components of its
eigenvectors their shares.

Two numbers describe where the weight of a probe begins, and they can differ:

- the **lowest level with weight**: the lowest level whose share exceeds $10^{-10}$ (levels of other symmetry enter by
  rounding with shares near $10^{-20}$);
- the **first level above 1 %**: the lowest level that holds at least 1 % of $W$ and is converged (same energy within
  $10^{-4}$ and same share within 2 % at 300 and at 400 steps).

| probe | kind | $W$ | lowest level with weight | its share | first level above 1 % | its share |
|---|---|---|---|---|---|---|
| site spin | M B2 | 0.4381 | 0.164190 | 6.21 % | the same | |
| site spin | $\Gamma$ E2 | 0.5000 | 0.173284 | 27.51 % | the same | |
| site spin | M A1 | 0.1885 | 0.183374 | 0.149 % | none converged (spectrum peaks at 0.370) | |
| site spin | M B1 | 0.0994 | 0.189605 | 0.0033 % | none converged (spectrum peaks at 0.41) | |
| vector chirality | M B2 | 0.7702 | 0.164190 | 0.0016 % | 0.208408 | 3.83 % |
| vector chirality | $\Gamma$ A2 | 0.9040 | 0.174681 | 0.266 % | 0.281877 | 14.82 % |
| vector chirality | $\Gamma$ B1 | 0.6180 | 0.191011 | 9.40 % | the same | |
| vector chirality | M A2 | 0.6372 | 0.197145 | 3.83 % | the same | |

Energies above $E_0 = -15.781555119$; "spectrum peaks at": first maximum of $A_O/W$ with a Gaussian of width 0.012 on
every level (Fig. 11), for the two probes that have no converged level above 1 % within 400 steps.

The lowest triplet of the cluster, 0.164190 at M in the representation B2 (0.164189902 here, 0.164189901 in Läuchli,
Sudan and Sørensen, 2011), is the lowest level with weight of both probes of that kind, with very different shares:

| level of kind M B2 | site spin | vector chirality |
|---|---|---|
| 0.164190 | 6.21 % | 0.0016 % |
| 0.180776 | 8.91 % | 0.55 % |
| 0.192695 | 1.27 % | 0.068 % |
| 0.208408 | 0.33 % | 3.83 % |
| 0.21898 | 8.89 % | 3.16 % |

For the site spin the lowest level with weight is also the first level above 1 %. For the vector chirality the first
level above 1 % lies 0.044 higher than the lowest level with weight. The uniform vector chirality ($\Gamma$ A2) has
0.27 % of its weight in its lowest level, 0.174681, and then three levels, 0.281877, 0.320278 and 0.350594, with
14.8 %, 14.4 % and 13.8 %. Only levels of the kind of the probe can carry its weight, which fixes two labels that the
level runs (rotations only at $\Gamma$) had left open: the triplet at 0.17468 is A2 and the one at 0.19101 is B1.
Above about 0.25 the single levels of a 400-step run are converged only where stated; the share below 0.5 changes by
at most 1.5 % of $W$ between 300 and 400 steps.

![Spectral functions of the two probes](../results/2026-11-23_kagome36-probes/fig_probes.png)

**Fig. 11.** $A_O(\omega)/W$ on 36 sites with a Gaussian of width 0.012 on every level. a: site spin; b: triangle
vector chirality; colours: kind.

**Reproducing it.** Inputs: periods $(2,2),(-2,4)$, $J = 1$, $N_\uparrow = 18$, momentum, kind, 400 steps; the
patterns are fixed by the kind up to a sign and are stored with the results, the sites, bonds, oriented triangles and
translations in `geometry.json`. Driver `bench/probe_run.py` (commit 484a3b9) on the engine files of commit 407f75b;
job script `bench/jobs/probe.sbatch`; outputs in `results/2026-11-23_kagome36-probes/`.

```
python bench/probe_run.py gs_G.json --nup 18 --momentum G --save-psi psi_G.npy --load-psi psi_G.npy
python bench/probe_run.py gs_M.json --nup 18 --momentum M --save-psi psi_M.npy --load-psi psi_M.npy
python bench/probe_run.py probes_G.json      --nup 18 --momentum G --load-psi psi_G.npy --probes spin:E2,chir:A2,chir:B1 --steps 400
python bench/probe_run.py probes_M_B2.json   --nup 18 --momentum M --load-psi psi_M.npy --probes spin:B2,chir:B2 --steps 400
python bench/probe_run.py probes_M_A1B1.json --nup 18 --momentum M --load-psi psi_M.npy --probes spin:A1,spin:B1 --steps 400
python bench/probe_run.py probes_M_A2.json   --nup 18 --momentum M --load-psi psi_M.npy --probes chir:A2 --steps 400
python bench/probe_post.py summary.json --bench benchmarks.json probes_M_B2.json probes_G.json probes_M_A1B1.json probes_M_A2.json
python bench/fig_probe.py fig_probes.png --sigma 0.012 --xmax 0.6 probes_G.json probes_M_B2.json probes_M_A1B1.json probes_M_A2.json
python test_probe.py               # 12 sites: every probe against explicit operators in the full basis (CPU or GPU)
python test_probe_benchmarks.py    # the numbers below from the stored Lanczos coefficients (no engine, seconds)
```

Kept: for every probe all 400 Lanczos coefficients, the pattern, $W$, $E_0$ and the residual (`probes_*.json`); the
numbers of the table with the first 60 coefficients (`benchmarks.json`); the job outputs (`logs/`). The two
ground-state vectors (6 and 12 GB) are on cluster scratch only. Time on one H100: ground state 5.5 min at $\Gamma$ and
15.1 min at M; 400 steps 3.1 min at $\Gamma$ and 6.5 min at M (0.98 s per product, computed on the fly).

| kind, probe | $W$ | lowest level with weight | share | $\alpha_1 - E_0$ | $\beta_1$ |
|---|---|---|---|---|---|
| M B2, site spin | 0.438068949 | 0.164189902 | $6.206982\times10^{-2}$ | 1.000702131 | 0.889368118 |
| M B2, vector chirality | 0.770179199 | 0.164189902 | $1.579163\times10^{-5}$ | 0.909049558 | 0.907758476 |
| $\Gamma$ E2, site spin | 0.500001588 | 0.173283661 | $2.750853\times10^{-1}$ | 0.876750277 | 0.869509107 |
| $\Gamma$ A2, vector chirality | 0.904016951 | 0.174680855 | $2.661872\times10^{-3}$ | 0.818504278 | 0.843029919 |
| $\Gamma$ B1, vector chirality | 0.617978732 | 0.191011249 | $9.402060\times10^{-2}$ | 1.170613293 | 0.975758972 |
| M A1, site spin | 0.188464159 | 0.183373694 | $1.488432\times10^{-3}$ | 1.550698138 | 0.878724656 |
| M B1, site spin | 0.099371358 | 0.189605023 | $3.298301\times10^{-5}$ | 1.470499287 | 0.776075216 |
| M A2, vector chirality | 0.637213709 | 0.197144738 | $3.834006\times10^{-2}$ | 1.090092449 | 0.970947154 |

($\alpha_n$, $\beta_n$: Lanczos coefficients of the run started from $O|0\rangle/\sqrt W$; $\alpha_1 - E_0$ is the mean
energy of the probe state.)

**A benchmark for probes that cross symmetry blocks.** The ground state lies in the block ($\Gamma$, A1, even under
the spin flip) and $O|0\rangle$ of the vector chirality of kind M A2 in the block (M, A2, odd under the spin flip).
Here both were held in one sector of low symmetry, 1.5 billion states. A code that maps a vector of the first block
into the second can be tested against this run: $W = 0.637213709$; the coefficients $\alpha_n$, $\beta_n$ of
`benchmarks.json`, which are moments of $H$ in the state $O|0\rangle$ and do not depend on the basis
($\alpha_1 - E_0 = 1.090092449$, $\beta_1 = 0.970947154$); the lowest level 0.197144738 with share
$3.834006\times10^{-2}$, then 0.208905736 (2.79 %) and 0.232995929 (2.31 %). The pattern is $\pm1/\sqrt{24}$ on the 24
triangles, signs in the order of `geometry.json`.

## Cost

| calculation | GPU time (one H100) |
|---|---|
| thermodynamics of 36 sites, $J_2 = 0$ (300 blocks, all $M$) | 0.98 h |
| the same with $J_2 \ne 0$ | 2.8–3.1 h per point |
| a whole sector ($M = 2$, $J_2 = 0.05$) of 36 sites, four levels per block, first version | 0.98 h |
| the same with partly stored matrix elements and the error-bound stopping rule | 0.37 h (2.7 times less), levels equal to $2.2 \times 10^{-12}$ |
| all thermodynamics (four points) | 9.7 h |
| all spectra and step widths of 36 sites (eleven values of $J_2$) | 19.3 h |
| correlations on 36 sites, four sectors of $1.0$ to $7.2 \times 10^{8}$ states (translations only) | 0.30 h |
| thermodynamics of 36 sites at one anisotropy $\alpha \ne 1$ | 0.89 h |
| thermodynamics of a 30-site torus at one anisotropy | 0.04 h |
| spectral weight of eight probes on 36 sites (two ground states, $7.6\times10^8$ and $1.5\times10^9$ states; 400 Lanczos steps per probe) | 1.08 h |

The correlations on 27 sites (25 levels in the full $S_z$ basis) took 50.5 core-hours on CPU nodes.
The first-order calculation used no GPU: 16 minutes on a Mac mini for all six tori.

With $J_2$ three quarters of the thermodynamics time goes to the 46 blocks whose matrix elements do not fit on an
80 GB card; storing the rows that fit and computing the others on the fly is what the fifth line uses.

---

## Notes for the author (not part of the main text)

1. **This is a draft; its statements need your review.** The main text only gives the computed numbers and which levels are low; it does not give physical interpretations such as "tripled unit cell / orientational symmetry breaking". In the overnight log all such interpretations are marked "assistant's understanding, for the author to judge"; whether to put them in the paper is your decision.
2. **There is one gap: these calculations were run with driver scripts, not with `.edc` language programs.** Thermodynamics uses `bench/thermo_run.py` and levels use `bench/levels_run.py`; they call the engine directly. If this section is to show "a few lines of the language can do this", the language itself first needs to support "thermodynamics over all sectors" and "a scan of several levels per block", or else it should be written honestly as "scripts on top of the engine".
3. **The citations are not yet complete.** The journal information for Läuchli et al. (2011), Changlani et al. (2018), Iqbal et al. (2021), Li (2021), Capelo & Andrade (2026) is partly in the literature notes (`notes/2026-11-21_lit-kagome-physics.md`); before writing up, each item needs to be checked against the original. Most of these papers were read by subagents; the main session did not read them in full.
4. **Rows three and four of the cost table** come from a cross-check on the same sector (3,522 s vs 1,319 s), not an average over all runs. In the log the number 3,522 s appears twice (the total thermodynamics time at $J_2=0$, and the old-path time for this sector); before writing up it is worth going back to the raw records once to check whether this is a coincidence.
5. **Figures 2, 3, 4 are existing figures from the kagome session**; their style is that of working figures, not journal figures; to use them they need to be redrawn in your figure style.
6. **Content not included**: the 27-site level table and structure factors, low-temperature details other than $J_2 = 0.12$, experience with the queue. Can be added if needed.
7. **The correlation section (added on the night of 2026-11-22, kagome session) likewise only gives numbers.** "On 27 sites, for the fully symmetric 1/9 state, the strongest bond correlations are of the class with the 27-site unit cell, mirror-odd, which is exactly the class shared by the pinwheel crystal and the two Raikos crystals" is a computed result; "so the 1/9 plateau is a pinwheel crystal" is not, and the main text does not say so. The limitations are in section 6 of `notes/2026-11-22_kagome-correlation-test.md`: there is only one unit cell; the same class in adjacent sectors also reaches 1.9–2.5; among the other low levels at 1/9, another class of pattern is equally strong; 36 sites cannot accommodate this unit cell. Whether to write this result into the paper as a physics statement is your decision.
8. **This section was also run with driver scripts** (`bench/corr_full.py`, `bench/corr_sym.py`), not `.edc` programs. The 36-site part used two things from the engine: translation-only sectors (6.1 hundred million states, 0.40 s per step on one H100) and `operator()`. The engine has no three-spin terms and cannot apply momentum-changing operators, so the bond energies and chirality only have their zero-momentum parts, and the chirality was assembled from the commutator of two bond sums. For the language to support "correlations of arbitrary local operators", what is missing is multi-spin terms and cross-sector operators.
9. **The three literature items in this section need checking against the originals before writing up**: Table II and Table V of Raikos et al. (read in full by a subagent; I checked the tables and the text of the relevant paragraphs); the pinwheel crystal of Cheng & Li (partly); the 0.042 of He, Yu, Li is a value I read off their Fig. 2(c), not a number from a table.
10. **Figures 5–7 are working figures**; all three are included; when writing up probably only Figure 5 and one of Figures 6, 7 will remain.
11. **The anisotropy section (rung 1, added 2026-11-22/23) also only gives numbers.** What was computed is "the low-temperature peak appears only on tori with a period of two unit cells"; "so the hidden energy scale is not a property of the lattice" is not, and the main text does not say so. The fact that the low-temperature onset still moves with $\alpha$ is in section 4 of the notes. Why a short period produces this peak has not been studied. I did not identify which torus cluster (b) in the supplementary material of Popp et al. is. Whether the literature has already pointed out this shape dependence at the Heisenberg point was not checked tonight.
12. **Figure 8 is a nine-panel working figure**; when writing up probably only panels g and h plus one table are needed. The two newly added sections are placed at the end, before the cost table; the section order and figure numbers are provisional.
13. **The spectral-weight section (B, 2026-11-23) distinguishes two quantities as you asked**: "lowest nonzero spectral weight" = the lowest level whose share exceeds $10^{-10}$; "first strong peak" = the lowest level whose share is at least 1 % and agrees between 300 and 400 steps. The two thresholds $10^{-10}$ and 1 % were set by me; changing them only requires rerunning `bench/probe_post.py` (no GPU). The two differ only for the vector chirality M B2 (0.164190 vs 0.208408) and Γ A2 (0.174681 vs 0.281877); for the spin probes M A1, M B1 there is no converged level above 1 % within 400 steps, and the table gives the first peak position of the broadened spectrum.
14. **M/A2 is kept as the benchmark for cross-symmetry-block probes**: the numbers are in the last paragraph of that section and in `results/2026-11-23_kagome36-probes/benchmarks.json` (first 60 Lanczos coefficients; all 400 in `probes_M_A2.json`). The Lanczos coefficients are moments of $H$ in $O|0\rangle$ and are basis-independent, so future implementations can be compared step by step; "to how many digits they agree step by step" I have not verified with a second implementation; I only verified that the poles and shares do not change between 300/400 steps. The two ground-state vectors are only on cluster scratch (purged after 28 days), not in the repository.
15. **The statement of the first-order section (C) is "the lowest energy of half of the momentum sectors is raised"**: on 24 sites this is exactly 4 of the 8 momentum sectors; on 18 and 30 sites it is all of that half except $k=0$ ($k=0$ keeps one low level, and only its second level is raised); 12 sites have three periods of two sites, and all three sectors other than $k=0$ are raised. The main text and `benchmarks.json` both list the numbers by sector. Why this happens on a tube of circumference two is not explained; this step (constructing the first-order effective Hamiltonian) was my own decision under C.
16. **These two sections were likewise run with driver scripts**, not `.edc` programs; B needs the engine's magnetic-field term and `operator()`, so it used the sub engine (the layout engine has no magnetic-field term; timings in). Figures 9–11 are working figures. 36b, K, Q were not done (per your decision, not added for now).
