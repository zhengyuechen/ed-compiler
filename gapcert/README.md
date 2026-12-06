# gapcert — two-sided bounds on the singlet–triplet gap without Hilbert-space vectors

Model: spin-1/2 nearest-neighbour Heisenberg antiferromagnet on a kagome torus,
$H=\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$. Target: $\Delta_t=E_1-E_0$, where $E_0$ is the lowest level
with total spin 0 and $E_1$ the lowest with total spin 1.

Nothing here builds a state vector. The unknowns are **dimer correlators**

$$m_M=\Big\langle\prod_{(i,j)\in M}\boldsymbol\sigma_i\cdot\boldsymbol\sigma_j\Big\rangle ,\qquad M=\text{a set of disjoint pairs of sites,}$$

of the lowest level of a spin sector. For a state that is SU(2)-invariant and real, the expectation of every
site permutation is a fixed rational combination of these numbers, found by counting cycles of permutations
on at most nine sites (`algebra.py`, exact version in `verify.py`).

## What is imposed on the unknown correlators

Lowest singlet level (`relax.build_upper`), written for operators $A$ that are sums of site permutations:

| condition | meaning |
|---|---|
| $\langle A^{T}A\rangle\ge0$ | the correlators come from a state |
| $\langle X\,(\boldsymbol\sigma_k\cdot\sum_j\boldsymbol\sigma_j)\rangle=0$ for every site $k$ | total spin zero |
| $\langle[H,X]\rangle=0$ | the state is stationary |
| $\langle A^{T}[H,A]\rangle\ge0$ for spin-preserving $A$ | no spin-preserving operator lowers the energy |
| $\langle V^{T}[H,V]\rangle-\Delta\langle V^{T}V\rangle\ge0$ for vector operators $V$ | every triplet made from the singlet costs at least $\Delta$ (true when $\Delta\le\Delta_t$) |
| relations among correlators of 8 sites | four vectors in three dimensions are linearly dependent |

Lowest triplet level (`relax.build_lower`): the triplet is coupled to two ancilla spins $a,b$ into a singlet of
$N+2$ spins with $P_{ab}=1$, so the same machinery applies; $H$ acts on the lattice only.

## The three numbers that give the interval

| quantity | how |
|---|---|
| $\Delta_t<U$ | the vector condition at $\Delta=U$ contradicts the others (multipliers found by a semidefinite program) |
| $E_0\le E_0^{+}$ | largest energy any set of correlators passing the singlet conditions can have |
| $E_1\ge E_1^{-}$ | smallest energy any set of correlators passing the triplet conditions can have |

$\Delta_t\ge E_1^{-}-E_0^{+}$. The direct "from the lowest triplet down to a singlet" condition
($\langle X^{T}[H,X]\rangle+\Delta\langle X^{T}X\rangle\ge0$ for operators $X$ that take spin 1 to spin 0) is
implemented as well; at the levels run so far it is weaker than the energy difference (see the notes).

## Levels

`S` scalar operators: `2` all exchanges $P_{ij}$; `3` three-site cycles minus their inverses (scalar chirality);
`4` products $P_{ij}P_{kl}$ on four sites. `V` vector operators: `1` $\boldsymbol\sigma_i$; `2`
$\boldsymbol\sigma_i\times\boldsymbol\sigma_j$; `3` $\boldsymbol\sigma_iP_{jk}$. `j` = largest number of dimers in a
tracked correlator.

## Reproduce the 12-site interval (no exact diagonalisation anywhere in these commands)

```bash
GAPCERT_PROCS=10 python gapcert/scripts/run_level.py 2 2 upper 234 123 4 out --save
```

```bash
GAPCERT_PROCS=10 python gapcert/scripts/run_level.py 2 2 lower 24 - - 4 out --save
```

```bash
python gapcert/scripts/make_cert.py out/N12_upper_S234_V123_j4.pkl gap 0.3828 out/gap_upper.npz
```

```bash
python gapcert/scripts/make_cert.py out/N12_upper_S234_V123_j4.pkl energy +1 out/E0_upper.npz
```

```bash
python gapcert/scripts/make_cert.py out/N12_lower_S24_W-_X-_j4.pkl energy -1 out/E1_lower.npz
```

```bash
python gapcert/verify.py out/gap_upper.npz out/E0_upper.npz out/E1_lower.npz
```

`verify.py` is standalone (numpy integer arrays and the standard library), re-derives every identity in exact
integer arithmetic from the bond list and the certificate, and prints the combined interval. The header of
`verify.py` states what is proved and why.

`--ed` on `run_level.py` compares a built relaxation with exact diagonalisation (`ed_ref.py`). It is a debugging
aid: nothing from it enters the bounds, the certificates or the verifier.

## Files

| file | role |
|---|---|
| `lattice.py` | kagome tori, automorphisms of the bond graph, real irreducible representations |
| `algebra.py` | permutations → dimer correlators (cycle counting), the space of unknowns |
| `relax.py` | operator sets, equalities, symmetry-reduced blocks of the two relaxations |
| `ipm.py` | dense primal–dual interior-point solver for block matrix inequalities (numpy or CuPy) |
| `sdp.py` | phase-1 problems, bisection on $\Delta$, energy range, diagnostics |
| `certify.py` | multipliers → certificate file |
| `verify.py` | exact verifier |
| `ed_ref.py` | exact diagonalisation for debugging only |
| `scripts/` | `run_level.py`, `solve_saved.py`, `make_cert.py`, `pseudo_state.py` |

## Bounds that hold on every large enough torus (`local.py`, 2026-11-25)

`local.py` works on nine sites (an up triangle and the three down triangles at its corners) instead of a whole torus:
if no density matrix on nine spins passes the conditions that the lowest singlet level of a torus must pass when its
triplet gap is at least $\delta$, then $E_{\min}(S{=}1)-E_{\min}(S{=}0)<\delta$ on every torus on which the nine sites are
distinct.  Exact diagonalisation goes through `edc.Engine`; the multipliers come from `ipm.solve_lmi`.

```bash
python gapcert/local.py cert C2 tri 103/100 cert.json
```

```bash
python gapcert/verify_local.py cert.json
```

```bash
python gapcert/test_local.py
```

`verify_local.py` is standalone (standard library and numpy integer arrays) and states in its header what is proved.
Verified so far: $\Delta_t<1.03\,J$ (translations and inversion), $<1.051\,J$ (translations only).  `local_bench.py` holds
the small-system checks.

## Lower bounds on the ground-state energy per site (`energy_lti.py`, 2026-12-05)

Same idea applied to the energy: the reduced density matrix of a translation- (and inversion- or D6-) symmetric
state on a patch must give equal expectation values to permutation operators related by a lattice symmetry.  The dual
of the resulting SDP is an operator inequality on the patch; `energy_lti.py` solves it in SU(2) x point-group blocks
and writes the multipliers as exact integers, and `verify_energy_lti.py` (standard library and numpy integer arrays,
no solver) rebuilds the matrix in every S_z sector and proves it positive definite (Bareiss elimination up to
dimension 150, otherwise an integer Cholesky factor with a diagonal-dominance remainder).

```bash
python gapcert/energy_lti.py cert p12_star C2 cert_p12_C2.json
python gapcert/verify_energy_lti.py cert_p12_C2.json
python gapcert/test_energy_lti.py
```

| Patch | Symmetry | Certified bound on $E_0/N$ ($J$) |
|---|---|---|
| 9 sites (up triangle + three down triangles) | C2 or D6 | $> -0.470904$ |
| 12-site star | C2 or D6 | $> -0.464457$ |

For comparison: one triangle gives $-0.5$; the tightest rigorous bound we know of is $-0.454976$, from exact
diagonalisation of a 24-site open cluster (Bernu, Pierre and Misguich, quoted in Misguich and Bernu, Phys. Rev. B 71,
014417 (2005), as $-0.909952$ for $H = 2\sum \mathbf S_i\cdot\mathbf S_j$).  The patch bounds above are
weaker (lower) than it; variational and DMRG estimates lie near $-0.4386$.
