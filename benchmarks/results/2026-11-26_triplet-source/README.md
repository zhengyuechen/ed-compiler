Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# Triplet-source measurement entry point `edc_triplet_source.py` (2026-11-26)

**Conclusions:**
- The entry point is implemented and all three checks pass:
  - Check one: independent reference on small tori, a test run, 1806 passed, 0 failed.
  - Check two: probe recovery.
  - Check three: frozen rule measured on two tori.
- The coefficients of the ten-site probe from section 15 of the original report can be recovered: on 30 sites the $R_L$ regression difference is $-6.0\times10^{-15}J$.
- Freezing that probe and placing it unchanged on 24 sites $(1,2),(-3,2)$ gives $R_L=1.23496J$, $w_{\min}=1.856\times10^{-4}$. On 30 sites the values are $0.36080J$ and $3.706\times10^{-4}$.
- On 30 sites the region of this probe wraps around through the period $(2,1)$ and touches itself, while on 24 sites it is an open region. The tool now issues a warning for this case.

The code is on ed-compiler branch `triplet-source`, commit `8e02e7a` (based on `5775561`, not merged into main). The code files run on the cluster are byte-for-byte identical to that commit (md5 recorded in the tree's `COMMIT` file).

## 1. What the entry point measures

Notation:
- $H=\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$, $J=1$.
- $|s\rangle$ is the lowest singlet, with energy $E_s$.
- $O_L$ is a spin-operator rule defined by lattice position (JSON: relative positions `[n1,n2,sub]` plus local matrices; `placements` is `one` or `all`, with momentum in the `all` case).

The source is defined as $|b\rangle=O_L|s\rangle$. The two quantities below are computed only when the source is nonzero and $\langle S^2\rangle=2$ ($S=1$):

$$R_L=\frac{\langle b|(H-E_s)|b\rangle}{\langle b|b\rangle},\qquad
w_{\min}=\frac{\langle b|P_{\min,S=1}|b\rangle}{\langle b|b\rangle}.$$

- $R_L$ is a variational energy: $R_L\ge\Delta_t$ ($\Delta_t$ is the singlet-triplet gap). The closer it is to $\Delta_t$, the more the source is concentrated in the lowest triplet.
- $w_{\min}$ is the weight of the source on the entire degenerate subspace of the global lowest triplet, i.e. the projection $P_{\min,S=1}$ covers all degenerate states of that level.
- When the singlet is degenerate ($d>1$), the report gives the value $\operatorname{tr}F/\operatorname{tr}G$ for a uniform mixture over the singlet level, together with the minimum and maximum over the whole level.
- When the source norm satisfies $\|b\|\le10^{-10}\,N_{\rm placements}\|O\|_2$, it is flagged separately as a zero source and $R_L$ and $w_{\min}$ are not computed.

Each run outputs:
- source norm²;
- momentum weights: the distribution of the source over the momentum sectors;
- $R_L$, $w_{\min}$;
- an independent Krylov spectral weight, as a cross-check of $w_{\min}$;
- the coverage of the triplet reference;
- the region record `region`;
- per-stage time and GPU memory.

When the reference is incomplete, `coverage` states `incomplete`. For singlet or reference files supplied by the user, completeness is the supplier's responsibility.

```bash
python edc_triplet_source.py 1,2,-3,2 rules/probe30_hex10.json out=measure24.json device=gpu
```

## 2. The two rows of results

The frozen rule is `probe30_hex10`: the recovered seed-5 coefficients, sha256 `f90f751891cd4a6a5493cd6fe69c51716c68a1a6ceec6296fd86f796435d8698`, `placements=one`. Both rows go through the same public entry point.

| Torus | $N$ | $E_s/J$ | Singlet degeneracy | $\Delta_t/J$ | Triplet degeneracy | $\|b\|^2$ | Region | $R_L/J$ | $R_L/\Delta_t$ | $w_{\min}$ |
|---|---|---|---|---|---|---|---|---|---|---|
| $(2,1),(-2,4)$ | 30 | −13.154318948 | 2 | 0.152855536 | 1 | 1.0000 | wraps around: torus 14 bonds / lattice 12 bonds | 0.360797841 | 2.36 | $3.7059\times10^{-4}$ |
| $(1,2),(-3,2)$ | 24 | −10.589965547 | 1 | 0.207828742 | 1 | 1.9308 | open: 12 bonds | 1.234958755 | 5.94 | $1.8557\times10^{-4}$ |

Notes on the columns:
- **Momentum sectors:** in both places the source is spread over all allowed momenta, because `placements=one` does no momentum projection.
  - 30 sites: Γ 0.0631, M 0.0730, the other eight sectors 0.085–0.132.
  - 24 sites: Γ 0.1399, M 0.1072, the other six sectors 0.089–0.158.
- **The 30-site singlet is twofold degenerate** (momenta $(3/10,2/5)$, $(7/10,3/5)$, 0.5 each).
  - Per-state $R$: 0.37453, 0.35215; range over the level $[0.35027,0.37741]$.
  - Per-state $w$: $2.56\times10^{-4}$, $4.43\times10^{-4}$; range $[6.8\times10^{-20},6.57\times10^{-4}]$.
  - Per-state source norm²: 0.7726, 1.2274.
- **On 24 sites** neither the singlet nor the triplet is degenerate.
- **Krylov cross-check:** the difference from $w_{\min}$ is $5.9\times10^{-12}$ on 30 sites and $2.3\times10^{-12}$ on 24 sites.
- **Spacing between the lowest triplet and the next $S_z=1$ level:** 30 sites 0.014753, 24 sites 0.026915.
- **Difference between the two sets of recovered coefficients (seed 5 and seed 11):**
  - 30 sites: $R$ difference $2.5\times10^{-15}$, $w$ difference $6.0\times10^{-13}$.
  - 24 sites: $R$ difference $6.5\times10^{-11}$, $w$ difference $2.4\times10^{-13}$, norm² relative difference $2.0\times10^{-10}$.
  - On a different torus, the recovered coefficients fix the results to about $10^{-10}$.

### Why the region matters

Placing the ten positions $(0,0,0),(0,0,1),(1,0,0),(1,0,2),(-1,0,0),(-1,0,1),(0,0,2),(1,-1,2),(1,0,1),(-2,0,1)$ on the infinite lattice, there are 12 nearest-neighbour bonds among them.

On the 30-site torus the period $(2,1)$ is very short, and the 3rd position $(1,0,2)$, after wrapping around once, is adjacent to the 4th and 9th positions $(-1,0,0)$, $(-2,0,1)$. The region therefore has 14 internal bonds, and the local graph the operator acts on differs from the infinite lattice. Placing the same positions on 24 sites, the interior has only the original 12 bonds, and the outward bonds go from 12 to 16. Among the tori with existing ED, 12 sites cannot hold this rule (sites coincide), 18b can hold it but likewise wraps around (14 internal bonds), and 24 sites is the only open one. The choice of 24 sites as the second torus is recorded in ledger `3801260` (section 15 tool).

The original probe was optimised on the 30-site singlet and has two features specific to 30 sites:
- The wrap-around of the region.
- The ill-conditioning of the coefficients. Schmidt-weight condition number $8.8\times10^8$; 72% of $\|O\|_F^2$ lies in Schmidt directions of the 30-site singlet with $w<10^{-6}$.

$R_L/\Delta_t$ rising from 2.36 to 5.94 is consistent with these two points. This measurement cannot separate their contributions.

If the physics study wants a probe that can be compared across tori, there are two ready directions, neither done yet, for the author to choose:
- Switch to a region that is open on both tori.
- Truncate the small-Schmidt-weight directions from the recovered coefficients.

## 3. Error checks

### Check one: independent reference on small tori where the state vector can be built explicitly

Construction of the independent reference:
- 12 sites $(2,0),(0,2)$ and 18b $(2,-2),(-2,-1)$ use full-Hilbert-space scipy sparse matrices, with self-built Kronecker operators and translations.
- The singlet is solved with eigsh, tol $10^{-13}$.
- The triplet uses the complete dense spectrum of the whole $S_z=1$ sector: for 18b the dimension is 43758, and LAPACK `evr` takes the lowest 64 eigenpairs.

The GPU and CPU paths are compared rule by rule:
- Rules: single-site raising operator, single-site $S^z$ (via the $S^+_{\rm tot}$ partner), $S^+_{\rm tot}$ (must be a zero source), five-site bowtie (both terms and dense forms), a non-$S=1$ source, and sublattice waves at every allowed momentum.
- In addition: an illegal momentum, placement and BFS expansion, and rejection of disconnected regions and coinciding sites.

| Quantity | 12 sites max difference | 18b max difference |
|---|---|---|
| $E_s$ / $E_t$ | $2.8\times10^{-14}$ / $1.4\times10^{-14}$ | $8.9\times10^{-15}$ / $2.0\times10^{-14}$ |
| $R$ (mixed, per state, range) | $2.4\times10^{-11}$ | $7.1\times10^{-11}$ |
| $w$ / Krylov $w$ | $4.3\times10^{-13}$ / $6.0\times10^{-13}$ | $8.9\times10^{-13}$ / $6.3\times10^{-13}$ |
| Source norm² (relative) | $2.3\times10^{-11}$ | $1.8\times10^{-10}$ |
| Momentum weights / $S^2$ | $4.8\times10^{-12}$ / $2.2\times10^{-12}$ | $1.6\times10^{-11}$ / $3.6\times10^{-12}$ |
| Translation signs | $2\times10^{-16}$ | $9\times10^{-16}$ |

The table above is from a test run: 1722 items in total, 1718 PASS, 4 FAIL.

**The 4 FAILs:** all are source norm² on the 18b GPU path: `site_up` relative difference $1.17\times10^{-10}$, `not_spin1` relative difference $1.76\times10^{-10}$, with the tolerance then at $10^{-10}$. The cause is the eigenvector error of the tested engine singlet itself, not an implementation error:
- For any $S=0$ state, $\|S_i^+|s\rangle\|^2=\tfrac12-\langle S^z_i\rangle=\tfrac12$.
- The reference satisfies this to $2\times10^{-16}$.
- The engine singlet deviates by $-5.9\times10^{-11}$ (GPU) and $-3.9\times10^{-11}$ (CPU) on 18b, and by $-3.2\times10^{-12}$ and $7.8\times10^{-12}$ on 12 sites.
- 18b engine singlet residual: GPU $3.6\times10^{-10}$, CPU $2.9\times10^{-10}$.

Source norm², $R$, $w$ and momentum weights are first-order sensitive to the singlet error, with error about $2\|O\|^2r/\Delta$. $E_s$, $E_t$, $S^2$ are second-order sensitive.

The check script therefore uses two classes of tolerance: first-order quantities $10^{-8}$, second-order quantities and in-engine comparisons on the same singlet $10^{-10}$. The sum-rule check above and the region check were added at the same time.

Rerun result (a test run, took 1 h 13 min): all 1806 PASS, 0 FAIL, including the sum-rule check and the region check.
- Values bit-identical to 4718410; the maximum differences in the table above are unchanged.
- Maximum of the sum rule $|\|S_i^+s\|^2-\tfrac12|$: 12 sites $7.8\times10^{-12}$, 18b $5.9\times10^{-11}$.
- Region check: the bowtie is open on both tori (6 bonds); the four-site ring wraps around on 12 sites, adding `[[0,3]]`. Item-by-item agreement with the independently computed result.

### Check two: 30-site probe recovery

Job 4718476, took 8 min 38 s.

- **Re-optimised with the original report's region and arithmetic:**
  - Constrained lower bound $0.3607978407324932$, bit-identical to the archive.
  - Independent seed 11 rerun differs by $3.6\times10^{-15}$.
- **The optimum is unique:**
  - The second constrained $S=1$ solution is 0.393792, spacing 0.03299.
  - Relative difference of the coefficients from the two reruns $1.05\times10^{-9}$, Lanczos residual about $10^{-9}$.
- **The coefficients are ill-conditioned:**
  - Schmidt weights $w\in[6.9\times10^{-11},0.061]$, $\|O\|_2=23.80$, $\|O\|_F=149.48$.
  - 72% of $\|O\|_F^2$ lies in directions with $w<10^{-6}$, 13% at $w<10^{-8}$, 1.8% at $w<10^{-10}$.
  - Within each of the four weight bands, the two recovered coefficient sets differ by $(0.9\text{–}1.9)\times10^{-9}$.

### Check three: frozen rule measured on two tori

- 30 sites via the public entry point: $R_L=0.36079784073248716$, differing from the original report's $0.3607978407324932$ by $-6.0\times10^{-15}$; $\Delta_t$ differs from the archive by $8\times10^{-14}$.
- All built-in checks on both tori (singlet $S^2$, archived $E_s$ and gap, momentum weights summing to 1, projection minus Krylov $\le10^{-10}$, region bonds complete) pass.

## 4. Time and GPU memory

Data from one H100, a test run.

| Stage | 30 sites | 24 sites |
|---|---|---|
| Singlet (`torus_level`) | 110.1 s | 3.6 s |
| Triplet level plus next level | 73.8 s | 0.8 s |
| Source $O_L|s\rangle$ | 2.5 s | 0.06 s |
| Krylov check | 11.9 s | 0.1 s |
| Momentum decomposition | 12.3 s | 0.1 s |
| Total / job wall clock | 210.5 s / 3 min 34 s | 4.7 s / 7 s |
| CuPy in-use peak / pool reserved peak | 16.4 / 26.8 GB | 0.24 / 0.34 GB |
| nvidia-smi peak | 26181 MiB | 939 MiB |

Check-one a test run took 1 h 20 min. Most of it went to the 18b CPU path: per measurement, singlet 97 s, triplet 231 s.

## 5. Reproduction

On a GPU node, run from a tree containing the contents of branch `triplet-source`. `T` is the path of the tree; the job file is `explore/kagome_gap/torus/tsource/tsource.sbatch`.

```bash
cd runs/stage1 && TREE=$T TIME_LIMIT=2:30:00 CMD='check_small out=check_small.json' bash $T/explore/kagome_gap/torus/tsource/tsource.sbatch
```

```bash
cd runs/stage2 && TREE=$T CMD='recover out=recover30.json rules=rules' bash $T/explore/kagome_gap/torus/tsource/tsource.sbatch
```

```bash
cd runs/stage3 && TREE=$T CMD='measure 2,1,-2,4 ../stage2/rules/probe30_hex10.json out=measure30.json device=gpu' bash $T/explore/kagome_gap/torus/tsource/tsource.sbatch
```

```bash
cd runs/stage3 && TREE=$T CMD='measure 1,2,-3,2 ../stage2/rules/probe30_hex10.json out=measure24.json device=gpu' bash $T/explore/kagome_gap/torus/tsource/tsource.sbatch
```

```bash
python explore/kagome_gap/torus/tsource/compare.py measure30.json measure24.json measure30_seed11.json measure24_seed11.json out=comparison.json
```

For the two seed 11 rows, replace the rule file with `probe30_hex10_seed11.json` (sha256 `a3112d5338e82e24bbb35121bdd2146fdbc7f69e24be3f8eeda492553a37e9fc`).

The rule files are about 34 MB, are not put in the repository, and are regenerated by check two. The copy on the cluster is in `${EDC_ROOT}/tsource/runs/stage2/rules/`.

## 6. Jobs (New York time)

| Job | Content | Result |
|---|---|---|
| 4718378 | Check one | 16:06 failed: cuSOLVER `syevd` reported `INVALID_VALUE` at dimension 43758, switched to LAPACK `evr` |
| 4718410 | Check one rerun | 16:09–17:29, 1718 PASS / 4 FAIL (see section 3) |
| 4718476 | Check two recovery and regression | 16:12–16:21 completed |
| 4718571, 4718572 | 24 sites seed 5 / seed 11 (without region record) | 16:21 completed, values bit-identical to 4718732, 4718734 |
| 4718730 | Check one (new tolerances, sum rule, region check) | 17:33–18:46, 1806 PASS / 0 FAIL |
| 4718731, 4718733 | 30 sites seed 5 / seed 11 | 17:33–17:37 completed |
| 4718732, 4718734 | 24 sites seed 5 / seed 11 | 17:33–17:37 completed |

Raw output in `raw/`: comparison table `comparison.json`, the four `measure*.json`, `recover30.json`, each `check_small` JSON, and the job logs.

## 7. Saving levels and skipping ED when changing probes on the same torus (commit `40c4440`)

the author asked for this at 18:2x ("then optimise all of them and do the GPU test").
- **Usage:** with `save=DIR`, the lowest singlet level and lowest triplet level that pass the checks are written as `DIR/S0_p,q,r,s.npz`, `DIR/S1_p,q,r,s.npz`. Afterwards any rule on the same torus reads them in with `singlet=DIR/S0_… reference=DIR/S1_…`, without redoing ED.
- **File format:** the same as the existing `singlet=`/`reference=`, with an added torus key; on read, a torus mismatch is rejected.
- **Acceptance:** one H100, 30 sites, `probe30_hex10`; a test run solves and saves, 4718854 reads the files. All 28 comparisons pass: $R_L$, $w_{\min}$, source norm, momentum weights, $E_s$, $E_t$ bit-identical, singlet $\langle S^2\rangle$ absolute difference $2.4\times10^{-27}$.

| | Solve and save | Read files |
|---|---:|---:|
| Singlet | 110.7 s | 12.0 s |
| Triplet | 73.8 s | 15.3 s |
| Source + energy + Krylov + momentum | 27.8 s | 29.7 s |
| Save (3.72 GB + 2.33 GB) | 11.3 s | — |
| Job wall clock | 3 min 47 s | 1 min 00 s |
| nvidia-smi peak | 26181 MiB | 18743 MiB |

The two files for 30 sites $(2,1),(-2,4)$ stay on the cluster at `${EDC_ROOT}/tsource/runs/save30/states30/`. Scratch files unused for 28 days are purged. Of the roughly 57 s remaining after reading the files, the Krylov check takes 13 s (can be turned off with `krylov=0` when the reference is complete) and the singlet momentum decomposition takes 13 s. Both could be cached further; that was not done this time.
