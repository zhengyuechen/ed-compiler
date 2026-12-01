# Triplet source: one spatial rule measured on different kagome tori

`edc_triplet_source.py` measures, for $H=\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ ($J=1$, spin $1/2$),
whether $|b_a\rangle=O_L|g_a\rangle$ excites **the whole degenerate level of the global lowest triplet**, not the lowest state in some momentum sector.
The input singlets must be an orthonormal basis of the lowest singlet level. By default the read-only `gapcert.local.torus_level` is called.
If the singlet degeneracy is $d$, the uniform mixture (independent of the choice of basis) and the range over the whole level are reported:

$$G_{ab}=\langle b_a|b_b\rangle,\quad F_{ab}=\langle b_a|(H-E_s)|b_b\rangle,\quad
(P_t)_{ab}=\langle b_a|P_{\min}|b_b\rangle,$$
$$R_{\rm mix}=\frac{\operatorname{tr}F}{\operatorname{tr}G},\qquad
w_{\rm mix}=\frac{\operatorname{tr}P_t}{\operatorname{tr}G}.$$

The range is given by the smallest and largest generalised eigenvalues of $(F,G)$ and $(P_t,G)$ on the nonzero support of $G$ (numerical rank with relative cutoff $10^{-12}$); for $d=1$ it is a single value.
The squared source norm of the mixture is $d^{-1}\sum_a\|b_a\|^2$; the momentum weight is $\sum_a\|P_kb_a\|^2/\sum_a\|b_a\|^2$.
$B=N_{\rm placements}\|O\|_2$; a source with $\|b\|\le10^{-10}B$ is reported separately as a zero source; for nonzero sources $R,w$ are computed only when
$|\langle S^2\rangle-2|\le10^{-8}$. `dSz=0` is measured with $S^+_{\rm tot}b_0$; the reported source norm is still $\|b_0\|^2$, and the spin of the original source is checked as well, so that the raising operator cannot hide a singlet component.

## Rules and conventions

In the JSON, `positions` are integers `[n1,n2,sub]`, in the order of the tensor factors; $a_1,a_2$ make an angle of $60^\circ$ and have the length of two bonds;
the offsets of `sub=0,1,2` are $0,a_1/2,a_2/2$. Any positive or negative integer coordinates may be used; positions that fall on the same torus site are rejected immediately.
For example, a single-site raising operator:

```json
{"name":"site_up","positions":[[0,0,0]],"operator":{"terms":[[1,[[0,"+"]]]]},"placements":"one"}
```

Dense form of a spatial wave (key `O` of `local.npz` in the same directory); this $k$ can only be used on tori that allow it:

```json
{"name":"wave","positions":[[0,0,0]],"operator":{"dense":"local.npz","key":"O"},"placements":"all","momentum":["1/3","1/3"]}
```

`all` means a sum over all unit-cell translations with the factor $e^{ik\cdot R}$. The CLI option `momentum=k1,k2` overrides the value in the file and recomputes the hash.
$k\cdot(n_1a_1+n_2a_2)=2\pi(k_1n_1+k_2n_2)$; $k\cdot T_1,k\cdot T_2$ must be integer multiples of $2\pi$.
`one` does not project momentum; its `momentum` field takes no part in the sum. $\Gamma/M/K$ are identified with Cartesian reciprocal vectors: the reciprocal vectors make an angle of $120^\circ$,
$M=(1/2,0),(0,1/2),(1/2,1/2)$, $K=(2/3,1/3),(1/3,2/3)$, all modulo reciprocal vectors.

The translation $T_a$ moves the spin at position $x$ to $x+a$ (bit `translate_a(x)` of the image equals bit `x` of the original).
$T_a|\psi_k\rangle=e^{-ik\cdot a}|\psi_k\rangle$, $P_k=N_c^{-1}\sum_R e^{ik\cdot R}T_R$;
hence a rule with wave vector $k$ applied to a $\Gamma$ singlet gives a source with wave vector $k$. The check script verifies this sign directly.
All chain numbering uses `torus_geom(order='rows')`; bit $i$ of `codes` in the sector files is chain site $i$.
In dense local matrices **the first position is the high bit**, and index 1 is up; $\sigma^+=|\uparrow\rangle\langle\downarrow|$,
$\sigma^z=\operatorname{diag}(-1,+1)$; terms are products of Pauli operators, not of $S^z=\sigma^z/2$.
Both syntaxes first form a $2^k\times2^k$ matrix ($k\le12$); every nonzero element must have the same $\Delta S_z=0$ or $+1$.
The hash contains the name, positions, translation mode, normalised fractional momentum and the matrix bytes, but not the NPZ file name or ZIP timestamps.

`region_bonds(t, positions)` returns the bond record of the region; `measure()` writes it to `rule.region` after a successful placement.
`lattice_bonds` are the nearest-neighbour bonds of the infinite lattice on the unreduced integer coordinates, `torus_bonds` the bonds inside the region after it is placed on the torus;
both are sorted `[i,j]` ($i<j$), with indices referring to the order of `positions`, not to torus site numbers.
`wrap_bonds` are the extra inner bonds on the torus, `missing_bonds` the bonds present in the infinite lattice but absent on the torus; the latter must be empty,
otherwise the required check `region lattice bonds present on torus` fails, which means the placement is wrong.
`boundary_bonds` is the number of torus bonds with exactly one end inside the region, `wraps=bool(wrap_bonds)`.

`wraps` means that the region touches itself through the periodic boundary, so the inner graph on which the local operator acts differs from the infinite lattice;
the same set of positions moved to another torus can gain or lose such inner bonds even when no sites coincide.
In that case both the JSON `warnings` and stderr list the extra position pairs and state that the local graph differs.
For example, the recovered ten-site rule has 14 inner bonds on the 30-site $(2,1),(-2,4)$ torus, two more than the 12 of the infinite lattice:
`[[3,4],[3,9]]`; on the 24-site $(1,2),(-3,2)$ torus it has only the original 12.
Therefore, when $R_L$ and similar quantities are compared after a rule is moved, the region graph must be looked at as well. The `region` column of the comparison table shows
`open, N inner bonds` or `wraps: N torus / M lattice inner bonds, extra [[i,j],...]`;
all placements are translates of each other, so one region record is enough.

The five sites of `bowtie_rank1` are a centre and its four neighbours; the nine fixed random signs are the first nine
`sign(random()-0.5)` of seed 42. It mixes $\sigma_i^+$, $\sigma_i^+(\boldsymbol\sigma_j\cdot\boldsymbol\sigma_k)$ and
$\sigma_i^z\sigma_j^+-\sigma_i^+\sigma_j^z$; the sites involved in every factor are distinct. terms/dense are the same integer matrix.
`not_spin1` must report the actual spin result; if it happens to be pure spin 1, the check says so explicitly.

## Three stages (all on compute nodes, including the CPU checks)

Submit from the repository root; `TREE` must point to the tree that contains the new files. `CMD` is split on whitespace, so paths must not contain spaces.
The rule files `probe30_hex10*.npz` (about 34 MB) are not in the repository; `recover` regenerates them. sha256: seed 5 `f90f751891cd4a6a5493cd6fe69c51716c68a1a6ceec6296fd86f796435d8698`, seed 11 `a3112d5338e82e24bbb35121bdd2146fdbc7f69e24be3f8eeda492553a37e9fc`.

```bash
TREE="$PWD" CMD='check_small out=tsource-results/check_small.json' bash explore/kagome_gap/torus/tsource/tsource.sbatch
TREE="$PWD" CMD='recover out=tsource-results/recover30.json rules=tsource-results/rules' bash explore/kagome_gap/torus/tsource/tsource.sbatch
# Only after stage 2 has succeeded, submit: the O of seed 5 / seed 11 is frozen separately; the 24-site torus is not re-optimised.
TREE="$PWD" CMD='measure 1,2,-3,2 tsource-results/rules/probe30_hex10.json out=tsource-results/measure24.json device=gpu' bash explore/kagome_gap/torus/tsource/tsource.sbatch
TREE="$PWD" CMD='measure 1,2,-3,2 tsource-results/rules/probe30_hex10_seed11.json out=tsource-results/measure24_seed11.json device=gpu' bash explore/kagome_gap/torus/tsource/tsource.sbatch
# The 30-site row also goes through the same public entry point (identical to the regression row inside recovery, plus a region record):
TREE="$PWD" CMD='measure 2,1,-2,4 tsource-results/rules/probe30_hex10.json out=tsource-results/measure30.json device=gpu' bash explore/kagome_gap/torus/tsource/tsource.sbatch
TREE="$PWD" CMD='measure 2,1,-2,4 tsource-results/rules/probe30_hex10_seed11.json out=tsource-results/measure30_seed11.json device=gpu' bash explore/kagome_gap/torus/tsource/tsource.sbatch
# Compare after all have succeeded; the difference between the seed-5 and seed-11 rows shows how much the uncertainty of the recovered coefficients carries over to each quantity.
TREE="$PWD" CMD='compare tsource-results/measure30.json tsource-results/measure24.json tsource-results/measure30_seed11.json tsource-results/measure24_seed11.json out=tsource-results/comparison.json' bash explore/kagome_gap/torus/tsource/tsource.sbatch
```

1. `check_small`: independent sparse references in the full Hilbert space for 12 and 18b; for every rule GPU and CPU are compared, for all allowed momenta and one illegal momentum.
   The lowest singlet uses `eigsh(k=8)` with checks of spin and degenerate cluster; the lowest-triplet reference is determined from the **complete dense spectrum** of the whole $S_z=1$ sector.
   18b has dimension 43758: host LAPACK (`scipy.linalg.eigh`, `driver='evr'`, lowest 64 eigenpairs; cuSOLVER `syevd` reports `CUSOLVER_STATUS_INVALID_VALUE` at this dimension).
   Every item prints PASS/FAIL, value, reference and difference; the JSON holds all differences, the maximum and the first failure. The full 18b spectrum and the Krylov checks without weight in the lowest state can be slow; the two-hour template has not been timed.
   The two tolerances are `SECOND_ORDER=1e-10` ($E_s,E_t,S^2$, and the in-engine dense/terms comparisons and `site_z == site_up`, which share the same deterministic singlet)
   and `FIRST_ORDER=1e-8` (relative error of the source norms, mixture/range/per-state values of $R,w$, Krylov weights, all momentum weights and the rule momentum sign); boolean and integer checks keep zero tolerance.
   The reason is that the latter are sensitive to first order in the error of the engine's singlet eigenvector, with typical scale about $2\|O\|^2r/\Delta$, while the errors of the energies and of $S^2$ are second order.
   For 18b the singlet residual is about $5\times10^{-10}$ and the gap about $0.28$, so $10^{-10}$ for first-order quantities would be tighter than the accuracy of the engine eigenvector, and a failure would not mean an implementation error.
   For any $S=0$ state the single-site raising operator satisfies $\|S_i^+|s\rangle\|^2=1/2-\langle S_i^z\rangle=1/2$;
   `site_up sum rule norm2 = 1/2` is checked with absolute tolerance `FIRST_ORDER` for the reference and for both devices, per state and for the mixture, which measures this singlet error directly.
   The largest singlet residual of every torus and device is written to `tori[N].singlet_residual[device]` and printed.
   The region check identifies infinite-lattice bonds by an independent real-space distance (sublattice offsets and the $60^\circ$ metric), then cross-checks with an independent placement and the torus bond table;
   the bowtie must have 6 lattice bonds and the four-site ring 3, with an extra `[[0,3]]` on the 12-site $(2,0),(0,2)$ torus.
2. `recover`: 30-site $(2,1),(-2,4)$, original region `[0,2,3,1,28,29,27,6,5,26]`.
   The matrix-free optimisation arithmetic of the certificate line is copied unchanged; only returned quantities such as $u,w,X$ and a second-eigenvalue diagnostic are added.
   $O=X\operatorname{diag}(w^{-1/2})u^T$; in the low-rank case the complement is set to zero. It checks $\Delta S_z$, the rank-one tensor commutator, the condition number and the contribution of low-weight Schmidt directions,
   and saves `probe30_hex10.json/.npz` (the NPZ also holds $u,w,X$ and the singular values). Rounding left in the forbidden sector by the eigensolver is first checked against relative Frobenius norm $10^{-8}$, then set to zero.
   Through the public entry point again, it regresses $R_{\rm mix}=0.3607978407324932$ with tolerance $10^{-8}$, and also reports per-state values and the range.
   The second eigenvalue and the spacing are used to judge uniqueness; a spacing below the numerical resolution cannot confirm uniqueness.
3. With this file, through the same entry point, measure the 30-site and the 24-site $(1,2),(-3,2)$ tori, once each for seed 5 and seed 11; `compare` prints both Markdown and JSON.

## Output and limitations

`source.per_state/mixture` holds the raw norms, relative bounds, spin and momentum; for zero sources and sources that are not spin 1, `R/w` are null.
`R` and `w` contain `mixture/range/per_state`. `triplet_reference` holds the energy, degeneracy, spin, residuals, Gram eigenvalues, the next level and the spacing.
`reference=ed` calls `EngineH.level`; it closes when a new start no longer increases the rank, so "at most 14 starts" does not mean that 14 were used.
`coverage` is written as `whole lowest Sz=1 level; independent-start rank closure ({used} starts used, at most {len(seeds)}, max_dim={max_dim})`,
where `used` is the actual `len(starts)`; the default cap on starts is 14 and `max_dim=12`; custom calls report their own parameters.
This is a numerical coverage check, not a mathematical proof of the degeneracy.
Krylov uses a separate three-term recursion for each real/imaginary source and does not store the Krylov basis; weight in an energy window of $10^{-8}$, error of the lowest Ritz value $10^{-10}$,
consecutive weight checks change by $<10^{-10}$; at most 2000 steps. No weight or no convergence is reported explicitly; a timeout cannot be read as a proven zero weight.
`w.krylov` reports the independent weight and its difference from the projected reference, to detect missed degenerate members.

`singlet=FILE.npz` requires full-sector `codes`, orthonormal `V` (columns) and optionally `E`; otherwise $\langle H\rangle$ is measured.
`reference=FILE.npz` additionally requires `E`, `complete` (bool) and `coverage` (text); all columns should belong to the same triplet level.
The provider of the file is responsible for its claims of "globally lowest" and completeness; the program checks orthogonality, energy, residual and spin, but cannot prove from the file itself that no state is missing.
Weights from an incomplete reference are explicitly labelled `incomplete: ...`; the Krylov energy window still covers other states at the same energy.
Beyond the size at which ED fits on a single H100, use `reference=none` or a user reference file, and also provide a singlet file that fits, to avoid the default ED.

## Saving a level and reusing it (same torus, later rules skip ED)

`measure(..., save='DIR')` / CLI `save=DIR` saves only **levels computed by ED in this run that have passed the checks**; the directory is created automatically.
Without `save` the previous behaviour and output keys are unchanged. After saving, the CLI additionally prints a line `reuse: singlet=… reference=…` that can be used directly for later probes.
The two file names are `DIR/S0_<p>,<q>,<r>,<s>.npz` and `DIR/S1_<p>,<q>,<r>,<s>.npz`, with the period vectors $(p,q),(r,s)$ in that order.
Levels loaded from files are not saved again; `saved` records only the items actually written, each with `path/bytes/columns`.
Disk writes and device→host transfers are counted separately in `timing.save/gpu_memory.save`, not mixed into the solve stages.

The format is **uncompressed `np.savez`** of host arrays, no pickle needed; a temporary file is written in the same directory first and then atomically replaces the final file with `os.replace`:

| Key | S0 (singlet) | S1 (triplet) |
| --- | --- | --- |
| `codes` | full $S_z=0$ sector, `int64`, in the engine's own `eh.st[nup]` row order | full $S_z=1$ sector, same row-order convention |
| `V` | all degenerate columns of the lowest singlet level from `torus_level` | all columns of the lowest triplet level returned by `triplet_level` |
| `E` | $E_s$ | $E_t$ |
| `torus/N/kind` | `[p,q,r,s]`, number of sites, `'singlet'` | `[p,q,r,s]`, number of sites, `'triplet'` |
| `residuals/S2` | solver residuals and $\langle S^2\rangle$ of every column | same |
| `complete/coverage` | `True`; `complete lowest singlet level from torus_level (<UTC run timestamp>)` | the completeness bool and coverage text of the reference, saved as they are |
| `next_level/separation/next_residual` | none | deflated next level, its separation from $E_t$, and its residual |

`V` keeps the computed `float64` or `complex128`. On the GPU, the columns are copied one by one with `.get()` into a preallocated host array, so the extra device memory is at most one column,
and each temporary device copy is released as soon as its column has been transferred; the whole device matrix is never copied for saving.
S0 must first pass the per-column check $|S^2|\le10^{-8}$ and, when an archive exists, $|E_s-E_s^{\rm archived}|\le10^{-9}$.
S1 is saved only when `available=True` (per column $|S^2-2|\le10^{-8}$) and the existing archived gap check has passed.
State sets that fail are not written. With `save=DIR reference=ed` the usable triplet is still solved and saved even if the source is zero or not $S=1$,
so that the first probe also leaves both files; the `R/w` of that source remain null.

On loading, `_load_vectors` first compares the codes with the engine row order: if they are identical element by element (files written by `save=DIR`) they are used directly, without sorting or scattering; otherwise the full-sector codes are validated and reordered to the engine row order. Then it checks finite non-empty columns, orthonormality error $\le10^{-10}$,
per-column energy error against `E` $\le10^{-9}$ and recomputed residual $\le10^{-8}$; after that, spin and existing energy archives are still checked.
If the file has a `torus` key it must equal the current `[p,q,r,s]` exactly, otherwise `ValueError`; different tori with the same number of sites cannot be told apart by the codes alone.
Older user files may lack `torus`; in that case the provider must make sure the torus is correct. The optional `kind/next_level/separation/next_residual/residuals_saved` are kept as metadata;
the `residuals` of a saved file are recorded as `residuals_saved` after loading, and the `residuals` actually used are always recomputed.
The next level and spacing of a reference file enter `triplet_reference`, with the source marked as `next_level_source='file'`.
Saving and reuse do not strengthen the existing numerical completeness claims, and do not prove from the file that the level is globally lowest.

Disk usage is that of full sectors and cannot be estimated from a few nonzero coefficients: for 30 sites, $S_z=0$ has about $1.55\times10^8$ codes;
the codes take about 1.24 GB, two real singlet columns about 2.48 GB, S0 in total about **3.72 GB** (decimal, about 3.46 GiB).
$S_z=1$ has about $1.45\times10^8$ codes; the codes take about 1.16 GB, plus 1.16 GB per real triplet column,
i.e. S1 takes about $1.16(1+d_t)$ GB; with two columns about 3.48 GB, both files together about 7.20 GB.
Complex columns take twice the space of real ones, the codes are unchanged; host memory must also be reserved for the arrays reordered on loading.

The acceptance test first saves on a GPU node, then loads both files to measure **the same rule on the same torus**.
Set `TREE` to the absolute path of the repository containing the new code and submit from the acceptance output directory; relative rule paths are taken relative to that directory:

```bash
CMD='measure 2,1,-2,4 ../stage2/rules/probe30_hex10.json out=full30.json device=gpu save=states30'
CMD="$CMD" bash "$TREE/explore/kagome_gap/torus/tsource/tsource.sbatch"
# After the full job has succeeded, run reuse in the same output directory:
CMD='measure 2,1,-2,4 ../stage2/rules/probe30_hex10.json out=reuse30.json device=gpu singlet=states30/S0_2,1,-2,4.npz reference=states30/S1_2,1,-2,4.npz'
CMD="$CMD" bash "$TREE/explore/kagome_gap/torus/tsource/tsource.sbatch"
# After both have finished, on a login node put check_reuse.py in the directory holding the JSON files (or use its absolute path):
python check_reuse.py full30.json reuse30.json out=reuse_check.json
```

`check_reuse.py FULL.json REUSE.json [out=…]` reads only JSON and uses only the Python standard library, no NumPy or GPU; it is not part of `tsource.sbatch`.
It checks that the rule hash and the torus agree, and prints PASS/FAIL and the largest difference per item: mixture/range/per_state of `R/w`, `w.krylov.mixture`,
source norms (mixture and per state), $S^2$, all momentum weights (per-state sources, mixture source, singlets), $E_s/E_t/gap$, and the singlet and triplet degeneracies.
Values take full as the reference; the relative error must be $\le10^{-12}$; when the absolute value of the reference is below $10^{-300}$ (including zero), the absolute error is used instead. The singlet $\langle S^2\rangle$ itself is about $10^{-17}$ and uses the absolute error.
Degeneracies must agree exactly; null on both sides means equally unavailable; a missing key or mismatched structure is a FAIL.
A table lists the two runs side by side: seconds per stage, total seconds (sum of the stages), and CuPy pool in-use/reserved peaks (bytes; the total row takes the maximum of the per-stage peaks).
Any FAIL gives exit code 1; the optional JSON report keeps all checks and the timing table.

## Capacity and timing

The target ED limit is 30 sites (one H100 80 GB); the two 30-site sectors have about 155 million and 145 million states, and each float64 vector takes about 1.2 GB.
Source application is blocked by spectator columns and keeps no full-sector index map; the actual capacity and timing are as measured on a GPU node.
`timing/gpu_memory` reports per-stage seconds and CuPy pool in-use/reserved peaks (allocator hook); it does not include allocations by CUDA libraries outside the pool.
The job also records `nvidia-smi memory.used` every 5 seconds and prints the peak on exit. `row` is the flat row of the comparison table; it includes region and coverage, which show whether the region touches itself and keep an incomplete reference from being confused with $w_{\min}$.

Acceptance of 2026-11-26 (30 sites, `probe30_hex10`, one H100; one full job and one reuse job): all 28 comparisons pass.
$R_L$, $w_{\min}$, source norms, momentum weights, $E_s$ and $E_t$ are bit-identical; the absolute difference of the singlet $\langle S^2\rangle$ is $2.4\times10^{-27}$.

| | full (ED and save) | reuse (read both files) |
| --- | ---: | ---: |
| Singlet | 110.7 s | 12.0 s |
| Triplet | 73.8 s | 15.3 s |
| Source / energy / Krylov / momentum | 2.5 / 0.04 / 11.6 / 13.7 s | 3.5 / 0.04 / 13.1 / 13.0 s |
| Save | 11.3 s (3.72 GB + 2.33 GB) | — |
| Sum of stages / job wall clock | 223.6 s / 3 min 47 s | 56.9 s / 1 min 00 s |
| CuPy in use / reserved peak | 16.4 / 26.8 GB | 16.9 / 19.0 GB |
| nvidia-smi peak | 26181 MiB | 18743 MiB |
