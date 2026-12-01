Excerpt of research/(internal) §11 and §14; original lines 234-252, 316-338 (copied 2026-11-30; the original is not maintained here)

<!-- original lines 234-252 -->
## 11. Resource usage (measured)

| Run | Time | Peak memory | Machine |
|---|---|---|---|
| 9-site relaxation, thresholds for 20 configurations (engine interior-point method) | 50 s | 0.57 GB | Mac mini |
| Same batch of configurations, cvxpy+Clarabel (independent check, 11 configurations completed) | 11–27 s each | — | Mac mini |
| cvxpy check did not converge on the six-fold-axis configuration | terminated by me after 29 minutes of runtime, about 50 minutes of CPU | — | Mac mini |
| Writing one certificate | 1–2 s | — | Mac mini |
| Exact verification of one certificate | 57–85 s (227 s for all four; 366 s for all four on the cluster) | 0.22 GB | Mac mini, single core; the cluster CPU a test run |
| 30-site exact-data lower bound, triangle up to a 7-site region (engine style) | 124 s (Lanczos plus refinement for each of the two level states 109 s) | — | the cluster, 1 H100 |
| 30-site region scan, 6–10 sites (including the 9-site patch) | 281 s (10-site region 75 s) | 8.5 GB host memory | the cluster, 1 H100 |
| Overnight the cluster total (03:40–05:20, sacct) | 1.80 H100-hours, 0.41 CPU core-hours | | job ids in `out/ris/logs/` |
| Exact-data ceiling, 24 sites (engine) | 84 s | 3.6 GB | Mac mini, 4 threads |
| Same, independent scipy version (including the 7-site region) | 204 s | 12.9 GB | Mac mini |
| Small-system benchmarks (ladder, MG, kagome) | 3 s | — | Mac mini |
| Test `gapcert/test_local.py` | 136 s | — | Mac mini |

The first round submitted no the cluster jobs (from the night on, everything ran on the cluster; see the last three lines above). Two problems to record: the 12.9 GB peak of the scipy version's 24-site run came close to this shared machine's 16 GB; one of my verification scripts was killed by the system because the enumeration of symmetry equalities was written wrongly (now changed to enumerate only subregions of 2, 3, 5 sites). After that, no run of the same scale was started on this machine again.


<!-- original lines 316-338 -->
## 14. Overnight update: move to the cluster H100, code-review fixes, refactoring in the engine's style (from 03:40 New York time, 2026-11-25)

**Trigger (words):** "why is it all CPU work, what about the GPU"; "from now on remember: if something isn't supported, first add support in our library, preferably on GPU; you can also first look at how others who do it well do it and then optimise a bit"; "when writing code you can also look at how the other methods/functions are implemented; the ED and DMRG basics are very fast, so whatever they don't use, don't use either". There was also a code review relayed by the with the priority in its own words: "first fix the two issues that would count a failure as a success, then do the GPU speed-up".

**Where the computation runs.** The first round ran entirely on the Mac mini, violating two rules: "kagome runs go to the H100 by default" and "use the cluster, not the Mac". From the night on, all computation is on the cluster: ED, relaxation and exact-data lower bounds go to the H100 (`general-gpu`); the only CPU job is the exact integer verification of certificates (big-integer arithmetic has no GPU form). Three certificates were re-verified successfully on the cluster, and the tampered 1.02 control was rejected (a test run, 366 s).

**The four code-review points and what was done:**

| Review comment | Change | Check |
|---|---|---|
| 1. When GPU Lanczos hits the iteration limit, the record left behind is from the previous run, so the two-start check may compare the same state | `edc_gpu`: each run first clears the record; the record states the seed, whether it converged and the number of steps (also written when hitting the limit); reconstructing the wavefunction is refused when there is no record. The two-vector version in `edc_gpu_lean` is handled the same way. Solves in the certification line all go through `lanczos_vector`: it checks this run's seed, that it finished before the limit, and that the residual after refinement is $<10^{-9}|E|$, otherwise it raises an error | `test_vector_gpu.py` (18b, 24 sites); `test_local.py` item 10 (CPU) and item 8 (GPU) each inject a 5-step limit once |
| 2. Bisection accepts failed solves | For a given $\delta$ only two verdicts can update the interval: the multipliers, recomputed directly in floating point, satisfy $K\le-\varepsilon/2$ ("excluded"), or the density matrix returned by the solver satisfies the constraints one by one ("passed"); the solver status code takes no part in the verdict. Bisection stops when the midpoint is undecided, and an error is raised when an endpoint is undecided | `test_local.py` item 10: two kinds of failed returns are injected and the endpoints are rejected; when injected only at the midpoint the interval stays unchanged; with normal solves the threshold is still 1.02925 |
| 3. Vectors stay in a fixed $S_z$ sector | Vectors stay in their sector and on the device; $\langle S^2\rangle$ uses $S^\pm$ to map to the already-built neighbouring sectors; region bounds do a Schmidt decomposition in blocks of the region's $S_z$, engines are built only for B sectors that carry weight, and the final matrix is built only on total $S_z=0$ (at most $\binom{2k}{k}$ rows for $k$ sites) | `test_local.py` item 11: the blocked algorithm and the full-space algorithm agree on 18b to $10^{-10}$ |
| 4. Check the staging area before committing | Commits list only the paths of this line's files; look at `git diff --cached --stat` before committing | The first-round commit `fdbf6a6` contains only this line's 6 files |

**Refactoring in the engine's style (after the third quote).** After reading the engine's existing implementation, changed to: Lanczos, wavefunctions and refinement all use the engine's `edc_hubbard_sym.lanczos` / `ground_state_vector(refine=)` (interface: `xp`, `dim`, `real`, `matvec(x, y, accumulate)`; `_SectorOp` in `gapcert/local.py` connects one $S_z$ sector of `edc.Engine` or `edc_gpu.GPUEngine` to this interface); state-to-index uses the engine's Lin table `JA[t >> LA] + JB[t & low]`; degenerate levels are checked, following the engine's `edc_levels` convention, with a second run using a different seed. SciPy ARPACK `eigsh` and `searchsorted` were removed. The refinement I had earlier added in `edc_gpu.ground_state_vector` duplicated the engine's existing `refine` and has been withdrawn; `edc_gpu.py` keeps only the change for the first review point (18 lines).

**Degenerate singlet level.** The lowest singlet level of the 30-site torus is a two-fold degenerate pair (see section 5). Proposition 1 requires the uniform mixture over the level: the region bound is computed by purification (state $g_a$ paired with auxiliary index $a$), equal to $\min_T\sum_a\langle g_a|T^\dagger(H-E_0)T|g_a\rangle/\sum_a\langle g_a|T^\dagger T|g_a\rangle$. `test_local.py` item 9 compares it, on the 12-site Majumdar–Ghosh ring (two-fold degenerate singlet), with the result from listing the operators one by one; they agree to $10^{-9}$.

**Large regions.** Regions of 8 sites or more no longer build dense matrices: a state on the space $\mathcal H_A\otimes\mathrm{span}(\chi)$ is written as a coefficient matrix $X$ ($2^k\times$ rank), $(O_A\otimes O_B)X=O_AXO_B^{\mathrm T}$, so each application is just a few small matrix multiplications; the lowest $S=1$ energy is taken as the lowest eigenvalue of $H+c[(S^2-2)^2+(S_z-1)^2]$ ($c=2$, other spins are raised by at least $8J$), solved with the engine's Lanczos. It agrees with the dense algorithm on two regions of 18b to $10^{-9}$.

**Check results (the cluster H100):** all of the engine's GPU regression tests pass (`test_vector_gpu`, `test_observables_gpu`, `test_k_gpu`, `test_levels_gpu`, `test_2v_gpu`, `test_k_lean`, a test run); the energy difference between the GPU and CPU engines is $\le1.2\times10^{-11}$. The 30-site lower bound was computed once with the code before and once after the refactoring, with the same six digits; 124 s after the refactoring (178 s before), 1–7 s per region.
