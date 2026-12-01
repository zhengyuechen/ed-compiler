Excerpt of research/(internal) the section "Benchmark line (engine performance acceptance)"; original lines 347-473 (copied 2026-11-30; the original is not maintained here)

<!-- original lines 347-473 -->
### Benchmark line (engine performance acceptance)

- **01:36 The gpu3p/gpu3e/gpu3ge patch passed acceptance on one H100; the predicted YC6 D=2400 drop from 41 s → 31–32 s materialised, and YC8 production 1slab is about 8% faster. The production default is unchanged and the patch is not merged into the repository.** Detailed tables, commands and raw data are in `results/2026-11-26_gpu3e-accept/README.md`. Code = ed-compiler `5af17cc` + patch (sha256 `0a58ebfe…`), standalone the cluster copy `edc/gpu3e_accept/`; 4 cores, `OPENBLAS_NUM_THREADS=1`, alternating on the same card.
  - **Correctness:** against 18-spin ED, all five versions have D=512 error $2.4$–$2.8\times10^{-11}$; the patch's own tests all pass on the card. On 857 real D=2400 heavy blocks, gpu3e keeps exactly the same number of states as the reference, the maximum subspace angle is $3.9\times10^{-6}$, and the truncation error exceeds the optimum by $\le6\times10^{-15}s_0$.
  - **YC6 60 spins (4716522, 3 seeds × S_z=0/1):** full run S_z=0 40.8 → 31.7 s, S_z=1 45.1 → 36.1 s, each pair faster by 8.4–10.1 s (v3g seed spread ≤3.6 s); process wall clock to $3\times10^{-5}$ faster by 4.0–5.3 s per pair; moves 20 → 11 s. No difference in final energy (difference $\le4\times10^{-7}$), true residual (3–8% of tolerance) or GPU memory (in-use peak 11.4/11.5 GiB). Cold start costs about 5 s extra in both versions.
  - **Breakdown:** mostly from the thread pool. No pool 38.1 s, pool with SVD kept 32.8 s, everything 32.5 s (v3g 40.9 s).
  - **YC8 56 spins (4716547, production 1slab vs pooled 1slab, 2 seeds × 2 S_z):** each pair faster by 6.9–9.1 s (92–101 → 85–92 s), moves 16–17 → 9–10 s. For S_z=0 the two seeds' full runs differ by 8.6 s, more than the lead in one of the pairs, so by the literal D45 criterion this item does not clear the bar. The remaining YC8 time is mainly in the slab kernel, 39 s.
  - **Device decomposition path (v3d/gpu3gd):** the unexplained extra tens of seconds on first run in have been traced: it is the first JIT compilation of the CUB reduction kernel (`cupy_cub_all_pass*`), about 51 s this time, and it no longer appears once the persistent cache is in place. v3d has no tail correction; in the $\alpha=10^{-6}$ sweep it gets the truncation count wrong in 8 blocks, with angle 0.61, so it is not suitable as the default.
  - **Block size and routing (probe 4716607):** the largest $n$ of the heavy blocks falls in 192–384; $n<96$ suits the host thread pool, and for $n\ge192$ the device is about 3× faster (single-thread ratio). Hybrid routing at D=2400 saves only about 1.5 s on a full run, below the seed fluctuation, so it is not implemented for now; to be measured again at D=3600/4800.

- **06:00 YC8 single-slab lookup table (LUT) experiment: the kernel is 45% faster and passes the preregistered criterion; but the host table build takes 10.6–15.9 s per round, so a whole round is only 0.5–6.1 s faster. The production default is unchanged.** Detailed tables and raw data are in `results/2026-11-26_yc8-slab-lut/README.md`. The code is at `41d66c0` on ed-compiler branch `slab-lookup`, adding only the optional classes `1slablut` and `1slablutsplit`. The previous step's segment timing is in `results/2026-11-26_yc8-slab-split/` (4716942, 4716960: slab 39.2 s, ring band 93%, left and right builds about 2e-11 s per output).
  - **Bit-by-bit check (4717142, H100):** 820 PASS, 0 FAIL. The vectorised table is byte-for-byte identical to the loop reference table; for every solve, each layer's SL and SR are bit-identical to the original kernel; 1slab and the two lookup-table versions have identical energies, true residuals, product counts and trajectories.
  - **Three pairs on the same card (4717143, YC8 D=2400, A B / B A / A B):** slab 39.20 → 21.58 s, all three pairs down 45.0%. All 8 runs agree with the 4716533 reference, and the nine-segment reconciliation passes. Left build per output $2.0\times10^{-11}\to1.0\times10^{-11}$ s, thread utilisation 97–99%; right build $2.2\times10^{-11}\to1.2\times10^{-11}$ s, utilisation 74–77% (narrow labels leave threads idle).
  - **The host table build eats most of the gain:** 187 Products per round, `lut_build` totals 10.6, 14.3, 15.9 s, warm-up round 22.0 s; each sweep grows with D and the rounds are not stable; upload adds 0.95 s. Whole round 100.5–100.9 → 94.5–100.4 s. Excluding the table build, about 84 s (−16%). Possible next steps: move the table build onto the device, or reuse tables across solves; pack the narrow labels on the right side. None of these done yet.

- **02:21 The 48-site K=2 triplet reached the 3000 rung; the projection is now computed on the CPU.**
  - **3000 rung (4716540, H100, 34 minutes):** $-20.82429536$, 0.0653 above the M-point candidate and 0.0114 below the 2000 rung; 8 closing-sweep passes, last change $-9.7\times10^{-6}$; pool reserved peak 36.8 GiB (the ladder log records only the reserved amount).
  - **Singlet:** rungs 500–2000 are bit-identical to the original ladder, pool peak at the 2000 rung 18.3 GiB (originally 70.77); the 3000 rung is running.
  - **Projection:** the certification-line tool `su2_parity.py device=gpu` (read-only call, a test run) ran out of GPU memory at the H insertion of the 3000 rung (`pair_dev` keeps the layer cache on the card, reaching 81.8 GB). Switched to `su2_to_u1.py project` to compute the two halves of $T$ on the CPU (4716770, 16 cores; reason: the existing GPU measurement does not fit at the 3000 rung, and the hot spot worth porting is the layer cache of `pair_dev`).
  - **Left for the certification line:** stored states `states/s6su2/t48_S1K2_c3_D3000.pkl`, `states/s6su2/t48_S0K0_s_D{500,1000,1500,2000,3000}.pkl`; projection output `logs/s6/u6-pj-48K2-3000-4716770.out`.

- **03:32 Night shift continues (/night).**
  - **4716770 (CPU 16 cores, projection of the K=2 triplet at the 3000 rung):** has run 1:10. Conversion check: $-20.8242953570$ identical before and after; $\langle T_2^2\rangle=+0.008297$ (M weight about 0.50415, Λ about 0.49585). The energies of the two halves (two $H$ insertions) are still being computed; the same kind of job at the 2000 rung took 2734 s. Collect from `logs/s6/u6-pj-48K2-3000-4716770.out`.
  - **Running at the same time:** 4717013 (GPU, $P$, $T$ weights of the K=0 and K=2 triplets at the 3000 rung, certification-line tool read-only, no energies), 4717014 (CPU, energies of the two $T$ halves of the K=0 triplet at the 3000 rung, for the Σ upper bound).

- **04:41 4716770 collected: M/Λ halves of the K=2 triplet at the 3000 rung (REPORT.md section 10).** M weight 0.504149, energy $-20.82561527$ (0.06395 above the candidate); Λ weight 0.495851, energy $-20.82295335$ (0.06662 above); unprojected $-20.82429536$. Weights sum to 1, weighted reconstruction differs by $3\times10^{-9}$. From 2000→3000 both branches improve by about 0.0113 (Λ $-0.01143$, M $-0.01131$). **Λ updates the upper bound to $-20.82295335$ (previously $-20.81152563$), still 0.06662 short of the M candidate; 6.4 stays open.** Output for the certification line: `logs/s6/u6-pj-48K2-3000-4716770.out`; stored states `states/s6su2/t48_S1K2_c3_D3000.pkl`, `t48_S1K0_c3_D3000.pkl`, `t48_S0K0_s_D{500..3000}.pkl`; parity output `out/s6su2/parity/par_48_S0K0_D3000.json`, `par_48_S1K0_D3000.json` (4717013 running).

#### 06:30 SU(2)-native symmetry projection (benchmark line)

- Branch `su2-sym`, measurement code `dd4a5a5`, README `b7af4b0`, not merged into main.
- Entry point: `edc_su2_sym.py STATE.pkl out=… device=gpu`.
- ⟨1⟩, ⟨T⟩, ⟨P⟩, ⟨PT⟩, ⟨H⟩, ⟨HT⟩ are contracted entirely on (2j, k) multiplets, without expanding into 12273 U(1) states.
- All three checks pass:
  - 24 sites against the U(1) tool and the explicit full vector: a test run, 485 items, maximum difference 1.2e-13.
  - 48 sites D=500 against the archived full precision: a test run, difference ≤ 1.8e-14.
  - 48 sites D=2000: a test run, results within the archived printed digits.
- K=2 at the 3000 rung (a test run, one H100, measurement 201 s; GPU memory in-use peak 5.73 GiB, pool reserved peak 5.77 GiB):
  - M half: w 0.504148705, E −20.8256152725.
  - Λ half: w 0.495851295, E −20.8229533544.
  - ⟨P⟩ 0.99993259.
  - Agrees with CPU a test run.
- K=0 at the 3000 rung:
  - Two halves: w 0.50663 / 0.49337, E −20.8193651403 / −20.8168138670.
  - For the comparison with 4717014 see the next item.
- Recorded in `results/2026-11-26_su2-sym/README.md`.
- 11:36 addendum: CPU a test run (K=0 3000, 8 h 12 min) produced numbers, agreeing with 4717180: ⟨T⟩ differs by 6.5e-17, the two half energies differ by −3e-10 / 3e-9 (CPU side prints 8 digits), weights agree to 6 digits.

- **14:36 SU(2)-native $T_2^2$ projection passed acceptance; 30-site LSM partner gap.**
  - **Native projection:** acceptance of `edc_su2_sym.py` written by another branch, branch `physics/su2-t2proj`, commit `559decf`. 24-site job `4718035` passes in full. For 48 sites $K=2$ at rungs 500, 2000, 3000 (`4718050`, `4718051`), the absolute differences of the projected energies from the U(1) full-precision reference are all $\leq 2.5\times10^{-14}J$, and they agree with the CPU archives `4715910`, `4716770` within printed precision. `check48.py` still reports isolated `FAIL`s against the full-precision reference; the corresponding differences and the item-by-item check are in `explore/kagome_gap/torus/su2sym/ACCEPTANCE.md`. The 3000-rung job took 3 min 23 s, in-use GPU memory peak at the $H$ insertion 6.16 GB; the CPU reference took 2 h 19 min.
  - **30 sites $(2,1),(-2,4)$:** $k_0=\pm(0.6,0.8)$, $E_0/J=-13.15431894847017$. Taking the plus sign, $k_0+Q=(1.6,0.8)$, where the lowest singlet energy is $-13.149526478468426J$. The lowest triplet is at $\Gamma$, $\Delta_t/J=0.1528555364$, $\delta_\pi/J=0.0047924700$, $\delta_\pi/\Delta_t=0.031353$ (18b gives 0.140417, 24 gives 0.332236, 36c gives 0.064130). Results in `results/2026-11-26_lsm30/`.
  - **A10:** `notes/analytic-stages.md` has withdrawn the claim of a shared cross-shape coefficient 0.032; the two-dimensional asymptotic law remains open.

- **14:48 6.4: 48-site K=1 triplet (the sector with Σ, Λ and no M) started.**
  - **Method:** 48-site K=1 ($k_1=1/4$) contains only Σ $(1,0),(1,3)$ and Λ $(1,1),(1,2)$, with no Γ or M. Plain ground-state DMRG here makes the lowest $S=1$ a variational upper bound on $\min(E_\Sigma,E_\Lambda)$, with no need for a $T_2^2$ constraint, and the bond dimension is not shared with M. The middle-bond optimisation (only 0.001 lower) and the truncation scheme (before , actually higher) are not pursued further.
  - **Control:** $S=0$ K=1 in the same sector with the same schedule; exact lowest singlet $-21.005970$ (Σ, published).
  - **Jobs:** 4718125 ($S=1$ K=1), 4718126 ($S=0$ K=1), one H100 each, 500→3000, stored states for each rung `states/s6su2/t48_S1K1_D*.pkl`, `t48_S0K1_D*.pkl`; code main `ceb74fc` (su2_far.py md5 94cd61fc).

- **16:16 6.4: the K=1 triplet at the 3000 rung gives a new Σ/Λ upper bound (REPORT.md §10.x).**
  - $S=1$ K=1: $-20.82855807$, 0.00560 below the previous Λ upper bound $-20.82295335$ and 0.06101 above the M-point candidate; 0.0043 below K=2 at the same rung. The upper bound covers both Σ and Λ and does not distinguish them.
  - Control $S=0$ K=1: $-20.97654354$, 0.0294 above the exact $-21.005970$; the M-type triplet projection is 0.064 high at the 3000 rung. Given these two errors, the true value could be near M or below it; they cannot be told apart.
  - Both used all 12 closing sweeps at the 3000 rung (intermediate values); continued closing sweeps 4718525, 4718526; afterwards check H and $T_2^2$ with `edc_su2_sym`.
- **16:39 6.4 prediction awaiting test (independent comparison):** the shell model predicts a true 48-site triplet gap of $0.14727J$, with the lower candidate in Σ or Λ, total energy about $-20.911J$, about 0.021 below the M candidate. Recorded in REPORT.md §10.x and marked as awaiting test; the current K=1 upper bound $-20.82856$ lies 0.083 above it, so no comparison is possible yet.
- **16:47 6.4 free exploration ("start free exploration now, submit GPU jobs yourself").** After the continued closing sweep at the 3000 rung, $S=1$ K=1 is $-20.82870856$ (0.06086 above the M candidate), control $S=0$ K=1 error 0.02923; the native measurement confirms $\langle H\rangle$ (difference $\le1.5\times10^{-14}$), $\langle T_2^2\rangle=0$ (in K=1, $T_2^2$ cannot separate Σ/Λ). Power-law extrapolation is still 0.04 high on the M type, so no conclusion is drawn; K=1 extrapolation −20.86~−20.87. Running: 4000 rung K=1 triplet 4718645, singlet 4718646, K=2 triplet 4718647 (queued). Details in REPORT.md §10.x.

#### 18:10 Triplet-source measurement entry point `edc_triplet_source.py` (benchmark line section 15 tool)

- **Code:** `8e02e7a` on branch `triplet-source`, not merged into main. Ledger `3801260`.
- **Entry point:** input a torus plus a rule defined by lattice position; output:
  - source norm², momentum weights;
  - $R_L$, $w_{\min}$ (projection onto the entire degenerate level of the lowest triplet);
  - Krylov cross-check;
  - region record: whether the region wraps around through the periodic boundary on the torus and touches itself.
- **Acceptance status:**
  - The second check (probe recovery) and the third check (frozen rule measured on two tori) are complete.
  - Rerun of the first check 4718730 (finished 18:46): 1806 passed, 0 failed. All three checks pass.
  - Previous round 4718410: 1718 passed, 4 failed, all 18b GPU source norm², relative difference $1.2$–$1.8\times10^{-10}$. The cause is the first-order error of the engine's singlet eigenvector, which the $\|S_i^+s\|^2=1/2$ sum rule measures directly. Since then tolerances are split into two classes, first-order and second-order quantities.
- **Probe recovery:**
  - The ten-site probe of section 15 of the original report can be recovered: lower bound $0.3607978407324932$ bit-identical to the archive, coefficients from the two seed sets differ by $1.1\times10^{-9}$, the optimum is unique (0.033 from the second solution).
  - The coefficients are ill-conditioned: condition number $8.8\times10^8$, and 72% of $\|O\|_F^2$ lies in Schmidt directions with $w<10^{-6}$.
- **The two rows after freezing the seed-5 probe:**

  | Torus | $R_L/J$ | $\Delta_t/J$ | $w_{\min}$ | Region |
  |---|---|---|---|---|
  | 30 $(2,1),(-2,4)$ | 0.360797841 (difference from archive $-6.0\times10^{-15}$) | 0.152856 | $3.706\times10^{-4}$ | wraps around through period $(2,1)$, 14 internal bonds |
  | 24 $(1,2),(-3,2)$ | 1.234958755 | 0.207829 | $1.856\times10^{-4}$ | open, 12 bonds, same as the infinite lattice |

  - The two rows from the seed 11 coefficients differ from the table above by $\le6.5\times10^{-11}$.
  - Among the tori with existing ED, 12 sites cannot hold this rule (sites coincide), 18b can hold it but likewise wraps around, so only 24 sites is open.
- **Time:** 30 sites 3.5 minutes on one H100, 26 GB GPU memory; 24 sites 5 seconds.
- **For the author to choose:** to get a probe comparable across tori, either switch to a region that is open on both, or truncate the small-Schmidt-weight directions.
- **19:15 Saved-level reuse (`40c4440`):** with `save=DIR`, later rules on the same torus read the lowest singlet and lowest triplet directly instead of redoing ED. Same rule on 30 sites: job wall clock 3 min 47 s → 1 min 00 s, nvidia-smi peak 26181 → 18743 MiB, $R_L$, $w_{\min}$, norms and momentum weights bit-identical. The two files total 6.0 GB, at the cluster `tsource/runs/save30/states30/`.
- Detailed tables, reproduction commands and raw output in `results/2026-11-26_triplet-source/README.md`.
- **18:29 A13.1b update (relayed by the author):** the shell line has downgraded $0.14727J$ to an empirical prediction from an $N\ge30$ fit. Any lower Σ/Λ triplet found from now on is judged only by its own spin, sector and variational energy; the M-point candidate $0.168217J$ remains the upper bound on the global gap. REPORT.md §10.x has been synced.
- **19:41 6.4: 4000 rung collected (REPORT.md §10.x).** Raw $S=1$ minus the M candidate: K=1 +0.05296 ($-20.83661287$), K=2 +0.05755, Λ type +0.05810 (Λ upper bound updated to $-20.83146919$). Calibration errors: $S=0$ K=0 +0.01401, $S=0$ K=1 +0.02112, M type +0.05701. Within the K=1 sector, triplet minus singlet 0.148237; minus the global exact ground state 0.221174. No state below the M candidate; the K=1 triplet is 0.0041 below the M type at the same rung (growing with bond dimension from 0.0022), only a lead. Running: K=0 triplet at the 4000 rung.
- **20:08 Analytic line P6 test: 48-site quintet gap.** There is no 48-site $S=2$ among the existing stored states and jobs. Approach: the (j,k) engine directly solves for a strict $S=2$ variational state; the energy difference $E_{\rm var}(S{=}2)-E_0$ ($E_0=-21.057787063$ exact) is a strict upper bound on the quintet gap; an upper bound below $0.42J$ in any single sector refutes P6 (original prediction $[0.454,0.554]J$). Jobs 4719055 (K=0), 4719056 (K=2, queued behind 4718907), 500→2000, stored states for each rung `states/s6su2/t48_S2K*_D*.pkl`; the account's 8 cards are full, queued.
- **20:57 Distance-three probe tool and quintet progress.**
  - **Probe tool** `ed-compiler/explore/kagome_gap/torus/probe_c3.py`: constructs the 192-term $C^z$ following §3 of the twelfth-round Pro report, mapped onto our 48-site numbering. Checks: 192 pairs, 8 terms per site, signed row sums 0, distance on our graph all 3 (the other neighbour convention gives distances 2, 4, 5 and is excluded), invariant under 60 random automorphisms and all translations; dimer test $\langle t|C^z|d\rangle=-ic/2$ holds bit-for-bit on 4 pairs. Contraction: (S_z,k) layer basis, single-site operators split into components by momentum shift, first pair + channel environment. 24 sites, 40 random pairs of operators against the full vector: $\|C^z\psi\|^2$ differs by $2.2\times10^{-14}$.
  - **Simplified contraction comparison**: on a D=200 singlet (CPU 4719476, newly computed), all three of full (192 first pairs), ring (48, using only ring-direction translations, exactly guaranteed for K=0) and cell (12, additionally using the $a_2$ translation) are measured (4719477, CPU). The GPU is kept for the quintet.
  - **Quintet K=0**: $S=2$ variational energy minus exact $E_0$ gives upper bounds 0.5766 (500), 0.5292 (1000), 0.5084 (1500), still above $0.42J$.

#### 21:47 YC8 two-level excitation solve: two levels from one replay (benchmark line)

- **Code:** ed-compiler branch `joint-replay`: `dcb44bb`, `05b8ea5`, `bd36830`, not merged into main.
- **Approach:** previously each of the two levels replayed Lanczos once; now there is only one replay. Each basis vector is copied to the host and accumulated into both results at the same time (in host memory, 6.16 GB each); the copy and accumulation run in parallel with the product. The original path is kept as `replay=separate`.
- **Check (4718985, YC8 D=120):** 178 PASS, 0 FAIL.
  - With summation on the card, the vectors and true residuals are bit-identical to the original path; with summation on the host the vectors differ relatively by \times10^{-16}$.
  - Products 272→137 (2 levels), 408→138 (3 levels).
- **Production scale (4718986 vs 4718052, same D=1560 state, same parameters, same engine, only the branch files swapped in):**
  - Levels 0.16459277659197766, 0.1690436334775693, exactly the same as 4718052; true residuals .87\times10^{-8}$, .25\times10^{-6}$, relative difference about ^{-10}$.
  - Two-level solve **7,606 → 5,560 s (−26.9%)**, products 935 → 623.
  - GPU memory: nvidia-smi 75,955 → 70,095 MiB (the replay phase no longer holds an extra vector); in-use 72.6 → 66.8 GB.
  - Single level 337 → 227 s.
- **Not fully on target:** during the two-level replay phase the main thread waited 471.5 s in total (1.5 s per step). The background work itself needs only 2.3 s per step, yet it did not fully overlap with the 8.1 s product; the cause is still to be found. With full overlap it would be about 5,090 s (−33%).
- **Host memory:** peak 49.5 GB (limit 64 GB).
- Detailed tables, reproduction commands and raw data in `results/2026-11-26_yc8-joint-replay/README.md`.

#### 22:49 YC8 single-slab lookup table: table build moved to the GPU (benchmark line; option B, to which the author replied "OK")

- **Step one, repeat rate:** of 187 local solves, 67 have a table identical to an earlier one, but that saves only 26% of the table-build time (2.77 s of 10.54 s). The most expensive layers 2, 4, 6 start repeating only after the 9th sweep, so per the plan the table build was moved to the GPU instead.
- **Step two, GPU table build (`lut-reuse` branch `f49d5dd`, optional version `1slablutdev`):**
  - Check 4719872: all 1001 pass. The GPU-built table is byte-for-byte identical to the host version; energies, residuals and trajectories are identical to `1slab`.
  - Whole-round acceptance 4719873 (three rounds ABC, CAB, BCA): all criteria pass. Full run `1slab` 99.7–100.2 s → `1slablutdev` 82.5–83.0 s (−17.2%); table build 10.5–11.4 s → 0.28–0.29 s; GPU memory unchanged.
  - Production default unchanged, not merged into main.
- Detailed tables in `results/2026-11-26_yc8-lut-reuse/README.md`.

- **23:53 Quintet K=0 up to the 4000 rung (REPORT.md §10.y):** upper bounds 0.4967 (2000), 0.4849 (3000), 0.4786 (4000); K=2 up to the 2000 rung 0.5105. Still above $0.42J$, P6 not refuted; A13.1c status unchanged (no reliable upper bound below the threshold yet). GPU timing of the vectorised probe version 4720159 (einsum replaced by tensordot).
