Excerpt of research/(internal) §6, §8 and §10 (including §10.x-§10.z); original lines 170-182, 189-245, 268-502 (copied 2026-11-30; the original is not maintained here)

<!-- original lines 170-182 -->
## 6. Core-hours

As of 03:36, all stage-six jobs (including tests, cancelled and requeued ones) used 108 core-hours in total (sacct core count × run time). Measured time per sweep (16 threads, Davidson threshold $10^{-6}$, average over the sweeps at that bond dimension):

| | $M=1000$ | $M=2000$ | $M=3000$ |
|---|---|---|---|
| 36d, $S=0$ | 57 s (old settings) | 108 s | 195 s |
| 36d, $S=1$ | 117 s | running | |
| 48, $S=0$ | 34 s | 145 s | running |
| 48, $S=1$ | 111 s | running | |

Each $S=1$ sweep is 2–3× slower than $S=0$ at the same bond dimension.


<!-- original lines 189-245 -->
## 8. Our own GPU layer engine: 48-site results separated by momentum (night of 11-25 …)

**Engine.** The torus is written as the layer lattice of ed-compiler's layer DMRG: layers are ordered in the folded order 0, n−1, 1, n−2…, so each bond spans at most two layers. I wrote subclasses on top of the main session's frozen engine, without changing the frozen files:

- the GPU effective Hamiltonian adds the coupling between layers two apart (two grouped cuBLAS calls);
- the device-side environment update adds the skip-layer part (`DMRGFar3`, built on v3g);
- at most 12 spins per layer (`big_layers.py`).

Besides $S_z$, each state also carries the momentum K along $\mathbf a_1$ (in units of $2\pi/4$). block2 has no momentum label; this is where it cannot compete.

**Checks.**
- On 12 sites, four sectors differ from the exact values by $\le 4\times10^{-11}$.
- On 48 sites, layer-by-layer comparison: $Hv$ differs from the C library by $\le 3.9\times10^{-16}$, the environments differ from the C library by $\le 2.3\times10^{-15}$.
- The energy reported by the engine, $\langle H\rangle$ on its own environments, and $\langle H\rangle$ after saving to disk and rebuilding the environments in the host-side engine agree to 10 digits.
- In the 12-spin layers of 36d, in sectors with 1–3 flipped spins, all 6 K values give the exact values.

**Grouping of the 48-site momenta.** The 16 momenta $(k_1,k_2)\in\{0,\tfrac14,\tfrac12,\tfrac34\}^2$ are split by $K=4k_1$ into:

| Sector | Momenta contained |
|---|---|
| K=0 | Γ, one M, two Σ (Γ–M midpoint) |
| K=1 (equivalent to K=3) | two Σ, two Λ (on the Γ–K line, three quarters of the way from Γ) |
| K=2 | two M, two Λ |

The names Σ, Λ follow the Brillouin-zone inset of Fig. 2 of the original paper. The published ED computed all four momentum classes in the even-spin sector, so the exact $S_z=0$ lowest energy of each K is known: K=0 is −21.057787 (Γ), K=1 is −21.005970 (Σ), K=2 is −20.997096 (M). For odd spin only Γ and M were computed.

**Same engine, same bond dimension: how far each sector lies above its own exact lowest energy ($S_z=0$, seed 1):**

| D | K=0 (Γ) | K=1 (Σ) | K=2 (M) | K=0 minus K=2: computed / exact |
|---|---|---|---|---|
| 2000 | +0.1426 | +0.1220 | +0.1080 | 0.026 / 0.061 |
| 3000 | +0.1202 | +0.0981 | +0.0831 | 0.024 / 0.061 |
| 4000 | +0.1080 | +0.0850 | +0.0534 (last sweep still drops $1.3\times10^{-4}$) | 0.006 / 0.061 |

**Lowest triplet ($S_z=1$) values** (each rung takes the lowest over all runs; D=2000 has 3–5 independent starting states):

| D | K=0 | K=1 | K=2 | Spread between starts (D=2000, 3 new seeds) |
|---|---|---|---|---|
| 2000 | −20.76874 | −20.77645 | −20.77324 | 0.0006–0.0007 |
| 3000 | −20.78978 | −20.79791 | −20.79581 | |
| 4000 | −20.80079 | −20.80896 | −20.80685 | |

K=0 at D=4000 is 0.089 above the M-point candidate (−20.889570).

- **The truncation error differs by 0.02–0.05 between sectors.** Measured directly in the singlet sectors: K=0, which contains Γ, converges worst, and the computed inter-sector energy differences are less than half of the exact ones.
- **The differences between triplet sectors (0.006–0.008) are several times smaller than this.** Although the order K=1 < K=2 < K=0 stays unchanged from D=2000 to 4000 and the spread between starts is only 0.0007, it can come entirely from differences in sector error.
- **Therefore one cannot claim** "the lowest 48-site triplet is at Λ, which the literature did not compute". If the sector errors were equal, the order would point to Λ; the singlet calibration shows that this premise does not hold.
- **The "gap" at the same D,** $E(S_z{=}1,K)-E(S_z{=}0,K{=}0)$, is 0.141–0.149, below the candidate energy difference 0.168: the singlet error (0.108) is larger than the triplet error (about 0.089), so the cancellation goes in the opposite direction to block2.

**Comparison with block2.** Triplet: our K=1 at D=4000 is −20.80896, lower than block2 SU(2)'s −20.80104 at $M=2000$ (sweeps settled); but it is the lowest $S_z=1$ state, without a total-spin label. Singlet: block2 at $M=4000$ (intermediate value) is −20.96800, 0.018 below our −20.94977 at D=4000.

**Cost.** At D=4000 the memory pool peak is 78.5 GiB, essentially the limit of one H100; each closing sweep takes 30–43 s; one ladder from a random start to settled sweeps at D=4000 takes about 13–14 min. D=5000 does not fit in GPU memory: besides the Krylov vectors, the environments also grow as $D^2$.

**Assessment.** On 48 sites we can compute the energy of a single sector to 0.05–0.11 above the exact value (D=4000). Energy differences between momentum sectors are affected by sector-dependent errors and distorted by 0.02–0.05, so triplet momenta that differ by less than 0.01 cannot be resolved. Answering "is there a lower triplet at Σ or Λ" needs a method with sector error below 0.005. On one card this requires an effective bond dimension one order of magnitude larger, which is only possible with SU(2) symmetry or multiple cards.

Files: `gpu48.md`, `gpu48.png`, `gpu/` (records of each run); scripts `ed-compiler/explore/kagome_gap/torus/` (`torus_layers.py`, `gpu_far.py`, `far_lists.py`, `big_layers.py`, `torus_gpu.py`, `gpu_table.py`); stored states on the cluster in `states/s6torus/gpu/`.


<!-- original lines 268-502 -->
## 10. Our SU(2) layer DMRG with skip-layer coupling: 36d calibration (from the afternoon of 11-25 …)

**Code**: `ed-compiler/explore/kagome_gap/torus/su2_far.py`. On top of the main session's (j,k) layer DMRG (`su2_dmrg.py`, `su2_gpu.py`), the coupling between layers two apart is added in subclasses; those three files are unchanged. The labels on the bonds are total spin and momentum, and $D$ counts multiplets.

**Validation**: on the 12-site torus, the four sectors $S=0$, 1 and K=0, 1 differ from ED by $\le 2.6\times10^{-11}$, matched both on the host side and on the H100.

**36d, CPU ladder** (a test run–4713708, 16 cores each). Each rung first does 4 expansion sweeps, then closing sweeps at the same $D$ until the energy change is below $10^{-5}$, at most 12 sweeps. Exact value $E_0=-15.781555118$, lowest triplet $-15.617365217$ (M point, falls in K=0 and K=3), gap 0.164189901.

| $D$ (multiplets) | $S=0$ | Deviation | Drop from closing sweeps | $S=1$, K=3 | Deviation | Drop from closing sweeps | $S=1$, K=0 | Deviation | Energy difference (K=3) | Energy-difference deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| 300 | −15.40133 | +0.380 | −0.547 | −15.11413 | +0.503 | −0.161 (not stopped) | −15.12106 | +0.496 | 0.28720 | +0.123 |
| 600 | −15.66970 | +0.112 | −0.0018 | −15.41143 | +0.206 | −0.059 | −15.34952 | +0.268 (not stopped) | 0.25827 | +0.094 |
| 1000 | −15.71350 | +0.068 | −0.0005 | −15.49884 | +0.119 | −0.0013 | −15.45485 | +0.163 | 0.21466 | +0.050 |

**Current reading**:
- For $D\ge 600$ the closing sweeps bring only drops of order $10^{-3}$; the error comes mainly from insufficient bond dimension, not insufficient sweeping.
- At the same $D$ the triplet error is about twice the singlet error, so the energy difference is too high.
- The two triplet sectors K=0 and K=3, which should be degenerate, still differ by 0.044 at $D=1000$; this is the sector-dependent truncation error.
- On 36d this engine is worse than block2 at the same number of multiplets (block2 at $M=1000$: singlet +0.055, triplet +0.058). The reason is that 36d can only be written as 2 rows, so the cut of the layer engine has to cut 24 bonds.

**36d, GPU ladder (first delivery, 11-25 20:23)**. After batching the cross-layer terms, with 150 multiplets, the same seed and the same schedule, the batched and per-block GPU versions give the same final energy, and the CPU version differs from them by 0.003815 (corrected, see below); each closing sweep is 10–20× faster than on CPU (a test run, one H100 each). Each rung first does 4 expansion sweeps, then closing sweeps until the energy change is below $10^{-5}$; "closing drop" in the table is the energy drop from the closing sweeps.

| $D$ (multiplets) | $S=0$ | Deviation | Closing drop | $S=1$, K=3 | Deviation | Closing drop | Energy difference | Energy-difference deviation | Per closing sweep (singlet / triplet) |
|---|---|---|---|---|---|---|---|---|---|
| 600 | −15.66293 | +0.1186 | −0.040 | −15.42104 | +0.1963 | −0.063 | 0.24189 | +0.0777 | 9.3 / 9.9 s |
| 1000 | −15.71300 | +0.0686 | −0.0004 | −15.50293 | +0.1144 | −0.0013 | 0.21007 | +0.0459 | 11.3 / 13.2 s |
| 1500 | −15.72712 | +0.0544 | −0.0003 | −15.53912 | +0.0782 | −0.0006 | 0.18800 | +0.0238 | 13.5 / 17.1 s |
| 2000 | −15.73510 | +0.0465 | −0.0003 | −15.55397 | +0.0634 | −0.0004 | 0.18112 | +0.0169 | 16.4 / 22.9 s |
| 3000 | −15.74417 | +0.0374 | −0.0002 | −15.56819 | +0.0492 | −0.0004 | 0.17598 | +0.0118 | 24.1 / 33.2 s |

- Beyond 1000 multiplets, the closing sweeps of the same rung lower the energy only by order $10^{-4}$; the error comes almost entirely from the bond dimension.
- The errors of both sectors are still 0.04–0.05; the energy-difference deviation +0.012 is the difference of the two; the triplet error is always larger than the singlet error, so the energy difference is always too high.
- The triplet sectors K=0 and K=3, which should be degenerate, differ by 0.047 at 1500 multiplets (CPU: −15.49222 vs −15.53912).
- Compared with block2 at the same 3000 rung (corrected): gap error block2 +0.003692, layer engine +0.011791, 3.19 times as large; comparing absolute energies separately, the singlet error is 11.68 times and the triplet 7.13 times as large. 36d written as layers has only 2 rows with 24 bonds across the middle cut, which can explain why it is hard.
- **36d is kept as an accuracy test.** From 2000 to 3000 the energy difference changed by only 0.005140, while the last rung is still 0.011791 from the exact value: on the new engine this is a direct counterexample of "the change between adjacent rungs is below 0.01 while the true error still exceeds 0.01". The 48-site GPU same-rung pairing (singlet and triplet deviations each, and the residual after subtraction) has started; on 48 sites the distinction between the M-point candidate and the not yet fully checked Σ, Λ momenta must be kept.

**48 sites, GPU same-rung pairing (11-25 20:53, a test run, ran up to 2000; 3000 did not fit in GPU memory).** Reference values: exact ground state −21.057787063; for the triplet only the published M-point candidate −20.889569935 (K=0 and K=2 both contain the M point; the Σ, Λ triplets were not computed), candidate energy difference 0.168217.

| Multiplets | $S=0$ K=0 | Deviation | $S=1$ K=0 | Minus M-point candidate | Energy difference | Minus candidate energy difference | Per closing sweep (singlet / triplet) |
|---|---|---|---|---|---|---|---|
| 500 | −20.93984 | +0.1179 | −20.72354 | +0.1660 | 0.21630 | +0.0481 | 9.3 / 10.5 s |
| 1000 | −20.99678 | +0.0610 | −20.77703 | +0.1125 | 0.21975 | +0.0515 | 18.1 / 20.7 s |
| 1500 | −21.01720 | +0.0406 | −20.79685 | +0.0927 | 0.22035 | +0.0521 | 36.7 / 35.2 s |
| 2000 | −21.02775 | +0.0300 | −20.80724 | +0.0823 | 0.22051 | +0.0523 | 51.6 / 55.8 s |

**3000 cannot run** (11-25 21:25): on the two cards the GPU memory peak at the 2000 rung already reached 70.8 / 77.6 GiB; going to 3000 does not fit in GPU memory on one H100 (80 GiB), and the jobs stopped at the 2000 rung. Reaching 3000 requires moving the environments back to host memory or chunking them, which is new engine work and not yet done.

**48-site K=2 triplet** (a test run, same schedule, state stored at each rung). K=2 contains M and Λ. The energy difference uses the K=0 singlet of the same rung.

| Multiplets | $S=1$ K=2 | Minus M-point candidate | Minus same-rung K=0 triplet | Energy difference | Minus candidate energy difference |
|---|---|---|---|---|---|
| 500 | −20.70568 | +0.1840 | +0.0179 | 0.23415 | +0.0659 |
| 1000 | −20.78040 | +0.1092 | −0.0034 | 0.21638 | +0.0482 |
| 1500 | −20.80215 | +0.0874 | −0.0053 | 0.21505 | +0.0468 |
| 2000 | −20.81292 | +0.0766 | −0.0057 | 0.21482 | +0.0466 |

K=2 also does not fit in GPU memory at the 3000 rung and stopped at the 2000 rung.

**3000 rung (11-26 01:5x, a test run):** after changing the GPU memory usage (Tb chunks ≤2 GiB, O_L deduplicated, two-vector Lanczos, pool cleared after each solve), the K=2 triplet was continued from the 2000-rung stored state to 3000: $-20.82429536$, 0.0653 above the M-point candidate and 0.0114 below the 2000 rung; 8 closing sweeps, last change $-9.7\times10^{-6}$; pool reserved peak 36.8 GiB, 34 min. Stored state `states/s6su2/t48_S1K2_c3_D3000.pkl`.

Singlet $S=0$ K=0 rerun to 3000 (4716541, state stored at every rung): rungs 500–2000 are bit-for-bit identical to the original ladder; 3000 rung $-21.03826935$, 0.01952 above the exact value; pool reserved peak 37.2 GiB.

| 3000 rung | Value | Relative to reference |
|---|---|---|
| $S=0$ K=0 | −21.03826935 | +0.01952 (exact −21.057787063) |
| $S=1$ K=2 | −20.82429536 | +0.06528 (M-point candidate) |
| Same-rung energy difference | 0.21397399 | +0.04576 (candidate energy difference 0.168217) |
| Triplet minus exact singlet | 0.23349170 | +0.06528 |

The same-rung energy difference only drops from 0.21482 at the 2000 rung to 0.21397 (−0.00085), still 0.046 away from the candidate energy difference.

**The M/Λ halves of the 3000-rung K=2 triplet (11-26 04:41, a test run, CPU 16 cores 2:19; same tool and same convention as 4715910 at the 2000 rung):**

| | Weight | Energy | Relative to M-point candidate | 2000 → 3000 improvement |
|---|---|---|---|---|
| Unprojected (total) | 1 | −20.82429536 | +0.06528 | −0.01137 |
| M class ($T_2^2=+1$) | 0.504149 | −20.82561527 | +0.06395 | −0.01131 |
| Λ class ($T_2^2=-1$) | 0.495851 | −20.82295335 | +0.06662 | −0.01143 |

- Cross-check: the weights sum to 1.000000; the weighted energy reconstructs −20.8242953543, differing from the total energy −20.8242953570 by $3\times10^{-9}$ (from the 6 decimals of the weights). The energy is the same before and after conversion; $\langle T_2^2\rangle=+0.008297$; the state comes from the (j,k) engine, total spin $S=1$ exact, K=2.
- The two branches improve almost equally (Λ by 0.00012 more); the difference between the halves goes from 0.00278 to 0.00266. The drop in total energy is not one branch alone getting better.
- Computed independently with the certification-line tool (4717013, GPU, read-only): $\langle P\rangle=+0.99993$, $\langle T_2^2\rangle=+0.008297$ (bit-for-bit identical to the table above), (T,P)=(+,+) 0.50413, (−,+) 0.49583; within K=2, $P$ exchanges the two M points and the two Λ points, so it does not separate M from Λ.
- Λ weight 0.496, the reading is reliable. **Λ upper bound refreshed:** $-20.82295335$, 0.01143 below the previous upper bound $-20.81152563$; **still 0.06662 above the M candidate**, so it does not show that a Λ triplet below the candidate exists. 6.4 remains open.


K=0 triplet continued to 3000: $-20.81810642$, 0.07146 above the M-point candidate and 0.00619 above K=2 at the same rung; pool reserved peak 38.0 GiB. Symmetry of the singlet at the 3000 and 2000 rungs (certification-line tool, read-only, GPU, 4716786): $\langle P\rangle=+0.99994$, $+0.99992$, $\langle T_2^2\rangle=+0.99994$, $+0.99990$, (T,P)=(+,+) weights 0.99996, 0.99993, consistent with the exact ground state (Γ).

**Half-period translation (11-25 22:02).**

| 48-site stored state | Energy | $\langle T_2^2\rangle$ | Reading |
|---|---|---|---|
| $S=0$ K=0, 300 | −20.86887 | +0.9983 | control: exact ground state at Γ, should be +1 |
| $S=0$ K=0, 500 | −20.94283 | +0.9995 | same as above |
| $S=1$ K=2, 500 | −20.70568 | −0.0008 | about half M, half Λ |
| $S=1$ K=2, 1000 | −20.78040 | +0.0025 | same as above |
| $S=1$ K=2, 1500 | −20.80215 | +0.0047 | same as above |
| $S=1$ K=2, 2000 | −20.81292 | +0.0065 | same as above |

Jobs: 4715760, 4715876, 4715877; the control singlet comes from CPU ladder 4715766.

- Control passes: the winding-row sign $(-1)^k$ used on 48 sites is correct.
- From the 500 to the 2000 rung the K=2 triplet is always a half-and-half mixture of M and Λ, not an M-point state. So neither the difference between K=2 and the M-point candidate nor the difference between K=2 and K=0 can be counted entirely as truncation error: they include which class of state is being tracked.
- $T_2^2$ commutes with $H$, so the energy of each half is an upper bound on the lowest level of that class. Next step: compute the weights and energies of the two halves with the certification-line tool (read-only reference to `gapcert/torus_ident.py`); its $\langle T\rangle$ is an independent implementation and also cross-checks the numbers of this section.

**Weights and energies of the two halves (22:23, a test run, 1500 and 2000 rungs being computed).** The $\langle T\rangle$ computed independently by the certification-line tool is bit-for-bit identical to the table above.

| 48-site stored state | $T=+1$ weight | $T=+1$ energy | $T=-1$ weight | $T=-1$ energy |
|---|---|---|---|---|
| $S=0$ K=0, 500 | 0.99974 | −20.94416 | 0.00026 | (weight too small, not read) |
| $S=1$ K=2, 500 | 0.49960 | −20.70524 (M class) | 0.50040 | −20.70612 (Λ class) |
| $S=1$ K=2, 1000 | 0.50125 | −20.78138 (M class) | 0.49876 | −20.77942 (Λ class) |
| $S=1$ K=2, 1500 | 0.50236 | −20.80343 (M class) | 0.49764 | −20.80087 (Λ class) |
| $S=1$ K=0, 500 | 0.49971 | −20.72321 ({Γ,M} class) | 0.50030 | −20.72387 (Σ class) |
| $S=1$ K=0, 1000 | 0.50081 | −20.77758 ({Γ,M} class) | 0.49919 | −20.77648 (Σ class) |
| $S=1$ K=0, 1500 | 0.50218 | −20.79764 ({Γ,M} class) | 0.49782 | −20.79605 (Σ class) |
| $S=1$ K=0, 2000 | 0.50371 | −20.80820 ({Γ,M} class) | 0.49629 | −20.80626 (Σ class) |
| $S=1$ K=0, 3000 | 0.506631 | −20.81936514 ({Γ,M} class) | 0.493369 | −20.81681387 (Σ class) |

K=0 3000 rung (a test run, CPU 7.8 h, submitted before the acceptance of the SU(2)-native tool): the Σ-class upper bound is refreshed to $-20.81681387$, 0.07276 above the M-point candidate.

K=2 2000 rung: M-class weight 0.50323, energy −20.81430; Λ class 0.49677, −20.81153. The projected energies of all classes lie above the M-point candidate (0.075–0.083 above at the 2000 rung).

K=0 triplet at the 1500 rung $\langle T_2^2\rangle=+0.0044$, K=2 at the 1500 rung +0.0047: both sectors stay half-and-half mixtures throughout.

- The energies of the two halves differ by only 0.001–0.002, and both lie above the M-point candidate (−20.88957). The lowest Λ-class triplet $\le -20.77942$ is only an upper bound; it cannot yet tell whether Λ is above or below M.
- Consistent with the certification line's observation on U(1) states (the two K=2 halves differ by 0.0004–0.0022).
- The K=0 triplet (containing Γ, M and Σ) is measured the same way, a test run.

- From the 1000 rung on, K=2 is lower than K=0, by 0.0053 at the 1500 rung. Both sectors contain the M point; if both track the same M-point level, this difference is the sector-dependent truncation error; if K=2 tracks Λ, the difference also contains a real level difference. The half-period translation overlap below is used to separate these two cases.
- Using the lower triplet of the two sectors, the energy difference at the 1500 rung is 0.21505, 0.0468 above the candidate energy difference. This is still an "at least overestimated" in the lower-bound sense, because the true lowest triplet may be lower at momenta not computed.

- The singlet at 1500 multiplets is 0.041 above the exact value; block2 at $M=4000$ (intermediate value) is 0.090 above, and our U(1) GPU engine at D=4000 is 0.108 above. On 48 sites this engine is clearly more accurate for the singlet.
- The triplet (K=0) at 1500 is 0.093 above the M-point candidate, comparable to block2 at $M=2000$ (+0.089); the error lies mainly on the triplet side.
- So the sign of the energy-difference deviation is opposite to block2: block2 is 0.02 low, here it is about 0.05 high. Moreover, from 1000→1500 the energy difference changed by only 0.0006 and looks very stable, yet it is 0.05 away from the candidate value. This is another example of "the change between adjacent rungs is below 0.01, while the deviation is still much larger than 0.01". The sign also changes with the method, so the direction of the deviation cannot be judged from the energy difference alone.
- The K=0 sector contains Γ, M, Σ; its triplet error may differ from that of K=2 (containing M, Λ), not yet measured.

**Expectation value of the half-period translation $T_2^2$**. $T_2^2$ is a translation by two rows along $a_2$. Its eigenvalue is $+1$ on $k_2\in\{0,\tfrac12\}$ and $-1$ on $k_2\in\{\tfrac14,\tfrac34\}$. Within 48-site K=2, the M point gives $+1$ and Λ gives $-1$; within K=0, Γ and M give $+1$ and Σ gives $-1$. Procedure: the (j,k) state is written block by block, with Clebsch–Gordan coefficients, as a state of the $(S_z,k)$ layer engine, taking the $M=+S$ component (the right-end virtual spin takes $m=-S$), and RQ is done from right to left to restore orthogonal form, without truncation; then the mirror tool `edc_dmrg_mirror` applies $T_2^2$ (with 4 rows it equals chain reversal plus an in-layer translation; this mapping was checked point by point in the code). Script `ed-compiler/explore/kagome_gap/torus/su2_to_u1.py`.

24-site (2,0),(0,4) cross-check (a test run; ED a test run):

| Sector | (j,k) energy | After conversion | Difference | $\langle T_2^2\rangle$ | Lowest ED level in this sector |
|---|---|---|---|---|---|
| $S=0$, K=0 | −10.7598972374 | same | $7\times10^{-15}$ | +1.000000 | −10.759897, $k=(0,\tfrac12)$ → +1 |
| $S=0$, K=1 | −10.5000614216 | same | $9\times10^{-15}$ | +0.0007 | |
| $S=1$, K=0 | −10.4444763563 | same | 0 | +1.000000 | −10.444477, $k=(0,\tfrac12)$ → +1 |
| $S=1$, K=1 | −10.4959910794 | same | $2\times10^{-15}$ | +0.0033 | −10.495991, fourfold degenerate, $k_2$ takes all four values → mixed, between ±1 |

The two non-degenerate sectors agree with ED; the K=1 values near 0 result from mixing within degenerate levels, not from an error.

### 10.x 48 sites K=1: upper bound on the Σ, Λ triplets (11-26 16:15)

**Why K=1.** The 48-site K=1 ($k_1=1/4$) contains only Σ $(1,0),(1,3)$ and Λ $(1,1),(1,2)$, no Γ or M. Doing ground-state DMRG directly in K=1, the lowest $S=1$ is a variational upper bound on $\min(E_\Sigma,E_\Lambda)$: no $T_2^2$ constraint is needed, and the bond dimension is not shared with M (the K=2 state is half M, half Λ). Middle-bond optimisation lowers the energy by only 0.001, and the truncation scheme is even higher than the projection; neither is pursued further.

**Jobs 4718125 ($S=1$) and 4718126 ($S=0$ control), one H100 each, schedule as before (4 expansion sweeps + at most 12 closing sweeps); code main `ceb74fc`.**

| Multiplets | $S=1$ K=1 | Minus M-point candidate | Minus same-rung K=2 | $S=0$ K=1 | Minus exact value −21.005970 |
|---|---|---|---|---|---|
| 500 | −20.73292 | +0.1566 | −0.0272 | −20.86586 | +0.1401 |
| 1000 | −20.78496 | +0.1046 | −0.0046 | −20.91533 | +0.0906 |
| 1500 | −20.80558 | +0.0840 | −0.0034 | −20.93628 | +0.0697 |
| 2000 | −20.81653 | +0.0730 | −0.0036 | −20.95084 | +0.0551 |
| 3000 | −20.82855807 | +0.06101 | −0.0043 | −20.97654354 | +0.02943 |

- At the 3000 rung both runs used all 12 closing sweeps, with last changes of $-1.8\times10^{-5}$ and $-4.9\times10^{-5}$ respectively, so these are intermediate values; closing sweeps are continued from the stored states.
- $S=1$ K=1 at the 3000 rung gives a new upper bound $-20.82855807$ on the $\min(\Sigma,\Lambda)$ triplet, 0.00560 below the previous Λ upper bound $-20.82295335$, **still 0.06101 above the M-point candidate**. This upper bound does not separate Σ and Λ.
- The same-sector singlet control has an error of +0.0294 at the 3000 rung; the triplet error on the M class (2000→3000 projection) is +0.064. Given these two errors, the true value of the K=1 triplet could lie either near or below the M candidate; the current data cannot tell. 6.4 remains open.

**Continued closing sweeps and verification (11-26 16:47).** The 3000 rung continued its closing sweeps from the stored states, last change $<10^{-5}$: $S=1$ K=1 $-20.82870856$ (0.06086 above the M candidate), $S=0$ K=1 $-20.97673814$ (0.02923 above exact). Native SU(2) measurement (4718639, 4718640, H100, about 6 GB): $\langle H\rangle$ differs from the stored-state energy by $\le1.5\times10^{-14}$, $\langle T_2^2\rangle=0$ ($<10^{-18}$), and the two halves have the same energy. In K=1 the two $T_2^2$ classes $\{\Sigma(1,0),\Lambda(1,2)\}$ and $\{\Lambda(1,1),\Sigma(1,3)\}$ are related by a symmetry that commutes with $H$, so here $T_2^2$ cannot separate Σ and Λ. The mirror $P$ maps K=1 to K=3; the tool previously checked PT=TP whether or not $P$ was measured; the patch `need_P=want_P` checks it only when $P$ is measured (branch `physics/su2-t2proj`, 24-site regression test 4718641).

**Test of extrapolation (not a conclusion).** $E(D)=E_\infty+aD^{-\alpha}$, using the points with $D\ge1000$ or $\ge1500$:

| Series | $E_\infty$ minus exact value | 3000 rung minus exact value |
|---|---|---|
| $S=0$ K=0 | −0.003, −0.001 | +0.0195 |
| $S=0$ K=1 | fit diverges (closing sweeps at the 3000 rung drop 0.0075, curve not monotonic) | +0.0292 |
| M-class triplet (K=2 projection) | +0.041, +0.038 | +0.0640 |
| $S=1$ K=1 | extrapolated −20.862, −20.867 (true value unknown) | — |

For the triplet the extrapolation is still about 0.04 too high and cannot be used to draw conclusions. Same-rung comparison: $S=1$ K=1 at the 2000 and 3000 rungs is 0.0022 and 0.0031 below the M-class half of the K=2 state, but the K=1 state uses its whole bond dimension to describe one class, while the M class is only half of a mixed state, so this difference cannot be read directly as "Σ/Λ below M".

**Next step (running):** 4000 rung $S=1$ K=1, $S=0$ K=1, then $S=1$ K=2 with projection, using the same-rung M-class error as control.

**4000 rung (11-26 19:41).** Continued from the 3000-rung stored states, one H100 per run, schedule 4 expansion sweeps + at most 16 closing sweeps; projection with the native SU(2) tool (`edc_su2_sym`, branch `physics/su2-t2proj` 74bff30).

1. Raw $S=1$ variational energy minus the M-point candidate $-20.889569935$:

| State | Job | Energy | Minus M candidate |
|---|---|---|---|
| $S=1$ K=1 ($\min(\Sigma,\Lambda)$ upper bound) | 4718645 | −20.83661287 | +0.05296 |
| $S=1$ K=2 (unprojected) | 4718647 | −20.83201649 | +0.05755 |
| Λ class of K=2 ($T_2^2=-1$, weight 0.49717) | 4718707 | −20.83146919 | +0.05810 |

2. Same-rung calibration errors (exact values known): $S=0$ K=0 +0.01401, $S=0$ K=1 +0.02112, M class ($T_2^2=+1$ of K=2, weight 0.50283, $-20.83255763$) +0.05701.

3. Energy differences of K=1 (listed separately): same-rung $S=1$ K=1 minus $S=0$ K=1 = 0.148237 (within the sector, not the global gap); minus the global exact ground state $-21.057787063$ = 0.221174; minus the same-rung K=0 singlet = 0.207168.

- Convergence: the two K=1 runs and the K=0 singlet have last changes $<10^{-5}$; K=2 used all 16 closing sweeps, last $-1.2\times10^{-5}$ (close). Pool reserved peak 65–69 GiB, fits on one card; the 5000 rung would exceed it.
- Native measurement: $\langle H\rangle$ differs from the stored state by $3.6\times10^{-15}$, all checks pass; in-use peak 10.9 GB, 194 s. At submission `ops=T,P` was cut at the comma by Slurm `--export`, so only $T$ was measured ($P$ is not needed here).
- Λ upper bound refreshed: $-20.82295335\to-20.83146919$ (−0.00852), still 0.05810 from the M candidate. The K=1 upper bound $-20.83661287$ is lower, still 0.05296 away. No state lies below the M candidate; 6.4 remains open.
- Same-rung comparison (a lead, not a conclusion): K=1 triplet minus M class at the 2000, 3000 and 4000 rungs is −0.0022, −0.0031, −0.0041, the gap growing with bond dimension; Λ class minus M class is +0.0028, +0.0027, +0.0011. If the K=1 triplet had the same error as the M class (+0.057), its true value would be about 0.004 below M; but at the same rung the singlet error of K=1 is 0.007 larger than that of K=0, showing that the K=1 sector itself is harder, so the two errors need not be equal. The current data cannot tell.

**Prediction to be tested (recorded 11-26 16:39, an independent comparison forwarded by the author).** The shell model predicts a true 48-site triplet gap $\Delta_t=0.14727J$, with the lowest triplet at Σ or Λ and a total energy of about $-20.911J$ ($=-21.057787+0.14727$, about 0.021 below the M-point candidate). This is a model prediction, not a measurement; it is recorded here for comparison with later calculations. (Updated 11-26 18:29, A13.1b: the shell line has downgraded 0.14727 to an empirical prediction from an $N\ge30$ fit. If a lower Σ/Λ triplet is found later, it is judged only by its own spin, sector and variational energy, not with this prediction as the basis; the M-point candidate 0.168217 remains an upper bound on the global gap.) The currently measured $\min(\Sigma,\Lambda)$ triplet upper bound $-20.82856$ lies 0.083 above it; the upper bound by itself neither supports nor excludes it. Distinguishing requires a K=1 triplet error below about 0.02, or a Σ/Λ state near $-20.911$.

### 10.y 48-site quintet gap (P6 test ; 11-26 23:53)

The strict $S=2$ variational energy ((j,k) engine) minus the exact $E_0=-21.057787063$ is a strict upper bound on the quintet gap. P6's original prediction is $[0.454,0.554]J$, with a preregistered falsification threshold of $0.42J$.

| Multiplets | K=0 upper bound | K=2 upper bound |
|---|---|---|
| 500 | 0.5766 | 0.5832 |
| 1000 | 0.5292 | 0.5401 |
| 1500 | 0.5084 | 0.5218 |
| 2000 | 0.4967 | 0.5105 |
| 3000 | 0.4849 | — |
| 4000 | 0.4786 | — |

- Jobs: K=0 4719055 (500–2000), 4719541 (3000, 4000, continued); K=2 4719056. Last changes of the closing sweeps are all $<10^{-5}$.
- The best upper bound $0.4786J$ (K=0, 4000 rung) is still above the threshold 0.42, **P6 is not falsified**. The upper bound falls inside P6's original interval; it allows any value of the true global quintet gap below 0.4786, including below 0.42. Only K=0 and K=2 are covered (K=1, K=3 not computed); this is an upper bound, not a converged estimate of the global minimum. A 0.01J accuracy has no calibration basis and is not reported.

### 10.z 48-site distance-three probe: total weight $Q_D$ of this stored state (11-27 11:53 –)

$Q_D=\|C^z\psi_D\|^2/(16N)$, where $C^z$ is the 192-term distance-three current from §3 of the Pro round-twelve report, and $\psi_D$ is the normalised $S=0$, K=0 SU(2) stored state ($\langle T_2^2\rangle$, $\langle P\rangle\approx+1$; full Γ and $A_1$ not directly confirmed). Tool `ed-compiler/explore/kagome_gap/torus/probe_c3.py`.

| D | Stored-state energy | Minus exact $E_0$ | $\langle(C^z)^2\rangle$ | $Q_D$ | Vs previous rung | Job | Time | Memory pool |
|---|---|---|---|---|---|---|---|---|
| 200 | −20.75281 (not converged) | +0.305 | 10.923448934229 | 0.014223240800 | — | 4720159 | 12408 s | — |
| 500 | −20.93984 | +0.118 | 10.667266581773 | 0.013889670028 | −2.35% | 4720678 | 17240 s | 20.7 GiB |
| 1000 | −20.99678 | +0.061 | 10.564946166624 | 0.013756440321 | −0.96% | 4720955 | 21439 s | 76.2 GiB |
| 1500 | −21.01720 | +0.041 | 10.536235310024 | 0.013719056393 | −0.27% | 4730888 + 4730889 (24 first pairs each) | 50547 s + 53802 s | 8.4 GiB (channels in host memory, uploaded in blocks of 48) |

- **Verification:** the distance, row-sum and automorphism-invariance checks of the 192-term operator all pass; the dimer test gives $\langle t|C^z|d\rangle=-ic/2$ on 4 pairs. The contraction differs from the 24-site full vector by $2.2\times10^{-14}$. The imaginary part of the full value is about $10^{-17}$.
- **Reduction:** only the ring-direction translations are used (ring, 48 first pairs ×4), which guarantees K=0 exactly; in the orbit check the ring-direction images are bit-for-bit identical to the original pairs. The single-step translation images along $a_2$ differ by 82% and 10% at D=200 and 500, so the cell reduction that takes only unit cell 0 is not used (off by +1.1% at D=200).
- **Reading:** $Q_D$ decreases monotonically over the three rungs with shrinking steps (−2.35%, −0.96%), but the stored-state energy error is still 0.06, so this quantity has not yet stabilised in D.
- **D=1500 (11-28 09:53):** channel environments in host memory, uploaded in blocks (`PROBE_HOST_CHAN=1`, 24-site cross-check difference $2.2\times10^{-14}$, 4723330), the 48 first pairs split into two jobs; the imaginary parts of the two halves, $\mp4.4\times10^{-6}$, add up to $2\times10^{-17}$. The steps over the four rungs are −2.35%, −0.96%, −0.27%, converging; the stored-state energy error is still 0.041.
