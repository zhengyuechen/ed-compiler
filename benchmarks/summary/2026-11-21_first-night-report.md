# Tonight's exploration: ED operator compiler (2026-11-21 night)

delegation in his own words: "Explore on your own tonight, don't stop; if you find it slow you can also improve the algorithm language itself", later adding "don't just use the mac, look at ris".
The reasons and raw numbers for each step are in `LOG.md` in the same directory; this is the summary.

## In one sentence

A small compiler that "first analyzes the structure of the Hamiltonian, then generates specialized code", on the same model with the same convergence criterion, computes ground-state energies, compared with XDiag (published 2025, latest version 2026-10),
6–20× faster (CPU), and the more cores there are the better it uses them; with the same compiler emitting CUDA, one H100 computes, in about 5 seconds, the ground state of the 6×6 square-lattice Heisenberg model (2.52×10^8 dim),
the Lanczos for the half-filled Hubbard chain L=18 (23.6×10^8 dim) takes 39 seconds, the 38-site ring (9.3×10^8 dim) at the true ground-state momentum takes 80 seconds,
the 40-site square lattice (8.6×10^8 dim, full space 1378×10^8 states) takes about 8 minutes, and the 5×8 result agrees with the value in a 2026 paper using an independent GPU code.
All energies match exact values, independent dense calculations, XDiag, or the finite-size formula of conformal field theory.

![summary](summary_2026-11-21.png)

Figure: (a) Ring L=32, momentum 0 (1878×10^4 dim), time per Lanczos step on one 64-core the cluster node versus thread count; the dashed line is one H100. (b) 36 sites,
total time from start to the ground-state energy (including preparation). (c) Hubbard at half filling, U/t=8 (1.66×10^8 dim), time per Lanczos step. All vertical axes are logarithmic.

## What the compiler does

1. The user only writes "which sites interact and how" (Heisenberg, XXZ, magnetic field, arbitrary couplings; or Hubbard hopping and U).
2. The compiler splits all bonds into a few groups, in each of which every site is a "start point" at most once; then the action of one group of bonds on the whole bit string can be written as **a few shifts plus masks**.
   The ring needs only 1 group with 2 shifts; the square lattice 2 groups with 3 each; arbitrary random couplings are also split automatically. Symmetry operations (translations) are also written as shifts plus masks in the same way.
3. It generates C (OpenMP) or CUDA source and compiles it at run time; Python only describes the model and checks convergence at each Lanczos step.
4. For several structures it can recognize, it generates dedicated kernels:
   - **Two-half blocking**: split the sites into a front half and a back half, so the basis naturally arranges into "rows"; flips that only touch the back half become whole-row additions (contiguous reads and writes), reducing random memory access.
   - **Solving a family together**: H = H_A + λH_B is solved at K values of λ simultaneously; one random read serves K problems at once.
   - **Hubbard spin tensor product**: up-spin hopping becomes whole-row additions, down-spin hopping stays within a row, U is elementwise.
   - **Autotuning**: it generates several kernels at once, measures once or twice, then picks the fastest by "setup cost + expected iterations × time per step", and checks memory.

## Results

### Correctness
- Ring, J1-J2 ring (exact value −3L/8 at the Majumdar–Ghosh point), 4×4 square lattice (−11.228483208428), random couplings plus random fields, Hubbard (compared with a dense Fock-space calculation built independently with a different fermion ordering,
  including the signs at periodic boundaries): all agree to within 10⁻¹². Run on both the Mac and the cluster (gcc).
- 36 sites: CPU and GPU energies agree to 10 digits; 6×6 square lattice −0.67887215 per site, agreeing with Schulz, Ziman, Poilblanc (cond-mat/9402061)
  Table 2, −0.678872 (the table value was obtained by a subagent reading the abstract, not checked word for word against the original table). XDiag independently computes −24.439397399299 (ring 36: −15.976235822052),
  agreeing with ours to within 10⁻¹¹.
- Correction: in chat I once quoted from memory a value for 6×6, "−24.4393969"; I cannot find a source for it, and its 7th digit also disagrees with our result; withdrawn.

### Comparison with XDiag (same model, same convergence criterion 1e-12, same machine; XDiag with default settings)

Total time (preparation + Lanczos):

| Model | Dimension | Machine | Ours | XDiag | Ratio |
|---|---|---|---|---|---|
| Ring L=26, no symmetry | 1040×10^4 | Mac 8 threads / 1 thread | 1.3 s / 5.6 s | 19.9 s / 112 s | 15× / 20× |
| Ring L=32, k=0 | 1878×10^4 | Mac 8 / 1 | 7.1 s / 17.6 s | 71 s / 249 s | 10× / 14× |
| Square lattice 4×8, k=0 | 1878×10^4 | Mac 8 / 1 | 14.4 s / 43.6 s | 86 s / 262 s | 6× / 6× |
| Ring L=32, k=0 | 1878×10^4 | the cluster 64 cores | 2.4 s | 41.4 s | 17.6× |
| Square lattice 4×8, k=0 | 1878×10^4 | the cluster 64 cores | 3.1 s | 49.8 s | 16× |
| Ring L=28, no symmetry | 4012×10^4 | the cluster 64 cores | 2.6 s | 38.0 s | 14× |
| Hubbard chain L=14 half filling | 1178×10^4 | Mac 8 / 1 | 1.9 s / 7.1 s | 17.4 s / 82 s | 9× / 12× |
| Hubbard chain L=16 half filling | 1.66×10^8 | the cluster 64 cores | 17.9 s | 210.7 s | 11.8× |
| Ring L=36, k=0 | 2.52×10^8 | the cluster 64 cores | 41.7 s | 516 s | 12.4× |
| Square lattice 6×6, k=0 | 2.52×10^8 | the cluster 64 cores | 68.9 s | 798 s | 11.6× |
| Hubbard 4×4 half filling | 1.66×10^8 | the cluster 64 cores | 18.4 s | 186.7 s | 10.1× |

### Do more cores make it faster (your original question)
Ring L=32 k=0, per Lanczos step: 1 thread 960 ms, 8 threads 157, 16 threads 84, 32 threads 52, 64 threads 35 (1→64 27× faster, 8→64 still 4.5× faster).
XDiag 64 threads 539 ms. So "no further speedup beyond 8 cores" is not a hardware necessity but a code problem: it only stalls at 8 cores when there is a lot of random memory access and not enough parallel work per step.

### GPU (one H100, double precision)
| Model | Dimension | Per Lanczos step | Whole Lanczos run | Total time (including preparation) |
|---|---|---|---|---|
| Ring L=32, k=0 | 1878×10^4 | 2.6 ms | 0.13 s | 1.3 s |
| Ring L=36, k=0 | 2.52×10^8 | 36 ms | 2.2 s | 3.9 s |
| Square lattice 6×6, k=0 | 2.52×10^8 | 80 ms | 3.3 s | 4.9 s |
| Hubbard 4×4 half filling | 1.66×10^8 | 23 ms | 2.5 s | 3.0 s |
| Hubbard chain L=18 half filling | 23.6×10^8 | 192 ms | 38.6 s | 39 s |

The preparation stage (finding representatives, building orbit tables) was also moved to the GPU: 36 sites went from 33–38 s down to 1.0–1.2 s.

### General momentum (CPU and GPU)
Any translation momentum can be computed (complex vectors, 1 extra byte per entry in the table for the translation index, orbits whose character on the stabilizer is not 1 are removed). Compared sector by sector with dense diagonalization,
and with a "full space plus projected Lanczos" that does not rely on symmetry tables: all agree (≤1.5×10⁻¹³ and 10⁻¹⁰). Physics check: the Heisenberg ring's
lowest Sz=1 energy at each momentum (figure below); for L=32, the 34 sectors take, on one H100, 49 s in total; the gap at k=π is 0.1827 (L=24), 0.1382 (L=32), both about 4.4/L.

![dispersion](dispersion_2026-11-21.png)

Figure: lowest Sz=1 excitation energy of the Heisenberg ring versus momentum; the gray line is the L→∞ des Cloizeaux–Pearson result (π/2)|sin k|.

### Memory-saving version (to go beyond 36 sites)
No orbit table is stored; after each flip the representative is found on the fly under all translations, then the index is looked up with a bitmap plus prefix counts (about 1.5 bits/state):

| Model | Table-lookup version: per step / GPU memory | Memory-saving version: per step / GPU memory |
|---|---|---|
| Ring L=36, k=0 | 36 ms / about 45 GB | 199 ms / 3.5 GB |
| Square lattice 6×6, k=0 | 80 ms / about 45 GB | 615 ms / 3.5 GB |

GPU memory drops to about one thirteenth, 5.5–7.7× slower, still faster than XDiag on 64 cores by 25–27×.

**38 sites** (ring L=38, k=0 sector, 9.3×10^8 dim; full Sz space 353×10^8 states, the table of the table-lookup version would need 141 GB): one H100 with the memory-saving version, preparation 2.2 s,
67 Lanczos steps 54 s, GPU memory 13 GB; a 64-core CPU with the table-lookup version, preparation 15 s, Lanczos 167 s, peak memory 180 GB. The two energies are identical
(−16.744420923703). Note that the ground state of an L=4n+2 ring is at k=π, so this is the lowest energy in the k=0 sector, not the ground state; the same holds for the L=34 entry.
The memory-saving version also does arbitrary momentum (agrees with the table-lookup version on all small systems and all momentum sectors to within 4×10⁻¹⁵). Using it for **the true ground state of L=34 (k=π)**:
E0 = −15.0912964657 (per site −0.44386166), on one H100, 4.4 s. **The true ground state of L=38 (k=π)**: E0 = −16.861318463816 (per site −0.44371891), complex vector of 9.3×10^8 dim, on one H100 preparation 2.5 s,
Lanczos 61 steps 77 s.

Physics check: conformal field theory gives the per-site ground-state energy of the periodic Heisenberg ring as e∞ − π²/(12L²), e∞ = 1/4 − ln 2.

| L | Prediction | Ours |
|---|---|---|
| 34 | -0.443859 | -0.4438617 |
| 36 | -0.443782 | -0.4437843 |
| 38 | -0.443717 | -0.4437189 |

The differences are of order 10⁻⁶, exactly the size of the logarithmic corrections known for this model.

### Point-group symmetry (only a few more permutations needed)
The compiler already accepts an arbitrary set of site permutations, so for Γ-point A1 (the sector of the 6×6 ground state) one only needs to compose the 36 translations and 8 point-group operations into 288 permutations and hand them over.
4×4: dimension 822 → 153, energy unchanged. 6×6 (one H100, table-lookup version): dimension 2.52×10^8 → 3157×10^4, Lanczos 3.3 s → 0.64 s, energy −24.439397399304;
but the preparation stage has to try 288 operations per state, going from 1 s to 10 s, so the total time of a single run is actually longer. The point group only pays off when computing many things in the same sector.
On a 64-core CPU, the same 6×6 with point group: preparation 9.2 s, Lanczos 8.7 s, 18 s in total (69 s with translations only, XDiag 798 s), peak memory 35.5 GB.
The memory-saving version was at first unsuited to large groups: each flip had to try 288 transformations; for 6×6 with point group, 7.1 s per step. Improvement: each point-group operation is done only once, and translations are obtained by repeatedly applying "one translation step"
(one step needs only two shifts), bringing 6×6 down to 0.78 s per step (9× faster), GPU memory 1.8 GB, energy unchanged. For 40 sites see below.
**40 sites (one H100)**: 4×10 square-lattice Heisenberg, Γ-point A1 sector (translations plus 160 symmetry operations), dimension 8.63×10^8, full Sz space 1378×10^8 states.
Preparation 10 s, 47 Lanczos steps 417 s (8.9 s per step), table plus vectors about 30 GB GPU memory; E0 = −27.394691349567 (per site −0.6848673).
There is no independent reference value at this size; the same code agrees with the table-lookup version and XDiag on 4×4, 4×6, 4×8, 6×6, and the per-site energies of the width-4 series converge monotonically
(−0.70178, −0.68969, −0.68627, −0.68487). For context: arXiv:2607.17429, on 5×8 (also 40 sites), on one B200 ran finite-temperature Lanczos over the whole M=0 sector
(56 symmetry blocks, 24 random vectors per block) in 36 hours with peak GPU memory 149 GB, giving E0 = −25.6505; that is a different calculation with far more work, so the times
cannot be compared directly. 5×8 in the Γ A1 sector of our code: E0 = −25.650472602476, **agreeing with the paper's −25.6505** (they give 4 decimal places), which shows that the 5×8 ground state lies in this sector,
and also gives the 40-site work a cross-check against an independent code. Our cost for this one ground-state energy: one H100, double precision, preparation 8.5 s, 50 Lanczos steps 453 s, about 7.7 minutes.

### Solving a parameter family together (Mac 8 threads, J1-J2 ring k=0, J2 = 0…0.7)
L=28, 8 points: 2.0 s vs 4.6 s solving one by one (2.3×); 16 points 4.6 vs 11.7 s (2.5×); L=32, 8 points: 57 vs 158 s (2.8×). Energy differences ≤ 8×10⁻¹².

## Why it is fast (first principles)
- The time of a matrix-vector multiply is spent almost entirely on "reading one number from a random location in memory". The hardware actually moves 64–128 bytes at a time, so reading one number wastes the rest.
- The three things the compiler does all reduce this waste: picking out the parts that can become contiguous reads and writes (whole-row additions); letting one random read serve several vectors;
  turning the symmetry lookup into one table lookup instead of dozens of group operations.
- What "knowing the structure" is worth by itself: also in C, also without storing the matrix, the generic version (reading a bond table at run time) is 4–5× slower than the generated structured code.
- The GPU memory bandwidth is about 10–20× that of this Mac, and it can keep far more memory requests in flight, which fits exactly this kind of computation dominated by random memory access.

## Limitations (must be stated clearly)
- **The point group only supports one-dimensional irreps** (A1, B1 etc., the case of characters ±1); two-dimensional irreps (E) are not done. Point group combined with general momentum is also untested.
- **General momentum is slower than k=0 by about 1.6×** (complex arithmetic); the characters at k=π are real, so real code could be generated to win this back; not done yet.
- **Memory**: the symmetric case uses a table "each Sz state → orbit index", 4 bytes/state; 36 sites need 36 GB. At 36 sites our CPU version uses about 50 GB (estimated from the arrays;
  this run's memory record had a unit error, now fixed), XDiag measured 43.9 GB, the same order of magnitude. But the table grows with the full Sz space; 40 sites would need 550 GB, which is infeasible;
  for the memory-saving version see above.
- Compared only with the default settings of XDiag and QuSpin; did not tune them.
- Few model types: spin-1/2 Heisenberg-type, Hubbard (no spatial symmetry).
- Novelty: the individual techniques (Lin two-table indexing, table lookup for representatives, the Hubbard tensor product, GPU Lanczos) are all known; see the novelty search below.
- During one end-to-end timing on the Mac I ran a small test for a few seconds; there may be slight interference.

## Novelty search (originals and source code read by subagents, 2026-11-21; last three years first)
- **Symmetric spin ED on GPUs has already been done.** Ghassemi Tabrizi and Kühne: arXiv:2605.26261 (2026-05, magnetization conservation only, single precision, ≤32 sites)
  and arXiv:2607.17429 (2026-07, translations plus point group, single- or half-precision vectors, one B200). The latter reaches 36-site kagome (finite-temperature Lanczos,
  1013 s) and the 5×8 square lattice with 40 sites (36 hours, peak GPU memory 149 GB). It is not the same kind of calculation as ours (finite temperature, many vectors, with point group, single precision),
  so speeds cannot be compared directly, but "36–40 sites on a GPU" is not a first in itself.
- **Code generation also has precedents.** lattice-symmetries v2 (arXiv:2308.16712) compiles Hamiltonians into low-level kernels with Haskell and generates symmetry kernels with Halide,
  but only on CPU and compiled ahead of time, not generated at run time per model. dynamite's CUDA kernels apply operators with bit masks, but without translation symmetry.
- **Table lookup and sublattice coding:** Wietek & Läuchli (PRE 98, 033309, 2018) call full-table lookup "computationally fast" but with exponentially growing memory;
  they reached 48–50 sites on supercomputers with sublattice coding (258–3304 s per matrix-vector multiply, 3456–10240 cores).
- **Hubbard:** no Hubbard ED above 10×10^8 dim on GPUs was found; on CPU, XDiag on 18432 processes reached 5.4×10¹¹ dim.
- **Combinations the novelty search did not find:** ED with translation symmetry that generates C and CUDA code at run time per Hamiltonian; Hubbard ED of ≥10⁹ dim on GPUs.
  So the novelty of tonight's work lies in "the compiler automatically finding structure and generating specialized kernels" and the resulting speed, not in any single technique.

## Resource usage
the cluster: 25 short jobs (plus 1 erroneous job cancelled before it started), about 57 core-hours in total (CPU jobs all in the `general-short` partition, not counting against your 128-core `general-cpu` allocation, no effect on production jobs),
about 0.6 H100 GPU-hours. The environment is in lab scratch, purged automatically after 28 days.

## For you to decide (research-direction choices; by the rules each needs one line of your own reason)
1. **Whether to make this a formal project** (project directory in Drive, git, decision ledger).
2. **Scoreboard**: which physics question the new method should answer first, e.g. "the spectrum of 6×6 J1-J2 at many J2 values", "40 sites", "larger Hubbard".
3. **Next technical direction** (my suggested order):
   - a. Make the memory-saving version also support general momentum under the point group (currently only Γ-point A1), so that any sector at 40 sites can be computed;
   - b. A head-to-head comparison with arXiv:2607.17429 on the same problem (finite-temperature Lanczos, kagome 36);
   - c. Back to DMRG (the order dependence and SVD problems measured earlier);
   - d. Package it as publishable code (SciPost Codebases requires benchmarks, actual demand and gains over existing software).

## Files
- Code: `edc.py` (CPU compiler), `edc_gpu.py` (CUDA), `edc_family.py` (solving a family together), `edc_hubbard.py`, `edc_hubbard_gpu.py`.
- General momentum: `edc_k.py` (CPU), `GPUKEngine` and the memory-saving `GPUEngineLean`, `GPUKEngineLean` in `edc_gpu.py`.
- Tests: `test_edc.py`, `test_hubbard.py`, `test_k.py`, `test_k_gpu.py`, `test_k_lean.py`, `check_dispersion.py`; benchmark scripts in `bench/`; results in `results/` (those from the cluster in `results/ris/`, including job scripts and logs).
- The the cluster environment is in lab scratch `${EDC_ROOT}/` (purged after 28 days); Julia, XDiag, QuSpin on the Mac exist only in the session temp directory.
