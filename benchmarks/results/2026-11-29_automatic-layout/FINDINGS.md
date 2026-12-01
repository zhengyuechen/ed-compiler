# Automatic layout exploration: findings

## Scope and implemented interface

`edc_autolayout.py` adds `discover_partitions`, `analyze_candidates`, and `choose_layout`. The existing LayoutEngine default is retained as the baseline and remains unchanged. The optional selector returns `(engine, report)`. Estimated selection uses an explicitly heuristic CPU traffic score; measured selection ranks setup plus an expected number of products over a bounded shortlist. Planning, tuning, final reconstruction, candidate failures of memory/index guards, and raw timing samples are visible in the report. Only the CPU table/table backend is supported here.

Discovery combines modular lattice colorings, merged crystallographic sublattices, and group-invariant block systems generated from site-pair orbits. This is a finite proposal family, not exhaustive partition enumeration. All proposed partitions are checked against the complete finite site-permutation group.

## Exact planning without spin-state enumeration

For a pair of parts containing 2w sites, let K be its set stabilizer and let F_g(k) count spectator bit strings of weight k fixed by g. The expanded layout entry count is

$$E=|K|^{-1}\sum_{g\in K}\sum_k F_g(k)\binom{2w}{n_\uparrow-k}.$$

The number of pair transitions for each bond is obtained by replacing the binomial weight with $2\binom{2w-2}{n_\uparrow-k-1}$. Permutation cycle lengths determine each F_g using a polynomial product. A permutation followed by spin flip has fixed strings only when all cycles are even. At half filling the binomial weights are invariant under complement, which is why weighted Burnside remains valid despite a representative changing Hamming weight. Both formulas are tested against constructed layouts for flip +1, flip -1, no flip away from half filling, and complex momentum.

Projected dimensions use integer fixed-point traces and cyclotomic cancellation after recognizing the roots of unity in the supplied characters. The large examples are independently checked with a separate fixed-point dynamic program and rational real characters.

## Measured results

All timings below used CPU affinity [0], OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. No GPU was available or used. The shared compiler cache was already warm from earlier correctness tests. Each product timing is a median of seven wall-clock samples; each solve time is a median of three random-seed Lanczos runs with energy tolerance 1e-12 and relative Ritz residual tolerance 1e-11. The layout changes the basis, so equal RNG seeds do not mean equal physical initial vectors. Full raw samples, solve iterations, residuals, setup times, and candidate partitions are in autolayout_results.json. The final selector and reproduction driver explicitly prepare both shared phase-code-width kernels before candidate setup timing, charge this common preparation separately, and test that it cannot bias the first candidate's ranking. The archived historical samples below are unchanged.

| Case | Candidates | Baseline Hv (s) | Best measured Hv (s) | Hv speedup | Best solve speedup | Best setup + solve speedup |
|---|---:|---:|---:|---:|---:|---:|
| kagome12 | 2 | 9.7803954774997642e-05 | 9.7803954774997642e-05 | 1 | 1.1631012983226214 | 1.3351237539794205 |
| kagome18 | 2 | 0.00097063052379824165 | 0.0006121000294168719 | 1.5857384041019085 | 1.4916987841018285 | 1.2435192934585408 |
| square16 | 2 | 0.00024137936985699861 | 0.00024137936985699861 | 1 | 1 | 1 |
| square24 | 8 | 0.0014461708461357586 | 0.00112523258822501 | 1.2852194837486979 | 1.3590495953619937 | 1.5069407001600341 |
| kagome24 | 2 | 0.01112245600006645 | 0.002328413874920443 | 4.7768380526621286 | 4.0166220747875236 | 1.1885231083575687 |
| square24_complex | 8 | 0.0052876050000122635 | 0.0040607933999126542 | 1.3021113066540144 | 1.5902018381786229 | 1.4637380966682689 |

The best product, best solve, and best setup + solve can select different candidates. Search overhead is not included in those three improvement ratios; it is separately accounted below. Two small cases (kagome12 and square16) show that the traffic proxy can choose a slower product. Dispatch/loop overhead and caching are missing from the proxy. There is no claim that estimated mode finds the fastest layout.

### Strongest observed case: kagome24

The model is the 24-site kagome (4,0),(0,2) torus with J1=1, J2=0.2, nup=12, k=(0,0), X0 and spin-flip parity +1. The symmetry-block dimension remains 43,276. Replacing three parts of eight sites by six parts of four sites increases expanded entries from 419,068 to 537,082, while reducing pair-transition entries from 7,011,264 to 2,246,592. The wavefunction dimension and physics are unchanged. This is a concrete case where minimizing expanded representation size does not minimize execution time.

The baseline energy was -11.29601020226036 and the six-part energy was -11.296010202260364. True reconstructed-vector residuals were 3.0295722570221285e-11 and 3.9084316014479686e-11 respectively. These residuals verify approximate eigenpairs; they are not lower-bound certificates of the many-body gap.

### Search and setup must be paid

The benchmark reconstruction of tuning cost is a lower bound: it sums measured setup, timed batches, and discovery, omitting warmup/bookkeeping. Product break-even also includes the winner-minus-baseline setup cost. The raw integrated selector run below records complete actual wall time.

| Case | Tuning cost lower bound (s) | Product break-even lower bound | Repeated solve count lower bound with retained tables |
|---|---:|---:|---:|
| kagome12 | 0.44958678500097449 | No product benefit | 522 |
| kagome18 | 0.36006127900054707 | 1035.9002562418686 | 11 |
| square16 | 0.50763564400040195 | No product benefit | No solve benefit |
| square24 | 4.3295313840017116 | 14072.20859053054 | 190 |
| kagome24 | 1.4518638589988768 | 228.37476241520372 | 3 |
| square24_complex | 6.2991671759991732 | 5091.092841387784 | 28 |

A fresh integrated measured-selection run for kagome24 selected candidate 1: planning 0.14181454699973983 s, tuning 1.3549252499997237 s, final engine build 0.630313794000358 s, and solve 0.4669475379996584 s. Total search + setup + solve was 2.5940242420001596 s. One-shot tuning therefore loses to already knowing the baseline; retaining the selected configuration and built tables is the useful mode. Timings vary across runs, and the second run is preserved rather than discarded.

## Large examples: symbolic preflight only

| Example | Exact block dimension | Candidates | Accepted under 512 MiB CPU construction guard | Planning time (s) |
|---|---:|---:|---:|---:|
| kagome36_example | 358245470 | 4 | 0 | 0.09881398200013791 |
| square40_example | 430909650 | 2 | 0 | 0.5048142549994736 |

The kagome36 geometry and sector match examples/kagome36_layout.edc. The square40 geometry and sector match examples/n40_j1j2_layout.edc. Neither constructed an engine or enumerated spin states. All candidates were rejected by the declared CPU construction-memory guard. The alternative five-part square40 layout also needs 4,336,931,536 entries, exceeding the current uint32 layout limit of 4,294,967,296. These CPU allocation estimates are not GPU memory-admission or runtime predictions.

## Validation and remaining limits

The tests in test_autolayout.py check actual independent SubEngine spectra, Hermiticity, exact per-layout and transition counts, complex sectors, group-invariance rejection, bounded measured selection, memory rejection, common-kernel preparation fairness, and a 36-site planning run that forbids LayoutEngine construction. The six timed cases cover 24 candidate layouts and 72 same-tolerance solves. All six baseline-relative median energy differences were below 1e-9; raw differences and residuals are recorded. The final integrated test results are recorded in verification_results.json.

Peak process RSS reported by the timing runs was 151064576 bytes. The conservative guard includes word tables, all spectator metadata, map tables, buffers, reserved solver vectors, and construction temporaries. It is a preflight screen rather than a hard OS allocation limit.

The exploration reached a useful stopping point: there are clear positive and negative cases, an exact allocation-free planning method, and explicit evidence that search/setup cost matters. Further wall-time optimization requires CPU dispatch/cache calibration or actual target-GPU measurements. No GPU, PTX, custom chip, polynomial-time scaling, or certified gap speedup is inferred from these results.

## Reproduction

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_CACHE=/tmp/edc-autolayout python test_autolayout.py
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_CACHE=/tmp/edc-autolayout python bench/auto_layout.py --output benchmarks/results/2026-11-29_automatic-layout/autolayout_results.json
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_CACHE=/tmp/edc-autolayout python bench/auto_layout.py --symbolic-large --output benchmarks/results/2026-11-29_automatic-layout/large_layout_counts.json
```
