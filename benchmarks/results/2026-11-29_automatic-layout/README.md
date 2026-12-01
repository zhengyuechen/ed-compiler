# Automatic layout and execution planning: completed exploration

This is the first-round research record at local commit `8a7ee80ccb94e6362d60c6abd446895b53889919`.
The [second-round report](../2026-11-29_joint-execution/README.md) adds joint scalar execution selection, persistent choice
reuse, and the D384 Krylov-vector experiment. The historical measurements below are retained unchanged.

This branch implements and tests three ED directions and one DMRG direction against upstream commit `18e054fea7d784183d3ea4b6be416b715d298d8f`. The main positive result is that a symmetry-compatible change of layout can substantially reduce the work in the existing pair kernel. Sharing the same work across multiple vectors provides a second, separately measured benefit, whose usefulness depends on the selected layout. The distributed experiment exposes a communication tradeoff; the DMRG experiment identifies a useful small-system optimization and limited gains on the larger tested case.

## Scope and environment

All new performance measurements are CPU measurements in the shared execution environment, on an AMD EPYC 9V74 host, with one OpenMP thread and one OpenBLAS thread per process. Individual experiments use fixed CPU affinities recorded in their JSON. The environment exposes nine logical CPUs and no CUDA compiler or usable GPU. The final joint experiment is run after the parallel experiment workers have stopped. Other users of the shared host are outside our control.

No GPU speedup, network throughput, MPI implementation, custom accelerator result, or complexity-class improvement is inferred. The distributed path executes virtual ranks in one process and counts explicitly defined communication payloads. Setup, search, retained buffers, and numerical convergence qualifications are separated from resident-kernel timings.

The existing layout and DMRG solver defaults are retained. Automatic selection and DMRG planning are opt-in. The CPU implementation of the existing `LayoutEngine.batched(R)` interface now uses fused mappings and transitions for `R > 1`; the scalar path and GPU batch path retain their existing algorithms.

## A. Choose a symmetry-compatible layout before building it

### Implementation

[`edc_autolayout.py`](../../../src/edc_autolayout.py) provides:

- `discover_partitions`: the existing baseline, modular lattice colorings, merged crystallographic sublattices, and block systems generated from group orbits of site pairs. Every proposed partition is checked against the complete supplied finite permutation group. This proposal family is finite and not exhaustive.
- `analyze_candidates`: exact projected dimensions, expanded-entry counts, and nominal pair-transition counts without enumerating spin configurations. It also reports a conservative CPU construction-memory screen and current index-width rejections.
- `choose_layout`: either rank an explicitly heuristic CPU traffic model (`estimated`) or build and time a bounded shortlist (`measured`). Measured selection minimizes candidate setup plus an expected number of matrix-vector products. Search, tuning, rebuilding the winner, and raw samples are recorded.

The exact counts use fixed-point polynomials of permutation cycles and weighted Burnside sums. Character projection uses integer arithmetic after recognizing the roots of unity, with cyclotomic cancellation. See [the derivation and full A findings](FINDINGS.md). The planner rejects a Hamiltonian that is not invariant under the requested group.

The memory screen concerns the current CPU table/table implementation and the explicitly reserved vectors. It is not an operating-system RSS limit or a whole-solver memory cap. The tuning time limit is checked between indivisible engine builds and is therefore soft. Only one candidate engine is retained during tuning; the winner is rebuilt at the end.

The measured selector prepares both shared phase-code-width kernels before timing individual candidates. This common preparation is charged to tuning and reported separately. Otherwise a cold compiler cache would penalize the first candidate and bias the ranking toward later candidates. The historical six-case experiment below already had a warm compiler cache from its correctness checks; its archived samples remain valid and are retained unchanged.

### The strongest tested layout change

The model is the 24-site kagome torus with periodic vectors `(4,0),(0,2)`, `J1=1`, `J2=0.2`, `nup=12`, momentum zero, irrep `X0`, and spin-flip parity `+1`.

| Quantity | Existing layout | Discovered layout |
|---|---:|---:|
| Partition | 3 parts of 8 sites | 6 parts of 4 sites |
| Symmetry-block dimension | 43,276 | 43,276 |
| Total expanded entries | 419,068 | 537,082 |
| Nominal pair-transition entries | 7,011,264 | 2,246,592 |
| Median single-vector product, seconds | 0.01112245600006645 | 0.002328413874920443 |
| Median Lanczos energy solve, excluding setup/search, seconds | 1.01133120600025 | 0.2517864980000013 |

The product ratio is **4.776838052662129** and the energy-iteration ratio is **4.016622074787524**. These are measured ratios, not predictions. The larger expanded representation does less pair-transition work. This is the practical reason that minimizing state-storage size alone is an inadequate layout objective.

The solve timings are medians over three seeds; product timings use seven samples. Different partitions have different compact bases, so equal random-number seeds do not generate the same physical initial vector. Independent energy and residual checks are therefore essential. The full six-case exploration contains 24 candidate layouts and 72 same-tolerance solves, including counterexamples: the traffic proxy selects a slower product for kagome12 and square16. The best product, best solve, and best setup-plus-solve can also select different candidates.

Data: [`autolayout_results.json`](autolayout_results.json).

### Search overhead changes the recommendation

A fresh complete measured-selection workflow on the same kagome24 problem recorded:

| Stage | Seconds |
|---|---:|
| Symbolic planning | 0.14181454699973983 |
| Candidate construction and timing | 1.3549252499997237 |
| Rebuild selected engine | 0.630313794000358 |
| Energy solve | 0.4669475379996584 |
| Complete search, setup and solve | 2.5940242420001596 |

The total includes surrounding bookkeeping, so it is not exactly the sum of separately measured stages. This one-shot tuning workflow loses to using an already known layout. Reusing the selected engine and tables across many products or a parameter scan is the useful application. The separate benchmark reconstruction of tuning cost is explicitly a lower bound; it omits warmups and bookkeeping. It must not be substituted for the complete workflow wall time above.

Data: [`selection_workflow.json`](selection_workflow.json). This first-round checkpoint did not include a persistent
cross-process choice cache; that is added in the [second round](../2026-11-29_joint-execution/README.md).

A final three-seed, alternating-order workflow benchmark, after the common-compilation accounting fix, compares fresh engines with a warm compiler cache. It uses the ordinary scalar execution path in all modes, includes actual search/tuning/rebuild costs, and separately checks reconstructed vectors after timing.

| Workflow | Median total search/setup/energy-solve seconds | Median before-solve seconds | Median solve seconds | Total ratio versus default |
|---|---:|---:|---:|---:|
| default | 1.278002495999317 | 0.2969819540012395 | 0.983260651000819 | 1.0 |
| estimated | 0.8708852889994887 | 0.6857797450011276 | 0.1851048529988475 | 1.4674751223178226 |
| measured | 1.952420367000741 | 1.7739778160012065 | 0.18143002400029218 | 0.6545734297796495 |

In this case, estimated selection wins even for a single fresh solve; exhaustive measured selection among the admitted shortlist loses for a one-shot use. This does not generalize the heuristic beyond this model: its negative small-case results remain in the six-case exploration. Stage medians need not sum to the total median. Reconstructed-vector verification times are separately retained rather than folded into the energy-only total.

Final workflow data: [`selection_workflow_final.json`](selection_workflow_final.json).

### Large cases can be screened without constructing their Hilbert spaces

| Existing example | Exact projected dimension | Candidate count | Planning seconds |
|---|---:|---:|---:|
| `examples/kagome36_layout.edc` | 358,245,470 | 4 | 0.09881398200013791 |
| `examples/n40_j1j2_layout.edc` | 430,909,650 | 2 | 0.5048142549994736 |

An independent fixed-point dynamic program reproduces these dimensions. No engine is instantiated and no spin basis is enumerated in these tests. All proposals are rejected under the declared 512 MiB CPU construction screen. A five-part square40 proposal additionally requires 4,336,931,536 entries, above the current 4,294,967,296-entry boundary of the `uint32` layout format. These are planning results, not successful 36- or 40-site solves.

Data: [`large_layout_counts.json`](large_layout_counts.json).

## B. Reuse each mapping and transition across multiple vectors

### Implementation

[`edc_glayout.py`](../../../src/edc_glayout.py) keeps `LayoutEngine.batched(R)` and adds a fused CPU path:

1. `expand_batch` reads each compact mapping and phase once, then applies it to adjacent batch columns.
2. The existing pair kernel treats the interleaved vector dimension as additional spectator columns, using `Mc * R`.
3. `fold_batch` shares the fold mapping and phase in the same way.

`R=1` uses scalar dispatch; `R=0` returns an empty product. The callable allocates its two layout buffers lazily, reuses them, and grows them if retuning activates a larger layout. It exposes required and retained workspace bytes. Those numbers exclude caller-owned input/output arrays, the engine's scalar buffers, and temporary copies for strided or aliased inputs.

The benchmark includes a native C serial control that loops over the original scalar kernels and column copies inside a single C call. It separates mapping/transition reuse from Python dispatch overhead.

### Same-model joint experiment and the resulting execution selector

The final joint experiment uses the exact kagome24 model and symmetry block from A, with eight simultaneous vectors. It compares both layouts with the old Python loop, the native C serial loop, and fusion. Its ratios are measured directly; separate A and B ratios are never multiplied. All modes are warmed, and sample order is randomized across eleven repetitions. Setup, search and initial allocation are excluded from these resident-kernel measurements.

| Layout | Execution | Median seconds for eight vectors | Additional numeric buffers, bytes |
|---|---|---:|---:|
| default | loop | 0.09208403099910356 | 692416 |
| default | native_loop | 0.08862356600002386 | 692416 |
| default | fused | 0.023687501000495104 | 29712384 |
| selected | loop | 0.017534135999691596 | 692416 |
| selected | native_loop | 0.01200657740009774 | 692416 |
| selected | fused | 0.016341350333580824 | 44515072 |

These are the initial control measurements, preceding promotion of the native wrapper. On the selected layout, native serial takes 0.01200657740009774 seconds while fusion takes 0.016341350333580824 seconds. Fusing an execution that already became cheaper is not automatically the best strategy.

Data and all timing samples: [`joint_results.json`](joint_results.json).

That experiment exposed a negative interaction: on the six-part layout, the native serial control beat fusion. The useful response was to make execution strategy selectable rather than assume two independent optimizations compose. [`edc_glayout_native.py`](../../../src/edc_glayout_native.py) therefore promotes the native wrapper into an opt-in production API, with lazy buffers, accumulation, strided/overlapping inputs, live retunes, and refreshed engine-buffer pointers. `native_batch(engine, R)` and `native_matvec(engine)` reuse the original scalar arithmetic; they do not mutate engine dispatch. The accumulation path starts from the existing output before folding, preserving scalar addition order.

[`edc_batch_plan.py`](../../../src/edc_batch_plan.py) adds `choose_batched(engine, R)`. It compares the native and fused strategies on the already selected layout and full batch width. The pilot reports common compilation/preparation, first use, all timing samples, reconstruction if needed, and total cost. It interleaves samples when the combined numeric work buffers fit the declared budget, or releases one strategy before warming the next. A separate limit covers pilot input/output arrays; native metadata, the existing engine and caller conversion copies remain outside the numeric-buffer budget. This is not a whole-job memory cap.

After a retune the returned callable remains numerically valid, rechecks its current workspace admission, and marks its timing evidence stale. Reading `timing_evidence_valid` or executing the callable refreshes that field in its otherwise serializable report. This two-stage selection is not a global optimization over every layout, batch width and kernel combination.

The final production pilot selected **fusion for the three-part layout** and **native serial for the six-part layout**. All eight implementations in this final experiment reproduced their within-layout scalar-column reference with maximum absolute error `0.0`.

| Layout and production path | Median seconds for eight vectors | Ratio versus original three-part Python loop | Required additional numeric buffers, bytes |
|---|---:|---:|---:|
| default_loop | 0.10198948500146798 | 1.0 | 692416 |
| default_chosen | 0.02948798400029773 | 3.458679474339047 | 29712384 |
| selected_loop | 0.02101946433322155 | 4.852144820849322 | 692416 |
| selected_fused | 0.021533403500143322 | 4.7363383591817785 | 44515072 |
| selected_native | 0.015242053000292799 | 6.6913220285685115 | 692416 |
| selected_chosen | 0.013859980999768595 | 7.358558789017877 | 692416 |

The measured selector wrappers use the same native/fused algorithms as the direct calls; small differences between their medians reflect the separate timing samples, not an additional numerical optimization. Full ranges and sample orders are retained.

| Layout | Selected strategy | Complete batch-pilot cost, seconds | Pilot X/Y arrays, bytes | Peak candidate numeric buffers during pilot, bytes |
|---|---|---:|---:|---:|
| default | fused | 1.1801452310010063 | 5539328 | 30404800 |
| selected | native | 0.4348387999998522 | 5539328 | 45207488 |

The native selected-layout callable requires 692,416 private numeric-buffer bytes plus 648 bytes of native pointer metadata, and reuses the engine’s scalar layout buffers. The fused alternative requires 44,515,072 additional numeric-buffer bytes. The selected layout itself still uses more engine mapping/buffer storage than the original layout. These workspace numbers do not imply that the full process is smaller than the original solver.

Data: [`execution_results.json`](execution_results.json). Both this experiment and the earlier control experiment are preserved; absolute timings vary in the shared environment. Compare implementations within an experiment and do not multiply ratios from different runs.

### Native scalar orchestration inside Lanczos

The same native wrapper supports ordinary single-vector ED. A matched-basis experiment alternates the original and native matvec on each of the two layouts, using three seeds and identical stopping tolerances. It checks the complete Krylov coefficients and reconstructed-vector hashes as well as energies and residuals. This isolates execution strategy from a change of physical starting state.

| Layout | Original solve median, seconds | Native solve median, seconds | Native solve speedup on the same basis |
|---|---:|---:|---:|
| default | 0.9074802600007388 | 0.9156323129991506 | 0.9910968050355171 |
| selected | 0.3296128719994158 | 0.22369283699845255 | 1.4735066013834675 |

All six per-seed pairs matched **bit for bit** in energy, iteration count, complete Krylov coefficients and reconstructed state hash. The selected layout benefits from native orchestration in this experiment; the original layout has no robust native-solve gain. The original-layout/original-kernel median divided by the selected-layout/native-kernel median is 4.056814121441969. Unlike the within-layout comparison, that cross-layout ratio also includes different physical random starts because the bases differ. Setup and all selection costs are excluded from these solve-iteration timings.

Data: [`native_scalar_results.json`](native_scalar_results.json).

### Independent batch sweep and rejected tiling

The independent batch sweep uses five models and widths `1,2,4,8,16,32,64`. These models use different couplings and symmetry choices from A; their ratios cannot be combined with A. Across all 35 combinations the maximum absolute difference from the original scalar-column product was exactly `0.0`.

At width eight, the fused/native-C-control ratios were:

| Case | Fused speedup over native serial control |
|---|---:|
| Kagome18, real | 5.5179691474500165 |
| Kagome18, complex | 4.829282339932572 |
| Triangular18, real | 4.12894746300819 |
| Square24, real | 1.088538706083799 |
| Kagome24, real | 3.868481144891236 |

The square24 counterexample has little benefit once Python overhead is removed. No universal fusion speedup is claimed. Kagome24 at width 64 needs 261,128,192 additional workspace bytes. Wider batches eventually stop improving time per vector while continuing to increase memory demand.

Both copied tiles and direct strided tiles were explored. They reduced workspace but revisited mappings and lost throughput. No public tiling option was added; the rejected experiment is retained only in the benchmark helper and raw data. No block eigensolver was added, so the multivector results do not establish a block-eigensolver improvement; the separate scalar Lanczos experiment above addresses ordinary single-vector solves.

Data: [`batch_results.json`](batch_results.json).

## C. Exact virtual-rank spectator sharding and communication counts

[`edc_layout_shards.py`](../../../src/edc_layout_shards.py) partitions each magnetization class by spectator columns, keeping all pair rows for each column on one virtual rank. Consequently, the local pair kernel needs zero remote reads. Compact-vector expansion still needs gathers, and folding still needs reductions.

The reference protocol aggregates duplicate requested compact rows per rank across layouts and aggregates produced partial rows before sending them to their owners. Both contiguous and work-balanced column assignments are tested. Compact-row ownership can be contiguous or a balanced greedy assignment, with fallback if the greedy choice increases payload. `apply` performs the full distributed algebra in one CPU process, including the gathers and reductions.

Communication numbers count scalar payloads for this protocol. They exclude message headers, latency, physical links, topology, packing, overlap and network software. The owner lower bound applies only to the fixed shard requests/produced rows and one unconstrained owner per compact row. It is not a lower bound over other partitions, pruning, recomputation, compression, or communication algorithms. Work balance uses a nominal loop-volume proxy, not measured arithmetic or runtime.

All rows below use four virtual ranks and balanced greedy compact-row ownership. The kagome24 geometry here is `(2,2),(-2,2)`, which differs from the A/B geometry.

| Case | Spectator columns | Gather + reduce payload, scalar values | One input all-gather, scalar values | Fixed-request owner lower bound | Nominal work imbalance |
|---|---|---:|---:|---:|---:|
| kagome24 | contiguous | 105840 | 129828 | 105840 | 1.289241841419531 |
| kagome24 | balanced | 112908 | 129828 | 112908 | 1.0271745874177938 |
| square20 | contiguous | 5242 | 3963 | 5242 | 1.1384943181818181 |
| square20 | balanced | 5642 | 3963 | 5642 | 1.0177556818181819 |

For kagome24, balanced columns improve nominal load balance but increase payload from 105,840 to 112,908 scalar values. The work-balanced square20 plan still needs 5,642 values versus 3,963 for the comparison all-gather. Its fixed-request ownership lower bound is also 5,642, so changing ownership alone cannot remove that gap within this protocol. The Pareto helper compares payload with the absolute maximum nominal pair-loop work, making comparisons across different rank counts meaningful; normalized imbalance is reported only as an additional diagnostic.

One whole-input all-gather is a comparison quantity, not a complete competing solver or a prediction of network time. A lower payload is not sufficient to establish faster distributed execution. Some square-lattice assignments already exceed that comparison even at the unconstrained-owner lower bound; this is a reason to reject a universal communication-saving claim.

The enumeration-based reference has explicit entry and plan-memory screens and is not intended to instantiate billion-entry layouts. A scalable distributed implementation would need symbolic routing, actual hardware topology, and network measurements.

Data: [`shards_results.json`](shards_results.json).

## D. DMRG plan reuse: a useful improvement with a measured limit

[`edc_dmrg_contract.py`](../../../src/edc_dmrg_contract.py) adds an immutable plan cache, while [`edc_dmrg.py`](../../../src/edc_dmrg.py) exposes three modes:

- `baseline`: existing numerical execution.
- `cached`: reuse metadata keyed by layer, full quantum-number labels, and both dimension vectors.
- `planned`: additionally precompile valid sparse slab transitions into offsets, strides and coefficients.

No wavefunctions, environments, or numerical contraction results are cached. Addition order is preserved. Both modes retain the existing FP64 contraction arithmetic, BLAS operations, SVD, Lanczos tolerances and truncation policy. Bitwise agreement was observed on the tested CPU build; these results do not establish cross-compiler or cross-device reproducibility.

The cache limits accounted retained payload to 64 MiB. A newly constructed plan can temporarily coexist with the old cache before eviction, and evicted plans remain alive while the MPS references them. Active references, Python-object overhead and these construction transients are outside the retained-cache bound; it is not a peak process-memory limit. Native schedule finalizers follow the lifetime of the owning plan. Oversized schedule specialization safely falls back.

The initial profile explains the results. In square24 at `D=160`, plan construction accounted for 0.071 seconds of an instrumented 0.2940762359994551-second sweep run. In the 60-site YC6 problem at `D=192`, plan construction accounted for 0.277 seconds, effective-H applications for 6.333 seconds, and complete local Krylov work for 9.143 seconds within an instrumented 10.992543394000677-second run. Profile times overlap by call hierarchy and must not be summed.

The final benchmark measures fresh initialization, two warmup sweeps, and all nine main sweeps. It alternates modes, uses three repetitions and two seeds, and records model construction and library preparation separately. Every mode reproduces the corresponding baseline energy, complete sweep history, product count, bond sizes and MPS byte hash.

| Case | Seed | Baseline median, seconds | Cached median, seconds | Planned median, seconds | Cached speedup | Planned speedup |
|---|---:|---:|---:|---:|---:|---:|
| square12, D=64 | 0 | 0.06790124899998773 | 0.053214952000416815 | 0.05159365799954685 | 1.2759806491877674 | 1.3160774334043945 |
| square12, D=64 | 1 | 0.06267609299993637 | 0.048525393000090844 | 0.049757775999751175 | 1.291614330662279 | 1.2596240836859307 |
| square24, D=160 | 0 | 0.4290884609999921 | 0.35224105900033464 | 0.3473014749997674 | 1.218167076313453 | 1.2354927689272828 |
| square24, D=160 | 1 | 0.39228894300049433 | 0.3514301160003015 | 0.3456304089995683 | 1.1162644438820883 | 1.1349954540631415 |
| kagome16, D=64 | 0 | 0.16663947400047618 | 0.11192149799990148 | 0.10824821300047915 | 1.4888960296137466 | 1.5394200918562837 |
| kagome16, D=64 | 1 | 0.14087075499992352 | 0.1007556240001577 | 0.10026301000016247 | 1.398142847090134 | 1.4050122273378314 |
| kagome60, D=192 | 0 | 16.022908660999747 | 15.451916269999856 | 15.320983046000038 | 1.0369528530327647 | 1.045814659078483 |
| kagome60, D=192 | 1 | 16.161196863999976 | 15.88233173199933 | 16.852737154999886 | 1.0175581984249074 | 0.9589656988867982 |

The small cases benefit. On 60 sites, `cached` gives only a small improvement and `planned` changes sign between seeds. An earlier seven-sweep P/B/B/P experiment was also negative and remains in the profile artifact. This is insufficient evidence for a robust large-case gain from sparse schedule specialization.

The two 60-site energies at `D=192` are `-26.63769583049049` and `-26.637498881365584`. Their seed dependence means these timings establish implementation equivalence at the chosen finite bond dimension and sweep schedule; they do not establish ground-state convergence. Independent small-system checks compare expanded MPS vectors with the original spin-basis Hamiltonian and ED.

Data: [`dmrg_results.json`](dmrg_results.json), [`dmrg_profile.json`](dmrg_profile.json). The profile file preserves the captured top-function listings, not a complete binary call graph.

## Verification

The final integrated run passed all seven test scripts and Python compilation:

| Test script | Main coverage |
|---|---|
| `test_autolayout.py` | 6 tests: exact counts, independent SubEngine spectra, complex sectors, memory rejection, large symbolic preflight, fair common compilation |
| `test_glayout_batch.py` | 6 tests: fused real/complex products, aliases/strides, accumulation, independent spectra, retune and workspace growth |
| `test_glayout_native.py` | 5 tests: bitwise scalar arithmetic, accumulation, aliases, retunes, shared-buffer relocation, native scalar installation |
| `test_batch_plan.py` | 7 tests: measured selection, budgets, sequential workspace release, zero operators, retune invalidation and growth |
| `test_auto_layout_cli.py` | Default/estimated/measured paths, scans, explicit memory scope and unsupported-route rejection |
| `test_layout_shards.py` | 72 products including complex momentum, rank-memory guard and mixed-rank Pareto tradeoffs |
| `test_dmrg_contract.py` | 36 full solves, two seeds, independent spin-basis residuals/ED energies, bitwise mode equivalence and cache safety |

The maximum independent small-system DMRG energy error is `3.4638958368304884e-14`, and the maximum full spin-vector residual is `2.864510393625521e-10`. The virtual-rank products have maximum absolute error `3.552713678800501e-15` in both the focused gate and the final 40-record benchmark. Full test output, return codes and final implementation hashes are in [`verification_results.json`](verification_results.json). These are numerical checks for the tested models and build, not general ground-state certificates.

Additional independent ED checks use `SubEngine`, the original layout, and the selected layout on kagome24, in both the `nup=12, flip=+1` and `nup=13, flip=0` sectors. All compare the same symmetry block; vectors in different compact bases are not compared entry by entry. The maximum energy differences and reconstructed-vector residuals are in [`independent_verification.json`](independent_verification.json). These checks do not certify a global singlet-triplet gap because all other symmetry sectors have not been searched.

The DMRG changes are also compared with the pristine upstream module, not merely with the modified baseline path. Square12, anisotropic further-neighbor kagome16, and YC6 kagome60 reproduce full states and trajectories bit for bit in all three modes: [`upstream_verification.json`](upstream_verification.json).

## Use and reproduce

### Automatic ED selection

The runnable example is [`examples/kagome24_auto_layout.edc`](../../../examples/kagome24_auto_layout.edc):

```text
lattice kagome a1=4,0 a2=0,2
couplings J1=1 J2=0.2
sector Sz=0 k=0,0 irrep=X0 flip=+1
solve engine=layout device=cpu layout_policy=measured expected_products=200 layout_memory_mib=512 layout_candidates=4 layout_tuning_seconds=15 tol=1e-12 time_product=1
```

`layout_policy=estimated` skips candidate timing and uses the traffic heuristic. Omitting the option preserves the original partition selection. The policy requires the supported CPU spin layout route and table/table storage. `layout_memory_mib` is a construction screen plus the `reserve` vector reservation; later scan-basis, Krylov, observable and batch allocations are outside its scope. Selection metadata is included in CLI JSON, including scan output.

Python usage:

```python
from edc_autolayout import choose_layout
from edc_batch_plan import choose_batched

engine, report = choose_layout(
    model, nup, cluster, momentum, irrep, flip,
    policy="measured", expected_matvecs=200,
    memory_budget_bytes=512 * 2**20,
)
# Retain this engine and its tables for repeated products or a compatible scan.
batch_product, batch_report = choose_batched(engine, 8)
batch_product(X, Y)  # arrays have shape (engine.dim, 8)
print(batch_product.workspace_bytes)
```

For explicit native scalar dispatch, which never recursively calls the engine's matvec:

```python
from edc_glayout_native import native_matvec

engine.matvec = native_matvec(engine)
energy, iterations, seconds = engine.ground_energy(tol=1e-12, rtol=1e-11)
```

This is an opt-in execution choice, not a promise of a benefit for every layout. The original three-part layout had no reliable scalar-solve gain from this wrapper in the matched experiment. The measured batch selector does not install itself as a scalar matvec.

DMRG usage:

```python
energy, engine, info = edc_dmrg.ground_state(model, D=192, contraction="cached")
```

Equivalent language option: `solve method=dmrg D=192 contraction=cached`.

### Commands

Run from the repository root. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `EDC_DMRG_THREADS=1` and an isolated `EDC_CACHE`. Pin to an available CPU if comparing timings.

```bash
python test_autolayout.py
python test_glayout_batch.py
python test_glayout_native.py
python test_batch_plan.py
python test_layout_shards.py
python test_auto_layout_cli.py
python test_dmrg_contract.py
python bench/auto_layout.py --output benchmarks/results/2026-11-29_automatic-layout/autolayout_results.json
python bench/auto_layout.py --symbolic-large --output benchmarks/results/2026-11-29_automatic-layout/large_layout_counts.json
python bench/glayout_batch.py --native-control
python bench/joint_layout_batch.py
python bench/execution_selection.py
python bench/native_scalar_solve.py
python bench/selection_workflow.py
python bench/layout_shards.py
python bench/dmrg_contract.py --repeats 3 --seeds 0,1 --sweeps 9 --output benchmarks/results/2026-11-29_automatic-layout/dmrg_results.json
python bench/verify_layout_selection.py
python bench/verify_upstream.py /path/to/pristine/ed-compiler
```

The complete actual selector-workflow run is archived separately because its wall time is the relevant one-shot metric. Do not reconstruct it by adding only favorable benchmark samples.

## Decisions and stopping point

1. Keep automatic layout selection opt-in and retain the existing baseline in candidate comparisons. The positive kagome result justifies the feature; the small negative cases and tuning cost prohibit a universal-fastest claim.
2. Keep CPU fusion and a safe native serial alternative, with opt-in measured execution selection and explicit workspace reporting. There is direct evidence that transition/mapping reuse contributes beyond Python overhead, and also evidence that a different layout can make native serial execution preferable. No automatic tiling policy is warranted by the measured results.
3. Keep sharding as a reference and planning tool. It proves algebraic correctness and exposes payload/balance tradeoffs; production MPI or multi-GPU work needs actual topology and execution measurements.
4. Keep DMRG `cached` and `planned` optional. Metadata reuse is useful for small jobs; further large-case work should target effective-H and Krylov execution rather than assume more plan compilation will produce a large gain.
5. The next target-dependent step is GPU calibration of candidate layouts and fused batches, with matched physics and complete solve timings. This environment cannot resolve that question. Large-index representation changes and genuinely scalable communication routing require separate implementations and validation.

This branch is a reviewable experimental result with both positive and negative evidence. It is ready for targeted use and hardware validation; it does not establish that replacing CUDA or designing dedicated hardware would improve these workloads.
