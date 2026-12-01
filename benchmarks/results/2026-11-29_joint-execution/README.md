# Joint scalar execution planning and reusable choices

This second exploration builds on local commit `8a7ee80ccb94e6362d60c6abd446895b53889919`, whose first-round
results are recorded in [the layout/batch/sharding report](../2026-11-29_automatic-layout/README.md). The original upstream
baseline is `18e054fea7d784183d3ea4b6be416b715d298d8f`.

The main delivered change is a complete opt-in path from a model and symmetry sector to a chosen site partition
and scalar execution implementation, followed by ordinary Lanczos. A separate explicit JSON cache reuses a
validated choice across Python processes. The DMRG branch adds an independently selectable way to stream Krylov
vector updates, with numerical validation and a larger-case profile.

The results distinguish three questions: which representation reduces a resident Hamiltonian product, whether
the search pays for itself in a complete workflow, and whether a previously measured choice can be reused
without paying for that search again. They give different answers on the tested problem.

## 1. Scope and environment

All new performance results are CPU FP64 results on the available AMD EPYC 9V74 host. The execution environment
exposes nine logical CPUs and no usable GPU or CUDA compiler. Each benchmark is pinned to one logical CPU with
one OpenMP and one OpenBLAS thread; DMRG also sets `EDC_DMRG_THREADS=1`. Affinities and relevant versions are
recorded in the data. Measurements were taken in a shared environment, so host load beyond these workers is
uncontrolled. The final ED benchmark workers were run sequentially after the other workers stopped.

The ED benchmarks use warm compiled libraries. Their reported workflows include current engine construction,
selection or cache validation, and the specified energy solves. They exclude imports, model construction and
post-solve eigenvector reconstruction unless a metric explicitly says otherwise. Actual common preparation and
model-construction times, raw samples and verification times are retained. A fresh Python process is not a cold
compiler cache. No new GPU, distributed-network, custom-hardware or asymptotic-complexity result is claimed.

Existing layout and DMRG defaults remain unchanged. New selection, choice reuse and DMRG vector streaming are
opt-in. The scalar kernel arithmetic, ED sector and Lanczos convergence controls are preserved.

## 2. Joint layout and scalar implementation selection

### The optimization variable

The planner changes the representation used to apply the Hamiltonian, while retaining the specified physical
Hamiltonian and symmetry sector. The previous experiment showed why this matters: the tested kagome24 block
has dimension **43,276** under either layout, but switching from three parts of eight sites to six parts of four
sites changes expanded entries from **419,068** to **537,082** and nominal pair-transition entries from
**7,011,264** to **2,246,592**. A smaller intermediate state representation is therefore not the only useful
objective. The exact counts and first-round measurements are in the earlier report.

[`edc_execution.py`](../../../src/edc_execution.py) measures a bounded Cartesian product:

- A finite family of symmetry-compatible site partitions admitted by `edc_autolayout`.
- The existing scalar implementation, called `original`.
- The native scalar orchestration, called `native`, when its additional memory fits.

The search uses the same generated pair/expand/fold kernels. Native orchestration puts repeated scalar dispatch
inside a compiled wrapper; it does not change the Hamiltonian or invoke a different eigensolver. The returned
engine installs the chosen callable at `engine.matvec`, so the ordinary solver uses the decision directly.
`engine.original_matvec` remains available as the original class implementation.

For layout \(L\), scalar strategy \(S\), and a declared number of future products \(N\), the ranking is

\[
C(L,S;N)=t_{\mathrm{layout\ build}}+
t_{\mathrm{strategy\ factory+first\ use}}+
N\,\operatorname{median}(t_{Hv}).
\]

This is a deployment score after common code preparation. It is not the full time spent exploring alternatives.
The report records planning, common preparation, all pilot builds/samples, rebuilding the winner, final
installation and warmup separately. `total_seconds_before_solve` includes those costs, and
`one_shot_expected_seconds_including_pilot` adds the selected expected product cost to that full total.
The cache wrapper also includes its own lookup and write overhead in this field.

The eligible default layout is measured first. Other candidates are ordered by the existing traffic heuristic,
and `max_layouts` bounds the shortlist. The time budget is soft because a build or native call is indivisible;
the first admitted layout and one sample of each admitted scalar strategy complete even if that overruns the
deadline. Only one large engine is retained at a time, and the winner is rebuilt. Shared original/native kernels
for both supported phase-code widths are prepared before individual candidates, avoiding first-candidate
compilation bias.

Products are timed with `accumulate=True`, matching the ordinary Lanczos loop; the output is reset outside each
timed sample. The measured callable includes the same guard and evidence bookkeeping installed on the result.
The selected strategy is not hard-coded: a controlled regression test makes a nonbaseline/original pair win.

### Memory and retune contract

Admission covers the symbolic CPU construction guard, the declared reserved vectors, and strategy-private
numeric vectors plus steady pointer metadata. For the selected six-part kagome24 native path, private numeric
vectors occupy **692,416 bytes** and steady pointer metadata occupy **648 bytes**. This is additional workspace,
not the size of the entire engine. The construction budget is not an RSS or whole-job limit: Python/compiler
memory, transient conversion copies, metadata refresh during retune and later unreserved Krylov/reduced-basis
or observable allocations remain outside it.

The installed retune path checks matching site count, zero fields and bondwise invariance under the engine's
actual permutation group before mutation, using the planner's `rtol=1e-12, atol=1e-13` coupling comparison.
This closes a weakness of the inherited aggregate coupling check:
compensated changes to two bonds can preserve a sum while breaking the required symmetry. Rejected retunes
leave the old operator and evidence untouched. Valid retunes preserve the numerical application, invalidate
the old timing and construction admission, and recheck private execution workspace at the next product. A
larger engine construction after retune is not automatically certified by the original guard.

The original scalar strategy retains the original contiguous, distinct input/output array contract with the
engine's exact dtype. The native strategy additionally handles its documented alias/stride/dtype conversions.
Ordinary Lanczos supplies the former contract; the planner does not promise identical copy behavior for every
arbitrary user array across both strategies.

### API

```python
from edc_execution import choose_execution

engine, report = choose_execution(
    model, nup, cluster, momentum, irrep, flip,
    expected_products=200,
    memory_budget_bytes=512 * 2**20,
    max_layouts=4,
    tuning_seconds=30.0,
    repeats=5,
)
```

`expected_products` is a user work estimate, not an automatically inferred number of Krylov iterations. This is
a bounded selector over the supported layouts and two scalar implementations, not a global optimum over
layouts, solver algorithms, batch widths, CPU/GPU devices or precision.

## 3. Complete ordinary ED workflows

The main case is a kagome torus with periodic vectors `(4,0),(0,2)`, `J1=1`, `J2=0.2`, `nup=12`, momentum zero,
irrep `X0`, and spin-flip parity `+1`. There are two admitted layout candidates in this case; `max_layouts=4` is
only an upper bound. Both are measured by the joint selector.

[`bench/execution_workflow.py`](../../../bench/execution_workflow.py) runs three repetitions of four policies. Each
workflow builds one engine and performs eight ordinary scalar Lanczos solves of the same Hamiltonian with
`seed=42+100*repeat+solve_index`: 42–49, 142–149, and 242–249 for the three repetitions. The 1/4/8-solve entries
below are medians of actual cumulative wall readings, including
current search and setup. They are not sums of independently measured medians. All eight timed solves finish
before any post-solve vector reconstruction, and the individual Krylov traces are saved for verification.

| Policy | 1 solve, seconds | 4 solves, seconds | 8 solves, seconds |
|---|---:|---:|---:|
| Default layout / original | 1.2515069259989104 | 3.9629455670001335 | 7.505710743000236 |
| Estimated layout / original | 0.9184051529991848 | 1.482229474999258 | 2.228933190999669 |
| Measured layout / original | 1.9858121399993252 | 2.5169053289992007 | 3.26300158399863 |
| Joint measured layout / scalar implementation | 2.19063945400012 | 2.6556904680001026 | 3.2087090160002845 |

All three joint selections chose **six parts plus native scalar execution**. The speedups versus default
(default time divided by joint time) at
one, four and eight solves are **0.5712975376726881**, **1.4922467865709041**, **2.339168402486133**, respectively.

For eight solves, the energy phase alone is:

| Policy | Median energy phase, seconds |
|---|---:|
| Default layout / original | 7.209314423000251 |
| Estimated layout / original | 1.4970652850006445 |
| Measured layout / original | 1.4702424689985492 |
| Joint measured layout / scalar implementation | 1.1575249170000461 |

The energy-phase ratio against estimated layout is **1.2933330963454197**,
while the total joint/estimated comparison still loses because of selection cost. Against measured layout, the
eight-solve total ratio is **1.016920377549854**.

The joint selector's lower resident solve cost must be weighed against its pilot. The final data and the
initial checkpoint both show that the cheaper estimated-layout policy is the better total workflow at the
measured prefixes. At eight solves the joint path has a lower observed median than layout-only measured
selection, but the small difference and reversed ordering at the shorter prefixes do not establish a robust
workflow gain over that control. A faster selected kernel does not by itself make the search worthwhile.

All policies keep the same `expected_products=200` declaration at every prefix; this experiment measures reuse
of a chosen plan, not a new selection calibrated separately for one, four and eight solves. Equal numeric seeds
do not imply the same physical starting vector across different compact bases. Same-model energies and explicit
residuals check the result; hashes may only be directly compared within a common compact basis.

Across all **96 solves and 96 reconstructions**, the maximum energy spread is
**3.552713678800501e-15** and the maximum explicitly reconstructed residual is
**5.050744880150608e-11**. Peak process RSS is **115494912 bytes**. Common warm library
preparation takes **0.0016309769998770207 seconds** and model construction takes
**0.26236054800028796 seconds**, both outside these workflow readings; every selector's own
preparation and pilot remain inside. Final affinity is CPU **6**. Stage medians need not sum to a total median.

Complete final evidence: [`execution_workflow.json`](execution_workflow.json). The earlier checkpoint is retained
as [`execution_workflow_before_retune_guard.json`](execution_workflow_before_retune_guard.json). Compare times
within a dataset; host/cache variation makes cross-dataset absolute comparisons inappropriate.

## 4. Explicit cross-process choice reuse

[`edc_execution_cache.py`](../../../src/edc_execution_cache.py) provides:

```python
from edc_execution_cache import choose_execution_cached

engine, report = choose_execution_cached(
    model, nup, cluster, momentum, irrep, flip,
    cache_path="kagome24-choice.json",
    expected_products=200,
    memory_budget_bytes=512 * 2**20,
    max_layouts=4,
)
```

The file stores one selected partition, scalar strategy and historical calibration. It stores no executable
code, basis tables, vectors or numerical solution. A hit avoids pilot construction/timing of competing engines,
but still repeats exact symbolic candidate/memory/index checks and constructs one fresh selected engine.

The fingerprint contains the exact Hamiltonian coefficients and fields, sector, permutation action and
characters, geometry, all selection options with defaults, relevant source hashes, compiler identity and
command, CPU model, Python/NumPy/platform identity, affinity and declared thread settings. Float coefficients
use exact hexadecimal serialization. Set and frozenset `point_ops` collections are normalized consistently.
Different exact couplings or expected work trigger a miss. The benchmark therefore does not show transferable
calibration across a phase diagram. One file retains one decision; multiple sectors need separate paths to
retain multiple choices.

The stored dimension, dtype and chosen parts are checked against freshly computed counts. The current memory
budget is checked before construction; stored admission claims are not trusted. Malformed, stale, oversized or
invalid records trigger fresh selection. Writes use a temporary file and atomic replacement. A write failure
is recorded and still returns the successfully constructed engine. The checksum detects accidental corruption;
it is not an authentication mechanism.

Shared-host load and programmatic runtime thread changes are not fingerprinted. A hit is explicitly historical
calibration: `cache_hit=True`, `calibration_is_current_measurement=False`, `timing_evidence_valid=False`, no new
measurement rows, and `pilot_seconds=0`. Historical samples remain under `cached_calibration`. Current lookup,
validation, construction, installation and warmup times are separately reported.

### Fresh-process measurement

[`bench/execution_cache.py`](../../../bench/execution_cache.py) first runs a separate training process from an empty
choice file, then three repetitions of four policies, each in a fresh Python process. The compiler cache is
already warm. Every worker performs one ordinary energy solve, followed by separately timed eigenvector
reconstruction. The primary workflow begins after imports and model construction. Parent-observed full process
wall times additionally include startup, model building, verification, serialization and exit; they are a
different metric and are retained separately.

| Policy | Median workflow seconds | Median before solve, seconds | Median solve seconds |
|---|---:|---:|---:|
| Default | 1.2649756520004303 | 0.3058502999992925 | 0.9732693539990578 |
| Estimated layout | 1.0539096600004996 | 0.6810522640007548 | 0.3728570050006965 |
| Fresh joint selection every process | 2.072812882999642 | 1.8105172340001445 | 0.25746458399953553 |
| Matching choice-cache hit | 0.9733350089991291 | 0.6993192979989544 | 0.2615139450008428 |

The cache-hit workflow ratio is **1.2996302817682397** versus default,
**2.129598610791875** versus repeating fresh joint selection, and
**1.0827820331709066** versus estimated layout. The last ratio is modest:
the estimated range is **[0.9704271420014265, 1.0767050289996405] seconds**,
and the cache-hit range is **[0.9340753870001208, 0.9757627769995452] seconds**.
They overlap, and the cached workflow loses one of the three paired repetitions. Stage medians are reported
independently and need not sum to the median total.

For the distinct full-process metric including imports/model construction/verification, the respective medians
in the same policy order are **2.4942967960014357**, **1.5465714080000907**, **2.5204521380001097**, **1.442362031999437 seconds**.

The separate first training process records **1.8567163380012062 seconds** before the solve and
**2.12869223800044 seconds** for the complete training workflow including its energy solve.
Its full process wall time is **2.6089462299987645 seconds**. The empty choice file is asserted to miss;
all three later cache workers are asserted to hit and to label the calibration historical. Common warm library
preparation is **0.00074904100074491 seconds**, outside these worker measurements.

Across the training row and all **12** timed workers, maximum energy spread is
**3.552713678800501e-15**, maximum explicit residual is **4.350175243673274e-11**, and maximum difference
between the solve energy and reconstructed energy is **1.0658141036401503e-14**. The final benchmark
records hashes for the selector, cache, layout/native code, planner, solver and benchmark driver; all match the
final files. Final affinity is CPU **6**.

The initial pilot is paid explicitly; subsequent hit medians are not first-use or aggregate amortized costs.
Across the retained observations, choice reuse consistently removes the cost of repeated pilot searches, while
its advantage over the cheaper estimated policy is smaller and affected by variability. The first checkpoint
had overlapping estimated/cache ranges and a cache loss in one paired repetition. These measurements do not
establish a universal winner over the heuristic.

Final data: [`execution_cache_results.json`](execution_cache_results.json). Earlier observations are retained as
[`execution_cache_results_before_cost_fix.json`](execution_cache_results_before_cost_fix.json) and
[`execution_cache_results_before_retune_guard.json`](execution_cache_results_before_retune_guard.json). The cost
review fixed a derived miss-path expected-time field that omitted wrapper overhead; the already measured wall
times were valid. The later guard changes retune validation. Final timings were repeated with the final sources.

## 5. Ordinary solve and scan integration

[`edc_cli.py`](../../../src/edc_cli.py) accepts `execution_policy=measured` for CPU table/table layout solves, with optional
`execution_cache=path`. It forwards the declared work, memory, shortlist, tuning time, repeats and reserved-vector
controls, and includes an `execution_selection` JSON report. It rejects conflicts with `layout_policy` and
unsupported GPU, alternative engine, DMRG, Hubbard and non-table routes before silently entering another path.

The example [`kagome24_joint_execution.edc`](../../../examples/kagome24_joint_execution.edc) is runnable as:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python edc_cli.py examples/kagome24_joint_execution.edc
```

Its solve command is one DSL line:

```text
solve engine=layout device=cpu execution_policy=measured execution_cache=~/.cache/edc/choices/kagome24-j1j2-cpu.json expected_products=200 layout_memory_mib=512 layout_candidates=4 layout_tuning_seconds=30 execution_repeats=5 tol=1e-12 time_product=1
```

The [delivered example smoke check](example_validation.json) runs it twice with a temporary choice path,
verifying the 43,276-state sector, equal energies, and a miss followed by a hit.
The first matching run trains the explicit choice file; later matching runs reuse it. Changing the target or
model reruns selection. The compiled-library cache controlled by `EDC_CACHE` is a separate mechanism.

Point scans and reduced-basis family scans both pass. The family regression uses an 18-site fixture with
**2,102 states**, above the dense shortcut threshold of 400, so it exercises the actual family algorithm. Retunes
invalidate selection evidence immediately, including in the final CLI result. A successful same-structure scan
does not claim that the original layout remains optimal or within its old construction admission at all couplings.

## 6. DMRG: profile first, then stream vector updates

### What the larger profile showed

The DMRG case is the repository's 60-site YC6 kagome cylinder at `D=384`, seed 0, with two standard warmups and
five main sweeps using `alphas=[1e-2,1e-3,1e-4,0.,0.]`. Closing sweeps retain the existing tighter tolerance.
The baseline uses `contraction=baseline` and `vector_ops=numpy`.

| Profile quantity | Recorded result |
|---|---:|
| Instrumented full solve | 62.40470061999986 s |
| Effective-H application self time | 41.129 s |
| Local-solve self time, including Krylov vector operations | 15.584 s |
| Final Krylov-vector combination | 0.843 s |
| Plan construction | 0.216 s |
| Hamiltonian products | 4,291 |
| Largest final local vector | 590,964 doubles |
| Peak RSS | 352,236 KiB |
| Final energy | -26.642012299277184 |

The printed function times have the precision of the profiler's text output. The local-solve bucket includes
dot products, vector updates and reorthogonalization; it is not a measurement of temporary arrays alone. The
profile does establish that further plan-cache work targets a small part of this particular run. Instrumented
times are diagnostic and are not used as the baseline for the uninstrumented speed comparison.

Evidence: [`dmrg384_baseline_profile.json`](dmrg384_baseline_profile.json), the
[text profile](dmrg384_baseline_profile.txt), and the complete [`pstats` profile](dmrg384_baseline_profile.prof).

### Implemented path

`vector_ops='streamed'` is available in the constructor, `ground_state`, magnetisation and the DSL. It is
independent of the earlier `contraction` option. Small native loops replace full-size temporary products in
`w -= coefficient * vector` and the final ordered sum of Krylov vectors, writing directly into the destination.

The implementation retains FP64, modified Gram-Schmidt projection order, the NumPy dot products and norms,
tridiagonal eigensolve, stopping tests, iteration budgets, truncation and sweep schedules. Multiply/add
contraction is disabled locally in these two functions to preserve NumPy's separate rounding. The surrounding
compiler preset is restored. Pointers remain owned by live Python arrays and are not retained beyond the call.
The code handles strided eigenvector coefficients and the extra unused Krylov vector possible at iteration
budget exhaustion. Cross-platform bitwise equivalence has not been established; the claim below concerns the
tested CPU/compiler build.

```python
energy, engine, info = edc_dmrg.ground_state(model, D=384, vector_ops="streamed")
```

### Full D384 result

An uninstrumented ABBA sequence uses a fresh engine for every run and includes initialization, both warmups
and all five main sweeps. Model construction and library preparation are recorded separately; these and final
state hashing are outside the reported wall time. State hashing is not timed separately.

| Run | Vector operations | Wall seconds |
|---|---|---:|
| 1 | NumPy | 60.89189964899924 |
| 2 | Streamed | 60.167888222998954 |
| 3 | Streamed | 57.39324651500101 |
| 4 | NumPy | 61.443115599999146 |
| Median | NumPy | 61.167507624499194 |
| Median | Streamed | 58.78056736899998 |

The ratio of medians is **1.0406076423270125**. Variation is substantial relative to the difference, so this is
a small exploratory result, not an established larger-case speedup. All four runs have energy
**-26.642012299277184**, **4,291** Hamiltonian products, identical histories and identical complete MPS byte hashes.
Peak RSS is **364,088 KiB**. Agreement of trajectories does not establish convergence of a finite-D, finite-sweep
calculation to the exact ground state of the 60-site system.

Data: [`dmrg_vectors_384_exploratory.json`](dmrg_vectors_384_exploratory.json).

## 7. Numerical and integration evidence

The focused tests cover the actual boundary conditions introduced here, rather than only the measured winner:

- Joint real/complex spectra against an independent `SubEngine`; a forced nonbaseline/original winner;
  original-strategy survival when native workspace fails; common preparation ordering and one-large-engine
  lifetime; numeric/metadata byte accounting; accumulation; zero operators, reinstallation and private
  workspace growth after retune; invalid-retune rejection without mutation.
- Cache miss/hit correctness for real and nonzero-momentum complex sectors; exact products with overwrite and
  accumulation; actual new-process reuse; model/work/thread invalidation; malformed/oversized records and
  invalid partitions; forged previous admission under a current tiny budget; explicit write failures;
  set/frozenset point-operation collections; and a real CLI miss followed by a hit.
- CLI ordinary solves, conflicting routes, point scans and the genuine reduced-basis family scan.
- DMRG: 24 full small-model solves across six cases and two seeds, each with NumPy and streamed vector paths;
  independent ED energies and full-spin residuals; complete state/history/product/bond equality; exhausted
  `maxit=1,2,5`; the planned-contraction combination; vector tails; and an adversarial case where FMA would
  change the result by `2**-54`.
- Twelve pristine-upstream DMRG comparisons across three cases and four paths (`upstream`, `baseline`,
  `cached`, `planned`, all using NumPy vector operations), including a 60-site `D=96` case, matching energies,
  full histories, product counts and complete MPS hashes. This checks that the added native functions did not
  change the existing numerical paths in the tested compiler build. Streamed vector operations are checked
  separately by the small-model solves and D384 sequence above.

The small DMRG checks have maximum independent ED energy error **3.4638958368304884e-14** and maximum full-spin
residual **2.864510393625521e-10**. Their [initial evidence](dmrg_vectors_validation.json) and
[final rerun](final_dmrg_vectors_validation.json) are preserved. The
[upstream comparisons](upstream_verification.json) make no timing claim.

Final commands, return codes, captured output and source hashes are recorded in
[`final_validation.json`](final_validation.json). The final source identities are checked against the final
performance artifacts as well. Earlier measurements are explicitly marked as historical checkpoints.

## 8. Reproduction and useful next boundary

From the repository root, with a warm compiler cache and an available logical CPU chosen for affinity:

```bash
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python bench/execution_workflow.py --repeats 3 --counts 1 4 8 \
  --expected-products 200 --output workflow-repeat.json

taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python bench/execution_cache.py --repeats 3 --output cache-repeat.json

taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=1 \
  python bench/dmrg_vectors.py --D 384 --seeds 0 --repeats 2 \
  --output dmrg-repeat.json
```

The delivered ED path now covers construction admission, joint scalar selection, ordinary solve/scan use,
persisted choice replay, stale-evidence reporting and independent numerical verification. Its practical lesson
is that the compiler should optimize representation and execution together, and account for how often the plan
will be used. Choosing how much to spend on search is a separate policy question: estimated selection remains
valuable for short jobs, measured selection provides calibration, and a matching cache avoids repeating it.

For DMRG, the larger profile points toward effective-H application and Krylov work rather than repeated plan
construction. The streamed update experiment is complete enough to preserve, but its modest variable result
does not justify changing the default or claiming a broad acceleration. Further work would need a specific
effective-H contraction/layout hypothesis or measurements on a real target GPU/accelerator. This exploration
does not infer such hardware speedups from the CPU results.
