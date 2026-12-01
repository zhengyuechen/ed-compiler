Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/REPRODUCE.md (copied 2026-11-30; the original is not maintained here)

# Reproduction and patch notes

## 1. Identity and deliverables

- Baseline main: dfb0d385a0c43285d2b82273e05339fa4558dbed.
- Earlier research reviewed separately: 55bd1a6c86a950c4a21c807cb8f16932bb4c12ca; it was not merged.
- Local implementation branch: research/antiunitary-real-ed.
- Implementation commit: 76b16fe8a13f7246544aceb89e64ea78c8d74cb3.
- SHA-256 of implementation.patch:
  cb257583d5caf09c744f6536df766bca590549e9e39dbec9ae8b78d32ccf1f2d.
- The patch went through apply --check, an actual apply and a SHA-256 comparison of all eight files on a fresh, independent baseline worktree; results in patch_validation.json.

The patch contains 8 implementation/entry/documentation files, 527 lines added and 4 lines removed. research/2026-11-29_structural holds the additional derivations, independent verification programs, raw data, failure records and reproduction programs; the complete archive includes that directory. Nothing was committed to the remote or to main.

## 2. Environment

Measured environment: Linux x86_64, AMD EPYC 7763, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, GCC/OpenMP. Performance experiments were pinned to logical CPU 0, with OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1. The host reported 9 usable logical CPUs and about 10 GB of memory; no CUDA compiler and no usable GPU.

Running the core needs the repository's existing dependencies and a C/OpenMP build environment; the reference programs need SciPy; plotting additionally needs Matplotlib. Ordinary verification can use other compatible NumPy/SciPy versions, but the last floating-point digits, iteration counts and wall-clock times may change. All original accuracy requirements should be kept.

## 3. Applying to an existing repository

In an independent checkout/worktree with no unsaved user changes, put the patch and the research directory in the appropriate places. The example puts the patch in the repository root:

~~~bash
git switch -c research/antiunitary-real-ed-repro dfb0d385a0c43285d2b82273e05339fa4558dbed
git apply --check implementation.patch
git apply implementation.patch
python -m pip install -e .
~~~

The local implementation branch here was not pushed, so one cannot assume research/antiunitary-real-ed exists on the remote; the patch is the delivery path that does not depend on a new remote branch. If taking the research files from the complete archive, keep the relative path research/2026-11-29_structural so that the scripts can locate the repository root.

Checking out the old joint-execution-planning branch and directly overwriting this round's files with it is not recommended; it lacks the features of the latest main.

## 4. Minimal actual invocation

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python edc_cli.py examples/kagome18_real.edc
~~~

The example uses CPU/sub, real_basis=auto, stored=0, tol=1e−12, rtol=1e−10. rtol passes the solver's existing Ritz-residual stopping condition in from the ordinary CLI entry; omitting it keeps the original energy-stability condition. The true residual is still checked after the observation; the Ritz residual cannot replace this check.

Minimal Python form:

~~~python
import numpy as np
import edc_lattices
import edc_hubbard_sym
from edc_real import RealSubEngine

cl = edc_lattices.LatticeCluster('kagome', (3, 0), (0, 2))
H = cl.heisenberg(1.0)
e = RealSubEngine(H, 10, cl, (2*np.pi/3, 0), 'X0', stored=False)
energy, iterations, seconds = e.ground_energy(tol=1e-12, rtol=1e-10)
psi_real, energy_checked, residual = edc_hubbard_sym.ground_state_vector(e)
psi_old_coordinates = e.to_complex(psi_real)
print(energy, energy_checked, residual, e.memory_accounting(vectors=3))
~~~

matvec only accepts non-overlapping contiguous float64 one-dimensional arrays; a general complex state must keep its real and imaginary parts explicitly and must not be forced to its real part. Vectors saved to disk should also record the sector, P, phase order and code identity; no new long-term self-describing ED state file format has been added at present.

## 5. Full correctness reproduction

First keep a copy of the original data from the archive; the scripts below rewrite the result JSON. Run single-threaded:

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python test_real.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python test_quickstart.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python test_cli.py
python check_package.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python research/2026-11-29_structural/independent_reference.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python research/2026-11-29_structural/adversarial_checks.py
OPENBLAS_NUM_THREADS=1 \
  python research/2026-11-29_structural/antiunitary_algebra_checks.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python research/2026-11-29_structural/physics_demo.py --prepare --validate
~~~

physics_demo's prepare rebuilds the ground state, target matrix and S+ source from the original fixed-Sz matrix; validate then compares independently using the generated real kernel. The supplied physics_reference.npz also allows running --validate only; this round's final re-check used that route, and prepare had actually been run earlier.

run_validation.py runs the same set of checks serially and saves all stdout/stderr; its last item assumes the reference file already exists. The final actual records are in final_validation.json and validation_logs/. The initial failures and the revision process are in initial_validation.json and VALIDATION.md.

Expected test coverage:

- the new entry's 5 unittests pass, including a genuine Lanczos/replay above 400 dimensions.
- the original CLI's small square/kagome/Hubbard examples pass; the complete quick start covers 924 states.
- 35 declared modules are consistent with the files; 25 are importable on CPU, 10 GPU-only are marked as needing the GPU extra, zero failures.
- independent projector/reference: 9 positive and 5 negative cases pass.
- adversarial script: 24 recorded items pass.
- original algebra script: 4 correct examples and 1 expected failure mechanism pass.
- 18-site physical response: the Hv, lowest 18 levels, weights, source parity and residual requirements for two q pass.

### Reproducing the rejected response chain

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python research/2026-11-29_structural/physics_demo.py \
  --prepare --validate --steps 180 --out /tmp/edc-physics-180
~~~

This command should fail at the response-accuracy threshold; do not lower the tolerance to make it pass. --steps 600 reproduces the problem on the second q where "the two implementations agree but the true residual still misses the target". The archive keeps both failure summaries.

## 6. Fair performance reproduction

Do not run other heavy CPU jobs at the same time. Choose one logical CPU that the current process can actually use; this round used 0.

~~~bash
python research/2026-11-29_structural/run_benchmarks.py --repeats 3 --cpu 0
python research/2026-11-29_structural/analyze_benchmarks.py
OPENBLAS_NUM_THREADS=1 python research/2026-11-29_structural/plot_results.py
~~~

For each case/policy the runner sets up a private empty compile cache for a cold run, followed by three new warm-cache processes; each warm process rebuilds the basis and solves from three physically identical starting states. It sets the thread count and taskset automatically, rotates the policy order, and never measures concurrently. The complete raw records contain source hashes, per-run iteration counts, true residuals, compile/basis/operator costs, the single-Hv distribution, workflow, process wall-clock time and peak RSS.

The same numeric RNG seed for the old/new compact basis does not mean the same physical vector; the benchmark.py fixture converts between the true coordinates and checks with Hv, so this step must not be removed in order to compare iteration times directly. The fixture construction is listed separately as verification work, not production engine tuning.

Every policy uses FP64, the same Hamiltonian/sector, tol=1e−12, rtol=1e−10, maxit=2000, stable=3, keep=False. The original stored and layout competitors are included. The complete workflow includes reconstruction and total-spin observation; imports/Hv diagnostics additionally have full parent-process times.

Do not use the seconds of the reference SciPy sparse matrix product against the seconds of the generated C kernel to claim a speed-up of the new algorithm. Do not write these CPU results up as H100 measurements.

## 7. File index

| File | Purpose |
|---|---|
| REPORT.md | Self-contained conclusions, derivation, implementation, physics and cost |
| HANDOFF.md | Completion state and first unimplemented step |
| SOURCES.md | Closest work, targeted search scope and novelty boundaries |
| BENCHMARKS.md / benchmark_analysis.json | All exact cost results and matching checks |
| INDEPENDENT_VALIDATION.md / independent_validation.json | Complete small-system reference |
| PHYSICS_DEMO.md / physics_results/ | Physical definitions, accuracy and failure records |
| antiunitary_audit.md / antiunitary_algebra_results.json | Phases, stabilisers, signs and counterexamples |
| adversarial_results.json | Input/interleaving/root-order/metadata checks |
| audit_main.md / audit_prior_planning.md | Independent audits of the two branches |
| MANIFEST.json | Environment, implementation identity and file hashes |
| implementation.patch / patch_validation.json | Minimal patch and independent apply verification |
