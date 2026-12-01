# ed-compiler

An operator compiler for exact diagonalisation. A model is written as terms on sites; the compiler finds the structure
of the bond list (families of bonds that act as a few shift-and-mask operations on the bit string), of the symmetry
group and of the Hilbert space, emits specialised C/OpenMP or CUDA code at run time, compiles it and drives a Lanczos
iteration with it.

## Changing the engine

Read the [contributor guide](AGENTS.md) before modifying a solver. It maps the CLI and benchmark drivers to the existing CPU/GPU implementations and the checks used to verify them. The [changelog](CHANGELOG.md) records changes to solver behavior and defaults.

## Quick start

Python 3.9 or later and a C compiler with OpenMP: clang from the Command Line Tools on macOS (`xcode-select --install`;
the OpenMP runtime comes with this package), gcc on Linux.

```bash
git clone https://github.com/zhengyuechen/ed-compiler
```

```bash
python -m pip install ./ed-compiler
```

This installs the command `edc`, which works from any directory. `check_package.py` checks what a user gets rather than
what is in the checkout — `py-modules` against the `edc*.py` files in both directions, then every declared module
imported from a directory that holds nothing else, so a module that needs a sibling the manifest does not ship fails
here. With `--installed` it does the same to the installed package. Twenty-four of the thirty-four modules import
without CUDA; the other ten are the GPU engines and need the `[gpu]` extra below (their import raises
`ModuleNotFoundError: cupy`, which the check reports as GPU-only rather than as a failure). A model is a few lines of text:

```bash
cat > kagome12.edc <<'EOF'
lattice kagome a1=2,0 a2=0,2
couplings J1=1
sector Sz=0 k=0,0 irrep=X2 flip=+1
solve device=cpu
EOF
```

```bash
edc kagome12.edc
```

It prints one JSON line. The first run compiles the kernel (6 s on an Apple M2 Pro); later runs take it from
`~/.cache/edc` (0.3 s):

```json
{"lattice": "kagome", "N": 12, "model": "heisenberg", "device": "cpu", "engine": "sub", "nup": 6, "k_over_pi": [0.0, 0.0], "irrep": "X2", "flip": 1, "dim": 10, "E": -5.4448752169718535, "iterations": 10, "seconds": 0.23}
```

| | |
|---|---|
| Lattice | kagome, 12 sites: 2 × 2 unit cells of 3 sites |
| Boundary | periodic in both directions: a torus with periods 2 a1 and 2 a2 (a1, a2 at 60°) |
| Hamiltonian | H = J1 Σ S_i · S_j over the 24 nearest-neighbour bonds, spin 1/2, J1 = 1 |
| Sector | S_z = 0, momentum (0, 0), irrep X2 (−1 under the sixfold rotation, +1 under the mirror S0), even under spin flip: 10 states |
| Reference | E0 = −5.444 875 216 — Läuchli, Sudan, Sørensen, PRB 83, 212401 (2011), Table 1, N = 12 |
| Tolerance | \|E − E0\| < 1e-9, one unit of the last published digit; `seconds` and the last digits of `E` vary |

The same number comes out of a dense diagonalisation of the 924 states with S_z = 0 that uses none of this code:
−5.444 875 216 972 (`test_quickstart.py`, agreement to 1e-10). With `sector Sz=0 all` in place of the sector line every
symmetry block of S_z = 0 is solved; the lowest level is the same and the block sizes add up to 924.

`edc --help` prints the model language; `examples/` holds more models (square J1-J2, scans, Hubbard, DMRG on cylinders).

## Triplet source measurement

Measure a position-defined spin rule against the whole lowest triplet level on a kagome torus:

```bash
python edc_triplet_source.py 2,0,0,2 explore/kagome_gap/torus/tsource/rules/site_up.json out=source12.json device=gpu
```

See [the triplet source guide](explore/kagome_gap/torus/tsource/README.md) for rules, independent checks, probe recovery and cluster jobs.

### SU(2) state measurements

On a GPU node, `python edc_su2_sym.py STATE.pkl out=sym.json device=gpu energy=1 ops=T,P`
measures half-period translation, reflection, class weights and T-projected energies directly
in the saved `(2j,k)` multiplet representation. See
[`su2sym` checks and Slurm commands](explore/kagome_gap/torus/su2sym/README.md);
run the 24-site reference checks before measuring production states.

## Contents

| File | What |
|---|---|
| `edc.py` | spin-1/2 models (exchange, zz, field, any bonds), Sz sectors, site-permutation groups at momentum zero; matrix-free, row-blocked and stored kernels; autotune; C/OpenMP |
| `edc_k.py` | translation symmetry at any momentum (complex), C/OpenMP |
| `edc_gpu.py` | CUDA versions: table engine (setup on the GPU), any momentum, memory-lean engines (bitmap rank, representatives on the fly), rectangle space groups |
| `edc_lattice.py` | square-lattice clusters with any periodic vectors (tilted included), point groups, momenta, 1D irreps, J1-J2 models |
| `edc_gpu_lean.py` | memory-lean GPU engine for any cluster and sector (momentum, 1D irrep, spin flip), table-based representative search, two-vector Lanczos, compiled observables |
| `edc_lattices.py` | triangular, honeycomb, kagome (and square) clusters; point groups C4v/C6v; all 1D irreps of any little group |
| `edc_sub.py` | spin engine with sublattice-table representatives and a compact index; C/OpenMP and CUDA; several GPUs of one node; other symmetric operators on the same tables (`operator`) |
| `edc_measure.py` | spin structure factor S(Q), M²(Q) of a sector's ground state on any lattice (Cartesian positions, star of Q) |
| `edc_cli.py`, `examples/` | plain-text model description (`lattice`, `model`, `couplings`, `bond`, `sector [all]`, `solve`, `measure`) for all lattices and engines |
| `edc_family.py` | H_A + λ H_B at many λ in one pass (parameter scans) |
| `edc_layout3.py` | kagome, nearest-neighbour Heisenberg, sector k = 0 / trivial irrep / spin-flip even on clusters with inversion only: one product through three layouts of the vector (the spectator sublattice of each bond family is fixed first); `solve engine=layout3`; 2.3 times the on-the-fly sub engine on one H100 at 36 sites |
| `edc_glayout.py` | spin-1/2 models on kagome, triangular and square clusters, any symmetry block (momentum, 1D irrep, spin flip, any S_z; XXZ, further-neighbour bonds): the product through layouts of the vector. The sites are split into parts that the group permutes (three sublattices, or the four sublattices of a 2 x 2 cell); the bonds of a pair of parts act as one operator on every column of the remaining (spectator) parts, and the result is folded back with one lookup per pair of the orbit. `solve engine=layout`; C/OpenMP and CUDA; same interface as `edc_sub.SubEngine`. One H100, 36 to 40 sites: 3 to 37 times the on-the-fly sub engine, as fast as its stored connectivity with a fifth of the memory; with less device memory it stores fewer tables (`fold=`, `expand=`) |
| `edc_autolayout.py` | optional CPU partition discovery and selection; exact symbolic dimensions/layout counts, construction-memory screening, heuristic or measured selection, explicit tuning cost |
| `edc_execution.py`, `edc_execution_cache.py` | opt-in joint layout and scalar-kernel selection for ordinary ED; explicit setup/pilot costs, memory admission, and validated cross-process JSON choice reuse |
| `edc_glayout_native.py`, `edc_batch_plan.py` | opt-in native scalar/batch orchestration and measured native-versus-fused batch selection; explicit pilot/workspace budgets, live-retune-safe products |
| `edc_layout_shards.py` | experimental single-process reference for spectator-column sharding; exact gather/reduce payload counts for a defined protocol, with work-balance tradeoffs |
| `edc_dmrg_contract.py` | optional immutable DMRG plan cache and sparse slab schedules; `contraction=baseline`, `cached`, or `planned` |
| `edc_dmrg.py` | cylinder DMRG; optional `vector_ops=streamed` avoids large temporary products in FP64 Krylov updates while retaining projection order and convergence controls |
| `edc_hubbard.py`, `edc_hubbard_gpu.py` | Fermi-Hubbard with fixed N↑, N↓, species-product kernel |
| `edc_hubbard_sym.py` | Fermi-Hubbard with translations, point group (1D irreps), any momentum and spin flip; representatives found species by species; one generated source for C/OpenMP and CUDA |
| `test_*.py`, `check_dispersion.py` | correctness checks (exact values, dense diagonalisation, independent projected Lanczos) |
| `bench/` | benchmark drivers (edc, XDiag, QuSpin), figure scripts |
| `vendor/libomp` | OpenMP runtime used on macOS (Homebrew bottle 23.1.6) |

## GPU DMRG on kagome cylinders

Install the GPU dependencies with `python -m pip install '.[gpu]'` on a CUDA 12 system.
From the repository root, run the fixed-rule GPU solver and its small-cylinder check:

```sh
OPENBLAS_NUM_THREADS=1 python bench/dmrg_gpu/check_small.py check.json gpu3
OPENBLAS_NUM_THREADS=1 python bench/dmrg_gpu/bench60.py 1200 gpu3 30 0 energy.json
```

Use `gpu3s` to benchmark the optional block factorisation selector. The `edc` model-file
DMRG command uses the CPU backend. The following commands profile CuPy allocations and
measure magnetisation and bond energies on a five-ring YC8 cylinder:

```sh
python bench/dmrg_gpu/mem_profile.py 5 4 2400 28 3 mem.json
python bench/kagome_gap/kg_run.py . 5 4 800 yc8.json sz=0,1
```

Memory profiling changes execution time. Use a separate run for timing.

### Saved states and further states of one sector

`edc_dmrg_state` writes a DMRG state (every layer tensor with the labels and sector sizes of every bond) to one file
and reads it back into the CPU engine or a GPU back end. `edc_dmrg_excited` finds further states of the same
(S_z, momentum) sector as the lowest state of H + w sum |earlier state><earlier state|, with the earlier states taken
from files or from engines in memory:

```python
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_excited as ex
model = ed.Model(ed.kagome_cylinder(2, 3, tail=True))
E0, eng, info = ed.ground_state(model, 256, nup=9, K=0)
st.save_state(eng, "state0.npz", D=256)
second = ex.excited(ed.DMRG)(model, 9, 0, seed=1)
second.orthogonal_to("state0.npz", weight=4.0)
for alpha in ed.ALPHAS:
    second.sweep(256, alpha, 3e-5 if alpha > 0 else 1e-6)
print(second.last["E"], second.last["overlaps"])      # <psi|H|psi> and the overlap with the stored state
```

The checks compare with exact diagonalisation on small cylinders: every state is written as a vector on the spins
(`edc_dmrg_vector`) and measured with the Hamiltonian of the bond list. The first two run on a CPU; `gpu3r` selects the
GPU back end with a record of every layer solve (`edc_dmrg_gpu3r`).

```sh
python test_dmrg_states.py
python bench/dmrg_gpu/check_state.py host
python bench/dmrg_gpu/check_excited.py 3 3 0 13 1 1000 3 4 host     # 24 spins, two lowest levels 0.00067 apart
python bench/dmrg_gpu/check_excited.py 3 3 0 13 1 1000 3 4 gpu3r
```
Use `gpu3g` with `bench/dmrg_gpu/bench60.py` to run grouped cuBLAS products.
`edc_dmrg_gpu3gr.DMRGGPU3gr` also records each local solve and releases unused CuPy pool blocks after each sweep.
For orthogonal-state runs, `excited(base, host_stored=True)` keeps reference tensors on the host and transfers them one layer at a time.

`edc_dmrg_mirror` exchanges the ends of compatible cylinders. `edc_dmrg_combine` builds the overlap and Hamiltonian matrices of saved states and computes the Ritz energies in their span. Run the CPU checks with

```bash
python test_dmrg_mirror.py
python test_dmrg_grouped_states.py
python bench/dmrg_gpu/ritz_check.py host
```

The experimental total-spin and momentum implementation is in `bench/dmrg_su2/`. Run `python bench/dmrg_su2/su2_gemm_check.py` to check the chained BLAS contractions against exact energies.

## Running

macOS: Python 3.12 with numpy and scipy; clang from the Command Line Tools; the OpenMP runtime in `vendor/` is loaded
automatically. Linux: gcc with `-fopenmp`; CuPy (`cupy-cuda12x[ctk]`) for the GPU engines. Compiled libraries are
cached in `~/.cache/edc` (override with `EDC_CACHE`).

```bash
python test_edc.py
```

```bash
python bench/e2e_edc.py square:4x8:sym 8
```

```bash
python edc_cli.py examples/square4x4_j1j2.edc
```

## Automatic layout and execution-planning exploration

The [complete research report](research/automatic_layout/REPORT.md) records the implementation, CPU measurements,
independent numerical checks, negative results, memory costs, and reproduction commands. Raw timing samples and
exact communication counts are retained beside it. The existing layout-selection and DMRG defaults are unchanged.

To try measured CPU layout selection:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python edc_cli.py examples/kagome24_auto_layout.edc
```

Add `layout_policy=estimated` or `layout_policy=measured` to a supported `solve engine=layout device=cpu` command.
`layout_memory_mib` screens construction plus reserved vectors; it is not a whole-job memory limit. Measured
selection pays for candidate construction and timing, so reuse is important. The current selector supports CPU
table/table layouts only. CPU `LayoutEngine.batched(R)` fuses mapping/transition work for multiple vectors and
reports its additional workspace. The GPU batch implementation is unchanged; none of this exploration's new
timings are GPU measurements.

For a fixed layout, `edc_batch_plan.choose_batched(engine, R)` can choose between fused execution and the
native serial wrapper. The best strategy can change after changing the site partition. Its pilot cost and
buffer budgets are explicit, and a retune invalidates the old timing evidence while preserving numerical
correctness. `edc_glayout_native.native_matvec(engine)` provides the native wrapper for ordinary Lanczos.

### Joint selection for ordinary ED, with optional choice reuse

The [second-round report](research/joint_execution/REPORT.md) follows the ordinary scalar solver all the way
through setup, selection and repeated solves. `edc_execution.choose_execution(...)` crosses each admitted
layout with the original and native scalar implementations. It minimizes setup plus an expected number of
products, while reporting all search and final-build costs separately. The existing solver defaults remain.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python edc_cli.py examples/kagome24_joint_execution.edc
```

The example uses `execution_policy=measured` and an explicit `execution_cache` path. On first use it measures
the candidates; later matching invocations validate the cached decision and build one fresh engine. The
JSON stores a choice and historical timings, not basis arrays or executable code. Exact couplings, sector,
symmetry, selection options, relevant sources, compiler/CPU identity, affinity and declared thread settings
are part of the key. A cache hit is labelled as historical calibration, and all current memory/index checks
still run. One file holds one choice; use distinct paths to retain multiple sectors. This choice cache is
separate from the existing compiled-library cache controlled by `EDC_CACHE`.

`execution_policy` is mutually exclusive with `layout_policy`. Joint selection currently supports CPU
table/table layouts. `expected_products` is a work estimate, and `layout_memory_mib` is a construction and
reserved-workspace screen, not an operating-system memory cap. Supported symmetry-preserving retunes remain
valid but make the old timing and construction admission stale. The new installed dispatch rejects retunes
that break the selected symmetry group before changing the engine.

Measured search can cost more than it saves: in the tested eight-solve workload, the simpler estimated-layout
policy still won on total wall time. Choice reuse removes repeated pilot work, but the initial selection cost
must be paid and recorded. Raw observations, numerical residuals, exact timing scopes and the DMRG result are
included in the second-round report.

For the independent DMRG experiment, add `vector_ops=streamed` to a DMRG solve or pass it to
`edc_dmrg.ground_state(...)`. The default is `vector_ops=numpy`. The tested D384 result is a small exploratory
gain with variable timings, so it is retained as an opt-in implementation rather than a general speed claim.
