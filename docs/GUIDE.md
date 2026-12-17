# Guide

The [README](../README.md) has the quick start. This page lists the modules and shows the less common entry points.
Run the commands from the repository root after `python -m pip install -e .` (or with `PYTHONPATH=src`).

See the [verified benchmark](../bench/ed/VERIFIED.md) for matched physical starts, energy-only and eigenpair checks, and device measurements. SciPy and CuPy reuse the internal operator.

## Modules

### Exact Diagonalization (Core, Lattices, Layout, Multi-GPU)

| Module (in `src/`, package `edc`) | What |
|---|---|
| `edc` (`src/edc/__init__.py`) | spin-1/2 models (exchange, zz, field, any bonds), Sz sectors, site-permutation groups at momentum zero; matrix-free, row-blocked and stored kernels; autotune; C/OpenMP |
| `edc/ed/k.py` | translation symmetry at any momentum (complex), C/OpenMP |
| `edc/ed/gpu.py` | CUDA versions: table engine (setup on the GPU), any momentum, memory-lean engines (bitmap rank, representatives on the fly), rectangle space groups |
| `edc/ed/gpu_lean.py` | memory-lean GPU engine for any cluster and sector (momentum, 1D irrep, spin flip), table-based representative search, two-vector Lanczos, compiled observables |
| `edc/lattice/square.py` | square-lattice clusters with any periodic vectors (tilted included), point groups, momenta, 1D irreps, J1-J2 models |
| `edc/lattice/clusters.py` | triangular, honeycomb, kagome (and square) clusters; point groups C4v/C6v; all 1D irreps of any little group |
| `edc/ed/sub.py` | spin engine with sublattice-table representatives and a compact index; C/OpenMP and CUDA; several GPUs of one node; other symmetric operators on the same tables (`operator`) |
| `edc/ed/layout3.py` | kagome, nearest-neighbour Heisenberg, sector k = 0 / trivial irrep / spin-flip even on clusters with inversion only: one product through three layouts of the vector; `solve engine=layout3`; 2.3 times the on-the-fly sub engine on one H100 at 36 sites |
| `edc/ed/glayout.py` | spin-1/2 models on kagome, triangular and square clusters, any symmetry block (momentum, 1D irrep, spin flip, any S_z; XXZ, further-neighbour bonds): the product through layouts of the vector (`solve engine=layout`; C/OpenMP and CUDA; same interface as `edc.ed.sub.SubEngine`, `pair_unroll=True`, `real_form=True`) |
| `edc/ed/nou1.py` | the layout engine without S_z conservation: triangular XXZ with the bond-dependent S^z S^+- term and a field along z, symmetry blocks of the magnetic group (rotations with N_up phases, mirrors as antiunitary elements: real form), M and M^2 per row; C/OpenMP and CUDA; driver `bench/ftlm/nou1_ftlm.py --sym all` |
| `edc/ed/mgpu.py` | bulk-transpose multi-GPU S_z product across several GPUs of one node |
| `edc/hubbard/kron.py`, `edc/hubbard/gpu.py` | Fermi-Hubbard with fixed N↑, N↓, species-product kernel; `kron` also takes per-site, density, correlated-hopping and pair-hopping terms (reference for small systems) |
| `edc/hubbard/sym.py` | Fermi-Hubbard with translations, point group (1D irreps), any momentum and spin flip; representatives found species by species; one generated source for C/OpenMP and CUDA; optional per-site $U_a$, $\epsilon_a$, density-density $V$ and $V_{\uparrow\downarrow}$ on any pairs, correlated hopping $t_n$ and pair / spin-flip hopping $t_c$ on any bonds (`hubbard_model`, `vector_bonds`: single band with $t, t', t'', t_n, t'_n, t''_n, V, V_{\uparrow\downarrow}, t_c$); complex boundary twist (`hubbard_model(..., twist=)`, uniform gauge; point group = the twist's stabiliser, the operations with $g\mathbf A\equiv\mathbf A$ modulo $2\pi\mathbb Z^2$ exactly (those that would need a gauge transformation $U_{\mathbf G}$ are left out); each block's physical momentum $\mathbf K_{\rm phys}=\mathbf k-N\mathbf A$ (characters $e^{-i\mathbf k\cdot\mathbf R}$: a plane wave $c^\dagger_{\mathbf p}$ has $\mathbf k=\mathbf p$ and energy $\epsilon(\mathbf p-\mathbf A)$); square clusters); stored products as 2-byte codes into a value table (full values when the codes do not fit or the sector is complex); run-time couplings (`retune`), per-term expectation values (`term_expectations`) |
| `edc/hubbard/kohn.py` | Kohn Drude weight $D_0=\partial^2E_0/\partial A_x^2$ of the single-band model (`Kohn(cl, nup, ndn, k, irrep, flip, t, tp, tn, tnp, U, V, Vud, tc)`, `drude()`) in real arithmetic: $D_0=\langle\tau_{xx}\rangle-2\langle\phi|(H-E_0)^{-1}|\phi\rangle$, $\phi=K_x\psi_0$ ($K_x=-i\,\partial H/\partial A$, real antisymmetric) in the sector with characters $\chi(g)s(g)$ ($s=-1$ for $C_2$, $M_x$); current and $\tau$ summed over the images of each bond (pair part of $t_c$ with charge 2, spin flip without); generated C/CUDA kernels in a library of their own; $\Lambda$ as a Lanczos continued fraction. $D_0$ is the ground-state Drude weight only when $\psi_0$ is the ground state of the whole system (`Kohn` does not scan sectors); `drude()` returns `below` (lowest Ritz value of the current sector minus $E_0$) and warns when it is negative |
| `edc/hubbard/emery.py` | Three-band Emery model of the CuO$_2$ plane on `LatticeCluster('cuo2', ...)`: uniform gauge on bipartite clusters (`emery_bonds`, `emery_vpd_pairs`, `emery_model`), physical labels of the blocks (`map_emery_qnum`) |
| `edc/ed/rows.py` | ring-of-rows engine: total spin S = 0 together with both translations on tori |
| `edc/ed/plan.py` | measure, then choose: the fastest product for this machine and sector |
| `edc/cli.py` (command `edc`) | plain-text model description (`lattice`, `model`, `couplings`, `bond`, `sector [all]`, `solve`, `measure`) for all lattices and engines |
| `edc/ed/autolayout.py` | optional CPU partition discovery and selection; exact symbolic dimensions/layout counts, construction-memory screening, heuristic or measured selection, explicit tuning cost |
| `edc/ed/execution.py`, `edc/ed/execution_cache.py` | opt-in joint layout and scalar-kernel selection for ordinary ED; explicit setup/pilot costs, memory admission, and validated cross-process JSON choice reuse |
| `edc/ed/glayout_native.py`, `edc/ed/batch_plan.py` | opt-in native scalar/batch orchestration and measured native-versus-fused batch selection; explicit pilot/workspace budgets, live-retune-safe products |
| `edc/ed/layout_shards.py` | experimental single-process reference for spectator-column sharding; exact gather/reduce payload counts for a defined protocol, with work-balance tradeoffs |

### Thermodynamics, FTLM, NLCE & Spectra

| Module (in `src/`, package `edc`) | What |
|---|---|
| `edc/nlce.py` | site-based numerical linked-cluster expansion (NLCE) for spin-1/2 XXZ models on the triangular lattice in a field along z, with Wynn resummation: clusters grouped by bond graph (canonical form with edge colours), integer coefficients per graph cached on disk, spectra per S^z sector in C/OpenMP (`python -m edc.nlce NMAX ALPHA --out f.json`) |
| `edc/ed/levels.py`, `edc/tridiag.py` | the lowest distinct levels of one block by two-vector Lanczos, stopped by an error bound on every Ritz value; tridiagonal eigensolver helpers |
| `edc/ed/scan.py`, `edc/ed/family.py` | H_A + λ H_B parameter scans as one family (reduced basis on one stored connectivity) |
| `edc/ed/measure.py` | spin structure factor S(Q), M²(Q) of a sector's ground state on any lattice (Cartesian positions, star of Q) |
| `edc/ed/dsf.py` | longitudinal and spin-flip dynamical structure factor between translation sectors |
| `edc/ed/parton.py` | Gutzwiller-projected parton states in the translation-sector bases |

Full-sector FTLM of a spin-1/2 model on a cluster: `bench/ftlm/thermo_run.py KIND A1x,A1y,A2x,A2y J1[,J2...] --out
run.jsonl [--alpha a] [--engine auto --real-form]`, then `bench/ftlm/thermo_post.py`. `--zz FILE` adds S^z S^z couplings,
one line `i j V` per pair (cluster site numbers): long-range terms such as dipolar ones; a pair that already has a bond
adds V to its J_z. The couplings must have the symmetry of the cluster (the engines check every group element). On the
GPU the layout engine reads the energy of zz couplings without exchange from six small tables per pair of parts instead
of looping over them (`EDC_DIAG_LUT=0` puts them back in the bond loop).

Use a separate FTLM output per independent seed and concurrent writer. Restarting checks the assembled
Hamiltonian, periods, symmetry policy, effective seed, sampling schedule and requested engine settings.
Changing `--nup`, `--part` or time limits is safe. Keep the same code revision and environment when resuming.
Post-process disjoint compatible shards. A single unversioned full-sector file can still be read for
inspection with run=null. It cannot be merged or resumed. Concatenating files bypasses provenance
and is unsupported. New full-sector records (version 2) bind the effective couplings, input digests,
draw, actual seed, driver and engine sources, precision, schedule and block payload. Conserved
runs record the first random stream per sampled block. The stride stays 64 through 64 chains
and grows to the maximum scheduled count above that, preventing overlap with the next block.
IncompleteTrace retains compatibility with scripts that catch AssertionError for missing sectors.
Field-block
runs with --sym and --blocks-out use a separate field-blocks-v1 format. Keep the same field grid
when changing --blocks. The merge function rejects unverified or overlapping field-block exports.
Disorder comparisons check the filename, draw, stream, schedule and ensemble before pairing.

For either checkpoint format, preserve a torn file and recover into a new path.

```sh
python bench/ftlm/recover_checkpoint.py old.jsonl recovered.jsonl
```

Recovery drops only an unterminated final fragment. It refuses a bad committed row, duplicate,
incompatible identity, concurrent writer or existing destination. Resume with the original
parameters and the recovered path. With no complete rows start a fresh file. A SHA-256 checksum
detects accidental corruption and does not authenticate an untrusted writer. The regression
drivers are tests/test_thermo_restart.py, tests/test_field_restart.py and tests/test_thermo_pairing.py.

### Finite-Cylinder & Torus DMRG (CPU & GPU)

| Module (in `src/`, package `edc`) | What |
|---|---|
| `edc/dmrg/layer.py` | CPU cylinder DMRG; optional `vector_ops=streamed` avoids large temporary products in FP64 Krylov updates |
| `edc/dmrg/contract.py` | optional immutable DMRG plan cache and sparse slab schedules; `contraction=baseline`, `cached`, or `planned` |
| `edc/dmrg/gpu.py` | **current production GPU DMRG default** (`dmrg-shared-slab`, `DMRGGPU3g1slab`): grouped cuBLAS products sharing one `S^L`/`S^R` slab, optional `trlan=(12, 4)` FP32 Krylov basis |
| `edc/dmrg/state.py`, `edc/dmrg/excited.py`, `edc/dmrg/mirror.py`, `edc/dmrg/combine.py`, `edc/dmrg/vector.py` | saved DMRG states; further states of one sector; mirror images; combinations and Ritz energies in a span; states as vectors for checks |
| `edc/dmrg/rsp.py`, `edc/dmrg/gpu_stub.py` | experimental real-space parallel DMRG; host stub for non-GPU testing |
| `edc/dmrg/twist.py`, `edc/dmrg/sparse_layers.py` | twisted boundary conditions; layer bases of more than 12 spins |
| `edc/qcdmrg/` | fermion QC-DMRG for momentum-conserving active spaces, CPU reference engine and one-GPU engine: `model.py` (npz export, analytic composite-operator MPO with $O(N_c)$ channels, $\hat S^2$ channels, named orbital orders), `bond.py` (labels `(n_up, n_down, k)`, block layouts), `engine.py` (two-site DMRG, White's density-matrix correction, truncation floors, FP64 Davidson, $\langle H\rangle$, $\langle \hat S^2\rangle$, $\Delta k=0$ 1-RDM, `pulse(kappa=, measure=)` sticking test with the three-way verdict, `variance()` one- and two-site variances, `init_sci` selected-CI starts), `kernels_cpu.c` (C/OpenMP environments, matvec, batched SVD), `gpu.py` (`QCDMRGGPU`: the sweep on the device with grouped GEMM, SVD and dsyevd on the host; Hermitian folding from `MPO.adj`/`eta` when the MPO has them; `expect()` and the `obs.py` contractions on the device for lattice models), `lattice.py` (real-space lattice models on the same engine: `RealSpaceHubbardModel` with the terms and parameter names of `edc.hubbard.sym.hubbard_model` on open-x cylinders or tori, `EmeryCylinderModel`; a fermion term list assembled into a $U(1)\times U(1)$ MPO with one minimum vertex cover per cut and the adjoint tables `adj`, `eta`), `obs.py` (expectation values of fermion strings by contraction: density, rung density, Green function, spin, density and singlet pair correlations); checks `tests/test_qcdmrg_tiny.py`, `tests/test_qcdmrg_gpu.py`, `tests/test_qcdmrg_lattice.py`, `tests/test_qcdmrg_lattice_gpu.py`; drivers `bench/dmrg/qcdmrg/` (`probe64.py`, `run_cylinder.py`: the production M ladder of the single-band lattice models (L5, L7, N5, N7, electron or particle-hole side); with `--basis hybrid` the Hubbard cylinder of `hybrid.py` ($t$, $t'$, $t''$, $U$; `--ky`, `--ky-order`, any `--theta-y` such as `0.37pi`), column pinning `--pin-lambda 4|8` released after `--pin-until` on the same MPS, `--penalty-release last` and `--measure-full` ($\langle k'\rangle$, $I_y$, column correlations, pair matrix); ladders `b2x`, `ramp16k` add $M=12000$, $16000$; checks `tests/test_run_cylinder_hybrid.py`, `extrapolate.py`: $E$ extrapolated in $\Delta_2$ and in the discarded weight, with the $n(x)$ branch check for lattice runs) |
| `edc/qcdmrg/hybrid.py` | Hybrid real/momentum cylinder MPO with continuous transverse twist. Pass `order='col'` or `order='snake'` to `QCDMRG` to use the model's `ky_order`; `order=None` uses ascending orbital indices. CPU checks in `tests/test_qcdmrg_hybrid.py`. The GPU engine (`QCDMRGGPU`, with and without Hermitian folding) and the device observables (density, rung density, hybrid Green function, kinetic current, column correlations, pair matrix) are checked against the CPU engine and the host contractions on $3\times4$ at three twists in `tests/test_qcdmrg_hybrid_gpu.py`. After changing `eps_col`, call `eng.set_penalty(eng.penalty)` to rebuild the MPO; it also drops the $H$ and 1-RDM MPOs cached by `energy()` and `rdm1()`. At $U=0$ each spin's momentum is separately conserved, so a sweep started from one momentum-pair block can converge to an excited state even when its total momentum is correct; use multiple starts or explicitly cover the momentum-pair blocks. |

For interacting hybrid calculations too, a single start can converge to an excited eigenstate with zero discarded
weight. Compare independent starts or an exact reference where available; a small discarded weight alone does not
establish the lowest energy in the sector.

Davidson and the density-matrix alpha correction preserve spin symmetry. If a retained basis loses a singlet
direction at a cut, early-stage `noise` may restore it, but this is not guaranteed; this applies to both hybrid and
lattice paths. Production schedules should use noise in the early stages and finish with both noise and alpha set
to zero. In CPU job 4963799 noise resolved the 2x4 example but not the 2x6, (1,1), Ky=4 example; in job 4963913
an S² penalty found its singlet. A penalty targets the lowest singlet only when its strength lambda exceeds the
possible value of (E(S=0) - E(S=1))/2; check the final <S²> and convergence rather than assuming success. If the
ground state of the full sector could have S >= 1, also run the (N_up+1, N_down-1) sector when it exists and take
the lower energy. This comparison and the penalty must be interpreted with the model's spin symmetry.
`HybridHubbardCylinder.neel` returns a single determinant, not an equal sum with its spin-flipped partner; open-shell
initial states therefore do not impose a fixed spin-flip parity. This does not by itself guarantee the ground state.

### Infinite Cylinders (VUMPS & Excitations)

| Module (in `src/`, package `edc`) | What |
|---|---|
| `edc/umps/vumps.py`, `edc/umps/excitations.py`, `edc/umps/probe.py` | uniform MPS (VUMPS) of infinite cylinders, plane-wave excitations at any momentum, probe-started spectra, on the GPU |
| `edc/umps/block.py`, `edc/umps/group.py`, `edc/umps/batch.py`, `edc/umps/slab.py` | merged layers, grouped and batched transfer steps, slab stacks in label chunks for the infinite-cylinder code |
| `edc/umps/excitations_dist.py`, `edc/link.py` | the excitation product split over two GPUs or two nodes; two-rank GPU transport |

### SU(2) Helpers & Custom GEMM/BLAS Backends

| Module / Research Driver | What |
|---|---|
| `edc/dmrg/su2_sym.py`, `edc/ed/triplet_source.py` | symmetries of saved SU(2) layer states; position-defined spin rules measured against the lowest triplet |
| [`explore/su2ed/su2ed_kernels.py`](../explore/su2ed/su2ed_kernels.py) | custom H100 SM90 FP64 `mma.sync.m16n8k16` K-merged GEMM kernels + cached per-shape tile auto-tuner (replaces grouped cuBLAS on compute capability 9.0) |
| [`explore/su2ed/su2ed_cpu.py`](../explore/su2ed/su2ed_cpu.py) | custom CPU C/OpenMP AVX-512/AVX2/NEON plan-specialised GEMM kernels with packed reduced matrices |
| [`explore/dmrg/`](../explore/dmrg) | experimental SU(2) × momentum layer DMRG and chained BLAS/C contraction engines |

## Triplet source measurement

Measure a position-defined spin rule against the whole lowest triplet level on a kagome torus:

```bash
python src/edc/ed/triplet_source.py 2,0,0,2 explore/kagome_gap/torus/tsource/rules/site_up.json out=source12.json device=gpu
```

Rules are JSON files in `explore/kagome_gap/torus/tsource/rules/`; `check_small.py` and `compare.py` beside them are the independent checks.

### SU(2) state measurements

On a GPU node, `python src/edc/dmrg/su2_sym.py STATE.pkl out=sym.json device=gpu energy=1 ops=T,P`
measures half-period translation, reflection, class weights and T-projected energies directly
in the saved `(2j,k)` multiplet representation. Run the 24-site reference check
(`explore/kagome_gap/torus/su2sym/check24.py`) before measuring production states.

## GPU DMRG on kagome cylinders

Install the GPU dependencies with `python -m pip install '.[gpu]'` on a CUDA 12 system.
From the repository root, run the GPU engine (`edc.dmrg.gpu.DMRGGPU3g1slab`) and its small-cylinder check:

```sh
OPENBLAS_NUM_THREADS=1 python bench/dmrg/gpu/check_small.py check.json gpu
OPENBLAS_NUM_THREADS=1 python bench/dmrg/gpu/bench60.py 1200 gpu 30 0 energy.json
```

The `edc` model-file
DMRG command uses the CPU backend. The following commands profile CuPy allocations and
measure magnetisation and bond energies on a five-ring YC8 cylinder:

```sh
python bench/dmrg/gpu/mem_profile.py 5 4 2400 28 3 mem.json
python explore/kagome_gap/kg_run.py . 5 4 800 yc8.json sz=0,1
```

Memory profiling changes execution time. Use a separate run for timing.

### Saved states and further states of one sector

`edc.dmrg.state` writes a DMRG state (every layer tensor with the labels and sector sizes of every bond) to one file
and reads it back into the CPU engine or a GPU back end. `edc.dmrg.excited` finds further states of the same
(S_z, momentum) sector as the lowest state of H + w sum |earlier state><earlier state|, with the earlier states taken
from files or from engines in memory:

```python
import edc.dmrg.layer as ed, edc.dmrg.state as st, edc.dmrg.excited as ex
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
(`edc.dmrg.vector`) and measured with the Hamiltonian of the bond list. The first two run on a CPU; `gpu` selects the
GPU engine.

```sh
python tests/test_dmrg_states.py
python bench/dmrg/gpu/check_state.py host
python bench/dmrg/gpu/check_excited.py 3 3 0 13 1 1000 3 4 host     # 24 spins, two lowest levels 0.00067 apart
python bench/dmrg/gpu/check_excited.py 3 3 0 13 1 1000 3 4 gpu
```
The GPU engine records each local solve (`eng.reslog`, `edc.dmrg.gpu.cap_table`) and releases unused CuPy pool blocks
before every solve and move.
For orthogonal-state runs, `excited(base, host_stored=True)` keeps reference tensors on the host and transfers them one layer at a time.

`edc.dmrg.mirror` exchanges the ends of compatible cylinders. `edc.dmrg.combine` builds the overlap and Hamiltonian matrices of saved states and computes the Ritz energies in their span. Run the CPU checks with

```bash
python tests/test_dmrg_mirror.py
python tests/test_dmrg_grouped_states.py
python bench/dmrg/gpu/ritz_check.py host
```

The experimental total-spin and momentum implementation is in `explore/dmrg/`. Run `python explore/dmrg/su2_gemm_check.py` to check the chained BLAS contractions against exact energies.

## Running

macOS: Python 3.12 with numpy, scipy and threadpoolctl; clang from the Command Line Tools; the OpenMP runtime in `src/edc/vendor/` is loaded
automatically. Linux: gcc with `-fopenmp`; CuPy (`cupy-cuda12x[ctk]`) for the GPU engines. Compiled libraries are
cached in `~/.cache/edc` (override with `EDC_CACHE`).

Threads: the compiled loops use `OMP_NUM_THREADS` (else the CPUs the process may run on); the CPU layer DMRG uses
`EDC_DMRG_THREADS`, else the same count, and holds every BLAS library at one thread during its sweeps and calls.
Automatic memory choices follow the job's limit (`edc.host_memory()`: Slurm allocation, cgroup, physical memory).

```bash
python tests/test_edc.py
```

```bash
python bench/ed/e2e_edc.py square:4x8:sym 8
```

```bash
edc examples/square4x4_j1j2.edc
```

## Automatic layout and execution-planning exploration

The [complete research report](../benchmarks/results/2026-11-29_automatic-layout/README.md) records the implementation, CPU measurements,
independent numerical checks, negative results, memory costs, and reproduction commands. Raw timing samples and
exact communication counts are retained beside it. The existing layout-selection and DMRG defaults are unchanged.

To try measured CPU layout selection:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 edc examples/kagome24_auto_layout.edc
```

Add `layout_policy=estimated` or `layout_policy=measured` to a supported `solve engine=layout device=cpu` command.
`layout_memory_mib` screens construction plus reserved vectors; it is not a whole-job memory limit. Measured
selection pays for candidate construction and timing, so reuse is important. The current selector supports CPU
table/table layouts only. CPU `LayoutEngine.batched(R)` fuses mapping/transition work for multiple vectors and
reports its additional workspace. The GPU batch implementation is unchanged; none of this exploration's new
timings are GPU measurements.

For a fixed layout, `edc.ed.batch_plan.choose_batched(engine, R)` can choose between fused execution and the
native serial wrapper. The best strategy can change after changing the site partition. Its pilot cost and
buffer budgets are explicit, and a retune invalidates the old timing evidence while preserving numerical
correctness. `edc.ed.glayout_native.native_matvec(engine)` provides the native wrapper for ordinary Lanczos.

### Joint selection for ordinary ED, with optional choice reuse

The [second-round report](../benchmarks/results/2026-11-29_joint-execution/README.md) follows the ordinary scalar solver all the way
through setup, selection and repeated solves. `edc.ed.execution.choose_execution(...)` crosses each admitted
layout with the original and native scalar implementations. It minimizes setup plus an expected number of
products, while reporting all search and final-build costs separately. The existing solver defaults remain.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 edc examples/kagome24_joint_execution.edc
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
`edc.dmrg.layer.ground_state(...)`. The default is `vector_ops=numpy`. The tested D384 result is a small exploratory
gain with variable timings, so it is retained as an opt-in implementation rather than a general speed claim.

### Connectivity preflight

When every orbit survives projection, a weighted Burnside count gives the number
of exchange entries before building a basis. Each antiparallel active bond emits one entry,
including duplicate destination columns. Count fixed configurations weighted by
that number and divide by group order. The native routine uses permutation
cycles and integer polynomial coefficients. A complemented fixed configuration
alternates around each cycle. Spin inversion must be positive or absent. A
nontrivial spatial character is allowed if it acts trivially on every stabilizer.
The cyclic case below also handles excluded orbits.

```python
from edc.ed.storage import full_storage
from edc.lattice.clusters import LatticeCluster

cl = LatticeCluster('kagome', (2, 2), (-2, 2))
args = cl.heisenberg(1., .05), 12, cl, (0., 0.), 'X0', 1
size = full_storage(*args)
assert (size.rows, size.entries, size.payload_bytes) == (43276, 2166708, 11612740)
lo, hi = size.prefix_bounds(6 << 20)
assert 0 < lo <= 23167 <= hi < size.rows
```

A payload of None rules out this stored format. A smaller budget rules out
full storage. For partial storage, pass the same table budget to an unstored
SubEngine with `engine.build_stored(budget_bytes=6 << 20, partial=True)`.
Bounds include the 5% cutoff. They assume a successful allocation. Budget for
the basis, count workspace, live vectors, verification, allocator and context
separately. Run `python tests/test_full_storage.py` to compare sizes at every
row boundary on small blocks.

### Excluded momentum orbits

Suppose a cyclic spatial group of order $g$ acts freely on sites and spin
inversion is off. Configurations can still have shorter periods. For each
divisor $s$ of $g$, count configurations fixed by the subgroup of order $s$
and their total active antiparallel degree. Subtract the counts for all
strict multiples of $s$ in descending order to obtain the counts $F_s,W_s$
with stabilizer of order exactly $s$. Mark $s$ allowed if the character is
trivial on this subgroup. Then

$$
D = g^{-1} \sum_{s\text{ allowed}} s F_s, \qquad
P = g^{-1}\left(\sum_{s\text{ allowed}}s W_s -
                  \sum_{s\text{ forbidden}}W_s\right).
$$

To see why the last term has no factor of $s$, index each site orbit by
$j$ modulo $g$. In each orbit form the Fourier sum of the occupancies with
weights $\exp(2\pi i j/g)$. Every configuration with a nonidentity stabilizer
has zero sum on each orbit. Exchanging unlike spins changes at least one sum,
since different indices in the same orbit have distinct weights. Thus every
exchange into a forbidden configuration starts from a configuration of
trivial stabilizer. Reversing these exchanges counts exactly the lost terms
before division by $g$. For example, the six-site nearest-neighbor ring with
three up spins at momentum $2\pi/6$ has three rows. Twelve of the 60 directed
exchanges out of the surviving configurations end in alternating states.
The table has $(60-12)/6=8$ entries. Other projections with forbidden orbits
raise `ValueError`. Sublattice translations need not form a cyclic group.

### Named FP64 buffers and bulk copies

`size.vector_bytes` is $V=8D$ for real and $16D$ for complex vectors.
`size.verified_krylov(steps=m, keep=k)` describes a successful scalar iterative
stop with an explicit live input, integer retention cap, no refinement and two
final checks. If $m\le k$, reconstruction uses retained vectors and the
total is $m+2$ products. Otherwise the saved vectors are dropped, replay
adds $m-1$ products and the total is $2m+1$. The named peak includes the
out-of-place residual expression described in the method. Add the persistent
table bytes to this count to obtain a necessary budget at that stop.
Use the unconditional table plus $3V$ lower bound during the recurrence
when the stop is unknown. None of these tests can certify that a run fits.

`size.peer_receives(p)` gives one number per device for a single stored ring
product or replicated bulk gather. Each card receives the other $p-1$ pieces
once, for $(p-1)V$ bytes across the devices. A partial ring can also read
unstored rows remotely. This count covers only explicit peer copies.
