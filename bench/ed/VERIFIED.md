# Verified ED pilot

Use this driver to check whether an attempt on one device achieved the requested accuracy. It measures two fixed spin-1/2 kagome tori. The nearest-neighbour exchange sets the energy unit. Both use zero momentum, zero magnetization and positive spin flip. K12 has periods (2,0),(0,2), J2=0 and irrep X2. K24 has periods (2,2),(-2,2), J2=0.05 and irrep X0. The target dimensions are 10 and 43,276. The reference energies in the driver are previous numerical results. Compare them to the QuSpin arm, which takes the same bonds and generators and builds its own basis and matrix. The selected sectors carry one-dimensional characters, including the signs under rotations and mirrors. QuSpin warns about noncommuting generators. Check both the dimension and the resulting energy. No total-spin projection is requested.

Use a checkout with its standard dependencies. The GPU arms need CuPy and a visible CUDA device. The independent reference and observable pilot also need QuSpin. Use a fresh output directory for every attempt.

```sh
rev=$(git rev-parse HEAD)
python bench/ed/verified.py K24 sub --device gpu --revision "$rev" --out trial/cold --cache trial/cache
python bench/ed/verified.py K24 sub --device gpu --revision "$rev" --out trial/warm --cache trial/cache
python bench/ed/verified.py K24 layout --device gpu --revision "$rev" --out trial/layout --cache trial/layout-cache
python bench/ed/verified.py K24 quspin --device cpu --revision "$rev" --out trial/independent --cache trial/ref-cache
python bench/ed/budget_search.py --revision "$rev" --out trial/limits --cache trial/cache --mib 8 12 13 14 15 16
python bench/ed/check_observables.py --device gpu --out trial/observables
```

## Reading an attempt

The supervisor starts a fresh worker and preserves stdout, stderr and [result.json schema](verified.schema.json). An accepted attempt exits 0. A rejected attempt exits 1. A started record left by a killed supervisor is incomplete. Validate the JSON and acceptance condition together. The source digest covers the ED driver, its instrumentation and package Python files. Identify the full source archive separately at release.

- The denominator of the direct residual is the absolute value of J1 times the vector norm. Reapply the actual operator to the reconstructed state at the energy returned by the solver. The native reconstruction uses zero refinement. Test the normalized energy difference separately. The primary targets are 1e-8 for the residual and 1e-9 for energy. Use --target 1e-6 or --target 1e-10 for sensitivity. Neither check proves a global minimum. The dimension and the explicitly supplied generators identify this pilot's sector. A projector test is needed before admitting arbitrary sectors.
- For SubEngine use --storage full, --storage partial --table-bytes 5806254 or the default on-the-fly path. The driver reserves the final row pointer and compact lookup table before passing a reduced budget to the engine. It then checks the actual connectivity arrays. The cap applies to persistent table payload only. The optional CPU column-block format is excluded. LayoutEngine reports its own combined index counter. Component sizes are available array payloads at setup and one vector size. Null denotes an unobserved or inapplicable cost.
- The SciPy and CuPy eigsh arms share SubEngine products. QuSpin supplies a separate CPU matrix and uses SciPy eigsh. External stopping criteria differ. Treat a returned eigenpair as a candidate until direct checks pass. The same seed in two bases or on two RNG implementations does not specify the same physical vector. Avoid performance ratios without mapped starting states and equally tuned runs.
- The memory hook reads live and reserved bytes after successful allocations in the default CuPy pool, in the instrumented worker thread. Each phase peak is [live, reserved]. The pool excludes CUDA context, other allocators and vendor workspace. Device samples are [elapsed seconds, phase, device-used bytes] from memGetInfo at phase boundaries and nominal 10 ms intervals. Their maximum is a lower bound on device peak and can include other processes. Host peak RSS covers the worker. A --pool-bytes cap constrains only this pool. The grid reports its smallest accepted tested cap and the largest failed value below it.
- Process wall covers worker launch through exit including imports, warmup, a diagnostic product, synchronization, reconstruction, validation and worker serialization. The supervisor's own setup and final rewrite are outside it. A single matvec here is a diagnostic. Nested compiler time tracks the available CuPy NVRTC routine or edc.compile_source, which includes loading on a CPU cache hit. The planner timer covers LayoutEngine mode choice. Both overlap other phases. Cache labels describe files under the controlled cache root, without implying every kernel hits. These are instrumented trials.
- Negative controls include K24 sub --stop-rule energy and K12 sub --device gpu, whose default dense branch calls NumPy. K12 sub --device gpu --stop-rule force-krylov bypasses the dense cutoff explicitly. A transient allocation can be tested via --spike-bytes 67108864. Compare the recorded pair of boundary values with the transient phase peak.

## Other observables

The separate K12 diagnostic checks the lowest three eigenvectors of a QuSpin fixed-magnetization matrix against dense levels, including residuals and orthogonality. It compares the existing longitudinal DSF routine at q=(pi,0) with a full fixed-magnetization matrix, using the same Lorentzian width 0.08 and 301 frequencies. It measures the zeroth and first moments before broadening. The FTLM pilot reports signed mean error, standard error of that mean and RMSE over four complete seed runs relative to the exact block spectra. The measurements are per site for C, S and chi. Magnetization is normalized by N/2. With --device gpu, tiny dense diagonalizations and the independent references still use the CPU. The observable pilot supplies accuracy diagnostics only. It is separate from the time and memory contract for individual ED attempts.

## Physical states and different search spaces

For K12, the following CPU commands check the entire zero-magnetization space and the
zero-momentum singlet representation. They search 924 and 48 states respectively. Both states
are verified against the same Hamiltonian on 924 configurations and the same target symmetry.
Compare energies and residuals only. Their setup, verification and dimensions differ from the
10-dimensional spin-flip and spatial sector. The CPU communication field is zero for this
single-process, single-device protocol. A null memory component is not measured.

```sh
python bench/ed/verified.py K12 dense --device cpu --out checks/all --cache checks/cache --revision "$rev"
python bench/ed/verified.py K12 su2 --device cpu --out checks/singlet --cache checks/cache --revision "$rev"
python bench/ed/check_physical_k12.py --target 1e-8
```

The final command compares four physical states, including a lifted SubEngine Lanczos vector.
It checks S squared, both translations and a character projector in a single basis. For an
exact degenerate level it compares the principal angle after rotating the basis and after
replacing a vector. Tests also include an excited eigenpair and wrong symmetry assignments.
The ground-match field compares to a named search domain only. On this even isotropic K12
torus every total-spin multiplet has an M=0 representative. The all-M=0 dense minimum
therefore identifies the ground energy. No such global identification is inferred from
the K24 sector tests. See tests/test_verified.py for the fixed K24 early-stop regression.
