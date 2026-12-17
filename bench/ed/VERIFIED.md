# Verified ED pilot

Use this driver to check whether an attempt on one device achieved the requested accuracy. The pilot includes three spin-1/2 kagome tori and two transfer cases. The nearest-neighbour exchange sets the energy unit. These cases use zero momentum, zero magnetization and positive spin flip. K12 has periods (2,0),(0,2), J2=0 and irrep X2. K24 has periods (2,2),(-2,2), J2=0.05 and irrep X0. The target dimensions are 10 and 43,276. The reference energies in the driver are previous numerical results. Compare them to the QuSpin arm, which takes the same bonds and generators and builds its own basis and matrix. The selected sectors carry one-dimensional characters, including the signs under rotations and mirrors. QuSpin warns about noncommuting generators. Check both the dimension and the resulting energy. No total-spin projection is requested.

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

## Matched states and accuracy tasks

Version 2 adds K36 with periods (2,2),(-2,4), T24 (triangular 6 by 4), and S24 (square 6 by 4). Each uses nearest-neighbour exchange and X0. They have 31,527,894, 29,394 and 15,578 coordinates. The older version 1 schema remains in repository history. Archive each schema alongside results.

Use --task energy --stop-rule energy for a native energy stop without state replay. An accepted energy record requires the reference error test. It makes no claim about vectors. --task eigenpair is the default and requires both tests. --stop-rule energy by itself still reconstructs a state and checks its true residual. The GPU dense fallback remains a rejection. An external solver may reconstruct internally even for an energy request.

Use --start matched for SubEngine, QuSpin and the SciPy/CuPy controls on 12- or 24-site problems. Supply the same seed. The benchmark maps normalized orbit representatives to ascending physical keys, including signs from spatial characters and positive spin inversion. Each key is the smallest integer configuration on its orbit with site zero at the low bit. A short orbit still contributes one normalized coordinate. The initial state has Gaussian coefficients in this common basis. The initial-state phase includes conversion, a diagnostic product and the first two raw moments of H. A matched solve invokes Lanczos even for a tiny block. The default --start native leaves the package in control. External eigsh chooses its own start in that mode. The seed controls the warmup only for native eigsh.

For each comparison check both attempt statuses, task, tolerances, sector, hardware and cache protocol. Then call matched_start.compare_initial on the two decoded records. It requires an identical SHA-256 of ordered orbit keys and normalized coordinates, and checks both moments within 1e-10 in the chosen units. Equality of coordinates in the common orthonormal basis implies unit overlap. Equal seeds in the original coordinate arrays are insufficient. No matched comparison is claimed for LayoutEngine, dense references or other packages without this conversion.

```sh
python bench/ed/verified.py K24 sub --device gpu --storage full --start matched --out trial/a --cache trial/a-cache --revision "$rev"
python bench/ed/verified.py K24 quspin --device cpu --start matched --out trial/b --cache trial/b-cache --revision "$rev"
PYTHONPATH=src:bench/ed python -c 'import json, matched_start as m; print(m.compare_initial(*[json.load(open("trial/"+p+"/result.json")) for p in ("a","b")]))'
PYTHONPATH=src python bench/ed/check_meter.py overhead
PYTHONPATH=src python bench/ed/check_meter.py two
```

SciPy and CuPy share the SubEngine operator and measure eigensolver behavior. QuSpin builds its own basis and Hamiltonian. The overhead control alternates warm solves with and without the allocator hook, sampler and phase synchronizations. Both arms synchronize before and after the work. The outer timer includes installation and teardown of the meter. This measures their combined cost on this one case. The two-device control checks a stored distributed product against one device with the same physical input. It samples device usage at boundaries and observes pool events on the calling thread. This kernel check supplies no distributed eigensolver timing.

## Reading an attempt

The supervisor starts a fresh worker and preserves stdout, stderr and [result.json schema](verified.schema.json). An accepted attempt exits 0. A rejected attempt exits 1. A started record left by a killed supervisor is incomplete. Validate the JSON and acceptance condition together. The source digest covers the ED driver, its instrumentation and package Python files. Identify the full source archive separately at release.

- The denominator of the direct residual is the absolute value of J1 times the vector norm. Reapply the actual operator to the reconstructed state at the energy returned by the solver. The native reconstruction uses zero refinement. Test the normalized energy difference separately. The primary targets are 1e-8 for the residual and 1e-9 for energy. Use --target 1e-6 or --target 1e-10 for sensitivity. Neither check proves a global minimum. The dimension and the explicitly supplied generators identify this pilot's sector. A projector test is needed before admitting arbitrary sectors.
- For SubEngine use --storage full, --storage partial --table-bytes 5806254 or the default on-the-fly path. The production engine accounts for the final row pointer and compact lookup table. The driver independently checks the actual connectivity arrays. The cap applies to persistent table payload only. The optional CPU column-block format is excluded. LayoutEngine reports its own combined index counter. Component sizes are available array payloads at setup and one vector size. Null denotes an unobserved or inapplicable cost.
- The SciPy and CuPy eigsh arms share SubEngine products. QuSpin supplies a separate CPU matrix and uses SciPy eigsh. External stopping criteria differ. Treat a returned eigenpair as a candidate until direct checks pass. The same seed in two bases or on two RNG implementations does not specify the same physical vector. Avoid performance ratios without mapped starting states and comparable search spaces and documented configurations.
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

## Comparing symmetry representations

For a real single-root Lanczos calculation, `--stop-rule target` uses the same
energy stability condition with one hit and an additional absolute projected
residual threshold of 0.1 times the requested residual times |J1|. The default
policy is unchanged. Always reapply H to the reconstructed vector before
accepting an eigenpair. Treat a limit, breakdown, or a projected estimate by
itself as insufficient evidence.

```sh
python bench/ed/verified.py K24 sub --device gpu --storage full --stop-rule target --out target24 --cache target-cache --revision "$(git rev-parse HEAD)"
python bench/ed/check_singlet.py
python bench/ed/check_singlet.py --device gpu --capture
```

The second and third commands use a different start from the orbit-Gaussian
comparison. Couple the three maximal sublattice spins to zero, in the trivial
Gamma X0 block. The spin-basis coefficient for populations (a,b,c) is the
coupled coefficient divided by the square root of the product of the three
binomial multiplicities. An orbit coordinate gains the square root of its
orbit size. At K12, compare against the full M=0 Hamiltonian projected to
X0 and S=0, including a nonzero second-neighbor exchange. Both starts,
their accumulated products and the two final states are lifted to the
924-component spin basis for direct checks. The X0 minimum
can differ from the global one.

Use `SU2SymFast(..., backend='gpu', profile=False)` to avoid synchronizing
each layout conversion. `capture_product()` prepares a CUDA graph for an
unchanged device plan, with two additional fixed-size vectors. Charge its
setup, memory and validation to the experiment. The captured product adds
to an existing vector after the fold. The uncaptured version accumulates
during the fold, so compare residuals and physical states across modes.
The stored SU(2) coordinates can be redundant. Check projector leakage
separately from the spin check on M=0 vectors.

### A product check without a full spin basis

Let each sublattice contain $n$ spins, with total spin $j=n/2$ in the
initial state. Each pair of sublattices has $2n$ unit bonds and, if used,
$2n$ distinct second-neighbor bonds of strength $g$. Check both row and
column sums and exclude repeated bonds. In units of $J_1$, the first
moment and variance used in `singlet_start.exact_moments` are

$$
\mu_1=-\frac{3(n+2)}4(1+g),\qquad
\mu_2-\mu_1^2 =
\frac{9(3n+2)(n-2)}{64(n-1)^2}
\big[2n(1+g^2)-4(1+g)^2\big].
$$

For two sublattices with total spins $\mathbf T_A,\mathbf T_B$, the
uniform part of the coupling matrix is $2(1+g)/n$. Their dot product has
eigenvalue $-j(j+1)/2$ in the three-spin singlet. Subtract the uniform
matrix. The remainder has zero row and column sums and squared Frobenius
norm equal to the square bracket. Its action takes both parts out of the
fully symmetric space. The three resulting pairs give orthogonal outputs.

To compute one squared norm, write $P$ for the fully symmetric projector
on one part. Within its range the one-site covariance is

$$
P S_i^\alpha(1-P) S_k^\beta P =
\frac{n\delta_{ik}-1}{n-1}
\left[\frac{\delta_{\alpha\beta}}4+
\frac{i\epsilon_{\alpha\beta\gamma} T^\gamma}{2n}
-\frac{T^\alpha T^\beta}{n^2}\right].
$$

The diagonal follows from spin-1/2 multiplication and $P S_i P=T/n$.
Permutation invariance and a zero sum over $k$ give the off-diagonal.
Contract the two brackets over $\alpha,\beta$ and use the dot-product
eigenvalue above. This gives $3(3n+2)(n-2)/(64n^2)$. The two zero-sum
contractions supply $n^2/(n-1)^2$ and summing over pairs gives the stated
variance. This checks one input vector, with no inference of convergence.

Set `SU2ED_BLOCK_ACTION=1` before constructing a kagome SU(2) engine to
compute point actions one allowed momentum block at a time. For each site
permutation, check its conjugation of every translation on all sites of
each part. Match the resulting characters and apply the adapted-basis
transforms only between the corresponding subspaces. The dense route
remains the default. Compare both with `python bench/ed/check_point_blocks.py`.
Use the same BLAS thread count for both routes. Timings of this check cover
point actions and the adapted basis, excluding the initial part construction,
Hamiltonian plan and iterative solve.

### Charging for total spin

For a single-device FP64 SubEngine, `apply = engine.spin_squared_operator()`
provides a separate action `apply(x, y)`. In a fixed magnetization sector
$M=N_\uparrow-L/2$, the diagonal of $S^2$ is $M^2+L/2$ and each unlike
pair contributes one exchanged configuration. The implementation reuses
the same orbit phases and normalization as the Hamiltonian. It includes
the on-site term. Use $\|y-S(S+1)x\|/\|x\|$ to check the returned vector.
Record first-use compilation, the action and the norm when the task asks
for this check. A small spin residual does not certify energy ordering.
