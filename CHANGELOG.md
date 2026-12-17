# Changelog

Selected changes, newest first. Dates are commit dates. Add new entries above the most recent dated section while a change is unreleased.

## 0.2.0 (unreleased)

- Extend the [storage preflight](docs/GUIDE.md#excluded-momentum-orbits)
  to excluded momentum orbits for free cyclic site actions. Include named
  FP64 Krylov memory and bulk peer-copy counts. See tests/test_full_storage.py.

- Add an opt-in, basis-free [storage preflight](docs/GUIDE.md#connectivity-preflight)
  for single-device spin blocks where every orbit survives. It counts emitted entries,
  accounts for compact tables and bounds partial prefix length. Existing solver
  choices are unchanged. See tests/test_full_storage.py.

- Add optional momentum-block construction of SU(2) point actions, compared against dense actions by bench/ed/check_point_blocks.py.
- Add an optional absolute projected residual tolerance and iteration timing to Lanczos.
  Compare GPU and CPU kagome singlets at nonzero second-neighbor exchange with
  [independent spin-basis checks](bench/ed/check_singlet.py). The experimental SU(2) GPU path also supports optional CUDA graph replay. See tests/test_absolute_stop.py.

- Count the last row offset and compact value table in single-device SubEngine storage budgets, including partial prefixes. See tests/test_stored_payload.py.
- Add matched physical orbit starts, separate energy and eigenpair tasks, transfer cases and device checks to the [ED benchmark](bench/ed/VERIFIED.md). Archive records now use schema version 2.

- Extend checkpoint validation to field-block runs, restrict legacy full-sector reads to a single
  file, and check paired disorder draws. Separate adjacent block streams above 64 chains
  and record the first stream in every sampled block. Use [recovery instructions](docs/GUIDE.md) for interrupted
  writes. See tests/test_field_restart.py and tests/test_thermo_pairing.py. The K12 validation
  driver also lifts both symmetry representations to a common physical basis, checks the total
  spin, translations and character projector, and distinguishes subspace rotations from missing
  eigenvectors. The CPU reference lanes are for accuracy checks only.

- FTLM restart identity and single-device ED validation (2026-12-16). The full-sector driver now checks
  run identity and record integrity before skipping blocks. Post-processing rejects incompatible shards.
  See `tests/test_thermo_restart.py` for CPU and GPU controls. The [ED pilot](bench/ed/VERIFIED.md)
  records direct residuals, process times and separate memory metrics. See `tests/test_verified.py`.
  It does not change the default production stopping rule.

- **bench/dmrg/qcdmrg/bench_scale.py: timing and memory ladder** (2026-12-11): fixed schedules for the QC-DMRG
  benchmark: `--stages f1` (the fair-comparison ladder $M=250,500,1000$ against block2, full round-trip sweeps) and
  `--stages scale` (warm-up, then per $M$ one expansion sweep and `--steady` sweeps at $\alpha=0$); per sweep the time,
  the engine timers, `need_hw` / `dev_used_hw` on the GPU and the host peak RSS; `--mom-map`, `--managed` (cupy pool on
  managed memory). A sweep that runs out of device memory is logged with the step it was in, the last finished stage is
  read back and `--bisect` narrows the largest $M$ that runs. Checked on the CPU: tiny F1 with
  `--mom-map trivial` and `none` against dense ED ($|\Delta E|<2\times10^{-14}$, `<H>` of the final MPS equal to the
  Davidson energy) and the recovery and bisection path with an injected allocation failure (`--test-oom-above`).
  Fix (2026-12-12): with `--mom-map kx` the HF start is the lowest determinant over the momenta with the same image as
  the target (it was the lowest over all momenta, outside the sector); checked on Tier 2 against the lowest reference
  energy of the preimage ($1.7\times10^{-8}$ at $M=1000$).
- **edc.qcdmrg: `mom_map` and the GPU memory need** (2026-12-11): `QCDMRG(..., mom_map=...)` labels the bonds by a
  quotient $\phi: G\to\bar G$ of the momentum group (`'trivial'` drops $k$ and gives the lowest state over all
  total momenta, `'kx'` keeps the first factor, or `(shape, phi)`); the MPO is unchanged, only its momentum labels
  are mapped, and $\phi$ is checked to be a homomorphism. `None` (default) is the old engine bit for bit.
  `QCDMRGGPU.need_hw` is the device memory the sweep really needed (CuPy pool in use plus memory outside the pool);
  `dev_used_hw` (`cudaMemGetInfo`) also counts cached pool blocks, which CuPy frees and retries on a failed
  allocation. `run_cylinder.py --max-vram-gib` now stops on `need_hw_gib` (`dev_used_hw_gib` is still logged) and
  `probe64.py` reports `need_hw` as the peak. Observables read the momentum group of the bond space.
  - Tests: `tests/test_qcdmrg_mommap.py` (CPU: identity map equal to `None`, trivial / kx / kx mod 2 against dense ED
    minimised over the preimage, a non-homomorphism refused); `tests/test_qcdmrg_mommap_gpu.py` (GPU, fold on and off,
    against the CPU engine sweep by sweep; $0<$ `need_hw` $\le$ `dev_used_hw`). Also run on DeltaAI GH200 (aarch64).
- **edc.qcdmrg: `set_penalty` drops the cached $H$ and 1-RDM MPOs** (2026-12-11): `energy()` and `rdm1()` cache
  their MPOs on first use; after a change of the model (e.g. `eps_col` at a pin release) followed by `set_penalty`,
  `energy()` used to return $\langle H\rangle$ of the old model. `set_penalty` now drops both caches (the GPU engine
  already dropped its device copies). The driver's own drop at a pin release is kept and is now redundant.
  Test: `tests/test_qcdmrg_hybrid.py` (`test_free_particle_and_pinning`).
- **bench/dmrg/qcdmrg/run_cylinder.py: hybrid basis** (2026-12-11, H2): `--basis hybrid` runs
  `HybridHubbardCylinder` (t, t', t'', U; `--model custom` only) in the total $k_y$ sector `--ky` with `--ky-order`;
  `--theta-y` takes any value (`0.37pi`, `3pi/4`, radians) in the hybrid basis and still 0 or pi in the lattice basis.
  Column pinning `--pin-lambda 4|8` (`--pin-mu`, the fs8/hfs4 field of the path-1B driver) is released before the
  first stage with $M>$ `--pin-until` on the same engine: `eps_col` is zeroed, the cached `<H>` MPO dropped and
  `set_penalty` rebuilds the MPO; the run checks the new MPO against a fresh unpinned one element by element and
  $\langle H\rangle_{\rm after}=\langle H\rangle_{\rm before}-\sum_x\epsilon_x N_x$.  `--penalty-release last` turns the
  $S^2$ penalty off for the last stage; `--measure-full` writes $\langle k'\rangle$, $I_y$, the column correlations and
  the pair matrix at the end.  New ladders `b2x`, `ramp16k` ($M=12000$, $16000$ added; `b2`, `ramp` unchanged).  The
  header records basis, theta_y (string and radians), ky, ky_order, DW_avg and the pinning.  Also fixed: `--model
  custom --t ...` raised (duplicate keyword).  The lattice path runs as before (2x4 L7e and L7h, smoke ladder, CPU:
  every field of sweeps.jsonl equal to the cfb5c70 driver bit for bit except the new `--max-sweep-s` default).
  - Tests: `tests/test_run_cylinder_hybrid.py` (CPU: theta parsing, ladders, refused combinations, the pin release
    on the same engine against a fresh one, hybrid against lattice at theta 0 and pi, the driver with pinning, penalty
    release and `--measure-full`); `tests/test_qcdmrg_hybrid_gpu.py` (GPU: g8, QCDMRGGPU fold on and off against
    QCDMRG sweep by sweep on 3x4 open and pbc_x at theta_y 0, 0.37 pi, pi, the device observables and `_Device.axpy`
    against the host; the driver on the GPU against the CPU).
- **edc.hubbard: twisted Emery hopping** (2026-12-11): `HubbardSym` accepts complex hopping on `cuo2` clusters;
  `emery_model` forwards the boundary twist, and bond phases use the displacement of each constructed bond image.
  Its point operations are restricted to those preserving the hopping amplitudes, and `K_phys` includes the Emery
  gauge shift $(N\bmod2)(\pi,\pi)$ on bipartite clusters, also at zero twist (where it used to be the uniform-gauge $k$). `sectors` uses a conservative cuo2 stabilizer; retunes check it even for real-phase
  twists. The CLI explicitly rejects Emery twists; use the Python API.
  - Tests (CPU, job 4963927, source identical to this commit): `tests/test_emery_twist.py` T2–T7 (zero-twist
    real against complex kernel, free bands in every k sector of $2\times2$ and $\sqrt8$ for odd and even $N_h$,
    $\sqrt8$ stabilizer and gauge equivalence at $\theta=(2\pi,2\pi)$, real-phase twist and retune invariant at
    $\theta=(4\pi,4\pi)$, constructed against minimal images, term sums, SU(2) sectors), `tests/test_emery.py` and `tests/test_cli_errors.py` pass; the real path
    writes the eight-sector output of `1dae665` bit for bit.
  - `tests/test_emery_twist_fixture.py` (T9, CPU, job 4964061): all 244 independent fixture blocks, 152 of them
    spin-flip blocks, match the dense fixture spectra to $10^{-10}$, with dimensions and `K_phys`.
  - `tests/test_emery_twist_gpu.py` (T8, H100, job 4964765): twisted GPU and CPU products agree to $1.4\times10^{-16}$.

- **edc.qcdmrg: hybrid real-x / momentum-y Hubbard cylinder (H1, CPU)** (2026-12-11): `HybridHubbardCylinder`
  with continuous twist $\theta_y$ and `build_hybrid_mpo`, built from the composite recurrences shared with the
  lattice MPO (`u_recurrence_step`, `u_close_step`, `s2_step` in `model.py`); the lattice MPO is bitwise unchanged.
  Hybrid observables: Green function and its real-space transform, column correlations, pair matrix, kinetic
  current and $k'$. `obs.evaluate` now carries the momentum label; lattice observables are bitwise unchanged.
  CPU checks (`tests/test_qcdmrg_hybrid.py`): full spectra against ED agree to $\le 2.1\times10^{-14}$; lattice
  and hybrid observables on the same cluster agree to $2.19\times10^{-14}$; singlet targeting on open-shell
  sectors uses the $S^2$ penalty (`set_penalty`; the accepted run has $\lambda\langle S^2\rangle<10^{-10}$); a $U=-6$
  open-shell control recovers the triplet gap. The hybrid `neel` initializer returns one determinant, so it does
  not fix the spin-flip parity of an open-shell seed. Known limitation: the `noise` stage alone does not restore
  the singlet on 2×6, $(1,1)$, $K_y=4$ (see `docs/GUIDE.md`). GPU paths of the hybrid
  MPO and observables are not validated yet (H2).

- **edc.qcdmrg: device memory of the GPU sweep (lattice M3a)** (2026-12-10):
  - `QCDMRGGPU.sweep` drops every environment once the sweep has used it: `R[p+2]` after the solve of the
    left-to-right half, `L[p]` at the end of a step of the right-to-left half, and `L[K-1]` (never used) is not built.
    The sweep held up to three environments per cut before (the previous sweep's L in `self.L`, which nothing read and
    is gone, and the used ones); now at most one.  Energies, discarded weights and bonds are unchanged bit for bit.
  - At the end of every sweep the engine returns the cached free blocks of cupy's pool to the device
    (`QCDMRGGPU.release_pool`: default stream synchronized, then `free_all_blocks`); `run_cylinder.py` also does it at
    the start of every stage.  So the sweep-end `pool_total_gib` is now close to `pool_used_gib`.
  - A sweep that raises (an aborted `_gbuild_right` too) leaves `R = None`, so the next sweep rebuilds the right
    environments instead of failing on a half-released list.  If a split of that sweep had already changed the MPS
    (mixed canonical, center somewhere in the chain), it also leaves `center = None`, and the next sweep calls
    `canonicalize()` first (a printed note, `eng.notes`); before, the next sweep built its environments as if sites
    1..K-1 were right canonical.  `_split` writes bonds, layouts and tensors together at its end, so an exception never
    leaves them half updated.  `eng.where` names the step that was running (half, p, solve / split / env);
    `run_cylinder.py` writes one record with the error, `where`, the device high water and the last sample before it,
    then exits as before.  `tests/test_qcdmrg_lattice_gpu.py --gate abort`: an exception before any split leaves the
    next sweeps bit for bit; in the middle of either half the next sweep canonicalizes once, starts at or below the
    interrupted state's energy and ends at the energy of the uninterrupted run.
  - Device memory high water: `QCDMRGGPU.mem_sample` (cudaMemGetInfo total - free) after every solve and split,
    `eng.dev_used_hw` per sweep; `run_cylinder.py` records it per sweep as `dev_used_hw_gib` (also sampled at every
    timer update) and `pool_total_hw_gib`, and `--max-vram-gib` now stops on `dev_used_hw_gib` (it was the sweep-end
    pool total).  The device value includes the CUDA context and the cuBLAS / cuSOLVER work spaces, about 0.5-1 GiB
    above the pool numbers, and the pool's cached free blocks.  The device total of an 80 GB H100 is about 79.2 GiB,
    so `--max-vram-gib 80` never stops a sweep there (the default 75 does); the limit is not tied to the device yet.
  - `QCDMRGGPU(maxsub=24)` and `run_cylinder.py --maxsub` (default 24, as before; in the header): the Davidson subspace
    of the device solver, $2\,\text{maxsub}$ vectors of $\theta$'s size.
  - `run_cylinder.py --ladder ramp` has an $M=6000$ stage (alpha $10^{-5}$) between 4000 and 8000, for the memory
    probes.
  - Measured on one H100 80 GB (4-leg open cylinder of length 16, L7e, $N=62$, snake, ramp ladder, `--closing 1`):
    $M=4000$ now fits (it ran out of memory before); device high water 78.6 GiB in the first $M=4000$ sweep, then
    72.7-74.3 GiB, 290-400 s per sweep, split 32-46 %; $E=-41.7552557275$, discarded weight $2.9\times10^{-5}$.
    $M=6000$ runs out of memory in the Davidson subspace (`davidson_dev`, $\theta$ of $1.8\times10^{7}$ entries) at
    maxsub 24.

- **edc.qcdmrg: lattice models on the GPU engine, production driver (M2)** (2026-12-10):
  - `QCDMRGGPU._fold_table` reads `MPO.adj`, `MPO.eta` when the MPO has them (lattice models), so the GPU engine folds
    the lattice L and R channels; without them (active space) the tables come from the channel names as before.
  - `QCDMRGGPU.expect` (and so `energy()`, `s2()`) runs on the device for models with their own MPO (`device_expect`,
    default on for lattice models, off for the active-space models, which stay bit for bit the CPU contraction);
    `ggrow_left` / `ggrow_right` take another MPO; `edc.qcdmrg.obs` runs its contractions on the device with the GPU
    engine (`norm_envs(eng, device=False)` keeps them on the host).
  - `bench/dmrg/qcdmrg/run_cylinder.py`: the production driver of the single-band lattice models (presets L5, L7, N5,
    N7 on the electron side e or the particle-hole side h, every term overridable; open x or `pbc_x`, $\theta_y$, chain
    order, sector, M ladder `b2` / `ramp` / `smoke`, penalty, seed); Néel start with holes; per sweep and per stage end
    one JSON line (energy, discarded weight, $\Delta_1,\Delta_2$, $\langle\hat S^2\rangle$, $n(x)$, pulse verdict, wall
    time, device memory, timers, git SHA and the driver's sha256); h runs on open cylinders get the edge potential
    $\delta\epsilon=V_{\uparrow\downarrow}+2V$ and record the electron-side energy $E_e(2L-N)$.  Its `kappa_calib` has
    the exact-rank fallback of `probe64.kappa_calib` (a previous stage with $\delta w_{\rm sum}\le10^{-14}$ does not
    calibrate $\hat\kappa$).  Closing sweeps: when the last two energy differences $d_{t-1},d_t$ are not both
    positive (an oscillating energy), the remainder estimate is the amplitude $\max(|d_{t-1}|,|d_t|)$ instead of 0;
    stage ends record `tail` and `tail_kind` (`geometric` or `oscillation`).  `probe64.py` keeps the old rule (zero
    remainder when not monotone), so the ute2 production runs stay reproducible.
  - `bench/dmrg/qcdmrg/extrapolate.py`: lattice stage ends carry `nx`; a window is invalid when $n(x)$ moves by more
    than `--max-dnx` (default 0.01) at one rung between neighbouring stages; stage ends without `nx` are read as before.
    The default (also of `run_cylinder.py --max-dnx` for the $\hat\kappa$ pairs) is calibrated on the 4x4 torus L7 runs
    only: without a jump neighbouring stages move $n(x)$ by at most $2.4\times10^{-3}$ at one rung, the $S$ jump of L7h
    $N=15$ ($M$ 1000 to 2000) by $2.1\times10^{-2}$; 0.01 is 4 times the former and catches the latter (0.05 did not).
  - `tests/test_qcdmrg_lattice_gpu.py` (c0: 4x4 torus free fermions with $t''$, g2: GPU against CPU sweep by sweep,
    g3: folding, g5: device measurements, driver); `tests/test_qcdmrg_tiny.py --gate extrap`: three $n(x)$ cases and the
    exact-rank cases of `run_cylinder.kappa_calib`.
  - Device memory (H100 80 GB, pool peak): 4x4 torus L7 at $M=4000$ 37-72 GB depending on the sector.  The open L7e
    run with $N=62$ that gave 67 GB at $M=1000$-2000 and out of memory at $M=4000$ was `--Lx 4 --Ly 16` (length 4,
    circumference 16: a 16-leg ring, $D_W\le354$), copied from a wrong docstring example, not a 4-leg cylinder of length
    16 (`--Lx 16 --Ly 4`).  The 4-leg cylinder ($D_W\le90$, ramp, one sweep with noise and one without per $M$):
    in-sweep used high water 0.5, 1.8, 6.7, 25 GB at $M$ = 250, 500, 1000, 2000 and 70 GB in the first sweep at
    $M=4000$ (290 s; the device reads 79 GB); the second $M=4000$ sweep runs out of memory in the Davidson basis
    allocation (2.3 GB asked, 77 GB held).  Every cut's L and R environments stay on the device
    ($\propto K D_W M^2$); one H100 does not hold this cylinder at $M=4000$.  The pool caches freed
    blocks: at $M=2000$ the device read 74 GB with 20 GB in use, cupy released the cache when an allocation failed and
    the sweep went on, so the sweep-end pool total (and the running `peak_vram_gib`, the maximum of the sweep-end
    totals) can be well below the in-sweep device peak.  `run_cylinder.py` now records per sweep `pool_used_gib`,
    `pool_total_gib` and the in-sweep high water `pool_used_hw_gib` (sampled at each timer update, 0.01 s per sweep;
    transients between two samples are missed) besides `peak_vram_gib`, and `--Lx` / `--Ly` have help texts
    (length / circumference).
  - Checks (one H100): `test_qcdmrg_gpu.py` bit for bit as on main; `test_qcdmrg_lattice_gpu.py` all gates (GPU against
    CPU every sweep: $E$ 4.8e-12, discarded weight 1.4e-13, $\Delta$ 6.0e-12; folding 5.5e-13; device measurements
    6.7e-16; c0 3.2e-14); active-space $M=2000$ sweep time within 0.3% of main; `bench/regression.py --quick` 8 of 8 and
    the qcdmrg checks 6 of 6 pass; `test_qcdmrg_lattice.py` twice on one commit gives the same values bit for bit;
    `extrapolate.py` output on five active-space runs bit for bit as on main.  4x4 torus L7 against exact
    diagonalization (b2 ladder to $M=4000$, two-point extrapolation in the discarded weight): $E(N)$ within 5e-3,
    binding energies $B_-=E(14)+E(16)-2E(15)$ 0.02346 (exact 0.02698), $B_+$ (particle-hole side) -0.65520 (exact
    -0.65478).

- **edc.qcdmrg: real-space lattice models (cylinders, CPU)** (2026-12-10):
  - `edc.qcdmrg.lattice`: `RealSpaceHubbardModel` ($t,t',t'',t_n,t_n',t_n'',U,V,V_{\uparrow\downarrow},t_c$, the
    parameter names and image convention of `edc.hubbard.sym`; open x or `pbc_x`, periodic y with $\theta_y\in\{0,\pi\}$,
    extra on-site `eps`) and `EmeryCylinderModel` (three-band, uniform gauge).  The model is a list of fermion terms;
    `assemble` turns it into a $U(1)\times U(1)$ MPO (Jordan-Wigner along the chain order `col` or `snake`, one
    minimum vertex cover per cut and charge class, mirrored under the adjoint) that always carries the folding tables
    `adj`, `eta`.  `build_mpo(rdm=True)` raises: the one-body density matrix is `edc.qcdmrg.obs.green`.
  - `edc.qcdmrg.obs`: expectation values of products of single-mode operators by contracting the MPS (no MPO with
    $O(K^2)$ outputs): density, rung density $n(x)$, Green function, $\langle\mathbf S_i\cdot\mathbf S_j\rangle$,
    $\langle n_in_j\rangle$, singlet pair-pair correlations.
  - `QCDMRG` takes the chain orders, the MPO and the pulse branch observable from the model when it has them
    (`orbital_order`, `build_mpo`, `branch_obs`, `branch_tol`; lattice models: $n(x)$); `MPO` gets optional `adj`,
    `eta`.  The active-space path is unchanged (bit for bit).
  - `tests/test_qcdmrg_lattice.py`: free fermions, the MPO against `edc.hubbard.kron` and `edc.hubbard.emery`, DMRG
    against ED (energy and correlations), tori against `edc.hubbard.sym` and the momentum-space model, the
    particle-hole identity with its edge potential, $\langle\hat S^2\rangle$, the folding law (`--big`: larger cases).
  - Results (CPU, job 4946084): MPO against `kron` $1.1\times10^{-14}$ and the Emery torus against `cuo2` $4.0\times10^{-13}$;
    DMRG against ED $8.7\times10^{-14}$ (energies), correlations $\le8.5\times10^{-11}$ (tolerance $10^{-9}$: the slowest
    case converges its state more slowly than its energy); 3x4 torus against `edc.hubbard.sym` $1.4\times10^{-14}$;
    particle-hole $9.8\times10^{-15}$; folding law $1.2\times10^{-16}$.  The active-space path is unchanged: CPU runs
    bit-equal to the previous release (18/18), GPU gates G0–G4 bit-equal to the 2b-1 references (job 4946566),
    every `test_qcdmrg_tiny.py` gate passes (job 4946567).  The GPU engine does not fold the lattice channels yet
    (their names are not those of `adjoint`; correct, not the fastest): it is to read `MPO.adj`, `MPO.eta` (queued, M2).

- **edc.hubbard.sym: complex twist for twist averaging; third-neighbour $t''$, $t''_n$; CLI records every Hubbard
  parameter** (2026-12-10):
  - `hubbard_model(..., twist=(theta1, theta2))` (radians; $\theta_\mu=\mathbf A\cdot\mathbf T_\mu$): uniform gauge, every
    image of a bond carries $e^{iq\mathbf A\cdot\mathbf d}$ ($q=1$ for $t,t',t'',t_n,t'_n,t''_n$, the whole amplitude;
    $q=2$ for the pair part of $t_c$, new keyword `tc_pair_bonds`; $q=0$ for its spin-flip part; diagonal terms none).
    `bonds` and `tn_bonds` take complex amplitudes of $c^\dagger_ac_b$ ($a<b$); the generated product takes the conjugate by
    direction and splits the $t_c$ slot into its two parts.  This code (tables `HAM`, `TPR`, `TPI`) is generated only for a
    complex model; without twist, or with twist $(0,0)$, keywords, generated sources and products are unchanged.
  - `HubbardSym(twist=)` keeps the point operations with $g\mathbf A\equiv\mathbf A$ modulo $2\pi\mathbb Z^2$
    (`twist_stabilizer`; operations that need the gauge transformation $U_{\mathbf G}$ are left out), records `ops`, `A`
    and $\mathbf K_{\rm phys}=\mathbf k-N\mathbf A$ (with this engine's characters $e^{-i\mathbf k\cdot\mathbf R}$ a plane
    wave $c^\dagger_{\mathbf p}$ has $\mathbf k=\mathbf p$ and energy $\epsilon(\mathbf p-\mathbf A)$).  Complex models make
    every sector complex (stored entries 16 B + 4 B).  Complex hopping that the group does not keep raises; square
    `Cluster` only (Emery and `LatticeCluster` raise `NotImplementedError` as before); `Kohn` stays real.
    `sectors(..., twist=)`; CLI `model hubbard twist=θ1,θ2` (units of $\pi$), each block reports `point_ops` and
    `K_phys_over_pi`.
  - `hubbard_model(..., tpp=, tnpp=)`: $-[t''+t''_n(n_{a\bar s}+n_{b\bar s})]$ on the vectors $(2,0)$, $(0,2)$, images
    summed (on $\sqrt8$ the four third neighbours are one site: each pair carries $4t''$); terms `T_t''`, `T_tn''`; CLI
    `tpp=`, `tnpp=`.
  - CLI `model hubbard`: the JSON holds every parameter (`t tp tn tnp tpp tnpp V Vud tc U twist`, defaults included).
  - `Kohn(..., tpp=, tnpp=)`: the current and $\tau_{xx}$ tables include the $(2,0)$, $(0,2)$ shell, image by image (on
    $\sqrt8$ the four images of a pair have $dx=+2,0,-2,0$: no current, $\tau$ $8t''$); `tests/test_hubbard_kohn.py` K1, K2,
    K5 and K9 with $t''$, $t''_n$, and W5 of `tests/test_hubbard_twist.py` with them.
  - Checks: `tests/test_hubbard_tpp.py`, `tests/test_hubbard_twist.py`, `tests/test_cli_hubbard.py`, twist cases in
    `tests/test_cli_errors.py`; $t''$ also against an independent code's $\sqrt8$ archive ($E_{\rm gs}$, $E_{\rm ls}$,
    $N=6$–$10$).  Results: all pass on CPU and on an H100 (GPU products of 43 complex blocks equal the CPU ones to
    $2.2\times10^{-16}$); twist $(0,0)$ and no twist: generated sources, products and sector lists identical to the
    previous release, CLI values unchanged; $\sqrt8$ archive $E_{\rm gs}$, $E_{\rm ls}$ to $7.1\times10^{-14}$; Kohn $D_0$ with
    $t''$, $t''_n$ against the twisted engine's $\partial^2E_0/\partial A_x^2$ to $2.2\times10^{-9}$.
  - Cost of a complex block: stored entries 20.1 B (6.1 B with real coefficient codes; 4x4, $N=10$, 95M entries,
    stored product 0.101 s vs 0.030 s on 4 cores); on the fly on an H100 (20 sites, $N=19$, $k=0$, translations only,
    $1.55\times10^9$ states) 4.38 s per product vs 3.81 s at $\mathbf A=0$ (+15%), device memory 70.7 GiB vs 47.5 GiB
    (two complex vectors of 23.1 GiB).

- **edc.qcdmrg: GPU sweep overheads, two-site variance, three-way pulse verdict, Seed 2 starts** (2026-12-10):
  - GPU engine (`QCDMRGGPU`): GemmPlan argument tables built once per operator; counting sorts in C for the environment
    growth; incremental projected matrix in the device Davidson; White's $\Delta\rho$ built from $\Phi$ cut to the
    singular values above `phi_cut` $=10^{-4}$ of the largest ($\rho'$ keeps the whole $\Phi$); Hermitian folding of the
    environment growth (`fold=True`: one channel of each adjoint pair is grown, its partner filled by
    $L[\bar a]=\eta_aL[a]^T$); the environment index tables (`EnvLayout`, `group_offsets`, the block orders of the stacks
    and of the folded growth, the adjoint pairs) in C; stage 2 of the matvec as `w2_rows` (one thread block per row of
    $XU$, threads along its columns, host-built term lists; 887 to 492 ms per sweep at $M=2000$, 623 GB/s); the site
    tensor uploaded once per growth.  On the 64-cell export, $(6,2)$, `eps_asc`, one H100, $M=2000$ from the same
    checkpoint: a sweep with $\alpha=0$ 11.6 s before, 6.2 s after; with $\alpha=10^{-5}$ 20.5 s before, 13.3 s after
    (jobs 4928983, 4932268).  Each step against the one before: bit for bit equal, or within $4.2\times10^{-14}$
    (incremental projection, folding), except the $\Delta\rho$ cut (64/8 energies within $6.6\times10^{-10}$, below
    the discarded weight; the GPU references regenerated).
  - `QCDMRG.variance()`: the one- and two-site variances $\Delta_E^{1\perp}$, $\Delta_E^{2\perp}$ of Hubig, Haegeman
    and Schollwoeck (PRB 97, 045125) in one left-to-right pass on a copy of the MPS (one two-site matvec per bond,
    projections per middle label by batched GEMMs; the center moves by splits that keep exactly the bond dimension of
    each label); the GPU engine uses its device matvec and environments.  The MPS and environments of the engine are
    unchanged.
  - `QCDMRG.pulse(kappa=, measure=)`: $\langle\hat{\mathbf S}^2\rangle$ and $n_f(k)$ before and after, and a three-way
    verdict against $\epsilon=\kappa\,\delta w_{\rm sum}$: BRANCH_JUMP ($\Delta n_f\ge0.05$,
    $|\Delta\langle\hat{\mathbf S}^2\rangle|\ge0.1$ or drop $>10\epsilon$), CONVERGED (drop $\le2\epsilon$), SLOW_BASIS
    otherwise; the old verdict is kept.
  - `bench/dmrg/qcdmrg/probe64.py`: `--ladder b2` (3-4 $\alpha$ sweeps per $M$ up to 4000; closing sweeps stop when the
    geometric tail $|dE|\,r/(1-r)$ is below $\max(\epsilon_{\rm stage},0.05|\Delta E_{\rm stage}|)$ and
    $\Delta_1\le0.1\Delta_2$; $\hat\kappa$ calibrated per run from the stage ends; $\Delta_1$, $\Delta_2$,
    $\delta w_{\rm sum}$ logged at every stage end); `--start S2` (Seed 2: spin-adapted configurations of lowest one-body
    energy, each the $\hat{\mathbf S}^2$ eigenvector with $S=S_z$ in its spatial configuration);
    `bench/dmrg/qcdmrg/extrapolate.py` ($E$ against $\Delta_2$ and against $\delta w_{\rm sum}$ over the last stage ends,
    $E_\infty$ with the error bar $\max(|E_\infty^{\Delta_2}-E_\infty^{\delta w}|,\,|E(M_{\max})-E_\infty|/2)$).
  - Checks: `tests/test_qcdmrg_tiny.py --gate tables` (the C tables against the numpy ones), `--gate var` ($\Delta_1$,
    $\Delta_2$ against dense projector formulas on truncated MPS, $<10^{-12}$; the first run, job 4932355, found the
    center moved by splits that kept rounding-level singular values, fixed), `--gate seed2`
    ($\langle\hat{\mathbf S}^2\rangle=S(S+1)$ of the Seed 2 MPS, $\langle H\rangle$ against the dense vector; the first
    run, job 4943190, found $S_+$ looked up among the determinants of the same $S_z$, so $\hat{\mathbf S}^2$ was
    $S_z(S_z+1)$ times the identity and Seed 2 not spin-adapted, fixed);
    `tests/test_qcdmrg_gpu.py` G4 compares $\Delta_1$, $\Delta_2$ of the GPU engine with the CPU engine.
  - Regression at this head (rebased on the Kohn Drude weight entry below): Gates 1a, 1b, 1c, fold, 2b0, tables bit for bit equal to
    the run before the variance work (job 4931695; every check value and every JSON value); `--gate var` 13 cases,
    $|\Delta_{1,2}-{\rm dense}|\le1.4\times10^{-17}$; `--gate seed2` 13 sectors, $\langle\hat{\mathbf S}^2\rangle$ and
    $\langle H\rangle$ within $3.6\times10^{-15}$; `test_qcdmrg_tiny.py` without arguments 0 failures (336 s);
    `check_package`, `test_repo_contracts` pass (job 4943215).  `tests/test_qcdmrg_gpu.py` without arguments (as
    `bench/regression.py` runs it; one H100): 0 failures, 238 s; the 1040 checks it had before bit for bit equal to job
    4932268, the 32 new variance checks (GPU against CPU) within $5.5\times10^{-17}$ (job 4943191).
  - Later fix: the stage-end check of `probe64.py` compares $\langle H\rangle+\lambda\langle\hat{\mathbf S}^2\rangle$
    with the Davidson energy (the engine MPO is $H+\lambda\hat{\mathbf S}^2$, as the `set_penalty` docstring now says);
    it subtracted $\lambda S_z(S_z+1)$ too and stopped a correct $S_z=1$ run with $\lambda=0.03$ (job 4943255_3,
    difference 0.06).  $S_z=0$ runs were not affected.
  - Later addition (`7fb3455`): `probe64.py --seed2-nf-max` caps the f electrons of a Seed 2 configuration (default none:
    the same seed as before), and the start's $n_f$ is printed and stored in the header.  With `--seed2-nf-min 0` alone
    the 48 lowest one-body configurations of the 64/8 Q36 sectors still carry $n_f\approx6$; `--seed2-nf-max 4` gives a
    start with $n_f\approx2.6$–$2.8$ (job 4943831).  `test_qcdmrg_tiny.py --gate seed2` covers `nf_max`.
  - Later addition (`a16a41f`, `99078b8`): `extrapolate.py` refuses a window that is not on one branch (a BRANCH_JUMP
    verdict, or $\langle\hat{\mathbf S}^2\rangle$ or $n_f$ changing by more than `--max-ds2` / `--max-dnf`, default 0.5,
    between neighbouring stages): `valid: false` with the reasons and no $E_\infty$.  `--window 2` gives a 2-point value
    without error bar; `--energy pen` extrapolates $E_{\rm Dav}-\lambda S(S+1)$ (`--target-s`, default $S_z$).  `probe64.py`
    does not calibrate the pulse slope $\hat\kappa$ across a branch change (`kappa_calib`; last valid $\hat\kappa$, else 50;
    `kappa_fallback` in the pulse record).  Checks (jobs 4945569, 4945846): `--gate extrap` 18/18; the valid Q16 and Q36
    runs reproduce their $E_\infty$ exactly ($\langle H\rangle$) and to $1.1\times10^{-13}$ (`--energy pen`); the Q36 runs
    S0lo, T53lo and T62hi (an $n_f$ jump of $-0.89$ inside a sweep that the pulse did not see) are invalid; tiny runs
    of the old and new `probe64.py` agree bit for bit except the `kappa` of fallback stages.
  - Later fix (`ec621ef`, `5b8fa44`): the three-way pulse verdict uses $\epsilon=\max(\hat\kappa\,\delta w_{\rm sum},\
    {\rm etol})$ (`pulse_verdict3`; etol the pulse's closing tolerance, `eps_kappa` logs the unfloored value).  At exact
    rank $\delta w_{\rm sum}=0$ made $\epsilon=0$ and any rounding-level drop a BRANCH_JUMP (lattice 3x4 at $M=4096$, drop
    $3\times10^{-14}$; Q36 T53hi at $M=250$, drop $3.5\times10^{-11}$).  `kappa_calib` does not calibrate against a
    previous stage at exact rank ($\delta w_{\rm sum}\le10^{-14}$; $\hat\kappa$ would only hit a clip bound).  Checks
    (jobs 4947460, 4947933): energies, states and every other field of the tiny and ute2 runs unchanged bit for bit;
    of the 51 Q16 and Q36 production stages recomputed offline only T53hi $M=250$ changes its verdict (to CONVERGED).
- **edc.hubbard.kohn: Kohn Drude weight $D_0$ in real arithmetic** (2026-12-10):
  - $D_0=\partial^2E_0/\partial A_x^2|_{A=0}=\langle\tau_{xx}\rangle-2\langle\phi|(H-E_0)^{-1}|\phi\rangle$ with
    $\phi=K_x\psi_0$, $K_x=-i\,\partial H/\partial A$ (real antisymmetric), $\tau_{xx}=\partial^2H/\partial A^2$, for
    `hubbard_model` ($t,t',t_n,t'_n,U,V,V_{\uparrow\downarrow},t_c$; the pair part of $t_c$ carries charge 2, the
    spin-flip part none).  The ground state is taken in the sector restricted to $\{E,C_2,M_x,M_y\}$; $\phi$ lies in the
    sector with the same $k$ and spin flip and characters $\chi(g)s(g)$, $s(C_2)=s(M_x)=-1$, $s(M_y)=1$.
  - Current and $\tau$ amplitudes are summed over the images of each pair with their own $\Delta x$ (on $\sqrt8$ the two
    diagonal images of a pair cancel in the current).
  - $K_x$ and $\tau_{xx}$: generated C/CUDA kernels appended to the ground-state engine's source, compiled as a library of
    their own and bound to that engine's tables before every call; `edc.hubbard.sym` is unchanged.  $\Lambda$: Lanczos
    from $\phi/|\phi|$ in the current sector, $[(T_m-E_0)^{-1}]_{00}$ as a continued fraction after every step.
  - $D_0$ is the ground-state Drude weight only when $\psi_0$ is the ground state of the whole system (`Kohn` works in
    one sector).  `drude()` returns `below` (lowest Ritz value of the current sector minus $E_0$) and issues a
    `RuntimeWarning` when it is negative; a positive value does not exclude a lower level elsewhere.  The table order of
    the generated `bind()` is checked against the copy in `kohn.py`, and every bond family has $a<b$.
  - Checks: `tests/test_hubbard_kohn.py` ($D_0$ against the sum over states of the full basis, with $H(A)$ built
    operator by operator from every image of every bond; 12 ground states on $\sqrt8$ with $t$-$t'$, Lange's terms with
    and without $t'_n$, and a mixed model at $N=6,8,10$, one on $\sqrt{10}$ with $C_2$ only; finite-difference
    $\partial^2E_0/\partial A^2$; continued fraction against a dense solve; $U=0$ closed shell; particle-hole duality;
    products of the engines bit-equal before and after $K_x$, $\tau_{xx}$).  Results: $D_0$ to $3.5\times10^{-13}$,
    $\langle\tau_{xx}\rangle$ to $5.1\times10^{-13}$, $|K_x\psi|^2$ against $\langle J_x^2\rangle$ to $3.7\times10^{-12}$;
    finite difference (Richardson on $h=0.02$–$0.005$) $2.0\times10^{-8}$; continued fraction against dense
    $1.6\times10^{-14}$; $U=0$: $\Lambda=0$, $D_0=6$ exactly; particle-hole $4.4\times10^{-15}$; `tab=False` gives the
    same bits as the rank tables; a sector that is not the ground state ($\sqrt8$, $N=8$, $B_y$) gives
    `below` $=-10.04$ and the warning.  GPU (H100) against CPU:
    the same $\psi$ gives the same $K_x\psi$ (difference 0); $4\times4$, $N=14$, whole run $D_0$ to $9.6\times10^{-11}$.
    $\sqrt{20}$, $N=18$ ($C_2$ only, $3.5\times10^8$ states) on one H100: ground state 620 s, $\tau_{xx}$ and $K_x$ 1.6 s
    each, continued fraction 61 steps in 116 s.  `edc.hubbard.sym`, `kron`, `emery` and `gpu` are unchanged (the
    generated sources are the same text); the existing Hubbard, Emery and CLI tests pass.
- **edc.hubbard: correlated hopping $t_n$ and pair hopping $t_c$ in the single-band model** (2026-12-10):
  - `edc.hubbard.sym.HubbardSym`: `tn_bonds` (any bond list: the hop of spin $\sigma$ on $(i,j)$ has amplitude
    $t+t_n(n_{i\bar\sigma}+n_{j\bar\sigma})$, read from a three-entry table per bond) and `tc_bonds`, the term
    $t_c(c^\dagger_{i\uparrow}c_{j\uparrow}c^\dagger_{j\downarrow}c_{i\downarrow}+c^\dagger_{i\uparrow}c_{j\uparrow}c^\dagger_{i\downarrow}c_{j\downarrow}+\mathrm{h.c.})$
    (both species hop across the bond; a separate connection class, compiled only when $t_c$ bonds are given, so the
    plain source is unchanged).  $V_{\uparrow\downarrow}$ and $t_c$ have to agree pair by pair ($SU(2)$); otherwise
    `ValueError`, unless `allow_su2_breaking=True`.
  - `hubbard_model(cl, t, tp, tn, tnp, U, V, Vud, tc)` (named terms `T_t`, `T_t'`, `T_tn`, `T_tn'`, `U`, `V`, `V_ud`,
    `T_c` for `term_expectations`) and `vector_bonds(cl, vecs)` (explicit bonds by lattice vector, multiplicities added).
  - Stored products: the 2-byte codes cover every amplitude (several hoppings, the three $t_n$ occupations, $t_c$); more
    codes than `_CODE_LIMIT` (65536) or a complex sector store full values.  `retune` of hopping values that keep the
    amplitude order and signs recomputes only the value table.
  - `edc.hubbard.kron.HubbardModel.corr_hop`, `pair_hop` (a sparse table over the basis, built operator by operator).
  - CLI: `model hubbard t= U= tp= tn= tnp= V= Vud= tc=` (square and rect lattices; `Vud` without an equal `tc` is
    refused).
  - Checks: `tests/test_hubbard_tn.py` (particle-hole duality $(t,t_n)\to(t+2t_n,-t_n)$,
    $(t',t'_n)\to(-t'-2t'_n,t'_n)$ with the constant $(U+zV_{\uparrow\downarrow}+2zV)(N-L)$; $[H,\mathbf S^2]=0$ and
    $[H,F]=0$ for $t_c=V_{\uparrow\downarrow}$; `kron` against the blocks; term expectations), `tests/test_hubbard_stored.py`
    (Emery, $t$-$t'$-$t_n$-$t'_n$-$t_c$, complex $k$, forced fallback, `retune`).  Results: particle-hole duality on the
    $\sqrt8$ torus, whole spectra (3136 and 1568 levels) to $1.3\times10^{-13}$; $t_c=V_{\uparrow\downarrow}$:
    $\max|[H,\mathbf S^2]|=8.9\times10^{-16}$, $[H,F]=0$, $S_z=1$ levels inside the $S_z=0$ spectrum to
    $8.7\times10^{-14}$ (without $t_c$: $\max|[H,\mathbf S^2]|=0.36$); `kron` against the blocks $\le 6.9\times10^{-13}$; term
    expectations against `kron` $1.8\times10^{-14}$, sum $-\langle H\rangle$ $4\times10^{-15}$; stored against on the fly
    0 (codes, values, value-table-only `retune`, forced fallback).  GPU (H100) against CPU with $t_n$, $t_c$: 48 blocks,
    products $2\times10^{-16}$, energies $4.6\times10^{-13}$.  Against the previous code on a 64-core node: the 34 sector
    lists identical, the 8 Hubbard cases bit-equal; 18 sites $\Gamma$ $A_1$ stored Lanczos step 0.04300 / 0.04310 s before,
    0.04284 / 0.04285 s after; the existing Hubbard, Emery and CLI tests pass.  The on-the-fly CPU product (same sector)
    is 0.1265 / 0.1276 s before (c4cf461) and 0.1301 / 0.1322 s after, about 3 % slower: the run-time coupling tables of
    the previous entry (its on-the-fly GPU product is unchanged within 0.2 %); the plain generated source is the same
    as in the previous entry.

- **edc.hubbard: three-band Emery model, per-site and density terms, run-time couplings** (2026-12-10):
  - `edc.lattice.clusters`: kind `cuo2` (Cu at the cell origin, O$_x$ at $(1/2,0)$, O$_y$ at $(0,1/2)$, $C_{4v}$) and
    `LatticeCluster.is_bipartite()` (square-lattice kinds: $(-1)^{x+y}$ single valued on the torus).
  - `edc.hubbard.emery`: the Emery model in the uniform gauge $s(\mathrm{Cu},x,y)=s(\mathrm{O}_x,x,y)=(-1)^{x+y}$,
    $s(\mathrm{O}_y,x,y)=-(-1)^{x+y}$, in which every $t_{pd}$, $t_{pp}$ and across-Cu $t'_{pp}$ bond has one sign and the
    plain permutations of `HubbardSym` are symmetries (bipartite clusters; a non-bipartite cluster raises unless the
    $(\pi,\pi)$ twist is given, whose complex bonds `HubbardSym` does not take yet).  `map_emery_qnum` gives the physical
    labels of a block: $\mathbf k+(N \bmod 2)(\pi,\pi)$ and $\chi(R)(-1)^{N\,\mathrm{swap}(R)}$.
  - `edc.hubbard.sym.HubbardSym`: keywords `U_site`, `eps_site`, `V_pairs`, `Vud_pairs` (and `tn_bonds`, checked in a
    later entry), optionally as named terms.  Every coupling is now a run-time table (`CPL` diagonal classes, `HA`
    hopping amplitudes, `HAI` their stored codes) instead of a literal in the generated source; `retune()` changes them on
    the same basis (recompiling only when the structure changes; the stored table is rebuilt only when the hopping
    changed); `term_expectations(psi)` returns $\langle H_\alpha\rangle$ per named term (diagonal classes summed in the
    generated code, hopping terms by one on-the-fly product each) with their sum and $\langle H\rangle$.  More than 32
    orbitals raise `ValueError`.  The stored codes index the distinct $|$amplitude$|$ of every bond slot (zero included).
  - The plain Hubbard source now reads $U$ and $t_{ab}$ from those tables: the generated text changes, so
    `bench/ed/execution_cache.py` (which keys on the source hash of `sym.py`) recomputes its entries once.
  - `edc.hubbard.kron.HubbardModel`: `site_U`, `site_eps`, `density`, `density_ud` (a diagonal table filled in C; the
    plain model compiles the unchanged source).  CLI: `lattice cuo2`, `model emery tpd= tpp= tpp2= Ud= Up= Delta_pd= Vpd=`
    (every block also reports its physical labels).
  - Checks: `tests/test_emery.py` (physical-gauge dense reference with lobe-signed symmetry operations on $2\times2$
    CuO$_2$, $N_h=2,3,4$; one-body limit; $3\times3$ with the twist; `kron` against the blocks; term expectations;
    `retune` and stored codes; T5 fixes the sign of $t'_{pp}$: $E(\pi,0)-E(\pi/2,\pi/2)$ of the lowest hole band is
    0.1472, 0.2010, 0.2499 at $t'_{pp}=-0.15,0,+0.15$) passes, deviations $\le 4.5\times10^{-13}$.  Against the previous
    code on a 64-core node: the 34 `sectors()` / `sectors_named()` lists are identical; products, accumulate and stored
    products of 8 Hubbard cases are bit-equal and the energies equal; `tests/test_hubbard.py`, `test_hubbard_sym.py cpu`,
    `test_hubbard_lattices.py cpu`, `test_hubbard_stored.py` pass.  18 sites, $\Gamma$ $A_1$, stored: Lanczos step
    0.04285 / 0.04348 s before, 0.04272 / 0.04310 s after (alternating runs).  GPU (one H100 80GB, old and new
    alternating on the same card): on-the-fly product 20 sites $A_1$ / $B_1$ ($2.1\times10^8$) 0.2889 / 0.2899 s before,
    0.2891 / 0.2901 s after; 18 sites $A_1$ 0.0089 s both; Lanczos steps within 0.8 %; products bit-equal.  Emery blocks
    on the GPU against the CPU: energies equal, term expectation values within $7\times10^{-15}$;
    `test_hubbard_sym.py gpu`, `test_hubbard_lattices.py gpu` pass.

- **edc.qcdmrg: sweep overheads, orbital orders, selected-CI starts** (2026-12-09):
  - `QCDMRG(eta=False)` by default: White's correction is computed only for $\alpha>0$ (at $\alpha=0$ it was computed at
    every split and thrown away; the sweep log keeps the boundary gap, multiplet extras and floor counts without it).
  - The right environments are kept between `run()` calls (the right-to-left half of a sweep leaves them consistent);
    they are dropped by `canonicalize`, `init_*`, `set_penalty` (new: change $\lambda$ of the $\hat{\mathbf S}^2$
    penalty, e.g. to anneal it) and `invalidate()` (after setting tensors by hand); a sweep refuses environments whose
    bonds differ from the MPS.  Drivers that ran one sweep per `run()` call rebuilt them every sweep.
  - Sweep log: `disc_max` (= `disc`) and `disc_sum` (sum over the cuts of the right-to-left half).
  - `edc.qcdmrg.model.orbital_order(model, name)` (`default`, `kx_shift[:s]`, `eps_k_asc`, `eps_asc`); `build_mpo` and
    `QCDMRG` take the name as `order`.
  - `QCDMRG.init_sci(occ_up, occ_dn, coeffs, M)`: a selected-CI vector as an MPS (exact prefix-tree MPS per batch of
    determinants, direct sum, SVD compression), with the interleaved or up-then-down sign convention; `det_signs`
    computes the signs with matrix operations.
  - `bench/dmrg/qcdmrg/probe64.py`: `--order`, `--anneal` (penalty per stage), `--start SCI --sci FILE --m0`.
  - Checks: `tests/test_qcdmrg_tiny.py --gate 2b0`, 55 checks (kept against rebuilt environments, a penalty change in
    between: every value equal; selected-CI MPS against the dense vector within $10^{-14}$, permuted chains within
    $3.1\times10^{-15}$); Gates 1a-1c and fold bit for bit equal to job 4925721 (job 4926264); G0-G4, 1040 checks, bit
    for bit equal to job 4924114 (job 4926265).
  - On the 64-cell export (one H100, $M=2000$, `OPENBLAS_NUM_THREADS=1` in the job): a sweep with $\alpha=0$ takes
    11.7 s instead of 16.5 s, one with $\alpha=10^{-5}$ 20.2 s instead of 34.2 s (the host BLAS threads competed with
    the OpenMP threads).  `eps_asc` gives the lowest energy of the three orders at $M=1000$ in the $(6,2)$ sector
    (job 4926266).  From the 15997-determinant selected-CI vector of the $(4,4)$ sector ($M_0=1000$ reproduces its
    energy within $10^{-13}$), $\lambda$ 0.03 then 0, $M=2000$: $\langle H\rangle=-114.337353955$, $5.4\times10^{-3}$
    below the selected-CI energy, $\langle\hat{\mathbf S}^2\rangle=2.8\times10^{-6}$; not converged in the sweeps
    (jobs 4927667, 4927668).

- `edc.ed.nou1`: on the GPU, `mdots` (<v|M r>, <v|M^2 r> in every step of `lanczos_obs`) is one RawKernel with a
  fixed grid (`MDOT_GRID` = 1024 blocks of 256 threads, a fixed tree per block, the partial sums added on the host)
  instead of two cupy ReductionKernel full reductions; the recursion (theta, w) does not use them and is unchanged.
  On the 2.5M-row block 0 of tri27 (3,3,-3,6) on the H100 a Lanczos step took 6.1 ms against 1.18 ms for the product
  (the two full reductions 4.6 ms; 2.26 ms per kernel in nsys); now 1.59 ms per step (1.35 x the product), mdots 0.08 ms.
  Old vs new on the same vectors (NL 160, lambda 0 and 0.2): theta, w bitwise equal, aM, aM2 within 1.4e-15 of their
  largest entry, Krylov Z, M, M^2 at T 0.04-6 within 1.7e-13; each version bitwise equal run to run (2026-12-09).

- **edc.qcdmrg: fermion QC-DMRG for momentum-conserving active spaces, CPU and GPU engines** (2026-12-09):
  - Model: two-site DMRG for active-space Hamiltonians
    $H=E_{\rm core}+\sum\varepsilon_p n_{p\sigma}+\frac{U}{N_c}\sum f_pf_qf_rf_s c^\dagger_{p\uparrow}c^\dagger_{q\downarrow}c_{s\downarrow}c_{r\uparrow}$
    with momentum conservation, $U(1)_\uparrow\times U(1)_\downarrow\times$ momentum labels on the bonds. The MPO is built
    analytically from $f$-weighted collective operators ($F_{k\sigma}$, $\rho$, $S^\pm$, pair and three-fermion operators),
    $O(N_c)$ channels per cut and no $O(K^4)$ integral tensor; optional $\lambda\hat{\mathbf S}^2$ penalty; FP64 Davidson with
    the diagonal preconditioner; OpenMP-parallel LAPACK SVDs; $\langle H\rangle$, $\langle\hat{\mathbf S}^2\rangle$ and the
    $\Delta k=0$ one-body density matrix.
  - Truncation: sweeps with $\alpha>0$ use White's density-matrix correction in factored form
    ($\Delta\rho=\sum_b(O_b\Phi)(O_b\Phi)^T$ over the channels of the cut other than I and H, trace-normalized so that
    $\alpha$ is the injected weight); labels that theta does not reach get blocks too, so labels lost at neighbouring cuts
    come back within a sweep. The one-state-per-label floor is an option, off by default. Floors on both branches
    (eigenvalues of $\rho'$ for $\alpha>0$, singular values for $\alpha=0$): a global cut of $10^{-14}$ of the largest value
    of the cut, and `white_floor` / `svd_floor` $=10^{-11}$ of the largest value of the same label (LAPACK gives each block
    to about $n\epsilon$ times its own norm). With only the global cut, eigenvectors kept near it were rounding noise while
    a bond was below $M$, and CPU and GPU runs differed by $7.6\times10^{-12}$ in the sweep energy; a floor relative to the
    whole cut instead dropped labels of small total weight that $\alpha=0$ sweeps cannot restore (three tiny sectors stayed
    $2.7\times10^{-12}$ to $8.6\times10^{-11}$ above ED). `multiplet=1e-8` (default) keeps whole groups of equal weights at
    the $M$ boundary (SU(2) multiplets are spread over several labels).
  - Diagnostics: sweep logs record $\eta$ (share of $\Delta\rho$ in empty labels; a record, not a sticking test), the
    boundary gap, states kept beyond $M$, splits ended by the floors, and per Davidson step the cut, energy, iterations,
    residual and bond. `QCDMRG.pulse()`: perturbation pulse test of a converged state with the verdicts STUCK (drop
    $>\max(10|dE_{\rm last}|,50\,{\rm disc})$), BASIS (drop $>10|dE_{\rm last}|$ only), OK and UNCONVERGED.
  - `edc.qcdmrg.gpu.QCDMRGGPU`: the sweep on one GPU (environments in ket / bra stacks, the matvec as grouped GEMM with
    the Heff2 terms in one gather kernel and optional buckets of left labels, environment growth, the diagonal and
    White's correction on the device, FP64 Davidson with device vectors; SVD and dsyevd on the host; per-part timers).
    `edc.dmrg.gpu.Grouped` takes transA/transB.
  - Benchmarks: `bench/dmrg/qcdmrg/mpo_probe.py` (MPO, Heff2 and environment memory per orbital order; on the 84-orbital
    64-cell export the export order has the smallest peak $D_W$, 594, 302 folded), `tier2.py` (against exact Lanczos
    references of 16-cell exports), `probe64.py` (a large sector on the GPU: $M$ ladder, pulse test per stage, closing
    sweeps until $|dE|<\max(10^{-10},0.1\,{\rm disc})$, at most 8, per-sweep JSON log, checkpoints, `--resume`),
    `davidson_trace.py`, `gpu_shadow.py` (every GPU operation along a CPU trajectory).
  - Completed checks:
    - `tests/test_qcdmrg_tiny.py` Gate 1a, 1b (job 4921643): MPO against the integral Hamiltonian on the whole Fock
      space, $K=6$-$8$, max difference $2.6\times10^{-14}$, $[H,\hat{\mathbf S}^2]$ $5.3\times10^{-15}$; DMRG against dense
      ED on 15 exported tiny sectors and synthetic 3D-momentum models, $|E-E_{\rm ED}|\le4.9\times10^{-15}$, $n_f(k)$
      within $5.3\times10^{-12}$.
    - Gate 1b, 1c with the final floors (job 4924000, `ec4bb3f`): 30 + 22 cases, 0 failures; Gate 1c starts from a
      single determinant with no floor, $M$ below the label count then full $M$, and reaches dense ED within
      $4\times10^{-15}$; the negative control ($\alpha=0$) stays up to $0.87$ above ED in 21 of the 22 sectors.
    - `tests/test_qcdmrg_gpu.py` G0-G4 (job 4924114, `ec4bb3f`): 1040 checks, 0 failures, random and label-sparse MPS:
      grouped GEMM $4.9\times10^{-16}$, environments $1.5\times10^{-14}$, matvec with 1/2/4/7 buckets
      $2.2\times10^{-14}$, $\Delta\rho$ and splits $1.6\times10^{-15}$, four sweeps from the same start
      $8.0\times10^{-15}$ in every sweep energy.
    - `tier2.py` (jobs 4923237, 4924115): 14 sectors and fixed-$S$ targets of 16-cell exports, $K=20$-24, up to
      $7\times10^6$ states, within $2.4\times10^{-9}$ of the exact references at $M=1600$; $n_f$ within $4.2\times10^{-8}$.
    - At the rebased head, which adds the pulse verdicts, the closing rule and the per-step log after `ec4bb3f`: Gate
      1a, 1b, 1c, fold and `test_qcdmrg_tiny.py` (job 4925721) and G0-G4 (job 4925722) give every value bit for bit
      equal to jobs 4924000 and 4924114; `tests/test_qcdmrg_gpu.py` without arguments, as `bench/regression.py` runs
      it: 528 checks, 0 failures, 256 s on one H100 (job 4926331).

- `edc.ed.nou1`: the full reorthogonalisation of small blocks (`lanczos_obs`) and small N_up slices (`lanczos_sliced`)
  keeps the Lanczos vectors as the rows of one preallocated matrix and runs two passes of classical Gram-Schmidt, two
  GEMV each, with the coefficients left on the device; before, every kept vector cost one dot product copied to the host
  (one GPU synchronisation each), which made the M-sliced run (`--u1-ref`) on a 24-site block about 200 times slower than
  plain Lanczos on the GPU.  On the CPU the two products are the C/OpenMP kernels `qhw`, `wmqc` (per-thread partial
  sums in thread order), not numpy: numpy's threaded BLAS beside the OpenMP threads of the product made the small GEMV
  of `tests/test_nou1_sym.py` so slow that the file did not finish in 23 min on 16 cores (943 s before).  The kept vectors of the small slices are logged and capped at 4 GB (`REORTH_TOTAL`; slices
  with the most levels run unreorthogonalised beyond it, with a warning).  `sdots` on the GPU converts n_up to int64
  once.  Checks: `tests/test_nou1_sym.py` and `tests/test_cylinder_bilayer_nou1.py` on CPU, 185/185 (job 4924852); on
  one H100 an M-sliced vector of a 24-site block takes 0.5 s instead of 19.7 s, and its Krylov Z, M, M^2 agree with the
  previous commit within 2.5e-14 (job 4924555) (2026-12-09).
- `edc.ed.nou1.ftlm_record(..., real_form)`: records of real-form blocks no longer carry `aM_im_max`, `aM2_im_max`
  (there the inner product is the real part of the complex one, so the imaginary parts of <v_k|M^p|r> are a by-product of
  the storage, up to 2.4e-3 on a 24-site block at l_zpm = 0, not an error); they carry `real_form: true` instead.  aM,
  aM2 are unchanged.  Complex blocks and the full-space path keep both keys (2026-12-09).
- `tests/check_package.py`: `edc.ed.star` is checkout-only like `edc.ed.triplet_source` (it imports `gapcert/` at
  module level); its docstring says so. The import sweep no longer reports it as a failure (2026-12-09).
- **NQS E-series: star, amplitudes, parity sums** (2026-12-09, branch `nqs-e-series`):
  - `edc.ed.parity`: the brute-force kernel `mask_sums` dropped the factor (-1)^|M| of chi_M = prod sigma^z (odd-degree
    masks came out with the wrong sign); the factor is now applied to its output. New default: partial Walsh-Hadamard
    transform (star = 12 sites, environment = the rest; 12-bit WHT per environment configuration, then the environment
    parities), tiles of `TE` environment configurations, Neumaier sums between tiles, no atomics, the same order in CUDA
    and in C/OpenMP (`device=cpu`). `method=brute` keeps the old path (GPU, or C). `state=DIR` reads the exported state;
    `part` defaults to 0/1. The star marginals use the same compensated sums.
  - `edc.ed.amplitude`: Lanczos with the stored connectivity (`stored=True`, released after the run), residual stop
    1e-12; `export()` and `SectorState.from_export(DIR)` / `state=DIR` (checks rows, stabilisers, read-back, norm and
    <x|H|x> against the file); `rdm ... state=DIR`; codes with bits >= N are zero; fast popcount; empty inputs.
  - `edc.ed.star`: `environment_bulk` (12 external neighbours) beside `passed`; `multiplets` flags negative
    multiplicities (`inconsistent`, `negative_multiplicities`); `isolated_star.npz` keys `codes_p`, `E_p`, `V_p`;
    `bond_energies` reads rho[a, flip(a)]; `top_cuts` keeps none for K <= 0.
  - Checks: `tests/test_star.py`, `tests/test_amplitude.py`, `tests/test_parity.py` (sums against the explicit product
    of the sealed E7 definition on 12, 18 and 24 sites, both methods, flip -1 odd-degree masks; R^2 against a full-space
    fit; bit-identical CPU/GPU with `--gpu`); timing `bench/ed/parity_throughput.py`. All pass on CPU and on an H100
    (test_star 18/18, test_amplitude 11/11, test_parity 5/5). 36d Gamma on an H100: stored Lanczos 18 s, amplitudes of all
    9.1e9 configurations 1.5 s, partial WHT for 1e5 masks 8 s (brute force 1.0e12 pairs/s).
  - Also fixed: `SectorState` binds its tables to the amp module before every call (two blocks of one torus share one
    compiled library); `random_pools` raises when its histogram cannot be filled instead of looping.

- **S_z-free FTLM in symmetry blocks, CPU and GPU** (2026-12-09): `edc.ed.nou1.NoU1LayoutEngine`, the layout engine of
  `edc.ed.glayout` without the classes of n_up (a layout row is the pair word; glayout's expand/fold kernels and phase
  tables), for the triangular XXZ model with V_zpm and a field along z.  The pair kernel sums V_zpm site by site (one
  coefficient per site from its six neighbours, `c_i = -(i/2) l (n_0 + n_1 w^* + n_2 w)`).  Blocks of the magnetic group:
  translations, rotations with the phase `w^(a N_up)` read off the bond phases (`a = 1` for +120 degrees), the inversion,
  and the mirrors as antiunitary elements (real form after a rotation of H about z; multiplicities of the blocks they
  relate).  M and M^2 are diagonal in every block.  `bench/ftlm/nou1_ftlm.py` gains `--sym all|none`, `--device gpu`,
  `--ops`, lists of fields and couplings run on the tables of one block before the next (`--hz 0,0.7324 --lzpm 0,0.2`,
  `--out` with `{hz}`, `{lzpm}`), `--R-mult`, `--blocks`, `--blocks-out` (resume), `--u1-ref` (l_zpm = 0 at every field
  from one M-sliced run at h = 0), `--stratify-m`, `--bench`, `--largest`, `--dense` per block; the full-space path keeps
  its output and adds the observables aM, aM2 of the XXZ session's nou1_obs.py (and `--check-dense`).  `nou1_post.py`
  weights block records (`mult Dg / Rg`), `magnet()` gives M, M^2, chi, `merge()` joins runs split with `--blocks`;
  `bench/ftlm/nou1_compare.py` compares runs vector by vector or statistically.  Checks: `tests/test_nou1_sym.py`
  (9 and 12 sites: the group on the full space, block matrices against the group definition, levels and
  Tr(e^{-H/T} M^p) against the full space, per-vector Krylov estimates, the M-sliced runs, the driver end to end).
  Lanczos keeps its vectors and reorthogonalises twice on a small block (levels x steps <= 2^22, 64 MB; per N_up slice
  in the M-sliced run): plain Lanczos that nearly exhausts a block, or starts in one N_up sector, left 1e-10 to 2e-8
  in the per-vector weights; large blocks run the plain recursion.  The per-vector check of a start vector in one N_up
  sector measures against at least Z_b(T) / D_b (N/2)^p (Z_b = Tr_b e^{-(H - e0)/T}, D_b the levels of the block:
  what an unstratified unit vector sees on average), since such a vector can carry Z ~ 1e-13 of the block at T = 0.2,
  where an independent fully reorthogonalised Lanczos on the dense block shows the same 3e-11 relative deviation;
  `nou1_compare.py vectors` uses the same floor with Z_b estimated from the stratified vectors.  Results: the 185
  checks of `tests/test_nou1_sym.py` pass on CPU; FTLM in symmetry blocks agrees with the full-space nou1_obs.py
  (18 and 21 sites, R 16) and with the dense blocks (18 sites, largest deviation 1.27 sigma).  One H100: 27-site torus,
  largest block (4,971,008 levels, real form) 0.237 ns per level and product; 30-site torus, largest block
  (35,792,554 states, complex) 0.325 ns per state, setup 2.9 s, GPU memory peak 9979 MiB.  CPU and GPU on the same
  input (21 sites, every block): at l_zpm = 0.2 the higher Ritz values of the unreorthogonalised runs differ (rounding
  order), the Krylov estimates of Z, M, M^2 agree to 5e-13; at l_zpm = 0 the Ritz values agree to 1e-14.

- **thermo_post.py `--fix` leaves out nosym blocks** (2026-12-09): in a nosym run (`thermo_run.py --nosym`,
  `--disorder`; records with `nosym`) a level that the lattice symmetry makes d-fold degenerate lies inside one block, a
  random start vector sees one vector of it, and `--fix` gave it weight 1 instead of d (27-site torus nosym: C(0.5 K)
  1.840 with `--fix`, 1.969 without, 1.965 with symmetry blocks; decoupled AA bilayer 0.475 vs 0.331 per site, exact
  0.329). `--fix` now treats such blocks as without `--fix` and says on stderr how many and in which files;
  `--fix-nosym` (`load(..., fix_nosym=True)`) fixes them anyway, only for blocks without degenerate levels (e.g. a
  disorder realization). Symmetry-block runs are unchanged. Check: `tests/test_thermo_post_nosym.py` (synthetic
  3-fold degenerate level).

- **Cylinders, bilayers, outside couplings, S_z-free FTLM** (2026-12-09):
  - `edc.lattice.clusters.TriangularCylinder(W, L)`: open triangular cylinder in the YC convention, W sites around the
    periodic direction, untwisted, L columns open. Symmetry blocks under T_y and the inversion, with multiplicities. Run
    with `thermo_run.py triangular-cylinder W,L`.
  - `TriangularBilayerNoSymmetry`: two AA-stacked triangular tori in the plain S^z basis, `thermo_run.py triangular-bilayer`.
  - `--couplings FILE`: extra (i, j, Jz, Jxy) pairs on top of the lattice bonds.
  - `--bond-scale FILE`: (i, j, s) scales a whole nearest-neighbour bond.
  - `bench/ftlm/nou1_ftlm.py`: FTLM in the full 2^N complex space for Hamiltonians that do not conserve S^z (any 4x4
    pair and 2x2 site terms, C/OpenMP kernels), with the bond-dependent anisotropic exchange of the triangular lattice
    (S+S+ and S^zS+ with phases 1, e^{2 pi i/3}, e^{-2 pi i/3}) and transverse fields.
  - `bench/ftlm/nou1_post.py`: thermodynamics and correlated differences with jackknife errors.
  - Checks (`tests/test_cylinder_bilayer_nou1.py`): every spectrum against brute force per S^z sector (cylinders 3x4 and
    4x3, a 2 x 6-site bilayer with couplings, bond scaling; 3e-14 to 6e-14); the S_z-free matvec against the dense
    matrix (1.4e-14).

- **thermo_run.py end message** (2026-12-08): prints `part finished` only when every block of the part is in the output;
  a run stopped by `--max-seconds` or with blocks left by `--deadline-seconds` prints `part incomplete: N blocks left`
  (before, `part finished` came after the time-limit stop as well, and a job script that took it as completion marked
  three cut 27-site disorder runs as done).

- **Bond disorder** (2026-12-08): `bench/ftlm/thermo_run.py --disorder SIGMA --draw r` runs FTLM with every
  nearest-neighbour bond scaled as a whole by 1 + sqrt(3) SIGMA u_b (u_b uniform in [-1, 1] from
  `edc.lattice.clusters.bond_disorder`, the same for every SIGMA; start vectors per draw) in the plain S^z basis
  (`--nosym`, `edc.lattice.clusters.NoSymmetry`: SubEngine with the identity group, spin-flip parity at S^z = 0); the
  records carry sigma, draw, the bonds and u_b. On the CPU the Lanczos column dots, axpy and scaling run in C/OpenMP
  (27 sites, 20M states, 8 columns: 20 steps 39.8 s -> 10.0 s; with `numactl --interleave=all` another 1.7x). Checks:
  12-site torus with random bonds equal to a dense Hamiltonian from the bond list (8e-14) and the sum rules; sigma = 0
  on the 27- and 24-site tori equal to the translation-symmetric runs (lowest level of every S^z sector to 1e-13,
  thermodynamics within the FTLM errors). 27 sites: one realization 6.2 min on 64 cores without interleaving.
  `bench/ftlm/disorder_post.py`: mean, spread, standard error and paired differences over realizations.
  `edc.nlce.run_disorder`: disorder-averaged up-triangle expansion; per draw the graph and all its connected
  sub-clusters with the same bond values and inclusion-exclusion draw by draw, then the average (order 1 by
  Gauss-Legendre, antithetic pairs). Equal to the clean expansion at sigma = 0 (order 5) and to an independent dense
  inclusion-exclusion per draw (2.5e-12, orders 1-3); C T^2 -> 3 (1 + 2 alpha^2)(1 + sigma^2)/16. Running sums per graph
  can be kept on disk (`store=`, chunks of draws, sums shifted by the first sample) so a run stops at a deadline and
  continues; CLI `python -m edc.nlce NMAX ALPHA --kind triangle --disorder S1,S2,.. [--draws n:count,..] [--store DIR]
  [--max-seconds S] [--part i/n]` (exit code 3 while incomplete, 4 when a part is done; a last call without --part sums the store).

- **NLCE, automorphism blocks** (2026-12-08): every twin-pair sub-problem whose largest S^z sector has at least 500
  states is split further by a group Z2^r of commuting involutions among its automorphisms (site permutations that keep
  the local spins and the bonds; chosen greedily, largest support first) times the spin flip at S^z = 0. All
  characters are +-1, so the blocks stay real: orbit representatives whose stabiliser has character 1, H[r, s] =
  sum_t amp chi(h_t) sqrt(|Stab r|/|Stab s|). Block sizes come from fixed-point counts and are checked against the
  basis the C code builds. The block queue now holds every block, largest first, one per thread, with buffers that
  grow per block; only blocks that would not fit 64 at a time run first in groups. Moments equal the whole graphs' to
  1e-14 (order 5) and the sub-problems without the group to 2e-14 (order 6); partial sums through order 8 equal the
  previous version's to 2e-13. Order 7: spectra 6.4 s -> 4.6 s; order 8 (largest block 13,156 -> 9,691): 454 s ->
  146 s on 64 cores, 28 GB -> 17 GB. Order 9: sum of d^3 over blocks 9.1e15 -> 4.0e15, largest block 50,193 ->
  37,037. `EDC_NLCE_2STAGE=n` uses LAPACK dsyevd_2stage for blocks of at least n states (off: with 64 blocks at once
  it was 1.25-3x slower than dsyevd for n 300-4000). `python -m edc.nlce --T` merges several grids joined by commas.

- **NLCE, twin-pair reduction** (2026-12-08): in the up-triangle expansion the two corners of a triangle that belong to
  no other triangle enter only through their sum: the singlet decouples (energy J_z(-1/4 - alpha/2)), the symmetric
  states are a spin 1 with J_z[D (S^z)^2 + E_t], D = (1 - alpha)/2, E_t = -1/4 + alpha/2, coupled by one XXZ bond.
  Every graph becomes 2^k smaller mixed spin-1/2 / spin-1 problems (`edc.nlce.twin_problems`), diagonalised per S^z
  sector and flip parity in C (`nlce_blocks`), all blocks in one queue, largest first, the big ones as many at a time
  as the memory allows. Spectra equal the whole graphs' to 1e-14 (orders <= 4, dense check), moments to 1e-13 (order 7),
  partial sums to 2e-13. Order 7: 51 s -> 6.4 s of spectra; order 8 (largest block 13,156): 7.5 min on 64 cores,
  28 GB. `run(..., reduce=False)` keeps the whole-graph path.
- **NLCE, up-triangle expansion** (2026-12-08): `edc.nlce.run(..., kind='triangle')` and `python -m edc.nlce NMAX ALPHA
  --kind triangle`: clusters of up-triangles of the triangular lattice that share sites (order = number of triangles,
  order 0 = a single site), identified up to translation and the six operations that keep up-triangles up; a cluster's
  Hamiltonian holds the bonds of its triangles only; graphs identified by the site-triangle incidence graph (the
  canonical form now takes vertex colours). Graph counts equal Rigol, Bryant and Singh (2007) Table VI through 8
  triangles; orders 0-4 equal a direct implementation (`run_reference_triangle`). Spectra run with as many threads as
  the job's memory allows for the largest sector (17 sites at 8 triangles). Order 7 (up to 15 sites): 48 s on 64 cores.
- **NLCE over graphs** (2026-12-07): `edc.nlce` groups the clusters of every order by their bond graph (canonical form
  by individualisation and refinement, edge colours allowed) and sums the expansion as `sum_g a_n(g) P(g)` with integer
  coefficients from the lattice constants and subgraph multiplicities, cached on disk (`EDC_CACHE/nlce/`); spectra per
  S^z sector (N_up >= N/2, flip parity at S^z = 0, eigenvalues only) and the Boltzmann moments per sector in C/OpenMP,
  combined with the field afterwards. Graph counts and summed lattice constants equal Rigol, Bryant and Singh (2007)
  Table V through 13 sites (49,138 graphs). Triangular XXZ, alpha 0.595, order 11: 20 s on 32 cores and 0.28 GB
  (before: 4 h 47 min on one core, 14.7 GB), same partial sums to their rounding floor; order 12: 4.2 min on 64 cores.
  The direct implementation stays as `run_reference`. Same CLI and JSON (`python -m edc.nlce`), plus `graphs`.
- **FTLM error bars** (2026-12-07): `bench/ftlm/thermo_post.py` writes for every quantity a jackknife error (`<k>_jack`:
  each chain of each Lanczos block left out in turn) and the typicality estimate (`<k>_sigma`: covariance of the
  random-vector trace from the block's own Ritz values, real or complex vectors, levels fixed by `--fix` left out).
  Without `--fix` both are the statistical error (test against the spread over 120 independent start-vector sets:
  `tests/test_thermo_errors.py`; 27-site XXZ, four independent runs: spread / jackknife 0.82). With `--fix` both are
  about 2x too small (spread / jackknife 1.85 median), because the set of levels that get the exact weight depends on
  the chains; for such runs use the spread of independent `--seed` runs.
- **Long-range zz couplings** (2026-12-07): `bench/ftlm/thermo_run.py --zz FILE` adds S^z S^z couplings, one line `i j V`
  per pair (dipolar terms, for example). On the GPU the layout engine reads the energy of the zz couplings without
  exchange from six small tables per pair of parts instead of looping over them (`EDC_DIAG_LUT=0` puts them back in the
  bond loop); `edc.ed.sub` generates no off-diagonal code for such couplings. Triangular 36- and 39-site blocks with a
  coupling on every pair: +0.3 % per product on one H100, same device memory; models without them give the same bits
  as before. Test: `tests/test_glayout_diag.py` (12 sites against a dense Hamiltonian in every engine and mode).
- **Hubbard model, stored connections** (2026-12-07; [report](benchmarks/results/2026-12-07_hubbard-stored/README.md)):
  `edc.hubbard.sym` stores the connections of every row on the CPU by default where they fit (`stored='auto'`), with
  2-byte coefficient codes in real sectors whose characters are ±1; the product agrees with the on-the-fly one to rounding. Per
  Lanczos step on 64 cores: 20 sites Γ B1 with spin flip 4.33 -> 0.93 s, 18 sites 0.143 -> 0.044 s (XDiag 0.6: 1.13 s).
  `edc.interleave()` spreads large tables and the Lanczos vectors over the NUMA nodes (`edc.ed.sub` kagome 36d
  stored: 0.318 -> 0.221 s per step).
- **Layout engine** (2026-12-07; [report](benchmarks/results/2026-12-07_ftlm-engine-items/README.md)): every fold table of a
  layout in one GPU kernel (same bits on the H100, 2-4.5 % per product); `mode_needs()` and `thermo_run --dry-modes`; the FTLM driver
  lets the engine keep room for two vectors, not four (the largest 39-site blocks: fly/scatter -> table/scatter, 1.43×).
- **CPU regressions fixed** (2026-12-07; [report](benchmarks/results/2026-12-07_cpu-regressions/README.md)): no
  non-temporal prefetch in the stored CPU products (one-thread `edc.Engine` stored product 72.2 → 47.1 ms; `edc.ed.sub`
  64 threads 0.457 → 0.344 s per step); `edc.ed.sub` CPU products and table fill on `schedule(dynamic, 1024)` again
  (0.344 → 0.297 s per step, as before the CPU pass); L3 column blocks off by default (`EDC_SUB_COLBLOCK_MIB=64` turns
  them on: same Lanczos time, twice the peak memory); the CPU layer DMRG takes its threads from `EDC_DMRG_THREADS`,
  `OMP_NUM_THREADS` or the CPUs of the process and holds every BLAS library at one thread during sweeps and calls
  (`threadpoolctl` is now a dependency); automatic memory choices follow the job's limit (`edc.host_memory()`).
- **The library is now the package `edc`** (2026-12-07): `src/edc/` with the sub-packages `edc.lattice`, `edc.ed`, `edc.hubbard`, `edc.dmrg`, `edc.umps`; `import edc` is unchanged (the compiler core), every other module moves (table below). The command `edc` is now `edc.cli:main`. The GPU layer DMRG is one module, `edc.dmrg.gpu` (class names unchanged, `DMRGGPU3g1slab` the default); the versions `dmrg-threads` (`DMRGGPU1t`), `dmrg-factor` (`DMRGGPU3d`), `dmrg-factor-pick` (`edc_dmrg_factorpick`, `DMRGGPU3s`), the slab lookup-table variant (`edc_dmrg_gpu3g1slab_lut`) and the one-line alias modules `edc_dmrg_gpu2/3/3g/3g1slab/3gr/3r/3s` are removed (history: `docs/VERSIONS.md`, git). `bench/` is grouped by function (`bench/README.md` maps the old paths). Old module name to new:

  | old | new |
  |---|---|
  | `edc` | `edc` |
  | `edc_cli` | `edc.cli` |
  | `edc_link` | `edc.link` |
  | `edc_nlce` | `edc.nlce` |
  | `edc_tridiag` | `edc.tridiag` |
  | `edc_dmrg_combine` | `edc.dmrg.combine` |
  | `edc_dmrg_contract` | `edc.dmrg.contract` |
  | `edc_dmrg_excited` | `edc.dmrg.excited` |
  | `edc_dmrg_devenv`, `edc_dmrg_devmove`, `edc_dmrg_factor`, `edc_dmrg_gpu`, `edc_dmrg_gpu2`, `edc_dmrg_gpu3`, `edc_dmrg_gpu3g`, `edc_dmrg_gpu3g1slab`, `edc_dmrg_gpu3gr`, `edc_dmrg_gpu3r`, `edc_dmrg_grouped`, `edc_dmrg_groupedlog`, `edc_dmrg_sharedslab`, `edc_dmrg_solvelog` | `edc.dmrg.gpu` |
  | `edc_dmrg_gpu_stub` | `edc.dmrg.gpu_stub` |
  | `edc_dmrg` | `edc.dmrg.layer` |
  | `edc_dmrg_mirror` | `edc.dmrg.mirror` |
  | `edc_dmrg_rsp` | `edc.dmrg.rsp` |
  | `edc_sparse_layers` | `edc.dmrg.sparse_layers` |
  | `edc_dmrg_state` | `edc.dmrg.state` |
  | `edc_su2_sym` | `edc.dmrg.su2_sym` |
  | `edc_twist` | `edc.dmrg.twist` |
  | `edc_dmrg_vector` | `edc.dmrg.vector` |
  | `edc_autolayout` | `edc.ed.autolayout` |
  | `edc_batch_plan` | `edc.ed.batch_plan` |
  | `edc_dsf` | `edc.ed.dsf` |
  | `edc_execution` | `edc.ed.execution` |
  | `edc_execution_cache` | `edc.ed.execution_cache` |
  | `edc_family` | `edc.ed.family` |
  | `edc_glayout` | `edc.ed.glayout` |
  | `edc_glayout_native` | `edc.ed.glayout_native` |
  | `edc_gpu` | `edc.ed.gpu` |
  | `edc_gpu_lean` | `edc.ed.gpu_lean` |
  | `edc_k` | `edc.ed.k` |
  | `edc_layout3` | `edc.ed.layout3` |
  | `edc_layout_shards` | `edc.ed.layout_shards` |
  | `edc_levels` | `edc.ed.levels` |
  | `edc_measure` | `edc.ed.measure` |
  | `edc_mgpu` | `edc.ed.mgpu` |
  | `edc_parton` | `edc.ed.parton` |
  | `edc_plan` | `edc.ed.plan` |
  | `edc_rows` | `edc.ed.rows` |
  | `edc_scan` | `edc.ed.scan` |
  | `edc_sub` | `edc.ed.sub` |
  | `edc_triplet_source` | `edc.ed.triplet_source` |
  | `edc_hubbard_gpu` | `edc.hubbard.gpu` |
  | `edc_hubbard` | `edc.hubbard.kron` |
  | `edc_hubbard_sym` | `edc.hubbard.sym` |
  | `edc_lattices` | `edc.lattice.clusters` |
  | `edc_lattice` | `edc.lattice.square` |
  | `edc_ubatch` | `edc.umps.batch` |
  | `edc_ublock` | `edc.umps.block` |
  | `edc_uexc_gpu` | `edc.umps.excitations` |
  | `edc_uexc_dist` | `edc.umps.excitations_dist` |
  | `edc_ugroup` | `edc.umps.group` |
  | `edc_uprobe` | `edc.umps.probe` |
  | `edc_uslab` | `edc.umps.slab` |
  | `edc_umps_gpu` | `edc.umps.vumps` |
- Organized `bench/` into functional subdirectories (`bench/ed/`, `bench/dmrg/`, `bench/ftlm/`, `bench/spectra/`, `bench/compare/`) with `bench/README.md` while keeping `bench/regression.py` and `bench/data/` at the top level; updated `docs/GUIDE.md` by functional family, clarified the current production GPU DMRG default (`edc_dmrg_sharedslab.DMRGGPU3g1slab`) vs legacy aliases in `docs/VERSIONS.md`, and documented canonical engines, custom SM90/CPU GEMM backends, and the compiled C/C++/CUDA hot-loop rule in `AGENTS.md`. (`tests/check_package.py`, `tests/test_repo_contracts.py`, `bench/regression.py`)
- Comparisons with other packages measured again with the current code, with the peak memory of both sides (XDiag, SciPy, TeNPy, block2 singlet and triplet on 8 and 64 cores, ITensorMPS.jl CUDA, the GPU FTLM code of arXiv:2607.17429): README, `docs/BENCHMARKS.md`, report [benchmarks/results/2026-12-07_outside-codes-rerun](benchmarks/results/2026-12-07_outside-codes-rerun/README.md). `bench/compare/summer/ed_compare.py` runs one route per process with `ROUTE=`; `bench/dmrg/gpu/bench60.py` takes `sharedslab` (the current default engine); `explore/dmrg/su2_split3.py` is `su2_split.py` for the current layout.
- `LayoutEngine(pair_unroll=True)`, the default: on a GPU the pair kernel is compiled once per bond count with the bond loop unrolled, and classes with an even number of columns run two adjacent columns per thread (one bond loop; on real blocks one 2-wide load per neighbour row).  Products bit-identical to the earlier kernel (`pair_unroll=False`); whole products on the triangular lattice 1.48x (36 sites, real FP64), 1.30x (39 sites, real), 1.09x (complex FP64), 1.45-1.58x (FP32); kagome complex 1.01x.  Probes of shared flip lists, branchless and locality-bound variants in `bench/glayout_pairsh_ab.py` and `bench/glayout_pair_profile.py` (`benchmarks/results/2026-12-07_pair-kernel/README.md`; `tests/test_glayout.py gpu`).
- `bench/thermo_run.py`: `--engine sub|layout|auto` runs the full-sector FTLM blocks on `edc_glayout.LayoutEngine` (auto: above `--layout-min` 2e6 estimated states where the cluster has a sublattice layout), one chain at a time; `--seed` gives independent start vectors; `--deadline-seconds` skips a block that would end after the job's wall limit at the measured rate.  `--real-form` holds complex blocks of the layout engine in their real form (half the stored numbers; the record's `dim` counts the block's levels).  Same blocks, lowest levels to 1.3e-13 and the same thermodynamics within the run-to-run FTLM spread (27 sites, four runs); 4.0x per vector on a 39-site block against the on-the-fly SubEngine path, slower than a warm stored SubEngine on blocks it can store (`benchmarks/results/2026-12-07_ftlm-layout/README.md`; `tests/test_thermo_engine.py`).
- `src/edc_nlce.py`: site-based numerical linked-cluster expansion for spin-1/2 XXZ models on the triangular lattice in a field along z (clusters up to the requested order under the twelve point-group operations, exact spectra per S^z sector, Wynn resummation); `tests/test_nlce.py`.
- Probes of the layout product on a GPU (`bench/glayout_batch_ab.py`, `bench/glayout_pair_ab.py`, `bench/probe_layout_block.py`, `bench/ftlm_engine_ab.py`): kernel split, batches of interleaved vectors, the pair kernel with a stored neighbour table; measured, not integrated.
- `DMRGGPU3g1slab(trlan=(12, 4))`: optional thick-restart Lanczos for the layer solves with the Krylov basis stored in FP32 (products, dot products and the Ritz vector FP64; `trlan_fp32=False` keeps the basis in FP64). Device pool peak 41-45 % lower on YC6-60 and YC8-56 at D = 2400 at equal or lower converged energy; off by default (`tests/test_dmrg_trlan.py`). Report: [benchmarks/results/2026-12-06_dmrg-trlan-fp32](benchmarks/results/2026-12-06_dmrg-trlan-fp32/README.md).
- `refine_fp32_fp64.py`: option `cg32` (FP32 conjugate-gradient vectors, unit-norm right-hand side, FP64-accumulated dot products), and the correction steps end early when the residual stalls once the energy bound is below 1e-13 |theta| (record field `converged`).
- `explore/su2ed/tflops/refine_fp32_fp64.py`: ground state from FP32 products with FP64 correction steps (projected correction equation solved by conjugate gradients with FP32 products); three FP64 products give FP64 residuals of 1e-11 on 36d and 42b. `long_lanczos.py` runs FP64 Lanczos without a stop test. Report: [benchmarks/results/2026-12-05_su2ed-mixed-refine](benchmarks/results/2026-12-05_su2ed-mixed-refine/README.md).
- su2ed on several cards of one node: the pipelined product orders its copies, adds and folds by GPU events instead of host waits, copies go on one stream per peer card, the adds are coalesced and cut into pieces of 32768 entries, and a card's own partial sums are read in place. Part labels are assigned to cards and chunks by their exact FLOP count together with their output size (`SU2ED_BALANCE=flop`, default; `size` keeps the old assignment). 48 Gamma singlet on four H100: 28.7 -> 16.9 s per product; per-card work max/mean 1.27 -> 1.00 (48 M triplet on eight cards 1.36 -> 1.00). Report: [benchmarks/results/2026-12-05_su2ed-comm-balance](benchmarks/results/2026-12-05_su2ed-comm-balance/README.md).
- su2ed on H100: our own SM90 FP64 tensor-core kernels for both GEMM stages, with the K windows of stage 2 merged into one output tile, and per-shape tile selection timed once and cached (`explore/su2ed/su2ed_kernels.py`; switches `SU2ED_KMERGE_MMA`, `SU2ED_S1_MMA`, `SU2ED_CC_KMERGE`, `SU2ED_TILE_AUTOTUNE`, all on by default on compute capability 9.0, other GPUs keep the cuBLAS path). 42b singlet product on one H100 5.02 -> 2.69 s (6.8 -> 12.6 TF/s), 36d 1.8-2.2x; outputs equal to 1e-15. Multi-card su2ed (`su2ed_distsym`): vectorised plan construction (48 triplet plans in seconds per card instead of half an hour), one reusable workspace per card, pipelined exchange on by default (`SU2ED_OVERLAP=1`), opt-in FP32 products and storage with FP64 Lanczos reductions (`SU2ED_FP32=1`), opt-in low-memory mode (`SU2ED_MEM_MODE=low`, 1.3-1.8x slower). Report: [benchmarks/results/2026-12-05_su2ed-tflops](benchmarks/results/2026-12-05_su2ed-tflops/README.md).
- CPU performance improvements across exact diagonalization, DMRG, and SU(2) engines: Linux transparent hugepage hints for large scratch/operator tables (`edc.advise_hugepage`); fused Lanczos vector reductions and pre-allocated tridiagonal solves (`edc`, `edc_k`, `edc_hubbard_sym`, `edc_sub`, `su2ed_cpu`, `su2ed_symfast`); real-character `KEngine` storage and kernels (`edc_k`); L1d-tiled Kronecker/pair loops (`edc_hubbard`, `edc_glayout`); square-root/stabilizer/uniform-Jz fast paths, nnz-balanced row splitting, optional L3 column-blocking, and `float32` matvec support (`edc_hubbard_sym`, `edc_sub`); lock-free per-thread counters and persistent contraction scratch buffers (`edc_dmrg`); C/OpenMP `su2_heff` contraction engine (`explore/dmrg/su2_dmrg.py`); host-aware SIMD specialization (`AVX-512`/`AVX2`/`NEON`), aligned pre-packed reduced matrices, tail-ladder unrolling, first-write `beta=0` zero-skipping, division-free `relayout`/`sym_expand`, and `fp32` support (`explore/su2ed`).
- GPU Lanczos dot products through cuBLAS ddot: `cp.dot`, `cp.vdot` and `@` of two 1-D arrays allocate a temporary of the vector's size (CuPy 14), which raised the memory peak of every S_z-engine Lanczos run by one vector (`edc_gpu._ddot`, `tests/test_gpu_dot_memory.py`, `bench/lanczos_peak.py`).
- The compiled-library cache key includes the compiler command and the CPU (model and feature flags): a library built with `-march=native` on one CPU type was loaded on another node type sharing the cache and could stop on an illegal instruction (`edc.host_key`, `tests/test_compile_cache_key.py`).
- New layout: the modules are in `src/` (install with `pip install -e .`, or set `PYTHONPATH=src`), the tests and their data in `tests/`, the benchmark records in `bench/data/`, research drivers in `explore/`, documentation in `docs/`. Module names and imports are unchanged.
- New engines from the development tree: SU(2) × momentum exact diagonalization of the kagome Heisenberg model (`explore/su2ed`); uniform MPS, plane-wave excitations and probe spectra on the GPU (`edc_umps_gpu`, `edc_uexc_gpu`, `edc_uprobe` and helpers); the excitation product on two GPUs or nodes (`edc_uexc_dist`, `edc_link`); dynamical structure factor (`edc_dsf`); twisted boundaries (`edc_twist`); gap certificates (`gapcert/`).
- The GPU DMRG versions have descriptive names (`docs/VERSIONS.md`); the old module names remain as aliases.
- Every GPU DMRG engine builds its layer product from `product_cls`, so the excited-state penalty also reaches the grouped products of the newer engines.
- Excited states recognise the renamed GPU back ends (`dmrg-*` versions) as device engines again.
- `bench/regression.py` runs on machines without a GPU (only the listed multi-card checks are skipped).
- Layout real form: an operation that does not keep the model is no longer used to make a block real (checked bond by bond; `tests/test_glayout_realform_model.py`).
- Merged the automatic layout and execution selection (`edc_autolayout`, `edc_execution`, `edc_execution_cache`, CPU batched layout products, layout shards, DMRG contraction plans, streamed Krylov updates) with its reports in `benchmarks/results/`. The policies select double-precision layouts without real form.
- Multi-GPU: the bulk-transpose S_z product (`edc_mgpu`, 3.65–3.84× on 4 H100s), replicated input (`edc_sub` replicate=True), su2ed on several cards and the point group in reference form (`explore/su2ed`), sector-parallel scans; real-space parallel DMRG as an experimental module (`edc_dmrg_rsp`).
- Several GPUs for symmetric sectors (`edc_sub`, `devices=[...]`): the stored connectivity is split over the cards by rows and column blocks, the input pieces are passed round the cards (no full copy), and a card that cannot store all its rows stores part of them (square 40: 12.3× per product on 4 H100s against one card; `bench/mgpu_stored.py`).
- `edc_sub.SubEngine.product_operator`: any translation-invariant sum of products of S^z, S^+, S^- on distinct sites (three-spin probes, scalar chirality, ring terms) applied in a symmetric sector on the CPU or GPU, with `expand_product` for x and y components (`tests/test_product_operator.py`); three-spin probes `three:<irrep>` and `three:all` in `bench/probe_run.py`.
- `edc_mgpu`: two-stage dot products in Lanczos (a one-block full reduction took 1.6 s per call on 1.9e9 entries).
- Triangular XXZ thermodynamics with odd N (`bench/thermo_run.py`, `bench/thermo_post.py`, `tests/test_thermo_xxz.py`).
- `benchmarks/`: the measurement records and reports.
- README with measured comparisons against XDiag, SciPy, TeNPy, ITensor, block2 and a GPU FTLM code ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)); MIT license; citation file; CPU tests in continuous integration.

## Earlier unreleased changes

- Added `tests/check_package.py`: the declared module list against the files (both directions), and every declared module imported from a directory holding nothing else, or with `--installed` from the installed package. It reports the ten GPU modules as needing the `[gpu]` extra instead of failing on their `cupy` import.
- Added a [contributor guide](AGENTS.md) with entry points, reference implementations and focused checks.

## 2026-11-24

- Added grouped GPU DMRG products and the mirror-state subspace solvers. Grouped and excited-state solves use the engine instance's product. See `c1d7858` and [the two-level regression](tests/test_dmrg_grouped_states.py).

## 2026-11-23

- Added GPU layer DMRG, saved-state reload and additional states in one symmetry sector. See `d26c330`, `e44f762` and [the saved-state checks](tests/test_dmrg_states.py).
- Added the installable `edc` command and a tested kagome quick start (`c4f819e`).

## 2026-11-22

- Added the layout engine for symmetry blocks on kagome, triangular and square lattices (`18e054f`). See [the layout comparison](tests/test_glayout.py).
