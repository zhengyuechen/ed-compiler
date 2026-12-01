Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/HANDOFF.md (copied 2026-11-30; the original is not maintained here)

# Where to resume: antiunitary sparse real ED

## Current status

This round completed and delivered early a CPU FP64 prototype together with a closed independent-validation loop; it was not forcibly stopped at the end of the six-hour limit. The research started at 2026-11-29 01:59:26 America/New_York (06:59:26 UTC); research and validation ended at 2026-11-29 02:36:48 America/New_York, after 2242 seconds; the upload/archive was completed afterwards. The full timing identity is also written in MANIFEST.json. No cluster, external research service or GPU was started.

The baseline main is dfb0d385a0c43285d2b82273e05339fa4558dbed; the earlier research 55bd1a6c86a950c4a21c807cb8f16932bb4c12ca was reviewed independently. Both actual remote heads matched the given versions when first read. The implementation commit is 76b16fe8a13f7246544aceb89e64ea78c8d74cb3, local branch research/antiunitary-real-ed, not pushed or merged into main.

## Conclusions already established

1. For SpinHalfModel within the conditions of this report, A=P C induces a phased involution on the original character sector. The implementation provides real coordinates of the same dimension and a one-row-per-two-cycle Hv, without needing a full complex buffer.
2. The mathematics is known, and the repository's DMRG layer already has a similar idea; this round's position is a sparse implementation and composition for the global orbit compiler, and must not be rewritten as a first-of-its-kind theory.
3. Small-system full spectra, Hv, Hermiticity, degenerate subspaces, static observables, purely imaginary chirality and finite-q S+ weights have all been independently validated. Full numbers, tolerances and failure records are kept.
4. 3 CPU cases, 4 strategies, 48 new processes and 120 solves were completed. The new on-demand path saves named arrays relative to the old on-demand path and its warm workflow is faster; stored/layout are faster on these tasks that fit in memory; cold start is slower on the small examples.
5. The distinction between the weak low line and the strong high line in the 18-site response is a genuine numerical discrimination, not a new-phase conclusion. Both lowest lines are nonzero, so a strict dark threshold cannot be claimed.

## First unimplemented step

The preferred route depends on the goal of the next round; neither route is currently complete.

### If the goal is a practical gain on H100

First implement the CUDA scalar accessor and paired output of edc_real.source_extension:

- Use the existing edc_sub CUDA bit tables, rank, representative search and phases; do not build a separate reference implementation to serve as production.
- Compute the original row within one anchor, then write one/two float64 outputs. d threads that simply skip the upper half of each pair is the minimal correct version; whether the anchor list needs compacting must be measured, not assumed to be effective.
- First make sure partner and phase reside on the correct device, and reuse the map for the same model/sector; account accurately for build, upload and occupancy. Multi-GPU needs an independent ownership/remote-gather design; do not simply split the old row ownership evenly and then claim reduced communication.
- Reuse the current four-strategy physical-starting-state conversion and true-residual checks; the GPU competitor must be the fastest currently applicable GPU engine, not only the CPU or a slow path.
- Record construction peak, steady-state vectors/tables, replay, operator and real device free bytes. The paper capacity formula in B−T is not a validated fit.

First acceptance gate: on the same small system, the GPU and the independent raw-spin reference agree in random Hv, Hermiticity, full spectrum, fixed points/short orbits, flip−1, complex little group and purely imaginary operator conversion. No large-GPU performance conclusions before this gate.

### If the goal is observable responses of larger systems

First replace physics_demo.fourier_raise with a direct rectangular orbit map:

\[
B_{\beta}^{\dagger}\,O^+(q)\,B_{\alpha}.
\]

Strictly keep:

- The current character convention is exp(−ik·a), O+ uses exp(+iq·r), target k=k0+q.
- nup changes by one; spin-flip is not a label that can be blindly reused between a fixed-magnetisation source and target.
- Different orbit/stabilizer normalisations on the two sides, canonicalizer phase, and the reordering of source and target bases.
- The star/irrep decomposition of q under a complex little group; not every source can stay in its original block.
- The overall phase of A-even/odd sources, and the cross terms of mixed sources.

Use physics_reference.npz and the full-spin source as the small-system oracle. First compare the source vectors, norms, zeroth/first spectral moments and the total weight of energy clusters, then remove the full-space construction. The full-space source footprint of the current demo is still an obstacle for large systems and must not be hidden outside the preprocessing.

## Scope explicitly not implemented or not proven

- CUDA/H100, multi-GPU/MPI, GPU latency/bandwidth/memory fits.
- real stored connectivity, batch/fused-block Krylov, layout real-coordinate expansion/folding.
- A production implementation of Hubbard/fermionic signs; the report gives the required sign formulas but did not validate that extension.
- Complex coupled models where P and C are each broken but PC is preserved.
- A²=−1, Kramers/quaternionic structure, or nonsymmorphic sector-dependent squares.
- Arbitrary three-body operators, general chirality, or a cross-sector response API.
- Interval-arithmetic certificates over the full frequency axis, full-spectrum completeness certificates for finite sources, any phase-identification conclusion for the infinite system.
- Safety of multiple Python threads binding the same generated library simultaneously.

## Failure records ruled out or to be kept

- Seven-site three-spin inversion-breaking counterexample: a correct orbit involution is still not sufficient for legitimate single-row fusion.
- Complex kagome X1 is incompatible with R3; it passes only with a suitable mirror.
- The NumPy complex128 silent float-conversion hole has been fixed.
- The wrong complex memory baseline for sectors that were already real has been fixed.
- CLI energy stability is not enough to guarantee vector accuracy: the existing rtol control has been exposed, and the final entry-point tests pass.
- Last-bit floating-point invariance failures of certain trigonometric operators are still conservatively rejected; no implicit symmetrisation was introduced.
- The 180-step response failed; at 600 steps the two implementations nearly agree for the second q but still did not meet the residual bound, so 1200 steps were used in the end.
- A single-Hv speedup cannot offset all cold-compile/graph-construction costs; the stored/layout competitors are faster on the current tasks.

## Work that need not be repeated when resuming

There is no need to re-audit all features of the two fixed versions, re-propose SU(2)/replay/automatic layout/caching, or repeat this round's small CPU performance samples to manufacture better numbers. First read REPORT, SOURCES, VALIDATION, BENCHMARKS and the target resume section, then run only validations that rule out the next concrete risk.

Reproduction commands and patch application are in REPRODUCE.md. If the code changes, first check the hashes in MANIFEST, rerun the affected independent checks; do not mix old measurements with a new source identity.
