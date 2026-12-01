Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/VALIDATION.md (copied 2026-11-30; the original is not maintained here)

# Final validation record

The following are checks that have already been run, not a list still to be run. All final acceptance commands returned 0.

| Check | Wall time, s | Log |
|---|---:|---|
| test_real.py | 6.480745323002338 | [validation_logs/followup_test_real.log](validation_logs/followup_test_real.log) |
| test_cli.py | 3.199893493001582 | [validation_logs/followup_test_cli.log](validation_logs/followup_test_cli.log) |
| test_quickstart.py | 0.8935224009983358 | [validation_logs/followup_test_quickstart.log](validation_logs/followup_test_quickstart.log) |
| check_package.py | 5.866334524995182 | [validation_logs/03_check_package.log](validation_logs/03_check_package.log) |
| independent_reference.py | 16.626371615995595 | [validation_logs/04_independent_reference.log](validation_logs/04_independent_reference.log) |
| adversarial_checks.py | 0.8971131860016612 | [validation_logs/05_adversarial_checks.log](validation_logs/05_adversarial_checks.log) |
| antiunitary_algebra_checks.py | 0.13097168000240345 | [validation_logs/06_antiunitary_algebra_checks.log](validation_logs/06_antiunitary_algebra_checks.log) |
| physics_demo.py --validate | 25.91701072199794 | [validation_logs/07_physics_demo.log](validation_logs/07_physics_demo.log) |

## Coverage

- test_real: 5 entry-point/solver tests; real Lanczos/replay, CLI measurement, a complete small-sector scan (total dimension 924), a reduced-basis family scan, and invalid dispatch.
- Existing CLI: square J1-J2, kagome12, triangular Hubbard12 complete scans, kagome structure factor.
- quick start: independent dense reference, all 924 states, 35 module installation checks.
- package: 35 declarations/files consistent; 25 CPU modules importable, 10 GPU-only markers require the GPU extra, 0 errors. Skipped GPU modules were not interpreted as GPU tests passing.
- independent_reference: 9 positive cases, 5 negative cases, independent raw-spin Hamiltonian/group projector; full spectrum, Hv, Hermiticity, degenerate projection, chiral transitions and static observables.
- adversarial_checks: 24 items; including odd roots × spin flip, different inversion centres, interleaved binding order, an invalid retune not changing H, general complex states, real baseline bytes, empty sectors, a genuine order-299 root, and a forced uint64 ABI.
- antiunitary_algebra_checks: 4 independent chain examples and 1 inversion-breaking counterexample. Its all_passed means the expected failure mechanism is correctly reproduced, not that the counterexample Hamiltonian can legitimately be made real.
- physics_demo --validate: two-momentum comparison of the final prototype against the archived raw-spin reference; 600/1200 steps, eta=0.08, true resolvent residual bounds at 6 points. --prepare was run earlier; the full reproduction commands are in REPRODUCE.md.

## Entry-point test that failed once, and its fix

initial_validation.json and validation_logs/00_test_real.log keep the first failure. With the CLI using only energy-stable stopping, the reconstruction residual was 3.0430496339944237e−06, failing the then 1e−6 vector check. The threshold was not lowered to make it pass: the ordinary sub/layout CLI now forwards an explicit rtol, the example uses 1e−10, and the final test requires the true residual of both the old and new representations to be below 1e−8. The original solver already supported rtol; the mathematical kernels and performance benchmarks were unchanged; the benchmarks passed the same rtol directly from the start.

After the fix, test_real, test_cli and test_quickstart were rerun and all passed. The edc_real/edc_sub content used by the other independent tests did not change. final_validation.json explicitly links the acceptance record to initial_run; the old failure was not deleted.

The ResourceWarning shown under unittest on the first cold compile comes from an existing file-writing habit of the main-line edc.compile_source; it did not affect return codes or numbers, and no unrelated code refactoring was done for this round.

## Performance and source consistency

48 new processes, 120 matched solves, pinned to CPU 0 and single-threaded. All four strategies used the same physical starting state, the same precision and stopping conditions, and the iteration counts for the three starting states of each case were identical. All true relative residuals were below 1e−10. The reconstructed-energy ranges of the three examples were 3.375077994860476e−14, 2.1316282072803006e−14 and 5.3290705182007514e−14. Detailed records are in BENCHMARKS.md.

Source file hashes were identical across all timing processes and match the final implementation commit. Later CLI revisions are not in the benchmark worker call chain. Additional check: the patch was actually applied on an independent main baseline worktree, and the 8 modified files are identical one by one to the current implementation; see patch_validation.json.

## Scope not run

CUDA/H100, multi-GPU, MPI, real stored connectivity, a fermionic implementation and cross-sector production sources were not run/not implemented. The current checks do not prove spectral completeness of a full finite source, do not prove phase identification of the infinite system, and do not call double-precision residual estimates interval-arithmetic certificates.
