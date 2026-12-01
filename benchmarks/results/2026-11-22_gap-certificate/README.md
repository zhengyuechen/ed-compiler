Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# results/2026-11-22_gap-certificate

Account: `notes/2026-11-22_gap-certificate.md`. Code: `gapcert/`.

| path | content |
|---|---|
| `N12/gap_upper_0.3828.npz` | certificate: Δt < 0.3828 on the 12-site torus (verified) |
| `N12/E0_upper.npz` | certificate: E0 ≤ −5.444860645 (verified) |
| `N12/E1_lower.npz` | certificate: E1 ≥ −5.062217199 (verified); with the previous one Δt ≥ 0.382643 |
| `N12/first_set/` | an earlier independent set: Δt < 0.3828, Δt < 0.3830, −5.444883685 ≤ E0 ≤ −5.444860680, E1 ≥ −5.062252905 (all verified) |
| `N12/pseudo_state_*.json` | explicit correlators that pass all conditions of a relaxation that is still wide |
| `N18/gap_upper_0.594.npz` | certificate: Δt < 0.594 on the 18-site torus (verified) |
| `N18/E0_upper.npz` | certificate: E0 ≤ −6.444942 on 18 sites (verified; far from the exact −8.048271) |
| `N18/*.json` | solver records of the 18-site points, the bisection, and a passing set of correlators at Δ = 0.50 |
| `levels/*.json` | one file per relaxation: sizes, energy range, gap bound, timings, peak memory |
| `logs/verify_N12_reproduction.log` | verifier output for the three certificates of `N12/` (cluster a test run) |
| `logs/reproduction_*.log`, `.err` | the build and certificate steps of that set, with timings |
| `logs/verify_N12.log` | verifier output for four certificates of `N12/first_set/` (see the note on its last lines in the account) |
| `logs/negative_control.log` | verifier on a certificate with a false claim |
| `logs/g18-*.out` | 18-site GPU bisection and the certificate + verification jobs |
| `sbatch/` | cluster job scripts |

Check a certificate:

```bash
python gapcert/verify.py results/2026-11-22_gap-certificate/N12/gap_upper_0.3828.npz results/2026-11-22_gap-certificate/N12/E0_upper.npz results/2026-11-22_gap-certificate/N12/E1_lower.npz
```
