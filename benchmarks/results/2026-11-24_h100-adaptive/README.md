Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# Shorter expansion ladders and premature stops on one H100: YC8 56 spins, D = 2400 (2026-11-24)

Job 4680890 (<node>, one H100 80 GB, 7 cores, OpenBLAS 1 thread), 54 min 48 s. Engine: frozen v3r-state
(`edc/dmrg_gpu/v3r-state`, ce9c9b9 = v3 arithmetic plus a record of every layer solve, save/load of states).
Driver `ed-compiler/explore/adaptive/adaptive_h100.py`, table `compare_adaptive.py`, job file `adaptive-yc8.sbatch`. Problem: kagome YC8, 5 rings, 56 spins, ring ends, Heisenberg, K = momentum around the cylinder; the gap
pair S_z = 0 K = 0 and S_z = 1 K = 1; random start seed 0 and pattern B (rows of bonds 30 % weaker on even rings for the
warm-up). `prod_4680329/`: the production runs of the physics session (same engine, same rules) reused for the lowest
known energies and for the two sectors not rerun.

Schedule of a run: warm-up (random: D/4 and D/2 with expansion 1e-2; pattern B: four sweeps at 600 on the patterned
Hamiltonian), the expansion ladder at D (tolerance 3e-5), two closing sweeps (tolerance 1e-6), then kg_run2's rule
close=10 (further closing sweeps until the last has no solve above tolerance at the 40-vector cap and |ΔE| < 1e-7).
"time to stop" runs from the construction of the engine to the end of the last closing sweep (as kg_run2); state files
and profiles are not in it. The saved stop state was then read back twice: the re-expansion check (one sweep with
expansion 1e-4, then the same closing) and the continuation (the full standard ladder, then the same closing).

## Table (`table.md`)
| sector | start | ladder | sweeps at D (rule) | time to stop | energy at stop | above lowest known | re-expansion check: dE, time | continuation: dE, layer S_z, rows, time |
|---|---|---|---|---|---|---|---|---|
| S_z=0 K=0 | B | standard | 16 (7) | 191 s | -24.934802431 | 2.7e-06 | -2.4e-06, 19 s | -2.4e-06, 9.5e-07, 9.5e-04, 60 s |
| S_z=0 K=0 | B | 1e-02, 1e-03, 1e-04 | 15 (10) | 218 s | -24.934798622 | 6.5e-06 | -5.2e-06, 22 s | -6.3e-06, 8.8e-07, 9.9e-04, 56 s |
| S_z=0 K=0 | B | 1e-03, 1e-04 | 14 (10) | 206 s | -24.934786761 | 1.8e-05 | -1.3e-05, 35 s | -1.8e-05, 2.7e-06, 2.1e-03, 60 s |
| S_z=0 K=0 | random | standard | 15 (6) | 149 s | -24.934785123 | 2.0e-05 | -2.7e-06, 18 s | -2.0e-05, 8.1e-07, 1.2e-03, 55 s |
| S_z=0 K=0 | random | 1e-02, 1e-03, 1e-04 | 15 (10) | 169 s | -24.934740154 | 6.5e-05 | -1.1e-05, 27 s | -6.5e-05, 1.2e-06, 2.3e-03, 62 s |
| S_z=0 K=0 | random | 1e-03, 1e-04 | 14 (10) | 163 s | -24.934663649 | 1.4e-04 | -6.7e-05, 53 s | -1.4e-04, 1.2e-06, 5.6e-03, 59 s |
| S_z=1 K=1 | B | standard | 15 (6) | 126 s | -24.803935174 | 1.2e-06 | -7.1e-07, 13 s | -7.4e-07, 8.1e-05, 3.8e-04, 68 s |
| S_z=1 K=1 | B | 1e-02, 1e-03, 1e-04 | 14 (9) | 136 s | -24.803926512 | 9.9e-06 | -6.9e-06, 29 s | -9.3e-06, 1.4e-04, 5.3e-04, 68 s |
| S_z=1 K=1 | B | 1e-03, 1e-04 | 14 (10) | 136 s | -24.803911925 | 2.4e-05 | -1.5e-05, 34 s | -2.4e-05, 2.2e-04, 6.9e-04, 66 s |
| S_z=1 K=1 | random | standard | 16 (7) | 119 s | -24.803912157 | 2.4e-05 | -1.2e-06, 16 s | -2.4e-05, 2.5e-04, 6.8e-04, 61 s |
| S_z=1 K=1 | random | 1e-02, 1e-03, 1e-04 | 15 (10) | 131 s | -24.803821539 | 1.1e-04 | -2.2e-05, 34 s | -1.1e-04, 9.0e-04, 1.8e-03, 62 s |
| S_z=1 K=1 | random | 1e-03, 1e-04 | 14 (10) | 126 s | -24.803703023 | 2.3e-04 | -9.4e-05, 52 s | -2.3e-04, 1.8e-03, 4.0e-03, 65 s |

Lowest known (all runs here and in 4680329): S_z = 0 K = 0 −24.934805155, S_z = 1 K = 1 −24.803936416 (both from the
continuation of the standard random-start run).

## Findings
1. Baseline reproduced: the four standard runs give the energies of a test run to all printed digits (the engine is
   deterministic for a given seed) and the times within 1 % (148.6 / 149.3 s, 118.6 / 117 s, 190.8 / 192 s,
   126.0 / 125 s).
2. The shorter ladders save no time: to the stop of the rule they take 6–14 % LONGER (+8 to +27 s), because the
   closing rule then runs all 10 sweeps without converging, and they stop 4e-6 to 2.1e-4 HIGHER than the standard
   ladder from the same start. The outside package's ladder (1e-3, 1e-4) is the worst: 1.4e-4 / 2.3e-4 above the
   lowest known from the random start.
3. The production rule itself stops early. From the random start the standard stop is 2.0e-5 (singlet) and 2.4e-5
   (triplet) above the lowest known; the continuation (one more full ladder, 55–61 s) removes it, and then the random
   and pattern-B states agree to 3.3e-7 (singlet) and 5.0e-7 (triplet). So the earlier difference between the random
   and the patterned starts (1.7e-5, 2.3e-5 in 4680329) is under-convergence of the random-start run, not a different
   state; corrected in the report.
4. The re-expansion check finds only a small part of that: −2.7e-6 and −1.2e-6 on the random-start standard states
   (13–14 % and 5 % of what the continuation finds). On the pattern-B states it finds nearly all (−2.4e-6 of −2.4e-6;
   −7.1e-7 of −7.4e-7), because little is missing there. It is no certificate.
5. The gap: K = 1 triplet minus K = 0 singlet 0.1308730 (random, at the stop), 0.1308673 (B, at the stop),
   0.1308687 / 0.1308689 after the continuation. The stop of the rule moves the gap by up to 4.3e-6.
6. Time split of the standard random singlet: ladder 67.5 s, two closing sweeps 28.9 s, six rule sweeps 43.1 s (the
   closing part, 72 s, gains 5.5e-6); the continuation's full ladder from the stopped state takes 23.7 s (its first
   sweep, expansion 1e-2, raises the energy by 1.1e-4, the rest brings it below the stop), its closing 31.7 s; in all
   55 s for 2.0e-5. Sweeps from a good state are cheaper: fewer Krylov vectors per solve. A second ladder is the
   cheaper way to the converged energy — tested in a test run (ladder twice, then the same closing).

The profiles (layer S_z, energy of every row of bonds) of every end state are in the JSON files; the row energies of
the singlet still change by up to 1.2e-3 in the continuation of the random-start standard run (9.5e-4 from B), the layer
magnetisation of the triplet by up to 2.5e-4. States (17 GB) stay on the cluster scratch `edc/kagome_gap/adaptive/states/4680890/`.

## Second step: the standard ladder twice, then the same closing (a test run, <node>, 26 min)
File `adaptive-yc8-twice.sbatch`, rows "standard twice" in `table.md`. No re-expansion check (a test run showed it is no
certificate); continuation = the full ladder once more.
| gap pair | current rule: time, above lowest known | current rule + one more ladder | ladder twice + closing: time, above lowest known | continuation of it: dE |
|---|---|---|---|---|
| singlet, random | 149 s, 2.0e-5 | 204 s | 158 s, 1.3e-7 | −3.9e-8 |
| triplet, random | 119 s, 2.4e-5 | 179 s | 131 s, 2.9e-7 | +7.5e-7 |
| singlet, B | 191 s, 2.7e-6 | 251 s | 164 s, 6.5e-8 | +3.5e-7 |
| triplet, B | 126 s, 1.2e-6 | 194 s | 144 s, 6.2e-7 | +2.5e-7 |
("current rule + one more ladder" = stop time of 4680890 plus the time of its continuation, without the read-back.)
- Converged to 1e-6 from both starts; the gap 0.1308689 (random) and 0.1308693 (B), 3.9e-7 apart (5.7e-6 under the
  current rule). To that accuracy it saves 22–35 % against the current rule plus one more ladder; against the current
  rule's own stop it costs +7 to +14 % in three cases and saves 14 % in one (singlet from B).
- S_z = 1 K = 2 (random): 291 s, −24.782525748, 8.9e-5 below the current rule (283 s, a test run), but not converged:
  3 solves above tolerance after 10 rule sweeps, the continuation lowers it by 8.8e-6 and moves layer S_z by 4.8e-3 and
  a row of bonds by 2e-2. Neither schedule converges this sector at D = 2400.
- S_z = 0 K = 1 (random): out of device memory in a rule sweep (a 20.7 GB Krylov block with 66 GB held by the pool);
  the current rule ran this sector without error in 4680329. Rerun with the pool freed after every sweep: a test run.
- Rerun of S_z = 0 K = 1 with `free=1` (a test run, <node>, 7.6 min): no error; 340 s (the frees are inside the
  timed part), −24.897113368, 8.5e-5 below the current rule (282 s, a test run), but not converged (7 solves above
  tolerance after 10 rule sweeps; the continuation lowers it by 8.8e-6 and moves a row of bonds by 2.6e-2). The pool
  peaked at 77.7 GiB: this sector is at the limit of one H100 at D = 2400. Same picture as S_z = 1 K = 2.

## Third step: why S_z = 0 K = 1 and S_z = 1 K = 2 do not converge (a test run, <node>, 4 min)
`ed-compiler/explore/adaptive/krylov_diag.py`, job file `krylov-diag.sbatch`, files `kdiag_*_4681217.json`. From the saved
"ladder twice" end states: two closing sweeps as before, then four in which a layer solve that ends at the 40-vector
cap above tolerance restarts from its Ritz vector (up to 3 times, same memory); every solve records the spacing of its
two lowest Ritz values (an upper bound on the local level spacing, from a Lanczos started at the current tensor; only
solves of ≥ 10 steps). The converged gap pair as contrast.
| state | energy step per closing sweep (6 sweeps) | ratio of the last two | geometric remainder | capped solves per sweep | sweep time |
|---|---|---|---|---|---|
| S_z = 0 K = 1 | −9.0e-7 −6.7e-7 −5.6e-7 −3.9e-7 −2.6e-7 −2.4e-7 | 0.93 | ~3e-6 | 6, 4, 2, 0, 0, 0 | 14, 10, 24, 17, 3, 8 s |
| S_z = 1 K = 2 | −8.7e-7 −8.0e-7 −8.4e-7 −7.4e-7 −6.6e-7 −6.0e-7 | 0.92 | ~7e-6 | 3, 3, 0, 0, 0, 0 | 11, 10, 17, 14, 12, 13 s |
| S_z = 0 K = 0 (gap pair) | −6.6e-8 … −1.9e-8 | 0.82 | ~9e-8 | 0 | ~3 s |
| S_z = 1 K = 1 (gap pair) | −6.3e-8 … −2.4e-8 | 0.84 | ~1.3e-7 | 0 | ~3 s |
- The 40-vector cap is not the reason: with restarts every solve reaches its tolerance after one or two sweeps (a few
  restarts per sweep, sweep time +25 to +75 %), and the energy keeps falling at the same rate as before.
- What remains is slow convergence of the closing sweeps themselves: each sweep removes only 7–8 % of what is left
  (ratio 0.92–0.93), so the rule's |ΔE| < 1e-7 is reached only after many sweeps; a geometric estimate leaves 3e-6
  and 7e-6 after the six sweeps. In the gap pair the ratio is 0.82–0.84 and the steps are ten times smaller.
- Signs of a flat direction: in these two sectors one more ladder moved a row of bonds by 2e-2
  against 2e-4 to 1e-3 in the gap pair, for energy changes of ~1e-5. The Ritz spacings of the long solves are 4.5e-3 to
  4e-2 (S_z = 0 K = 1) and 7.7e-3 to 1.1e-2 (S_z = 1 K = 2) — only upper bounds, so they neither show nor exclude a
  near-degenerate pair. The direct test is the second state of these sectors (the engine line's penalty / subspace
  tools), not done here.
