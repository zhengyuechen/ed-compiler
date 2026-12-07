# Several GPUs: five schemes measured (2026-11-30)

Background: the author asked on 11-29 why several cards are slow, whether it can be fixed, and to try every idea except number 5.
Idea 5 (other hardware such as GH200) is not part of this round. The other five were measured on the cluster H100 nodes, four cards per node, every pair linked by NV6 NVLink.

## 1. Summary

| Scheme | How | 2 cards | 4 cards | Use |
|---|---|---|---|---|
| 1 sector-parallel | each card solves different (momentum, spin) sectors; no communication | 2.05× (kagome 30 full scan) | not measured, expected close to 4× | first choice for full scans, FTLM, reference sets |
| 2 replicated input | every card holds the whole input and reads it locally; outputs split by card | 1.59× (square 40; old multi-card mode 1.28×) | — | one large sector whose input fits on one card |
| 3 two bulk transposes | vector split by sites; two bulk all-to-all exchanges per product | 1.84–1.91× | **3.65–3.84×** | one large S_z sector; memory per card drops to 1/p |
| 4 su2ed multi-card | input blocks dealt to cards (one host thread each); partial products summed on card 0 | 1.82× (36d S=0), 1.50× (S=1) | 2.91× (S=0), 3.21× (S=1) | one large su2ed sector; the plan set-up (up to 13 min at S=1) is not parallel yet |
| 6 DMRG real-space parallel | Stoudenmire–White: each card owns a block of layers; data crosses only at the cut | YC8 D=3000: 1.50× to 1e-3, 1.29× to 3e-4; no gain or not reached at 1e-4; final energy 1–2.5e-4 higher | 1.2× at small D; large D not measured (short queue allows 2 cards per job) | not worth integrating in this form |

**Why: bandwidth between cards (measured, a test run)**
- HBM copy 3040 GB/s vs NVLink 133 GB/s in one direction: a factor of 23.
- Random 8-byte reads: 26.6 G/s on the own card vs 2.94 G/s from the other card: a factor of 9.
- The old multi-card mode read the other cards at random inside the product, which is why it was slow.

**Two ways out**
- No communication: scheme 1.
- Communication only as large bulk copies: scheme 3. One transpose takes 0.07 s, 10–20 % of the product. In split mode the copies overlap with half of the work.

## 2. Scheme 3: two bulk transposes (branch mgpu-transpose, edc_mgpu.py; a test run)

The table gives one product on an S_z sector (no lattice symmetry), in seconds, for the fastest of the three schedules (split).

| System | Sector dimension | Precision | 1 card | 2 cards | 4 cards | 4-card speed-up | Memory per card (GiB, 1→4 cards) |
|---|---|---|---|---|---|---|---|
| kagome 36d, nup 18 | 9.08e9 | FP32 | 1.212 | 0.633 | 0.316 | 3.84× | 67.6 → 33.8 |
| kagome 36d, nup 14 | 3.80e9 | FP64 | 0.538 | 0.289 | 0.144 | 3.73× | 56.6 → 28.2 |
| kagome 36d, nup 12 | 1.25e9 | FP64 | 0.171 | 0.093 | 0.047 | 3.65× | 18.7 → 9.4 |
| square 6×6, nup 18 | 9.08e9 | FP32 | 0.983 | 0.522 | 0.260 | 3.78× | 67.6 → 33.8 |

- **Baseline.** The old one-card streaming kernel stream3g takes 1.185 s for kagome 36d nup 18 FP32 on the same node. The new code on 4 cards is 3.75 times faster.
- **Correctness.** kagome 36d nup 12 FP64 agrees with stream3g coefficient by coefficient on 1 and 4 cards (largest relative difference 4.9e-16). The small clusters agree with a sparse matrix on 1 and 2 cards, with peer copies and NCCL, in FP32 and FP64.
- **Exchange.** Peer copies are slightly faster than NCCL (0.316 s vs 0.334 s on 4 cards).
- **Bug fixed.** The overlap and split schedules ran out of memory for 2-card FP32 nup 18. After each product the input vector was still referenced, so every card held one vector too many. Fixed in ea450e9.
- **4-card Lanczos.** FP64 Lanczos for kagome 36d nup 18, the whole S_z = 0 sector without lattice symmetry. One vector is 9.08e9 numbers, 73 GB, more than one card holds. On 4 cards (job 4794819) it gave E = −15.78155511877 in 350 steps: 175 s in all, of which 137.5 s are products (0.39 s each). The run used the two-stage dot-product reduction of main 584da64; the earlier one-block reduction took 1.6 s per inner product at this size and dominated the Lanczos step. The exact value is −15.781555118991; the 2.2e-10 difference is the Lanczos stopping tolerance. A single sector of this size now runs on one 4-card node.

## 3. Scheme 1: sector-parallel (scan_parallel.py; a test run)

- The 12 sectors of kagome 30 (S = 0 and 1, all momenta) were dealt to 2 cards.
  - Wall time 350 s; sum of busy times on the two cards 690 s; load balance 0.99.
  - The one-card scan takes 716 s, so the speed-up is 2.05×.
- The levels agree with the one-card run (gap 0.152855536).
- It needs no communication and extends directly to 4 cards and to several nodes. The kagome reference set and the triangular FTLM are split by sectors or blocks and run this way.

## 4. Scheme 2: replicated input (edc_sub.py `replicate=True`; a test run)

| System | Dimension | 1 card (default) | 1 card (on the fly) | 2 cards, remote reads | 2 cards, replicated input |
|---|---|---|---|---|---|
| square 40 | 4.31e8 | 1.962 s | 1.965 s | 1.531 s | **1.232 s** |
| kagome 36d (symmetric sector) | 3.15e7 | 0.0106 s (stored matrix) | 0.138 s | 0.074 s | 0.073 s |
| triangular 36 (symmetric sector) | 1.05e7 | 0.0051 s (stored matrix) | 0.151 s | 0.100 s | 0.100 s |

- **Correctness.** Energies agree to 1e-12. On honeycomb 24, all 64 (sector, card set) pairs agree with one card to 2.3e-13.
- **Large sectors.** Replicating the input removes the remote random reads and raises the 2-card speed-up from 1.28× to 1.59×.
- **Small sectors.** The one-card engine with a stored matrix is 7–20 times faster than any multi-card mode, so several cards do not help.

## 5. Scheme 4: su2ed on several cards (branch su2ed-mgpu, su2ed_multi.py)

- **Unthreaded version (36d, S=0).** One product takes 0.288 s on 1 card and 0.309 s on 2 cards, i.e. it is slower. Two reasons:
  - The grouped GEMMs of all cards were issued from one host thread. The calls block, so the cards worked in turn.
  - At 36d S=0 a product takes only 0.29 s, so fixed overhead is a large share.
- **Threaded version.** One host thread per card (3c7b63e). Measured on general-short:

| Sector | dim | 1 card | 2 cards | 4 cards | Set-up (2 / 4 cards) | Job |
|---|---|---|---|---|---|---|
| 36d S=0, Γ | 39,815,544 | 0.2885 s | 0.1589 s (1.82×) | 0.0990 s (2.91×) | 122 s / 163 s | 4794182 |
| 36d S=1, Γ | 107,457,768 | 1.227 s | 0.8173 s (1.50×) | 0.3818 s (3.21×) | 687 s / 785 s | 4794183, 4794184 |

  - **Correctness.** Products agree with the one-card product to 3.8e-16. The S=0 Lanczos gives E = −15.781555118988 on 1, 2 and 4 cards (268 steps: 78.6 s, 43.6 s, 27.7 s).
  - **Load balance.** 1.000 on both card counts.
  - **Remaining cost.** The plan is built card after card in one process, so set-up grows with the card count. Building the per-card plans in parallel is the next step.

## 6. Scheme 6: DMRG on several cards (branch mgpu-dmrg, 15 commits up to 3460101, not merged; full report in [2026-11-30_mgpu-dmrg](../2026-11-30_mgpu-dmrg/README.md))

- **Method.** Stoudenmire–White real-space parallel DMRG (PRB 87, 155137 (2013)). Each card sweeps its own block of layers; only one layer tensor and two environments are exchanged at each cut.
- **Rejected alternative.** Splitting the Hamiltonian terms over cards: the subagent's cost model gave at most 1.30× on 2 cards and 1.54× on 4.
- **Test case.** kagome YC8, $S_z=0$, K=0, 13 sweeps, H100. The comparison is time to reach a given energy error.

| Case | 1-card total | 2-card total | to 1e-3 | to 3e-4 | to 1e-4 |
|---|---|---|---|---|---|
| 10 rings, D=3000, plain merge | 378 s | 206 s | 1.50× | 1.29× | not reached |
| 10 rings, D=3000, cutsweep + lrsolve=0 | 378 s | 235 s | 1.45× | 1.51× | 0.92× |
| 16 rings, D=3200, cutsweep | 778 s | 443 s | 1.44× | 1.21× | not reached |

- **Accuracy.** The final 2-card energies are 1.0–2.5e-4 J above the one-card energy. At D=400 with cutsweep the two agree.
- **Speed.**
  - The last closing sweeps are 1.6–2.0× faster per sweep.
  - Communication takes only 0.03–0.06 % of the wall time (CUDA IPC), but the left card waits 14–32 % of the time.
- **Memory.** Memory per card does not drop.
- **4 cards at small D** (variant a test run): on 10 rings, 1.20× to 3e-3, and 1e-3 is never reached.
- **Verdict.** Not worth integrating in this form. Untested changes:
  - a two-layer update at the cut;
  - moving the cut between sweeps;
  - finishing with one-card sweeps;
  - distributing the Krylov vectors over the cards to save memory.

## 7. Consequences for how we run

- **Sector-parallel (scheme 1).** Full spectra, FTLM and reference sets are split by sectors or blocks, one independent job per card, which fits the 30-minute general-short queue. The triangular XXZ runs and the kagome reference set already run this way.
- **Bulk transposes (scheme 3).** For a single sector too large for one card. The full kagome 36 S_z=0 FP64 vector (73 GB) can be iterated on one 4-card node. The 48-site S_z sector (8.4e10) is still too large and needs su2ed with the point group.
- **Not yet merged.** Schemes 2 and 3 are still on branches, not in main. The regression (bench/regression.py) runs before any merge.
