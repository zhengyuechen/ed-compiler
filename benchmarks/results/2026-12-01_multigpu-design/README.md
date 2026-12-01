# Several GPUs: how others move the data, and a cost model for ours (2026-12-01)

The 11-30 round ([2026-11-30_multi-gpu](../2026-11-30_multi-gpu/README.md)) measured five multi-card schemes by
prototype. This note asks the questions that round skipped: how do distributed ED codes and distributed state-vector
simulators split the vector and move data, and what does a model built from our measured bandwidths say about each
regime? No new GPU runs; every number is either quoted from a source or derived from earlier measurements, and the
derivations are marked.

## 1. Measured parameters (one cluster node: 4 H100 80 GB, NV6 NVLink between every pair)

| Quantity | Value | Source |
|---|---|---|
| Card memory copy | 3040 GB/s | 11-30 test run |
| NVLink, one direction, one pair | 133 GB/s | 11-30 test run |
| Random 8-byte reads, own card / peer card | 26.6 / 2.94 G/s | 11-30 test run |
| Bulk transpose, 2 cards, kagome 36d nup 18 FP32 (9.1 GB per card sent) | 69.7 ms, i.e. 130 GB/s | job 4788208 |
| Bulk transpose, 4 cards, same case | 18.1 ms (model at link peak: 17 ms) | job 4793657 |
| Symmetric sector kagome 36d (3.15e7), one card: stored matrix / on the fly | 10.6 / 138 ms per product | 11-30 report §4 |
| Same sector, 2 cards, remote reads / replicated input (on the fly) | 74 / 73 ms | 11-30 report §4 |
| square 40 (4.31e8), one card (on the fly) / 2 cards replicated | 1.962 / 1.232 s | 11-30 report §4 |

## 2. What the literature does

Read in full: Wietek & Läuchli 2018; Westerhout & Chamberlain 2023; lattice-symmetries (JOSS 2021); cuQuantum SDK 2023
and the cuStateVec distributed index-bit-swap documentation. Method and result sections read: XDiag (2025/2026), HPhi
(2017), DanceQ (2025), Läuchli–Sudan–Moessner (2019), Häner & Steiger (2017), mpiQulacs (2022), Atlas (2024),
Brown et al. (2025), Schnack (2026), Carson & Gergelits (2021). Abstracts or parts only: the 2026 single-GPU FTLM papers
of Ghassemi Tabrizi & Kühne, gZCCL, BMQSim, SV-Sim.

| Pattern | Who | What moves per product | Symmetry sectors | Reported cost |
|---|---|---|---|---|
| Bit split + bulk transposes (or pairwise swaps) | XDiag MPI, HPhi, distributed state-vector simulators (Häner–Steiger, cuStateVec, mpiQulacs), our `edc_mgpu` | coefficients only, 1–2 vector volumes, large contiguous messages | **no**: symmetry operations scramble the owner bits; XDiag lists distributed symmetries as future work | cuStateVec 3.4–3.6× on 4 H100 (QAOA, QV); XDiag N=42 U(1), 5.4e11 states, 31.4 s per step on 18,432 processes |
| Hashed owner + one bulk Alltoallv of (target state, coefficient) pairs | Wietek–Läuchli 2018, SPINPACK | about 16 B per off-owner matrix element, i.e. several vector volumes | yes (sublattice-stable symmetries only) | kagome 48, 8.4e10 states: 258 s per product on 10,240 CPU cores, 48 % in communication; 39–77 % across Table I |
| Hashed owner + streamed push (sorted by destination, one-sided puts, overlapped) | Westerhout–Chamberlain 2023 (Chapel) | same volume as above | yes (chains: U(1), spin inversion, translation, reflection) | 7–8× faster than SPINPACK on 32 nodes; scales to 256 nodes |
| Do not distribute / reduce the group | single-GPU FTLM papers (2026); Läuchli et al. 2019 used part of D6 "for performance reasons" | — | — | — |

Findings that matter here:
- No published multi-GPU ED with lattice symmetries was found, and no multi-GPU Lanczos ED with a communication
  analysis. Schnack (2026) runs one rank per GPU with stored stripes and rotating vector blocks and reports that MPI
  transfers dominate across nodes, without scaling numbers.
- In the symmetric codes the representative is found on the sender, the index on the receiver, and the representative
  tables are replicated per node.
- Overlap pays: Westerhout's overlapped push beats the blocking Alltoallv by 7–8×. Messages must be large; 2 KB messages
  did not fill the network.
- Communication-avoiding and pipelined Krylov methods hide reductions, not the product's data movement.
- Lower precision of the exchanged data: FP32 halves the bytes and is harmless for FTLM averages (Ghassemi Tabrizi &
  Kühne: changes "several orders of magnitude below" the trace error), but attainable Lanczos accuracy follows the product
  precision, so it is not for gap or certificate-grade energies. Lossy compressors paid off only on 100 Gb/s links.

## 3. Cost model

Notation: D sector dimension, b bytes per coefficient (8 FP64, 4 FP32), p cards, B = 133 GB/s per link and direction,
r = off-diagonal elements per row, T1 = one-card product time.

### 3.1 Plain S_z sectors (bulk transposes): already at the ceiling inside a node

Each transpose moves (p−1)/p² · D · b per card over p−1 links in parallel: t_x = D b / (p² B).
- kagome 36d nup 18 FP32 (D b = 36.3 GB): 69 ms at p = 2, 17 ms at p = 4; measured 69.7 and 18.1 ms.
- With the split schedule the transposes overlap with half of the work. The 4-card ceiling is
  T1 / (T1/4 + t_add) = 1.206 / (0.301 + 0.011) ≈ 3.87×; measured 3.82×.
- Left inside a node: fold the final add (10.8 ms) into the back exchange; skip the exchange for diagonal terms on
  distributed bits (as the circuit simulators do). Both are percent-level.
- Across nodes the same transposes run on InfiniBand at a fraction of NVLink, which is where the circuit simulators
  report 64–78 % of time in MPI (Brown et al. 2025).

### 3.2 Symmetric sectors: the current multi-card slowdown is not communication

The multi-card path of `edc_sub` disables the stored matrix, so every multi-card run is compared on the fly against a
stored one-card product (13× faster on kagome 36d). On the fly, 2 cards are 1.9× faster than 1 card (138 → 73 ms).

Three regimes, by whether the input vector x fits on one card:

| Regime | Size (FP64, 80 GB cards) | Scheme | Communication per product |
|---|---|---|---|
| R1: x fits one card | D ≲ 3e9 | rows split over cards; x copied to every card (all-gather); each card runs the one-card kernel (stored rows if they fit, else on the fly) | D b (p−1)/p received per card: t = D b / (p B) |
| R2: x fits the node, not one card | D ≲ 1e10 (2e10 FP32) | rows split; each card fetches only the remote entries its rows reference, from a fixed per-card list built once (values only, no keys, no search) | fraction f = 1 − exp(−r/p) of the vector (random owners) |
| R3: x exceeds the node | kagome 48: 8.4e10; triangular 52: ~8e11 | as R2 across nodes, or push sorted by destination as in Westerhout | R2: f D b; push: about r D (b + 8) / p per card |

Derivations:
- R1 example, kagome 36d sector (D b = 0.25 GB): all-gather 0.95 ms at p = 2, 0.47 ms at p = 4, against 10.6 ms stored
  on one card. The model gives 1.7× and 3.4×, but a 10 ms product does not need several cards: run sectors in parallel
  (scheme 1). R1 pays when the stored rows fit on p cards but not on one; then the gain over one card on the fly is
  about p · (T_fly / T_stored), 13p for the kagome 36d ratio (the ratio differs between systems and must be measured).
- R2: with random owners each row references r entries; a card's D/p rows touch a fraction 1 − exp(−r/p) of all
  entries. For r ≫ p (one node: r of tens, p = 4) f ≈ 1, so a card needs almost the whole vector and R2 reduces to the
  all-gather of R1 split into pieces. The list pays only when p is comparable to r or larger (many nodes), or when the
  owner map has locality (sublattice prefixes) so that rows reference mostly local entries.
- Pull with lists against push: per card, pull moves f D b, push about r D (b+8)/p. With r = 48, b = 4: at p = 64,
  pull 0.53 · 4 D = 2.1 D bytes against push 36 D; at p = 256, 0.17 · 4 D = 0.7 D against 9 D. Pull with fixed lists
  moves an order of magnitude less than the published push schemes, at the cost of building and storing the lists.

### 3.3 A rough frontier estimate (assumptions, not measurements)

kagome 48, D = 8.4e10, FP32 vectors, 64 H100 (16 nodes), r ≈ 48 (assumed: about half of the 96 bonds flip):
- Rows per card 1.3e9; the stored rows (≈ 5 bytes per element) would be about 300 GB per card, so on the fly.
- On the fly at the kagome 36d rate (4.4 ns per row; the larger group and N could double it): 6–12 s per product.
- Pull with lists: f = 0.53, 0.53 · 8.4e10 · 4 B = 178 GB received per card. At 25 GB/s per GPU of inter-node
  bandwidth: 7 s; partly overlappable.
- Total about 10–20 s per product, against 258 s on 10,240 CPU cores (Wietek–Läuchli). This is an order-of-magnitude
  estimate that rests on r, the on-the-fly rate at 48 sites and the inter-node bandwidth, all to be measured.

## 4. Consequences for phase B

- B1 (R1, one node): allow the stored matrix with several cards (rows split, one stored part per card), copy x to all
  cards each product, overlap the copy with the local rows. Measure: stored size per sector, per-card time and balance,
  all-gather time. Also find why square 40 gives 1.59× instead of about 2× on 2 cards: the copy accounts for only 13 ms
  of the 0.73 s gap.
- B2 (R2): per-card lists of referenced remote entries, values-only exchange, overlap; test on one node by forcing
  x to be distributed on a sector that would fit, and compare with a push prototype.
- B3 (R3): the same across nodes; needs a multi-node machine (ACCESS).
- Plain S_z sectors: no further work inside a node beyond the two percent-level items in §3.1.
