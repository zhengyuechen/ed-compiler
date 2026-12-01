# Folding the pair operator into the compact vector: tests of the three-layout product on one H100 (2026-12-01)

Question: can the three-layout product (`edc_layout3.Layout3Fly`) get closer to the stored connectivity by computing only the
pair outputs that the fold back into the compact vector reads, and by not keeping the expanded vectors X and Y in memory?
Code: `explore/layout3_fused/fused.py` (class `Layout3Fused`), drivers `gate.py`, `gate2.py` in the same folder.

Sector: kagome 3 x 4 cells (A1 = (3, 0), A2 = (0, 4)), 36 sites, nearest-neighbour Heisenberg J = 1, S_z = 0, k = 0, trivial
irrep, spin flip even; 189,090,447 states; FP64, one vector.  One H100 80 GB HBM3.  Times: one full H x, synchronised,
median of 10.

## 1. Variants

- **Layout3Fly** (reference): per sublattice S, pack (gather x into the expanded vector X), pair (Y = H_pair X on every
  expanded entry), unpack (one entry of Y per compact row, added to y).
- **fused**: pairfold kernel; an entry that is not the smallest-rank member of its orbit under the stabiliser of its
  spectator word returns at once, the others compute the pair value, recompute their compact index and stabiliser size
  (as pack does) and add Y / sqrt(ssz) to y.  No Y, no unpack.
- **fused2**: pack also records the compact index and a 4-bit stabiliser code per entry (4 bytes); the fold reads it.
- **panel2**: fused2 a few spectator columns at a time, into small X and index buffers (no full-length X).
- **flycanon**: Layout3Fly with the pair kernel on the canonical entries only.

## 2. Results

| Variant | H x | Phases | Expanded buffers |
|---|---|---|---|
| sub engine, stored connectivity | **35.7 ms** | — | entries 35.8 GiB (device 40.9 GiB) |
| Layout3Fly | **60.3 ms** | pack 21.7, pair 26.0, unpack 12.4 ms | X + Y 4.0 GiB |
| flycanon | 64.9 ms | pair on canonical entries 30.7 ms | not valid: unpack reads other entries of the orbit |
| panel2, 16,777,216 entries per panel (63 panels) | 67.9 ms | — | 0.19 GiB |
| panel2, 4,194,304 / 1,048,576 entries | 68.7 / 70.0 ms | — | 0.05 / 0.01 GiB |
| fused2 | 76.0 ms | pack 28.5, fold 47.3 ms | X + index 3.0 GiB |
| fused | 83.8 ms | pack 21.6, fold 61.8 ms | X 2.0 GiB |
| sub engine, on the fly | 139.6 ms | — | none |

- Correctness: every valid variant agrees with Layout3Fly to 6.5e-19 (largest |H x| entry 2.7e-3) on 36 sites and to
  1.8e-15 on 3 x 2 cells.  Lanczos: Layout3Fly and fused give −15.814334002941639 and −15.814334002941633 (185 steps); the
  stored sub engine gives −15.814334002943525 (189 steps).
- Counts: 800,876,790 expanded entries with 9,885,499,056 off-diagonal pair contributions; 567,271,341 canonical entries
  (= 3 x dimension) with 7,001,763,306 contributions.  Computing only the canonical outputs removes 29 % of the pair work.
- The saving is smaller than the new costs: deciding canonicity per entry and recomputing (or reading) the compact index,
  and scattered read-modify-write into y instead of the scattered read of unpack.  Layout3Fly stays the fastest
  low-memory product; the stored connectivity remains 1.7 times faster where it fits.
- panel2 is 13 % slower than Layout3Fly but keeps 0.19 GiB of expanded buffers instead of 4.0 GiB.  The expanded vectors
  are about 2.8 compact vectors, so for sectors where memory decides (larger clusters, several Lanczos vectors) it is
  the option to keep.

## 3. Reproduce

    python explore/layout3_fused/gate.py 10 1048576,2097152,4194304     # sub engine, Layout3Fly, fused, counts, Lanczos
    python explore/layout3_fused/gate2.py 10 1048576,4194304,16777216   # flycanon, fused2, panel2
