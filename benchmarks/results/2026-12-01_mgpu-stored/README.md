# Several GPUs for symmetric sectors: stored rows per card, input passed round the cards (2026-12-01)

Phase B1 of the [multi-GPU design note](../2026-12-01_multigpu-design/README.md) (regime R1: the input vector fits on one
card). Code: `edc_sub.SubEngine` with `devices=[...]` (`build_stored_multi`, `_ring_product`), driver
`bench/mgpu_stored.py`. Hardware: one cluster node, 4 H100 80 GB, NVLink between every pair.

## 1. What changed

Before, a multi-card `SubEngine` could not use the stored connectivity: every card computed its rows on the fly and read
the other cards' parts of the input at random over NVLink. On one card the stored product is about 13 times faster than
on the fly (kagome 36d sector), so every multi-card run was slower than one card with stored rows.

Now:
- **Rows split over the cards, and each card's rows split by column owner.** Card d stores the entries of its own rows,
  in P column blocks (block q holds the columns owned by card q, relative to card q's first row). Same entry formats as
  one card (5–8 bytes per entry).
- **Input passed round the cards.** Step s of a product on card d works on block (d+s) mod P. Step 0 uses the card's own
  piece; while it runs, the next piece is copied from its owner into one of two receive buffers (copy stream), and so on.
  No card ever holds the whole input vector: two buffers of one piece replace a full copy.
- **Partial storage per card.** A card that cannot store all its rows stores the first ones that fit (at least 5 %) and
  computes the rest on the fly.
- **Bounded build scratch.** The split into column blocks is done in chunks of rows (two passes: count, then fill), so the
  peak memory of the build is the final entries plus about 6 GB.
- Memory per card is recorded by component (`multi_memory`).

Correctness: `tests/test_sub_multi.py` compares every sector of three small clusters on 2 and 4 cards with one card
(largest energy difference 7.4e-13); the energies below agree with one card to 1e-12 or better.

## 2. Results

One product (`time_matvec`, best of 3) and the Lanczos ground state (tolerance 1e-12). Jobs 4800291 (4 cards) and
4801449 (2 cards).

| Sector | Dimension | 1 card | 2 cards stored | 4 cards stored | 4 cards on the fly |
|---|---|---|---|---|---|
| square 40, J2 = 0.5, Γ A1 | 4.31e8 | 1.966 s (on the fly: the entries do not fit) | 0.891 s (56 % of the rows stored) | **0.160 s** | 0.806 s |
| kagome 36d, Γ X0 | 3.15e7 | 10.6 ms (stored) | 5.6 ms | 7.2 ms | 38.8 ms |
| triangular 36, Γ | 1.05e7 | 5.1 ms (stored) | 2.5 ms | 2.8 ms | 50.2 ms |

| square 40 | Lanczos | Memory per card |
|---|---|---|
| 1 card | 131 s (66 steps) | — |
| 2 cards, partly stored | 59.6 s | 63 GB (entries 52 GB, receive buffers 3.5 GB, tables 0.19 GB) |
| 4 cards, stored | **10.9 s** | 54–56 GB (entries 47–49 GB) |

- **square 40:** the entries need about 190 GB. They fit on 4 cards but not on one, so 4 cards are 12.3 times faster per
  product and 12.0 times faster per Lanczos solve than one card.
- **Small sectors** (a product of a few ms): 2 cards give 1.9–2.0×; 4 cards are slower than 2, because fixed costs
  dominate. Such sectors are better run one per card (sector-parallel).
- **Partial storage** (half the budget, test mode): kagome 36d 40 ms on 2 cards and 24 ms on 4 cards, against 74 ms and
  39 ms on the fly.

## 3. Related fix: dot products of the multi-GPU S_z engine

`edc_mgpu.MultiGPU.dot` reduced a whole vector to one number with a CuPy `ReductionKernel`, which runs in a single block:
1.6 s for 1.9e9 doubles on one H100, against 11 ms for a two-stage reduction (job 4800840). Every Lanczos step of the
bulk-transpose engine paid this several times. After the fix:

| kagome 36d, whole S_z sector | Dimension | Cards | Precision | Steps | Lanczos | Energy |
|---|---|---|---|---|---|---|
| nup 18 (S_z = 0) | 9.08e9 (73 GB per FP64 vector) | 4 | FP64 | 350 | 175 s (products 137 s) | −15.78155511877 |
| nup 18 | 9.08e9 | 2 | FP32 | 252 | 195 s | −15.78155482 |
| nup 14 | 3.80e9 | 2 | FP64 | 363 | 135 s | −14.157319886594 |

Jobs 4794819, 4800857. The known ground state of 36d is −15.781555118990687.

## 4. Open items

- Rows that are not stored still read the other cards' pieces at random (about 7 ns per row on square 40).
- Single-precision vectors on several cards (an option for averages such as FTLM; not for gaps).
