# Hubbard model with lattice symmetries: stored connections, coefficient codes, interleaved pages (2026-12-07)

`edc.hubbard.sym` found the representative of every target state of every hop at every product (on the fly). It now
stores the connections of every row once on the CPU, by default where they fit in half of the job's memory
(`stored='auto'`), and uses the stored table in the product. Measured against XDiag 0.6 and against its own on-the-fly
product on the same node.

**Setup.** One exclusive node with two Xeon Gold 6548Y+ (64 cores, four NUMA domains), 64 threads, gcc `-O3
-march=native`; square-lattice Hubbard model, t = 1, U = 4, half filling, Γ point. XDiag 0.6 (`Electron` block with
the same permutation group and characters, `eigvals_lanczos` defaults) in the same job. Times per Lanczos step; energies
agree to 1e-10 between the codes and to rounding between our on-the-fly and stored products.

## Before the change: on the fly against XDiag

| Sector | Dimension | XDiag | ed-compiler | Ratio | Peak memory (XDiag / ours) |
|---|---|---|---|---|---|
| 4 × 4, Γ A1, 64 threads | 1,297,076 | 0.321 s | 0.0113 s | 28× | 0.38 / 0.09 GiB |
| 4 × 4, Γ A1, 1 thread | 1,297,076 | 1.607 s | 0.473 s | 3.4× | 0.38 / 0.09 GiB |
| 18 sites (3,3),(−3,3), Γ A1 | 16,421,304 | 1.128 s | 0.142 s | 7.9× | 0.75 / 0.49 GiB |
| 4 × 4, no lattice symmetry, U = 8 | 165,636,900 | 1.959 s | 0.171 s | 11.4× | 4.05 / 3.75 GiB |
| 20 sites (4,2),(−2,4), Γ B1, spin flip + | 213,380,189 | — | 4.40 s | | 5.4 GiB |

## Stored connections

The rows of the stored table come from the code that the on-the-fly product runs (a counting and a filling version of
the generated row), so the terms keep their order and the product agrees to rounding (bit for bit with gcc on the
node below; a compiler may fuse a different multiply-add in the two kernels under `-ffp-contract=fast`, about 1e-16
relative). In a real sector whose characters
are all ±1 every coefficient is ±|t| √(stabiliser size): the table then holds a 2-byte code per connection and the
product looks the value up in a table of a few hundred doubles built by the same arithmetic (other sectors keep the
full value, 8 or 16 bytes). Per Lanczos step, same node:

| Sector | Connections per row | On the fly | Stored, full values | Stored, codes | Table (values / codes) |
|---|---|---|---|---|---|
| 4 × 4, Γ A1 | 34.0 | 0.0112 s | 0.0049 s | 0.0039 s | 0.50 / 0.30 GiB |
| 18 sites, Γ A1 | 38.1 | 0.143 s | 0.0543 s | 0.0443 s | 7.1 / 3.6 GiB |
| 20 sites, Γ B1, flip + | 42.1 | 4.33 s | 1.049 s | 0.930 s | 102 / 51.8 GiB |

With codes the 20-site ground state takes 64 steps of 0.93 s (60 s) instead of 4.33 s (277 s), 4.7×; XDiag needs 25×
the time of the stored 18-site step and 82× that of the 4 × 4 step. The 20-site table adds about 8 s to the set-up
(10.9-11.8 s against 3.1 s).

## Interleaved pages

A vector that one thread fills, or a table filled on a dynamic schedule, sits on one NUMA domain or on domains unrelated
to the threads that later gather from it. `edc.interleave()` spreads the pages of a large array over every domain the
process may use before it is written (Linux `mbind`, `MPOL_INTERLEAVE`; `EDC_INTERLEAVE=0` turns it off). It is applied
to the stored tables of `edc.ed.sub` and `edc.hubbard.sym` and to the two Lanczos vectors they share. Same node:

| Run | Before | Interleaved in the code | `EDC_INTERLEAVE=0` | `numactl --interleave=all` |
|---|---|---|---|---|
| `edc.ed.sub` kagome 36d stored, per step | 0.3175 / 0.3160 s | 0.2218 / 0.2209 s | 0.3188 / 0.3168 s | 0.2503 s |
| Hubbard 18 sites stored, per step | | 0.0612 s | 0.0751 s | 0.0640 s |
| Hubbard 20 sites stored, per step | | 1.850 s | 1.966 s | 1.899 s |

On that node two of the four domains had 3.5 and 11.5 GB free (the rest held page cache), so the 102 GB table of the 20
sites could not be spread evenly; such nodes also ran unrelated jobs 1.5-6× slower than nodes of the same type.

## Correctness

`tests/test_hubbard_stored.py`: on 8-, 9- and 18-site clusters, real and complex sectors, spin flip ±1, rank-table and
byte-table group actions, the stored product with and without accumulation equals the on-the-fly product to 1e-14 relative
for both coefficient forms, and the Lanczos energies are equal; a budget too small leaves the engine on the fly. On
larger sectors (4 × 4 with and without spin flip, k = (π/2, π/2), 18 and 20 sites) the products were equal bit for bit on the node of the measurements
as well. The GPU engine is unchanged; its 20-site product takes 0.289 s on one H100.
