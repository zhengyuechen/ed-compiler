# Full-sector FTLM on the layout engine: what is left to gain, measured before coding (2026-12-07)

Triangular-lattice XXZ model (J_z = 1, J_xy = α J_z), FTLM with `bench/ftlm/thermo_run.py --engine auto --real-form`,
R = 8 / 4 / 2 chains and N_L = 160 Lanczos steps per block, one H100 80GB HBM3. Each candidate was measured on single
blocks before any code was written; only measured gains were kept.

**Where the time goes.** A whole 36-site run (cell (6,0),(0,6), α = 0.55, 400 blocks, 1,710 s) splits into layout-engine
products 76.0 % (complex blocks in real form 58.6 %, real blocks 17.5 %), engine set-up 13.8 %, Lanczos work outside the
products 8.0 % and the small blocks of the other engine 2.2 %. A 39-site run ((5,2),(−2,7), α = 0.595, without the real
form, 300 blocks, 21,396 s) is 85.4 % products, 9.1 % Lanczos work outside them and 3.8 % set-up; its 28 largest blocks
are 77 % of the run. The same blocks run in the same time with the code before and after the
package restructure (26.0-27.0 s against 26.0-26.2 s for the 63-million-row blocks).

## Kept

**One launch for every fold table of a layout.** The fold (14-17 % of a product) launched one kernel per table, each
reading and writing the whole result once. One kernel now adds the three tables in their order with the same rounding:
the same bits, and per product

| Block (N↑, index) | Rows | Per table | One launch | Ratio |
|---|---|---|---|---|
| (18, 32), complex, real form | 63,083,451 | 31.33 ms | 30.14 ms | 1.039 |
| (18, 24), real | 31,516,414 | 11.76 ms | 11.51 ms | 1.022 |
| (19, 16), complex, real form | 119,421,830 | 52.90 ms | 50.63 ms | 1.045 |

about 3 % of a whole 36-site run.

**Room for two vectors, not four.** The driver runs one chain at a time (two vectors), but the engine chose its mode
beside four. With two, by the memory count of every layout block (`thermo_run --dry-modes`): none of the 191 layout
blocks of the 36-site run changes (all already store every table), 22 of the 156 of the 39-site run do. On the largest
39-site blocks (complex, about 8 × 10^8 rows, 13-14 GB per vector), storing the expansion tables and folding by atomic
additions (table/scatter) against computing the entries in the kernel (fly/scatter):

| Block | fly/scatter | table/scatter | Ratio | Device memory, table/scatter |
|---|---|---|---|---|
| (20, 6) | 0.633 s | 0.446 s | 1.42 | 76.8 GiB |
| (21, 6) | 0.580 s | 0.405 s | 1.43 | 70.5 GiB |

With two vectors kept, (21, 6) now runs table/scatter by itself (20 Lanczos steps at 0.445 s, 71.5 GiB); (20, 6) still
needs 74.9 GiB against 71.7 GiB allowed and stays fly/scatter. Chunking the scatter buffers would move it; not done.

## Not kept

- **A fused Lanczos step without host round trips** (the two dot products kept on the device, the update with its norm
  in one kernel, both rescalings in one): block times within ±1.5 % of the plain loop (24.42 → 24.30, 44.40 → 45.07,
  44.33 → 43.80, 37.85 → 37.34 s), while the coefficients no longer equal the plain loop's bit for bit. So the 8 % outside
  the products is not in the per-step vector work and waits that this change removes.
- **The stored-table engine instead of the layout engine where the table fits:** equal on a real block (11.5 against
  11.8 ms per product, twice the device memory), 1.7-2.0× slower on complex blocks (29.8 against 17.3 ms; 61.4 against
  31.3 ms; 3× the memory). The earlier 1.1-2.7× in its favour was measured before the pair kernel and the real form.
- **Several α in one pass:** the α values do not commute, so each needs its own chains; what can be shared is one pass
  over the tables for several vectors, measured earlier at 1.10× (complex) and 1.21× (real) for eight interleaved vectors.
  With the set-up reused as well the ceiling is about 1.25-1.3× for a scan.
- **Fewer chains or Lanczos steps on blocks far above the ground state of their sector:** at a tolerance of 5e-4 in the
  specific heat per site (T/J_z from 0.1 to 10, fields up to 1.15 times saturation) the best setting saves 1-8 %; N_L = 100
  already changes C by 1-2e-3, R = 1 by 1-5e-2.
