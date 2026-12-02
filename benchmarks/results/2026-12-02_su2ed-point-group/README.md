# su2ed with the lattice point group: production form (2026-12-02)

su2ed (SU(2) x momentum exact diagonalisation of the kagome Heisenberg model; three sublattice parts, each a set of
total-spin multiplets of one momentum, coupled to total spin S) now also uses the point group of the cluster.  The
earlier reference (`su2ed_pg.py`) lifted a stored vector to the whole momentum sector before every product; this round
removes the lift, stores only one block group per orbit, and runs the product on the planned engines (CPU back end,
one GPU, several GPUs).  Code: `explore/su2ed/` (branch su2ed-dist).

Clusters: 12 = (2,0),(0,2); 18b = (2,-2),(-2,-1); 24 = (1,2),(-3,2); 36d = (2,2),(-2,4); 42b = (2,3),(-4,1);
48 = (4,0),(0,4).  Hardware: CPU = one node with 2 x Xeon Gold 6548Y+ (64 cores); GPU = A100-SXM4-80GB (sections 4-5)
and H100 80GB HBM3 (section 7).

## 1. Method

**Adapted part bases** (`su2ed_adapt.py`).  A point operation g maps part a to part sigma(a) and part momentum k to k'.
The pairs (part, momentum) fall into orbits of the point group.  On the representative pair of each orbit the
multiplets of every spin are split by the characters of its stabiliser (a subgroup of {E, C2, two mirrors}: abelian,
characters +-1; inside a character space the basis is fixed by a seeded probe vector, so it does not depend on the
linear-algebra library), then carried to the other pairs of the orbit by the operations themselves.  In these bases
every point operation acts on every part and spin as a signed permutation of the multiplets.  On a block of the
vector (one multiplet index per part) it is therefore an axis permutation, one sign per index, and for S > 0 a small
real matrix R_g on the intermediate spin t12 of the coupling tree.  The three parts now have different bases, so the
reduced matrices of the site spin are kept per part (host and engines).

**Sectors.**  A vector of a 1D irrep chi of the little group satisfies x[g b] = chi(g) rho_g x[b] for every block
label b: it is fixed by one block group (all t12) per orbit of block labels.  Inside a block group whose label has a
stabiliser, entries related by the stabiliser are related by signs (and R).  Two stored forms:
- compact (`su2ed_symprod.py`): one t12-vector per stabiliser orbit of entries, restricted to the range of a small
  projector; the count is the dimension of the sector;
- redundant (`su2ed_symfast.py`, used for production): the whole representative block group times sqrt(orbit size).
  Vectors produced by the product lie in the symmetric subspace, on which the plain dot product is the right inner
  product.  Extra stored numbers: 1.31x the compact size at 36d Gamma, 1.10x at 48 M S=1.

**Product without the lift.**
  w = expansion of the stored vector onto the representative blocks (scaled by 1/(sqrt(size) |Stab|)),
  z = H w with the planned engine restricted to representative input blocks (about 1/|G| of the GEMMs),
  (H x)[b] = sum_g chi(g) rho_g z[g^-1 b]  (fold of every output block onto the representative of its orbit).
Expansion and fold are structured kernels (C/OpenMP and CUDA): per (g, part, spin, momentum) a table of the inverse
index permutation and the signs, and one descriptor per (orbit, g); no per-entry index arrays.  Both are fused with
the engine's pair layouts (expansion writes the pair layout of the inputs, the fold reads the pair layout of the
outputs), so no buffer of the momentum-sector size is needed for inputs.

**Fold versus gather** (exact counts on the plan's GEMM list, `pg_flops.py`): flops relative to the momentum sector.

| sector | order of the little group | fold (restricted inputs) | gather (restricted outputs) |
|---|---|---|---|
| 36d Gamma S=0 | 12 | 0.104 | 0.124 |
| 48 Gamma S=0 | 12 | 0.095 | 0.112 |
| 48 Gamma S=1 | 12 | 0.092 | 0.102 |
| 48 M S=1 | 4 | 0.272 | 0.280 |
| 42b Gamma S=0, 1 | 2 | 0.510 | 0.510 |

**Two-dimensional irreps.**  A row of E1/E2 of C6v is a 1D irrep of the subgroup C2v = {E, C2, two mirrors}; the
C2v sector holds that row together with the levels of the 1D irreps that restrict to the same C2v irrep.

**Probe start states** (`su2ed_probe.py`).  A site-spin pattern sum_i c_i S^z_i of momentum q applied to a singlet,
built in the stored highest weights of S = 1 with the coupling routine of the Hamiltonian; projected onto an irrep by
the fold.  The basis phases phi_a(k) = -k.delta_a of su2ed are not periodic in k when the sublattice offset has
half-integer components, so the phase difference is applied explicitly (an earlier version that assumed it cancels was
wrong for q.delta_a = pi/2 and was caught by the 12-site check).

## 2. Checks

| check | what | worst difference |
|---|---|---|
| `check_adapt.py` | every point operation a signed permutation on every part and spin (12, 18b, 24, 36d); spectra of every momentum unchanged with per-part reduced matrices (12 S=0-2, 18b S=0-1) | 1.5e-13 |
| `check_sym.py` | host reference: 12, S=0-2, every momentum and real 1D irrep: compact size = rank of the old lift projector, isometry, compact matrix = J^T H J, levels in the momentum spectrum | 4.9e-15 |
| `check_symprod.py` | planned CPU product (restricted inputs, sparse expansion/fold) = host reference, same cases | 1e-14 |
| `check_parts.py` | CPU and GPU engines (fast and loop plans) with three different part bases = host prototype (12 S=0-3, 24 S=0-1) | 1.1e-15 |
| `check_cpu.py`, `check_high_spin.py` | earlier engine checks unchanged | 8.5e-16 |
| `check_symfast.py` (CPU, GPU) | structured kernels, fused and unfused: on the symmetric subspace the redundant operator equals the compact one (12, S=0-2, every momentum, little group and C2v) | 9.8e-15 |
| `check_probe.py`, `diag_probe.py` | probe start states against the full Hilbert space (12 sites, every sublattice and momentum): levels and weights; projections onto the irreps add up to the total weight | 1.1e-14 |

## 3. 36d results (all against independent references)

| sector | su2ed with point group | reference |
|---|---|---|
| Gamma S=0 A1 (ground state) | -15.78155511898906 | -15.781555118990687 (su2ed without point group) |
| Gamma S=0 E2 (C2v X0, 2nd level) | -15.770552690738 | E0 + 0.0110 (S_z engine, space group) |
| M S=0 A1 | -15.753043844051 | -15.753043844 (S_z engine) |
| Gamma S=1 E2 (C2v X0, lowest) | -15.608271458474 | -15.608271458470 (su2ed, 2026-12-01) |
| M S=1 X2 (lowest triplet) | -15.617365217333 | -15.617365217331; gap 0.164189901656 (published 0.164189901) |

Other lowest levels: Gamma S=0 X1 -15.739763876186, X2 -15.753063685833, X3 -15.726911942189; M S=0 X1 -15.726152420452,
X2 -15.737315435135, X3 -15.733249018875; Gamma S=1 X0 -15.595157071165, X1 -15.606874263797, X2 -15.590543869733,
X3 -15.555506938694; M S=1 X0 -15.598181424869, X1 -15.584410381027, X3 -15.591950074754.  The four Gamma S=0 1D
sizes (3,319,551 + 3,319,071 + 3,317,161 + 3,316,681) and twice the two E rows make up the momentum sector
(39,815,544); 3,319,551 equals the exact count by characters.

Site-spin probes from the Gamma A1 ground state (`probe_sym.py`; ground state residual 2.2e-6), against the S_z-engine
table of 2026-11-23 (sector with translations only, 400 Lanczos steps):

| kind | irrep here | W | lowest level with weight, its share | next levels | table |
|---|---|---|---|---|---|
| Gamma E2 (both rows) | C2v X0, X1 | 0.5000017 | 0.173284, 27.51 % | 0.193227, 0.208687, 0.234767 | 0.5000; 0.173284, 27.51 % |
| M A1 | X0 | 0.188464 | 0.183374, 0.149 % | 0.210987, 0.215496 | 0.1885; 0.183374, 0.149 % |
| M B2 | X2 | 0.438069 | 0.164190, 6.21 % | 0.180776 (8.9 %), 0.192695, 0.208408, 0.21898 | 0.4381; 0.164190, 6.21 %; same five levels |
| M B1 | X3 | 0.099371 | 0.189605, 0.0033 % | 0.199472, 0.207639 | 0.0994; 0.189605, 0.0033 % |

Each W is the sum over the three single-sublattice patterns of momentum q (an orthonormal basis of the site patterns
of that momentum) of their weight in the irrep.

## 4. Cost (one product, seconds)

| 36d Gamma S=0 A1 | CPU 64 cores | one A100 |
|---|---|---|
| momentum-sector product (no point group) | 0.544 | 0.641 |
| point group, sparse expansion/fold | 0.080 | 0.228 (cuSPARSE over 4e7 mostly empty rows) |
| point group, structured kernels, fused | 0.086 | 0.0876 |
| same, row-wise CPU fold | 0.069 | |
| whole sector (set-up + Lanczos) | 16-35 s | 15-16 s |

CPU split (fused, row-wise fold): expansion 3 ms, restricted GEMMs 49 ms, folds 17 ms.  One H100 (sparse form):
0.037 s (momentum-sector product 0.291 s).  For comparison on the same CPU type: XDiag
0.6 at its fastest setting 173 s for the 36d space-group A1 ground state; the S_z engine with a stored table 39 s;
su2ed without point group 156 s.

## 5. Several GPUs

`su2ed_distsym.py` uses the layouts and chunks of su2ed_dist (in layout L_c every block lives on the card that owns
its part-c label, so the GEMMs of the pair with spectator c are local) with the redundant coordinates: each orbit is
stored on one home card (greedy by size).  Per (layout, chunk): home cards expand the representative blocks that the
chunk needs into a pack buffer and send them (representative blocks only); every card runs its GEMMs into the chunk
outputs and folds them into per-orbit partial sums; the partial sums go back to the home cards and are added (one add
launch per source card, because an orbit can receive partial sums from several cards).

| 36d, A100 | cards | chunks | relative difference to one card | product (s) | lowest level |
|---|---|---|---|---|---|
| Gamma S=0 A1 | 1 | 1 | 1.3e-16 | 0.0898 | -15.781555118988988 |
| Gamma S=0 A1 | 2 | 1 | 2.6e-16 | 0.0593 | -15.781555118989047 |
| Gamma S=0 A1 | 4 | 1 | 3.8e-16 | 0.050 | -15.781555118989127 |
| M S=1 X2 | 2 | 2 | 3.1e-16 | 0.533 | -15.617365217332075 |
| M S=1 X2 | 4 | 2 | 3.1e-16 | 0.341 | -15.617365217332202 |

Per card (36d Gamma S=0, 4 cards, 1 chunk): vector piece 9 MB, chunk input 16 MB (representative blocks only), chunk
output 80 MB, partial sums 30 MB, stage buffer T 9-17 MB.  A dry mode (`budget_distsym.py`) builds the layouts and the
plans on the CPU back end without a GPU and gives these numbers before a run; they equal the measured allocations.

## 6. Kagome 48 = (4,0),(0,4): memory budget before running (dry mode, 8 cards, FP64)

Nothing has been run on 48.  Plans built on the CPU back end; per card: one vector piece (home), chunk input,
chunk output, pack, partial sums, receive buffer, stage buffer T; "peak" = fullest card for two-vector Lanczos
(2 x home + buffers + T + plan pointers), without the CUDA context and allocator slack.

| sector | order | stored numbers (redundant) | GB per vector | chunks (c x out x in) | home | biggest buffers | peak |
|---|---|---|---|---|---|---|---|
| Gamma S=0 A1 | 12 | 7,972,039,301 | 63.78 | 8 x 1 x 1 | 7.97 | output 13.9, partial sums 13.4, receive 13.6, T 8.2 | 75.4 |
| Gamma S=1, C2v X0 (one E2 row + A1) | 4 | 61,331,839,794 | 490.65 | 8 x 1 x 1 | 61.33 | input/output/partial sums 38.1, receive 41.2, T 38.9 | 331.8 |
| same | 4 | | | 8 x 4 x 4 | 61.33 | 9.5-11.6 each, T 9.2 | 178.1 |
| same | 4 | | | 8 x 8 x 8 | 61.33 | 4.8 each, receive 7.2, T 4.6 | 152.5 |
| same | 4 | | | 8 x 16 x 16 (card 0 only; the run hit its 3 h limit) | 61.33 | 2.3-2.9 each, receive 4.0, T 2.3 | 139.5 |
| M S=1 X2 | 4 | 61,331,839,794 | 490.65 | 8 x 1 x 1 | 61.33 | as the C2v sector | 333.3 |

The first chunk level splits part-c labels; one label holds 38 GB of outputs at 8 cards, so 8 and 16 chunks give the
same peak.  The second level (output and input groups by part-a label) removes that floor; its buffers shrink about
as 1/chunks, so the peak approaches 2 x home (122.7 GB) from above, while the plan time grows (card 0: 587 s at
8 x 8 x 8, 1827 s at 8 x 16 x 16).  For the two order-4
sectors two redundant vectors alone take 122.7 GB per card; compact coordinates for stabilised blocks give 111.6 GB
(55.81e9 numbers per vector), and a direct E2-row representation instead of the C2v sector about 2/3 of that.

## 7. Fewer flops per product (same day, later)

**q = 0 terms as a diagonal.**  The three pairs' q = 0 terms add up to (J/Nc)(S^2 - S_A^2 - S_B^2 - S_C^2), which is
diagonal in the coupled blocks.  The plan skips q = 0 and the product adds d_b x per block (per orbit in the stored
point-group vector).  Default on (`SU2ED_Q0=0` turns it off).

**Pair-coupled bases.**  The storage coupling ((t0 t1) t12, t2) S suits the pair (0, 1); for the pairs (0, 2) and (1, 2) one
stage-2 product B T fed several output t12 (28-30 % of the flops at S = 1).  In the basis where the pair's two spins are
coupled first, the pair term keeps the pair spin, so each (dSa, dSb) has exactly one output.  The basis change mixes
the t12 siblings of a block family (same (t, k) on all three parts) with an orthogonal R per spin triple: the
eigenvectors of the pair's own dS = 0 coefficient matrix.  Any orthogonal R gives the same product (the plan uses
W' = R_out W R_in^T); the eigenvectors make W' diagonal, checked by one nonzero per column of W'.  The mixing runs in
place on the pair layouts after the inputs are unpacked and before the outputs are folded (C/OpenMP and CUDA kernels,
at most 2S+1 siblings).  Default on for single-device engines (`SU2ED_PAIRB=0` turns it off); in the multi-GPU product
behind `SU2ED_PAIRB_DIST`.

**Cost-chosen factor order** (b first for the input blocks where it is cheaper): correct, 5-15 % fewer planned flops,
but slower on both CPU and H100 at every threshold tried; off.

Checks: q0 and pair-coupled engines against the host product on 12, 18b, 24 sites (S = 0-3) and on 15, 21 sites
(S = 1/2-5/2), with and without q0, CPU and H100: <= 1.4e-13 (the q = 0 GEMMs of the old plan carry ~1e-13 of noise
from the reduced matrices); point-group product with and without them on every 12- and 15-site sector: equal.
Multi-GPU product with q0 (2 H100, 36d, symmetric test vector): <= 1.2e-14 against one card, M S=1 energy
-15.617365217332436.

Per product, best of several (same sector, same hardware, products equal to 1e-14):

| sector | hardware | plain | q0 | pair-coupled | both |
|---|---|---|---|---|---|
| 36d Gamma C2v X0, S=1 | one H100 | 0.390 s | 0.354 s | 0.254 s | 0.231 s |
| 36d M X2, S=1 | one H100 | 0.398 s | 0.361 s | 0.258 s | 0.235 s |
| 36d Gamma A1, S=0 | one H100 | 0.0410 s | 0.0378 s | (no siblings at S=0) | |
| 42b Gamma X0, S=1 | CPU, 64 cores | 90.98 s (154.1 Tflop) | 80.67 s | 69.27 s (100.4 Tflop) | 64.74 s (92.9 Tflop) |
| 36d Gamma C2v X0, S=1 | CPU, 64 cores | 0.512 s | 0.473 s | 0.501 s | 0.462 s |

At 36d on the CPU the stage 2 is limited by memory traffic (the removed products reused operands already in cache):
stage-2 flops fall 42 % but the fused GEMM steps only 5 %.  At 42b, and on the H100, the flop cut shows in the time.
Planned flops at 21 sites S = 1/2 (the sector type of an odd-site torus): x0.767 with the pair-coupled bases, x0.657
with both.

## 8. Reproduce

    python explore/su2ed/check_adapt.py 12,18b,24,36d
    python explore/su2ed/check_symfast.py cpu        # or gpu
    python explore/su2ed/check_probe.py
    python explore/su2ed/su2ed_symfast.py 2 2 -2 4 0 G X0,X1 400 - cpu          # 36d Gamma S=0, two irreps
    python explore/su2ed/su2ed_symfast.py 2 2 -2 4 1 G X0 600 E,R3,S0,S3 gpu   # E2 row of the triplets
    python explore/su2ed/probe_sym.py 2 2 -2 4 X0 G,M 300                       # site-spin probe spectra
    python explore/su2ed/su2ed_distsym.py 2 2 -2 4 0 G X0 1,2,4 1 - check       # several GPUs against one
    python explore/su2ed/budget_distsym.py 4 0 0 4 0 G X0 8 4,8,16              # per-card budget, no GPU
    python explore/su2ed/check_q0eng.py cpu                                       # or gpu: q = 0 diagonal
    python explore/su2ed/check_pairb.py cpu                                       # or gpu; add odd for 15/21 sites
    python explore/su2ed/ab_pairb.py 2 2 -2 4 1 M X2 - 10 gpu                     # timing table of section 7
