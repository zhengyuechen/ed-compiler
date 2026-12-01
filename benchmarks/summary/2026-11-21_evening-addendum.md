# ed-compiler evening addendum (2026-11-21)

Three things continued after the daytime report (reasons and numbers in `notes/LOG.md` §23–25, decision all "decided by assistant under delegation").

## In one sentence
- **Not just the square lattice any more**: triangular, honeycomb and kagome lattices can all be computed, with all symmetries found automatically. The kagome 12-, 36- and 39-site ground-state energies agree with the table of Läuchli et al. 2011
  in every digit (39 sites: each sector 8.8×10^8 dim, one H100, 6 minutes).
- **A new method for finding representatives**, 9–18× faster than before on these lattices, with 150× less memory: one 40-site square-lattice sector used to need a 27 GB table, now 0.17 GB.
  Hence **the 42-site honeycomb lattice (21×10^8 dim) gives its ground state on one H100 in 3 minutes**.
- Compared with XDiag on the same 64-core node and the same sector (CPU vs CPU):
  | 36-site sector | XDiag: preparation / per step / total / memory | ours: preparation / per step / total |
  |---|---|---|
  | triangular (2100×10^4 dim, 432 group elements) | 652 s / 2.81 s / 804 s / 37 GB | 0.5 s / 1.04 s / 62 s (13×) |
  | kagome (6300×10^4 dim, 144 group elements) | 258 s / 4.18 s / 822 s / 38 GB | 0.6 s / 2.30 s / 335 s (2.5×) |

  Energies on both sides agree to within 10⁻¹¹; our tables are all under 1 GB. (On the GPU we computed the sector with spin flip added as well, half the size: kagome 36 on one H100 in 18 seconds.)
- Hubbard 20 sites: two-hole binding energy $\Delta_b=E(N-2)+E(N)-2E(N-1)$, U = 4: −0.147, U = 8: −0.239 (in units of t, negative sign = a bound pair forms),
  each number scanned over all symmetry sectors.

## 1. New lattices
- Notation: site coordinates are written in lattice basis vectors ($a_2$ and $a_1$ at 60° for triangular-type lattices); the sublattice offsets of honeycomb and kagome are chosen so that the rotation center is at a hexagon center.
  The point group (C4v or C6v) is represented by integer matrices; all one-dimensional irreps of the little group of each momentum are computed automatically (no hand-written tables).
- Verification: clusters up to 12 sites compared sector by sector with dense diagonalization (≤ 2×10⁻¹³); using rotations only, the spectra of all sectors put together equal the full spectrum.
- kagome (Läuchli, Sudan, Sørensen, PRB 83, 212401 (2011), Table 1):

| Cluster | Ours | Paper |
|---|---|---|
| 12 | −5.444875216972 | −5.444 875 216 |
| 36d | −15.78155511898 | −15.781 555 118 |
| 39b (ground state in a pair of complex irreps at the Γ point) | −17.020192866307 | −17.020 192 866 |

  Triangular 36 sites: −0.56037340 per site (agrees with the value of Bernu et al. 1994, −0.5603734, as I remember it, but I did not check the original);
  honeycomb 32 and 42 sites: −0.55168672, −0.54472897 per site (no published value found for comparison).

## 2. New method for finding representatives (`edc_sub.py`)
**Problem**: the "representative" of a state is the smallest of all its images under the symmetry group. The old approach applied every element of the group (for the 36-site triangular lattice, 864),
once for every matrix element, hence slow.

**Idea** (the same idea as the sublattice coding of Wietek & Läuchli 2018; we implement it our own way in the generated CPU/GPU code):
1. Renumber the sites so that the top w bits of the bit string (w ≤ 22) are exactly a "sublattice" T, and as many group elements as possible map T back to T (these elements form the subgroup K).
2. Comparison starts at the highest bit, so the top w bits of the representative must be the minimum of some w-bit string under K — this can be **precomputed as a table** for all $2^w$ strings.
3. The group splits into a few cosets of K (only 1–3 here): one table lookup per coset, then one full permutation of the winner. Hundreds of times before, a few times now.
4. Index of the representative = (which "minimum" the top segment is, rank of the remaining bits among strings with the same number of 1s). The representative table is therefore |K| times smaller;
   the state of each row also need not be stored, it can be decoded directly from the index (2% slower).

**Effect** (one H100, per multiply): kagome 36 sites 1.26 → 0.13 s, triangular 36 sites 1.36 → 0.15 s, honeycomb 32 sites 0.037 → 0.002 s,
square lattice 40 sites 3.1 → 2.0 s; the 40-site table 27 GB → 0.17 GB. The 40-site triplet sector (16×10^8 dim) now needs only a 0.6 GB table and 7.7 minutes.

## 3. Hubbard 20 sites: two-hole binding energy
| U | E(20 electrons) | E(19) | E(18) | $\Delta_b$ |
|---|---|---|---|---|
| 4 | −18.316366927 (Γ B, flip even) | −19.685622504 (k = (0, π)) | −21.201432156 (Γ A1, flip odd) | −0.147 |
| 8 | −10.828326364 (Γ B, flip even) | −12.718897053 (k = (0, π)) | −14.848644893 (Γ A1, flip odd) | −0.239 |

Each energy scans all momenta and all one-dimensional irreps (the dimensions add up to the full space, checked in the program), so it is indeed the ground state.
These are only numbers on a finite 20-site cluster, with strong finite-size effects; I did not judge what they mean for pairing in the two-dimensional Hubbard model.

## 4. Two bugs found and fixed
- The two sectors with spin flip ±1 generate exactly the same code, so the two engines shared the same compiled library, and the one built later overwrote the table pointers of the earlier one —
  in tests the energies differed by 16. Now each engine rebinds when it finds that someone else has bound the same library (fixed in the Hubbard engine too).
- The first 40-site run of the new engine ran out of GPU memory: the index table used 8 bytes per word, and the summation created several extra temporary arrays of the same size; changed to 4 bytes and to counting without temporary arrays.

## 5. Resources
From last night until now, 77 jobs on the cluster, 18.9 H100-hours, 100 core-hours (sacct totals), all in general-gpu and general-short; none used your general-cpu.

## 6. Still awaiting your decision (same as daytime report §6)
- whether to waive the written reason for starting the project; next major direction (a) DMRG / (b) momentum-space projected ED / (c) push ED further.
- Tonight's progress makes (c) more concrete: 42 sites are now computable on one GPU; going further (kagome 42, square lattice 50) needs the 4 GPUs of one node working together (the vector does not fit on one GPU);
  this is the next technical work I recommend.

Please write one sentence with your own reason (e.g. "choose c, because..."); if you cannot, first read §3.2 of the daytime report and §2 of this one.
