# What methods recent papers use for large-lattice ED, compared with ours (2026-11-22)

the author asked: "What methods are the recent papers using, the ones that say they can compute a very large lattice or very fast... I just want to compare with the methods used by the latest batch of papers."

Sources: three search subtasks read the original papers (how much of each was read is in Section 6), and I spot-checked the key numbers in XDiag Tables 1 and 2, Wietek–Läuchli Table I,
and the main text of Ghassemi Tabrizi–Kühne (arXiv:2607.17429); all agree with the reports. Our numbers are all measured on the cluster
(a test run and log Sections 86–90). Everything that is "my arithmetic" is marked as such and is not a number from the papers.

## 1. First, the answer to the question: what large lattices require

Yes, there are two walls:

- **Memory**. Lanczos must store at least 2–3 vectors of length $D$, where $D$ is the dimension of the block being computed.
  For 36 sites the full $S_z=0$ space has $D=\binom{36}{18}=9.1\times10^{9}$; one double-precision vector is 73 GB.
  Lattice symmetry splits it into blocks, each $|G|$ times smaller ($|G|$ is the number of symmetry operations; on 36 sites it is 72–432), giving $2\times10^{7}$–$4\times10^{8}$, 0.2–3 GB per vector.
  48 sites: $\binom{48}{24}=3.2\times10^{13}$; divided by 1152 it is still $2.8\times10^{10}$, 224 GB per vector, which does not fit on one GPU.
- **Time**. Total time = number of multiplies × $D$ × time per state.

So "can compute very large lattices" in the papers mainly shows that **they have enough memory** (supercomputers); it says nothing about computing each state fast. As shown below, the papers that reach 48–50 sites are in fact very slow per state.

## 2. The four routes taken by recent papers

| Route | How it gets past the memory wall | How the multiply is done | Representative papers | Scale | Reported time |
|---|---|---|---|---|---|
| A. Buy memory, no lattice symmetry | $S_z$ only, vectors distributed over thousands to tens of thousands of nodes | No representative search needed; each state is very cheap | Nakano–Sakai (2022/2023, Fugaku, 65536 nodes); XDiag MPI version (2025); DanceQ (2025); Bernaschi et al. (2024, 256 A100s) | 48 sites $3.2\times10^{13}$; 42 sites $5.4\times10^{11}$; 46 sites (two vectors 120 TiB) | XDiag: 42 sites 31.4 s/step, 18432 processes; the others not given |
| B. All symmetries + mid-size CPU machines | $S_z$, translation, point group, spin flip; blocks 400–1150× smaller | Representatives found anew at every multiply (matrix-free). Representatives via sublattice lookup (sublattice coding) or bit-permutation networks; indices via prefix plus binary search | Wietek–Läuchli (2018, origin of the method); Läuchli–Sudan–Moessner (2019, kagome 48); Wietek–Capponi–Läuchli (2023/2024, triangular 48); XDiag single node (2025); lattice-symmetries (2023) | 48–50 sites, $2.8\times10^{10}$–$3.2\times10^{11}$ | 258–3304 s/iteration, 3456–10240 cores; the triangular-48 spectrum used about 2500×10^4 core-hours in total |
| C. All symmetries + one large GPU | Same as B, but the whole block must fit in GPU memory | Representatives found once during preprocessing, connections stored as a table (entry table); the multiply only does table lookups; single or half precision | Ghassemi Tabrizi–Kühne (2026-07, one B200 192 GB) | kagome 36; square lattice 5×8 (40 sites, largest block $1.7\times10^{9}$) | kagome 36 finite-temperature Lanczos 1013 s; 5×8 $M=0$ 36 hours, peak GPU memory 149 GB |
| D. Only small sectors | Only sectors near saturation magnetization, or the largest sectors left out | Same as A or B | Honecker et al. (2026, square-lattice $J_1$-$J_2$ up to 52 sites, $m\gtrsim1/2$); Schlüter–Richter–Schnack (2022, kagome up to 72 sites, but incomplete partition function); QS³ (2022) | 52–72 sites, but not $S_z=0$ | not given |

A few observations (from the search reports; I agree with them):

- Codes that use lattice symmetry all take "the state with the smallest integer in the orbit" as the representative; they differ only in how they find it and how they look up its index.
- CPU codes almost all compute on the fly at every multiply, in double precision. The GPU paper does the opposite: stored table, single precision.
- None of the 2023–2026 papers read uses SU(2) in large-scale Lanczos.
- After 2022, the 48–52-site results are either in high-magnetization sectors (route D) or use the full space group plus very large machines (route B).

## 3. Which route we are on

We have the hardware of route C (one GPU), but the multiply is done differently:

| | Ghassemi Tabrizi–Kühne 2026 | Our original engine | Our new engine from tonight (layout) |
|---|---|---|---|
| Representatives | Found during preprocessing, never searched again | Sublattice lookup, on the fly; or stored connection table | Only 3–5 searches per state (previously one per matrix element) |
| What is stored | 6–7 bytes per matrix element | 5–6 bytes per matrix element with stored table | 30–45 bytes per state; can store nothing at all when GPU memory is short |
| Multiply bottleneck | Random-read latency (original: DRAM utilization below 4%) | On the fly: integer arithmetic and table lookups; stored table: random reads | Mostly contiguous reads and writes |
| Precision | Single, half optional | Double (partial single-precision support) | Double |
| Generated code | No | Yes | Yes |

They wrote one sentence themselves: sublattice coding could further speed up finding representatives, but they did not do it.

## 4. Numbers on the same problem

### 4.1 Same machine (the cluster 64-core Xeon Gold 6548Y+ node), same block

Triangular 36 sites, Γ point, trivial representation of the full point group, no spin flip, 21,029,820 states:

| Code | Preparation | Per Lanczos step | Note |
|---|---|---|---|
| XDiag 0.6 (run by us on 11-21) | 652 s | 2.81 s | on the fly |
| Our original engine, current default setting (stored connection table) | 2.6 s | 0.115 s | 24× faster than XDiag |
| New engine (layout), CPU | 223 s | 0.319 s | 8.8× faster than XDiag; 2.8× slower than our own stored table |

kagome 36 sites (2,2),(−2,4), same block, 63,044,766 states:

| Code | Preparation | Per Lanczos step | Note |
|---|---|---|---|
| XDiag 0.6 (11-21) | 258 s | 4.18 s | on the fly |
| Our original engine (stored connection table) | 3.9 s | 0.291 s | 14× faster than XDiag |
| New engine (layout), CPU | 248 s | 0.584 s | 7.2× faster than XDiag; 2.0× slower than our own stored table |

The three codes agree on the ground-state energy (triangular −20.1734422403, kagome −15.7815551190). **On CPU, when the connection table fits, the new engine has no advantage**: on CPU both are limited by memory bandwidth, and the stored table moves less data; moreover the new engine's table build on CPU is still written in numpy and is slow (220–250 s). The new engine is meant for GPUs and for large blocks whose table does not fit.

### 4.2 Comparison with published numbers (same block, different hardware)

Periodic Heisenberg chain, zero momentum plus reflection:

| Problem | States | Paper | Ours, one H100, new engine | Our original engine, same GPU |
|---|---|---|---|---|
| chain 36 | 126,068,558 | XDiag Table 1: 7.60 s/step (one node, 64 threads) | 0.026 s | 0.082 s |
| chain 40 | 1,723,176,308 | XDiag Table 1: 131 s/step | 1.03 s (no-stored-table setting) | 1.26 s (11-21) |
| chain 40 with spin flip | 861,725,794 | lattice-symmetries: 124.6 s/iteration (128 cores; this number was read off a figure on 11-21; tonight it was not found in the main text, only the dimension and hardware were confirmed) | 0.25 s | 0.75 s |

The two engines agree on the ground-state energy (chain 36: −15.97623582203; chain 40 with flip: −17.74652278830). The hardware differs (one GPU vs one CPU node), so this is "how long each takes for the same problem", not a pure method comparison.

### 4.3 Against the route-C paper

- On 11-22 during the day we ran their code and benchmark on the same H100 (kagome 36 finite-temperature Lanczos, log Section 71): they 1616 s, we 236 s (stored table) or 508 s (on the fly). That was with the original engine; the new engine has not been rerun on this problem.
- Their 5×8 square-lattice 40-site $M=0$ run over all blocks took 36 hours and 149 GB of GPU memory (B200). We have not done this problem. On tilted 40-site clusters, a single block takes us 0.22–1.47 s per multiply, and an 80 GB GPU holds all blocks.

## 5. Per state (my arithmetic: time given in the paper ÷ dimension)

| | States | Time/iteration | Hardware | Per state (wall clock) | Per state × cores |
|---|---|---|---|---|---|
| Wietek–Läuchli kagome 48 | $8.4\times10^{10}$ | 258 s | 10240 cores | 3.1 ns | 31 core·µs |
| Wietek–Läuchli square lattice 50 | $3.2\times10^{11}$ | 3304 s | 3456 cores | 10 ns | 36 core·µs |
| Wietek–Läuchli triangular 48 | $2.8\times10^{10}$ | 399 s | 3456 cores | 14 ns | 49 core·µs |
| XDiag chain 40 (with lattice symmetry) | $1.7\times10^{9}$ | 131 s | 64 threads | 76 ns | 4.9 core·µs |
| XDiag MPI 42 sites ($S_z$ only) | $5.4\times10^{11}$ | 31.4 s | 18432 processes | 0.06 ns | 1.1 core·µs |
| Ours, kagome 36 large block, $J_1$-$J_2$ | $3.6\times10^{8}$ | 0.148 s | 1 H100 | 0.41 ns | — |
| Ours, square lattice 40, $J_1$-$J_2$, Γ | $4.3\times10^{8}$ | 0.221 s | 1 H100 | 0.51 ns | — |
| Ours, square lattice 40, $(0,\pi)$, no stored table | $1.6\times10^{9}$ | 1.47 s | 1 H100 | 0.89 ns | — |

How to read this table:

- CPU codes with lattice symmetry need 5–50 core·microseconds per state; those without symmetry need only 1 core·microsecond. This gap is the cost of "finding representatives", and is also the bottleneck Wietek–Läuchli themselves name.
- One GPU of ours takes 0.4–0.9 nanoseconds per state, with all symmetries. Compared with Wietek–Läuchli's 31–49 core·microseconds, one H100 is, per state, equivalent to tens of thousands of their cores; but this is hardware from different eras and problems of different sizes (they spend 39–77% of their time on inter-node communication), so it is only an order-of-magnitude comparison.
- **In scale we have not beaten any record**. The limit on an 80 GB GPU is about $2\times10^{9}$–$3\times10^{9}$ states, i.e. 36–42 sites. At 48–50 sites one vector alone takes 0.2–2.6 TB, which requires many GPUs or many nodes.

## 6. Does the literature already have the new engine's approach

Searched specifically once (within what was read):

- **Parts that exist**: finding representatives by sublattice lookup (Weiße 2013; Wietek–Läuchli 2018); in the Hubbard model, using the direct-product structure of the up-spin and down-spin parts, combined with translation symmetry (Sharma–Ahsan 2013, zero momentum only, translation only); XDiag's distributed version transposes vectors between two orderings so that terms acting on one half need no communication (but it states explicitly that the distributed version does not yet support a symmetrized basis).
- **Parts not found**: decomposing the Hamiltonian by "a pair among three or more parts", with the spectator part taking a representative of a symmetric orbit; building only one table per orbit and folding the rest back with characters; and the argument that "this way the multiply can read and write contiguously".
- **Not read**: Isakov 2012 (Cray User Group meeting), Läuchli's two sets of lecture notes, the full texts of Olsen 1988 and Lin 1990. So the conclusion can only be "not found within what was read", not that it is new.

## 7. Old records corrected tonight along the way

- Hardware for XDiag Table 1: the original only says "one node, Xeon Platinum 8360Y, 64 threads", not dual-socket; our 11-21 summary wrote "2×".
- The 124.6 s and 509.6 s of lattice-symmetries are not in the main text, only in a figure; dimension and hardware check out.
- arXiv:2605.26261 uses only $S_z$ and runs on one 20 GB RTX 4000; the point group and B200 are arXiv:2607.17429.
- arXiv:2607.17429 does not compute "on the fly"; it stores the connection table.

## 8. How much of each paper was read

Full text: Wietek–Läuchli 2018 (arXiv:1804.05028); XDiag (arXiv:2505.02901v3, one subtask did not read the last ~30%);
Ghassemi Tabrizi–Kühne, both papers (arXiv:2605.26261, 2607.17429); lattice-symmetries (arXiv:2308.16712, HTML main text);
Läuchli–Sudan–Moessner (arXiv:1611.06990); Schnack–Schulenburg–Richter (arXiv:1806.05541); Nakano–Sakai (arXiv:2209.13105);
Wietek–Capponi–Läuchli (arXiv:2303.01585); Honecker et al. (arXiv:2601.14380, missing the last 7%); Bernaschi et al. (arXiv:2402.03920);
Schlüter–Richter–Schnack (arXiv:2206.08710); QS³ (arXiv:2107.00872); Weiße (arXiv:1210.1701); Sharma–Ahsan (arXiv:1307.7542).
Partial: DanceQ (arXiv:2407.14591, first ~75%); HΦ v3 (arXiv:2307.13222); Polfed.jl (arXiv:2605.10191); Wietek PhD thesis (arXiv:2210.03511).
Abstract only: Olsen et al. 1988; arXiv:1707.04346; arXiv:2501.01160.
The subtask reports are model output; of the paper numbers used in Sections 4 and 5 above, those I checked against the originals myself are: XDiag Tables 1 and 2, Wietek–Läuchli Table I,
and from arXiv:2607.17429 the 1013.4 s / 665.0 s / 36 h / 149.1 GB / "performs no lookups" / the sentence on DRAM utilization.
