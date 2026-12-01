# ed-compiler daytime progress (2026-11-21)

Delegation in his words: "Start the project, keep going on your own, don't stop." The reasons and raw numbers for each step are in `notes/LOG.md` §20–22, the decisions in `notes/decisions.md` D5–D6
(all "decided by assistant under the delegation"; you can overturn any of them).

## In one sentence

1. **40-site J1-J2 square lattice**: recomputed the whole table of Richter & Schulenburg 2010 (ground state and lowest triplet for 13 values of $J_2$) on one H100,
   3–12 minutes per symmetry sector. All 13 ground states agree (difference ≤ 2×10⁻⁸, mostly ~10⁻⁹); of the 13 triplets, 9 agree to within ~10⁻⁹,
   4 differ by 4.5×10⁻⁸–2.4×10⁻⁷; every cause on our side that we could think of has been ruled out (see §1.3).
2. **New: Hubbard model with full lattice symmetry** (translation, point group, arbitrary momentum, spin flip, fermion sign); CPU and GPU code are generated from the same source.
   20-site half filling (without symmetry 3.4×10¹⁰ dim, one vector 272 GB, too large for any single GPU): one sector has 2.1×10^8 dim, and one H100 gives the ground state in **20 seconds**.
   For the largest sector of Tohyama et al. 2005 on 20 sites (1,706,748,500 dim) we get **exactly the same dimension**; one H100 finishes it in **164 seconds**;
   they used 16 supercomputer nodes for 37 hours at the time.
3. Compared with XDiag on **the same sector and the same machine**, Hubbard is 3–5× faster per step (single thread), 5–8× (8 threads; 18 sites with 64 threads),
   and on a small sector with all 64 cores, 28×;
   neither side used spin flip in this comparison; with spin flip our engine halves the sector again (I did not verify whether XDiag's Electron has a corresponding option, so it is not counted).

## 1. 40-site J1-J2: reproduces Richter & Schulenburg 2010

### 1.1 What was computed
- Model: Heisenberg antiferromagnet on the square lattice, nearest neighbor $J_1=1$, next-nearest neighbor (diagonal) $J_2$:
  $H = J_1\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + J_2\sum_{\langle\langle ij\rangle\rangle}\mathbf S_i\cdot\mathbf S_j$.
  $J_2/J_1\approx0.4$–$0.6$ is the intermediate region still debated today (between Néel and stripe order there may be a spin liquid or a valence-bond solid).
- Cluster: tilted square with period vectors (6,2), (−2,6), 40 sites; the full $S_z=0$ space has 1.38×10¹¹ states.
- **sector**: the Hamiltonian commutes with translation, rotation and global spin flip, so eigenstates can be classified by "total momentum $k$ + sign under rotation (irrep) + flip parity";
  each sector is diagonalized separately, with a dimension a few hundred times smaller. The ground-state sector (Γ point, A1, flip-even) has dimension 430,909,650 —
  **identical to the $n_h$ given in the paper, digit for digit**, which shows that our symmetry treatment is exactly the same as theirs.
- **Triplet**: the lowest level with total spin $S=1$, computed in the $S_z=1$ space; at small J2 it is at $M=(\pi,\pi)$, at large J2 at $X=(\pi,0)$.

![n40](n40_j1j2_2026-11-21.png)

Figure: (a) ground-state energy per site vs $J_2$; (b) triplet gap $E_0(S=1)-E_0$. Circles are the paper's values, crosses are ours. The two coincide on the plot.

### 1.2 Results and speed
- Ground state, 13 points: all within the paper's 8th decimal place (max difference 2.2×10⁻⁸, the rest ~10⁻⁹).
- Triplet: at $M$ up to $J_2=0.55$, at $X$ from $0.6$ on — the same crossover position as in the paper.
- The command-line example with two-layer levels + structure factor (`examples/n40_j1j2_gpu.edc`) gives at $J_2=0.5$ $E_1=-19.041336387$,
  $M^2(\pi,\pi)=0.0977036$, $M^2(\pi,0)=0.0134461$; paper: $-19.0413364$, 0.097703, 0.013446.
- Per matrix-vector multiply on one H100: Γ 3.1 s, $M$ 3.8 s, $X$ 3.6 s (the morning's "walk through the group step by step" version took 37–46 s; switching to block-wise table lookup of the minimal image made it about 10× faster).
  3–12 minutes per sector.

### 1.3 Deviations of four triplets ($J_2$ = 0.2, 0.3, 0.8, 1.0)
Differences of 4.5×10⁻⁸ to 2.4×10⁻⁷ (7th–8th decimal place). I checked my own side:
| Possible cause | Check | Result |
|---|---|---|
| Lanczos not converged | convergence tolerance 10⁻¹⁵, at most 250 steps | unchanged |
| Starting vector | different random seed | unchanged (10⁻¹⁵) |
| Bug in the new representative-finding algorithm | recomputed $J_2=0.2$ with the morning's old algorithm (a completely different code path) | unchanged (10⁻¹³) |
| Missed another irrep at $M$ | computed B and E± at $M$ as well | all much higher (by more than 2) |

Also, at $J_2=0.3$ the paper's value is **higher** than ours by 2.4×10⁻⁷. Lanczos always gives an upper bound on the lowest energy of the sector, and our number is already lower than the paper's,
so the paper's entry cannot be the lowest energy of this sector. My judgment: these entries are last-digit errors in the paper's table (or come from a different convergence criterion),
with no effect on the physics; but I cannot confirm this from the paper itself, so I only record the facts and draw no conclusion.

## 2. Two corrections to the engine
- **Convergence criterion**: previously it stopped as soon as "the energy change in this step is below the tolerance"; now this must hold for 3 consecutive steps, so that a temporary plateau cannot fool Lanczos.
- After the change one test failed (N=10, two levels per sector, off by 0.17): in very small sectors Lanczos runs until steps = dimension, and rounding errors produce "ghost"
  duplicate levels, which were reported as the second level. Fix: sectors with ≤ 400 dim are diagonalized densely (exact). All GPU tests rerun and pass (worst 6×10⁻¹⁵).

## 3. New: Hubbard model + full lattice symmetry (`edc_hubbard_sym.py`)

### 3.1 Why
The second mainstream model on the scoreboard. Without lattice symmetry, 20 sites at half filling do not fit on any single GPU; with symmetry, one sector is only 1/160 of that.
The fermion-sign handling is also the basis for momentum-space (band-projected) Hamiltonians later.

### 3.2 Principle (derived from first principles, two points)
- **Fermion sign**: order all operators as "all spin-up first, then all spin-down, each by site index". A symmetry operation $g$ (a site permutation) maps $c^\dagger_a$ to
  $c^\dagger_{g(a)}$, and restoring the order gives an extra sign $\sigma(g,S)=(-1)^{\#\{a<b\in S:\ g(a)>g(b)\}}$ (the parity of the number of pairs of occupied sites whose order $g$ reverses).
  Sector basis $|r\rangle\propto\sum_g\chi(g)^*U(g)|r\rangle$, matrix element
  $\langle r'|H|r\rangle = h\,\sigma(g,s)\,\chi(g)\sqrt{|{\rm Stab}\,r'|/|{\rm Stab}\,r|}$, where $g$ maps the state $s$ after the hop to its representative $r'$.
- **Find the representative separately per spin**: the representative of a state $(u,d)$ is the smallest of all its images (the up-spin string is compared first). So the up-spin string of the representative must be the smallest string in the orbit of $u$ itself
  — this can be **looked up in a precomputed table** (for each up-spin string, store the "orbit-minimal string" and one group element $g_0$ that reaches it). What remains is to find the smallest down-spin string within the stabilizer subgroup of that minimal string
  (almost always just the identity). Previously all 160–320 group elements had to be tried; now it is a few table lookups.
  The representative table shrinks accordingly: only "up-spin orbit-minimal strings × all down-spin strings" is stored; for 20 sites that is a 55 MB bitmap (the full space would need 4.3 GB).
- Last optimization: "group element × down-spin string index → image index + sign bit" is also made into a table (20 sites: 59 MB); the inner loop has no bitwise permutations or sign loops left.

### 3.3 Validation
- Independent reference implementation (pure numpy; the hopping signs and the signs of $U(g)$ are written with a different algorithm; sector basis vectors are obtained by applying the projector directly).
  With rotations only (all one-dimensional representations), the spectra of all sectors combined = the spectrum of the full space (≤ 2.5×10⁻¹³); with the full point group, the dimension and the lowest two levels of every sector
  agree: CPU ≤ 6.7×10⁻¹³, GPU ≤ 8.7×10⁻¹³. Clusters N = 8, 10, 12, various fillings, including complex momenta and $N_\uparrow\neq N_\downarrow$.
- 4×4 half filling: agrees with the old GPU engine that **uses no symmetry at all** (1.66×10^8 dim, completely different code) to within 8×10⁻¹²; with XDiag to within 6.5×10⁻¹²;
  XDiag gets 1,297,076 dim in the same sector without spin flip = our flip-even 650,759 + flip-odd 646,317.
- 4×4 at $k=(\pi/2,0)$, A1: dimension 5,178,144 = the largest 4×4 sector given in the paper by Tohyama et al.; 20 sites at $K=(4\pi/5,2\pi/5)$: dimension
  1,706,748,500 = the largest 20-site sector they give.

### 3.4 Results
| Cluster | U | sector | dim | E0 | one H100 |
|---|---|---|---|---|---|
| 4×4 half filling | 4 | Γ A1 flip-even | 650,759 | −13.6218548212 (per site −0.8513659) | 0.9 ms/step, 0.1 s |
| 4×4 half filling | 8 | Γ A1 flip-even | 650,759 | −8.4688750142 (−0.5293047) | |
| 20-site half filling | 4 | Γ B flip-even (ground state) | 213,380,189 | −18.3163669275 (−0.9158183) | 0.29 s/step, ~20 s (measured on a Γ A1 sector of the same size) |
| 20-site half filling | 10 | $K=(4\pi/5,2\pi/5)$, translation only | 1,706,748,500 (complex) | −8.0202079805 | 1.0 s/step, 164 s |

At U = 8 the ground state is also in Γ B flip-even, E0 = −10.8283263643; the lowest state at $M=(\pi,\pi)$ is B flip-odd (at U = 4 it lies 0.264 above the ground state, at U = 8 0.190),
the antiferromagnetic "tower of states". The full table of 16 sectors is in LOG §22. The 20-site ground state is −1 (B) under rotation, while the Heisenberg ground state on the same cluster is +1 (A1). This is not a bug:
on singly occupied states $U(g)$ = "parity of the permutation" × "permutation of the spins", and C4 is an odd permutation on this 20-site cluster (2 fixed points, 1 2-cycle, 4 4-cycles),
while on 4×4 it is an even permutation — and the 4×4 Hubbard ground state is indeed in A1.

### 3.5 Speed: comparison with XDiag
Same 4×4 sector (Γ A1, 128 group elements, without flip, 1,297,076 dim), Mac:
| Per Lanczos step (incl. vector operations) | 1 thread | 8 threads |
|---|---|---|
| XDiag 0.6 | 0.764 s | 0.215 s |
| ours | 0.149 s (5.1×) | 0.030 s (7.2×) |

The energies of the two agree to within 6.5×10⁻¹²; 62 vs 65 steps (different convergence criteria).

One 64-core the cluster node (Xeon Gold 6548Y+), per Lanczos step:
| sector | threads | XDiag | ours | ratio |
|---|---|---|---|---|
| 4×4, 1,297,076 dim | 1 | 1.608 s | 0.472 s | 3.4× |
| 4×4 | 8 | 0.326 s | 0.069 s | 4.7× |
| 4×4 | 64 | 0.316 s | 0.011 s | 28× |
| 18 sites (3,3), 16,421,304 dim | 64 | 1.127 s | 0.142 s | 7.9× |

On small sectors XDiag hardly gets faster from 8 to 64 threads; ours keeps getting faster. The 18-site energies of the two agree (−17.25239368685).
The 20-site ground-state sector (2.1×10^8 dim) can also be computed on one 64-core node: 4.3 s per step, 4.6 minutes in total, energy agrees with the GPU to within 3×10⁻¹⁴; the H100 is about 15× faster.

Today's speedup of the Hubbard engine itself: Mac per multiply 97 → 29 ms, H100 3.2 → 0.9 ms (4×4), 1.26 → 0.29 s (20 sites),
from three steps: precomputing the sign of $g_0$ on the up-spin string, skipping the identity, and turning images and signs into a table; plus computing the spin-flip branch only when it can be smaller.
Before each step I first measured where the time goes (sign loop 37%, group action 17%).

## 4. Resources
- the cluster (from last night until now, 66 jobs): about 15 H100-hours, 64 core-hours, all in general-gpu and general-short; none of your 128 general-cpu
  cores were taken, and your queued stage14p job was not touched.

## 5. What I continue with next (under the delegation)
1. 20-site Hubbard: pair binding energy for two-hole doping (18 electrons) $\Delta_b=E(N-2)+E(N)-2E(N-1)$, a classic problem of 4×4 / 20-site ED;
   now under one minute per sector.
2. Hubbard speed: look again at where the time goes on the GPU; complete the 64-core comparison with XDiag on the cluster.
3. Apply today's "table lookup + representative finding by segment" idea to the spin engine too, to see whether 40 sites can get faster and whether 42–44 sites become reachable.

## 6. Needs your decision (not urgent)
- **Reason for D1 (project start)**: you have not written it yet. Should this project be exempt from the reason, like QGT and magrld?
- **Next major direction** (pick one of three, or rank them):
  - (a) DMRG stage (the c in your earliest "start from a, then c"). Cost: new measurements and prototypes, at least several days; gain: directly addresses your original question "no speedup beyond 8 cores".
    My last measurement showed little room for DMRG from better compilation alone (already within 1.3–1.7× of the hardware limit); what has to change is the algorithm itself (sequential sweeps, SVD).
  - (b) GPU ED for momentum-space (band-projected) Hamiltonians, e.g. of the moiré fractional Chern insulator kind. Cost: a new matrix-element structure; gain: such calculations are very mainstream now,
    and today's fermion-sign part can be used directly. But it is close to your FCI project, and you said benchmarks should not use FCI, so this is your call.
  - (c) Keep deepening the current ED (larger clusters, multi-GPU, more models) until it can be written up as a methods paper.
  - My recommendation: first (c) for one week until it can be written up, because today's results (faster than XDiag on the same sector, one GPU doing sectors that used to need a supercomputer) already form the seed of a methods paper;
    then (a).

When you reply, please write one sentence with your own reason (e.g. "pick c, because ..."); if you cannot write one right away, read §3.2 and LOG §22 first, then decide.
