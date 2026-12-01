# Kagome Heisenberg exact reference levels (first version, 2026-11-30)

Model: spin-1/2 nearest-neighbour Heisenberg on the kagome lattice, $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ with $J=1$, on periodic tori.
This is the first version of item B of decision D141. It lists the lowest level of every (momentum, total spin $S=0,1$) sector on the six tori computed so far. Everything was computed with su2ed (SU(2) × momentum ED) on one H100.

## 1. Contents and checks

- **Momentum.** $\theta_i=\mathbf k\cdot\mathbf a_i$ with $\mathbf a_1,\mathbf a_2$ at 60°; the tables give $\theta/\pi$.
  - Γ: $\theta=0$.
  - M: $2\theta\equiv0$.
  - K: $\theta/\pi=(2/3,4/3)$ or $(4/3,2/3)$.
  - Each momentum star is listed by at least one representative; the other momenta of the star have the same levels.
- **Tori.** Labels follow Läuchli, Sudan, Sørensen, PRB 83, 212401 (2011) (L11). A1 and A2 are the period vectors in kagome Bravais-lattice coordinates.
- **Checks.** On every torus the ground-state energy $E_0$ and the triplet gap agree with the known values. These come from L11 and from our own $S_z$ ED (section 3 of the 2026-11-29_su2ed report). For 36a/b/c the known $E_0$ is given only to 9 decimals.
- **Point group.** On 36d the Γ sector was also resolved by point group (reference implementation su2ed_pg.py, a test run); see section 3.
- **Reproduce.** `python3 make_table.py` regenerates `levels.json` and the tables below from `logs/`.

## 2. Summary table and levels per torus

| torus | N | A1, A2 | E0 | E0/N | triplet gap | known E0 / gap | job |
|---|---|---|---|---|---|---|---|
| 24 | 24 | [1, 2], [-3, 2] | -10.589965547014 | -0.4412485645 | 0.207828742 | -10.589965547014 / 0.207828742 | 4741465 |
| 30 | 30 | [2, 1], [-2, 4] | -13.154318948468 | -0.4384772983 | 0.152855536 | -13.15431894847 / 0.1528555364 | 4741466 |
| 36a | 36 | [-2, 3], [4, 0] | -15.787874847561 | -0.4385520791 | 0.144945554 | -15.787874847 / 0.144945554 | 4741468 |
| 36b | 36 | [3, 0], [-2, 4] | -15.806927756107 | -0.4390813266 | 0.170275671 | -15.806927756 / 0.170275671 | 4741469 |
| 36c | 36 | [3, 0], [-1, 4] | -15.814334002942 | -0.4392870556 | 0.184874846 | -15.814334002 / 0.184874846 | 4741470 |
| 36d | 36 | [2, 2], [-2, 4] | -15.781555118988 | -0.4383765311 | 0.164189902 | -15.781555118990687 / 0.164189902 | 4741467 |

**24** (N = 24, A1 = [1, 2], A2 = [-3, 2])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0, 0) | Γ | 26,122 | -10.589965547014 | 0.000000000 |
| 0 | (1, 0.5) |  | 26,112 | -10.529144209687 | 0.060821337 |
| 0 | (0, 1) | M | 26,122 | -10.520917460117 | 0.069048087 |
| 0 | (0.5, 1.75) |  | 25,886 | -10.517572897226 | 0.072392650 |
| 0 | (0.5, 0.75) |  | 25,886 | -10.517572897226 | 0.072392650 |
| 1 | (0, 0) | Γ | 66,762 | -10.382136804932 | 0.207828742 |
| 1 | (0, 1) | M | 66,762 | -10.355222177930 | 0.234743369 |
| 1 | (1, 0.5) |  | 66,762 | -10.354316459884 | 0.235649087 |
| 1 | (0.5, 0.75) |  | 66,960 | -10.318983158616 | 0.270982388 |
| 1 | (0.5, 1.75) |  | 66,960 | -10.318983158615 | 0.270982388 |

**30** (N = 30, A1 = [2, 1], A2 = [-2, 4])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0.6, 0.8) |  | 970,126 | -13.154318948468 | 0.000000000 |
| 0 | (0, 0) | Γ | 968,849 | -13.151426261064 | 0.002892687 |
| 0 | (0.2, 1.6) |  | 970,126 | -13.151294442843 | 0.003024506 |
| 0 | (0.4, 1.2) |  | 968,839 | -13.149526478466 | 0.004792470 |
| 0 | (1, 0) | M | 970,136 | -13.147474110152 | 0.006844838 |
| 0 | (0.8, 0.4) |  | 968,839 | -13.146586127184 | 0.007732821 |
| 1 | (0, 0) | Γ | 2,566,926 | -13.001463412043 | 0.152855536 |
| 1 | (0.8, 0.4) |  | 2,566,926 | -12.986368120200 | 0.167950828 |
| 1 | (0.4, 1.2) |  | 2,566,926 | -12.984819597880 | 0.169499351 |
| 1 | (0.6, 0.8) |  | 2,565,639 | -12.981430596058 | 0.172888352 |
| 1 | (1, 0) | M | 2,565,639 | -12.964247757458 | 0.190071191 |
| 1 | (0.2, 1.6) |  | 2,565,639 | -12.963236219257 | 0.191082729 |

**36a** (N = 36, A1 = [-2, 3], A2 = [4, 0])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0, 0) | Γ | 39,807,434 | -15.787874847561 | 0.000000000 |
| 0 | (0.5, 1) |  | 39,799,324 | -15.770557488659 | 0.017317359 |
| 0 | (1, 0) | M | 39,807,434 | -15.767878991431 | 0.019995856 |
| 0 | (1, 0.6667) |  | 39,807,198 | -15.765625147560 | 0.022249700 |
| 0 | (0, 0.6667) |  | 39,807,198 | -15.765218277160 | 0.022656570 |
| 0 | (0.5, 1.667) |  | 39,799,098 | -15.764725230543 | 0.023149617 |
| 0 | (0.5, 0.3333) |  | 39,799,098 | -15.754709328926 | 0.033165519 |
| 1 | (0, 0) | Γ | 107,465,040 | -15.642929293547 | 0.144945554 |
| 1 | (0.5, 1.667) |  | 107,472,354 | -15.630365991513 | 0.157508856 |
| 1 | (0.5, 1) |  | 107,472,354 | -15.629887189873 | 0.157987658 |
| 1 | (1, 0) | M | 107,465,082 | -15.621477317835 | 0.166397530 |
| 1 | (1, 0.6667) |  | 107,465,082 | -15.620358009946 | 0.167516838 |
| 1 | (0, 0.6667) |  | 107,465,040 | -15.619782917907 | 0.168091930 |
| 1 | (0.5, 0.3333) |  | 107,472,354 | -15.618432323775 | 0.169442524 |

**36b** (N = 36, A1 = [3, 0], A2 = [-2, 4])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0, 0) | Γ | 39,807,434 | -15.806927756107 | 0.000000000 |
| 0 | (0, 1) | M | 39,807,434 | -15.805741212119 | 0.001186544 |
| 0 | (0.6667, 0.8333) |  | 39,799,098 | -15.781291807765 | 0.025635948 |
| 0 | (0.6667, 1.833) |  | 39,799,098 | -15.781291807764 | 0.025635948 |
| 0 | (0, 0.5) |  | 39,799,324 | -15.777873061227 | 0.029054695 |
| 0 | (0.6667, 1.333) |  | 39,807,198 | -15.758423820251 | 0.048503936 |
| 0 | (0.6667, 0.3333) |  | 39,807,198 | -15.752327432470 | 0.054600324 |
| 1 | (0, 1) | M | 107,465,082 | -15.636652084942 | 0.170275671 |
| 1 | (0, 0) | Γ | 107,465,040 | -15.631530627612 | 0.175397128 |
| 1 | (0, 0.5) |  | 107,472,354 | -15.628617010632 | 0.178310745 |
| 1 | (0.6667, 0.3333) |  | 107,465,082 | -15.624107706614 | 0.182820049 |
| 1 | (0.6667, 1.833) |  | 107,472,354 | -15.623661388363 | 0.183266368 |
| 1 | (0.6667, 0.8333) |  | 107,472,354 | -15.623661388360 | 0.183266368 |
| 1 | (0.6667, 1.333) |  | 107,465,040 | -15.613947114988 | 0.192980641 |

**36c** (N = 36, A1 = [3, 0], A2 = [-1, 4])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0, 0) | Γ | 39,807,434 | -15.814334002942 | 0.000000000 |
| 0 | (0, 1) | M | 39,807,434 | -15.802477929584 | 0.011856073 |
| 0 | (0, 0.5) |  | 39,799,324 | -15.772645906310 | 0.041688097 |
| 0 | (0.6667, 0.6667) |  | 39,807,198 | -15.772606190472 | 0.041727812 |
| 0 | (0.6667, 1.667) |  | 39,807,198 | -15.768243860681 | 0.046090142 |
| 0 | (0.6667, 1.167) |  | 39,799,098 | -15.765789569864 | 0.048544433 |
| 0 | (0.6667, 0.1667) |  | 39,799,098 | -15.753125311426 | 0.061208692 |
| 1 | (0, 1) | M | 107,465,082 | -15.629459156686 | 0.184874846 |
| 1 | (0, 0) | Γ | 107,465,040 | -15.627114235642 | 0.187219767 |
| 1 | (0.6667, 1.167) |  | 107,472,354 | -15.626533894513 | 0.187800108 |
| 1 | (0, 0.5) |  | 107,472,354 | -15.625716289414 | 0.188617714 |
| 1 | (0.6667, 1.667) |  | 107,465,082 | -15.622749971533 | 0.191584031 |
| 1 | (0.6667, 0.1667) |  | 107,472,354 | -15.620662887143 | 0.193671116 |
| 1 | (0.6667, 0.6667) |  | 107,465,040 | -15.618364711200 | 0.195969292 |

**36d** (N = 36, A1 = [2, 2], A2 = [-2, 4])

| S | θ/π | point | dim | E | E − E0 |
|---|---|---|---|---|---|
| 0 | (0, 0) | Γ | 39,815,544 | -15.781555118988 | 0.000000000 |
| 0 | (0.6667, 1.333) |  | 39,815,298 | -15.771442284169 | 0.010112835 |
| 0 | (0.3333, 1.667) |  | 39,799,098 | -15.762637839041 | 0.018917280 |
| 0 | (0.3333, 0.6667) |  | 39,799,098 | -15.762637839039 | 0.018917280 |
| 0 | (0.6667, 0.3333) |  | 39,799,098 | -15.762637839039 | 0.018917280 |
| 0 | (1, 1) | M | 39,799,324 | -15.753043844046 | 0.028511275 |
| 0 | (1, 0) | M | 39,799,324 | -15.753043844044 | 0.028511275 |
| 0 | (0, 1) | M | 39,799,324 | -15.753043844044 | 0.028511275 |
| 1 | (1, 0) | M | 107,472,354 | -15.617365217331 | 0.164189902 |
| 1 | (1, 1) | M | 107,472,354 | -15.617365217329 | 0.164189902 |
| 1 | (0, 1) | M | 107,472,354 | -15.617365217328 | 0.164189902 |
| 1 | (0.3333, 1.667) |  | 107,472,354 | -15.608411557124 | 0.173143562 |
| 1 | (0.3333, 0.6667) |  | 107,472,354 | -15.608411557124 | 0.173143562 |
| 1 | (0.6667, 0.3333) |  | 107,472,354 | -15.608411557121 | 0.173143562 |
| 1 | (0, 0) | Γ | 107,457,768 | -15.608271458470 | 0.173283661 |
| 1 | (0.6667, 1.333) |  | 107,457,768 | -15.593603991992 | 0.187951127 |


## 3. Point-group decomposition of 36d at Γ

- The little group at Γ is $C_{6v}$ (12 operations). The reference implementation stores the vector on representatives of the block-label orbits.
  - A one-dimensional irrep needs 4,349,483 stored numbers, against 39,815,544 for the momentum sector: 9.2 times fewer.
- Singlets:
  - **irrep X0**: lowest level −15.781555118805 (123 steps, 501 s). It differs from the momentum-sector ground state −15.781555118991 by 1.9e-10. The difference comes from this run's Lanczos stopping criterion, not from the method.
  - **irrep X1**: lowest level −15.739763875887 (104 steps).
- **Check on kagome 12.** For S=0 and S=1 at all four momenta, every reduced level lies in the momentum spectrum to within 1.2e-14.
- **Labels.** X0–X3 are the program's labels for the one-dimensional irreps. Their correspondence to $A_1/A_2/B_1/B_2$ is not fixed yet. Two-dimensional irreps are not in the reference implementation yet.

## 4. Next: 42 and 48 sites

**Completing the existing tori**
- Compute several levels per sector (block Lanczos or deflation).
- Label the levels by irrep through the point-group characters $\langle\psi|g|\psi\rangle$ of the eigenvectors. This needs only one Ritz vector and a few block transforms, which is cheaper than solving per irrep.

**42 sites (42a, 42b), momentum only**
- **Size and time.**
  - About $1.75\times10^9$ coefficients (14 GB) per singlet vector.
  - Extrapolating from 36 sites, one product takes about 10–20 s.
  - About 300 Lanczos steps per momentum sector, i.e. about 1–2 H100 hours.
- **Engineering needed.** So that every piece fits a 30-minute general-short job:
  - Lanczos checkpoint and restart, saving $v_k$, $v_{k-1}$, $\alpha$ and $\beta$;
  - a plan cache on disk.
- **Memory.** The engine holds two layout buffers (xl, yl), three Lanczos vectors and a T buffer of about one vector. At 42 sites that is 6 × 14 GB = 84 GB, which exceeds 80 GB.
  - The backward relayout already accumulates (`dst += src`), so a product can add into an existing vector.
  - A two-vector Lanczos ($u \leftarrow H v - \beta u$) then needs about 70 GB, which fits.
- **Plan cache.** The plan stores absolute device pointers (to xl and the reduced matrices). A cache on disk must store relative offsets and add the new base addresses on reload. Measure the 42-site plan time first: if one job can build it, no cache is needed.
- **Triplet.** About $4.7\times10^9$ coefficients (38 GB), too large for one card. It needs either point-group reduction first or a vector split over several cards.
- **Validation.** L11 gives the triplet gaps 42a 0.120425 and 42b 0.149092139.

**48 sites (4×4)**
- Singlet with the full space group: about $6.7\times10^9$ coefficients (54 GB).
- Needs an efficient point-group product: act with the $U$ matrices and the recoupling directly on representative blocks, without lifting to the whole momentum sector.
- This is design work; the plan will be written separately.
