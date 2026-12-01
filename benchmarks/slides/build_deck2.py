#!/usr/bin/env python3
"""Version 2 of the ED-compiler comparison deck: message titles, intuitive ED/DMRG/CPU-GPU slides, package backgrounds and full
references on every slide that cites a paper, a 'where our speed comes from' and a 'space for time' slide, the summer tools, and two
closing context slides (why ED still runs on CPUs; how large ED goes).  Numbers: research/ed-compiler-benchmarks/BENCHMARK.md and
summary/2026-11-22_methods-comparison.md; references read from the arXiv abstract pages on 2026-11-28."""
import sys, os
from math import comb
from deck_helpers import *          # prs, colours, text, slide, bars, lines, stat, caption, Inches, Pt, RGBColor, PP_ALIGN, ...
from pptx.enum.shapes import MSO_SHAPE

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
CARD = RGBColor(0xF3, 0xF6, 0xF8)


def about(s, x, y, w, h, title, lines_):
    """Grey background box: who the other package is (first mention)."""
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06; sh.fill.solid(); sh.fill.fore_color.rgb = CARD; sh.line.fill.background(); sh.shadow.inherit = False
    text(s, x + 0.25, y + 0.2, w - 0.5, 0.45, title, size=17, bold=True)
    text(s, x + 0.25, y + 0.72, w - 0.5, h - 0.9, lines_, size=15, color=MUTED)


def pair(s, x, y, w, h, head, cats, vals, fmt, hi):
    """One small comparison: a bold header, then their bar (grey) and ours (blue) on their own linear scale."""
    text(s, x, y, w, 0.38, head, size=16, bold=True)
    bars(s, x, y + 0.38, w, h - 0.38, cats, [('time', vals, OURS)], fmt, log=False, lo=0, hi=hi, legend=False,
         point_colors=[OTHER, OURS], axis=False, gap=40, label_size=15)


def refs(s, items, y=6.62, h=0.85):
    text(s, 0.6, y, 12.1, h, [(('[%d] ' % (i + 1), {'bold': True}), (t, {})) for i, t in enumerate(items)], size=11, color=MUTED)


def card(s, x, y, w, h, big, head, sub, color=OURS):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06; sh.fill.solid(); sh.fill.fore_color.rgb = CARD; sh.line.fill.background(); sh.shadow.inherit = False
    text(s, x + 0.25, y + 0.18, w - 0.5, 0.75, big, size=34, bold=True, color=color)
    text(s, x + 0.25, y + 0.98, w - 0.5, 0.4, head, size=17, bold=True)
    text(s, x + 0.25, y + 1.42, w - 0.5, h - 1.5, sub, size=14, color=MUTED)


R_XDIAG = 'A. Wietek et al., "XDiag: Exact Diagonalization for Quantum Many-Body Systems", SciPost Phys. Codebases 70 (2026), arXiv:2505.02901.'
R_WL = 'A. Wietek and A. M. Läuchli, "Sublattice coding algorithm and distributed memory parallelization for large-scale exact diagonalizations of quantum many-body systems", Phys. Rev. E 98, 033309 (2018), arXiv:1804.05028.'
R_LS = 'T. Westerhout and B. L. Chamberlain, "Implementing scalable matrix-vector products for the exact diagonalization methods in quantum many-body physics", arXiv:2308.16712 (2023).'
R_GTK = 'S. Ghassemi Tabrizi and T. D. Kühne, "GPU-accelerated finite-temperature Lanczos method for Heisenberg spin systems with non-Abelian permutation symmetries", arXiv:2607.17429 (2026).'
R_GTK1 = 'S. Ghassemi Tabrizi and T. D. Kühne, "GPU-accelerated finite-temperature Lanczos method for spin Hamiltonians", Comput. Phys. Commun. 331, 110517 (2027), arXiv:2605.26261.'
R_B2 = 'H. Zhai et al., "Block2: a comprehensive open source framework to develop and apply state-of-the-art DMRG algorithms in electronic structure and beyond", J. Chem. Phys. (2023), doi:10.1063/5.0180424, arXiv:2310.03920.'
R_IT = 'M. Fishman, S. R. White, and E. M. Stoudenmire, "The ITensor Software Library for Tensor Network Calculations", SciPost Phys. Codebases 4 (2022), arXiv:2007.14822.'
R_SCIPY = 'P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python", Nature Methods 17, 261 (2020), arXiv:1907.10121.'
R_TENPY = 'J. Hauschild and F. Pollmann, SciPost Phys. Lect. Notes 5 (2018), arXiv:1805.00055; J. Hauschild et al., "Tensor Network Python (TeNPy) version 1", SciPost Phys. Codebases 41 (2024), arXiv:2408.02010.'
R_LSM = 'A. M. Läuchli, J. Sudan, and R. Moessner, "The S=1/2 Kagome Heisenberg Antiferromagnet Revisited", Phys. Rev. B 100, 155142 (2019), arXiv:1611.06990.'
R_NS = 'H. Nakano and T. Sakai, "Large-Scale Numerical-Diagonalization Study of the Shastry-Sutherland Model", JPS Conf. Proc. 38, 011166 (2023), arXiv:2209.13105.'

# 1 ---------------------------------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
text(s, 0.9, 1.6, 11.5, 1.2, 'ED compiler: how fast is it?', size=46, bold=True)
text(s, 0.9, 2.75, 11.5, 0.6, 'Exact diagonalization and DMRG, compared with other packages on CPU and GPU', size=20, color=MUTED)
stat(s, 0.9, 4.15, 3.6, '14×', 'vs XDiag, same CPU node')
stat(s, 4.9, 4.15, 3.6, '11×', 'vs ITensor, same H100')
stat(s, 8.9, 4.15, 3.6, '2.0×', 'our own DMRG, this week', color=ACC)
text(s, 0.9, 6.55, 11.5, 0.4, 'Zhengyue Chen · Ran Lab · November 28, 2026', size=15, color=MUTED)
s.notes_slide.notes_text_frame.text = ('14x: kagome 36 Gamma block, time per Lanczos step 4.18 s (XDiag 0.6) vs 0.291 s, same 64-core the cluster node type. '
    '11x: YC6 60 spins D=2400, ITensorMPS.jl CUDA 646.2 s vs ours 56.6 s on one H100. 2.0x: 48-site SU(2) torus D 3000->4000, 4755 s -> 2382 s.')

# 2 ---------------------------------------------------------------------------------------------------------- ED
s = slide('ED: keep every amplitude, exactly',
          'Dimensions: C(N, N/2) states with S_z = 0 (36 spins: 9.1e9, 73 GB per vector in double precision); one block with all lattice '
          'symmetries and spin flip is roughly C(N, N/2)/(8 N) for kagome tori with the full point group (N/3 translations x 12 point operations x 2; kagome 48: 8.4e10, as quoted by Wietek & Laeuchli; C(N, N/2)/(24 N) is the triangular lattice).  Lanczos: ~100-500 products H|psi>.')
text(s, 0.6, 1.12, 12.1, 0.9, [
    'The wavefunction is a list of all spin configurations: 36 spins → 9 billion numbers.',
    'Symmetry cuts the list into blocks; Lanczos only multiplies H × vector inside one block, a few hundred times.'], size=17, color=MUTED)
s.shapes.add_picture(os.path.join(HERE, 'ed_blocks.png'), Inches(0.8), Inches(2.25), height=Inches(4.5))
lines(s, 6.2, 2.1, 6.6, 4.75, [str(n) for n in [12, 18, 24, 30, 36, 42, 48]],
      [('all states with S_z = 0', [comb(n, n // 2) for n in [12, 18, 24, 30, 36, 42, 48]], OTHER),
       ('one symmetry block', [comb(n, n // 2) / (8 * n) for n in [12, 18, 24, 30, 36, 42, 48]], OURS)],
      lo=1, hi=1e14, axis_title='number of states (log scale)', cat_title='number of spins N')

# 3 ---------------------------------------------------------------------------------------------------------- DMRG
s = slide('DMRG: D sets how much entanglement fits',
          'Energy error vs D: kagome YC6 cylinder, 60 spins, S_z = 0, K = 0, our GPU layer DMRG (dmrg-solve), a test run.  The entanglement '
          'entropy across any cut of an MPS is at most log D; 2D systems need D growing exponentially with the width (area law).')
text(s, 0.6, 1.12, 12.1, 0.9, [
    'A chain of D×D matrices instead of all amplitudes. Bigger D lets more entanglement cross a cut (S ≤ log D).',
    'More D → more accurate; time grows like D³, memory like D². Wide 2D cylinders need large D.'], size=17, color=MUTED)
s.shapes.add_picture(os.path.join(HERE, 'mps_chain.png'), Inches(0.7), Inches(2.7), width=Inches(6.0))
lines(s, 7.0, 2.1, 5.8, 4.6, ['300', '600', '1200', '2400'],
      [('energy error', [3.31e-3, 6.49e-4, 1.13e-4, 1.23e-5], OURS)], lo=1e-5, hi=1e-2,
      axis_title='energy error (J, log scale)', cat_title='bond dimension D', legend=False, fmt='0.0E+0')
caption(s, '60-spin kagome cylinder, one H100: 8× larger D, 270× smaller error')

# 4 ---------------------------------------------------------------------------------------------------------- CPU vs GPU
s = slide('CPU vs GPU: many fast workers, small desk',
          'Same DMRG state (kagome YC6 60 spins, S_z = 0, K = 0), one closing sweep: CPU engine 32 threads on a 64-core Xeon Gold 6548Y+ node '
          '(<node>) vs H100 (<node>), a test run / 4680350.  Matrix-product throughput at D = 2400: CPU 319 GFLOP/s, H100 5328 GFLOP/s.  '
          'CPU node memory: Slurm RealMemory 928,415 MB.',
          'A CPU node is a few strong workers with a huge warehouse; a GPU is thousands of fast workers with a small desk.')
bars(s, 0.6, 1.85, 7.4, 4.9, ['D = 1200  (25×)', 'D = 2400  (54×)'],
     [('64-core CPU node', [114.40, 464.84], OTHER), ('one H100', [4.58, 8.63], OURS)],
     'General" s"', log=False, lo=0, hi=550, axis_title='one DMRG sweep (s)')
stat(s, 8.7, 2.1, 4.2, '25–54×', 'faster DMRG sweep on the GPU')
stat(s, 8.7, 3.55, 4.2, '17×', 'more TFLOP/s achieved (5.3 vs 0.3)', color=MUTED)
stat(s, 8.7, 5.0, 4.2, '80 GB', 'GPU memory (CPU node: ~0.9 TB)', color=ACC)

# 5 ---------------------------------------------------------------------------------------------------------- memory
s = slide('Memory decides how big we can go',
          'Left: one vector = states x bytes: kagome 36 (2,2),(-2,4) Gamma block 63,044,766 x 8 B; chain 40 block 1,723,176,308 x 8 B; chain 42 '
          'block 6,407,924,300 x 4 B (FP32); kagome 48 block 8.4e10 x 8 B = 672 GB (C(48,24)/384; Wietek-Laeuchli 2018 quote 8.4e10).  Lanczos keeps 2-3 vectors.  Right: '
          'device memory-pool peak, YC6 60 spins, dmrg-solve, a test run.',
          'ED: 2–3 vectors must sit on the card, so 48 spins needs several GPUs. DMRG: memory grows like D², D = 2400 fills 80 GB.')
bars(s, 0.6, 1.85, 6.4, 4.9, ['kagome 36 block', 'chain 40 block', 'chain 42 block (FP32)', 'kagome 48 block', 'one H100 card'],
     [('one vector (GB)', [0.50, 13.8, 25.6, 672, 80], OURS)], 'General" GB"', log=False, lo=0, hi=780, legend=False,
     point_colors=[OURS, OURS, OURS, OTHER, ACC], axis_title='ED: one vector (GB)')
lines(s, 7.3, 1.85, 5.5, 4.9, ['300', '600', '1200', '2400'],
      [('DMRG on the GPU', [1.13, 7.20, 33.4, 76.1], OURS), ('80 GB card', [80, 80, 80, 80], ACC, True)],
      log=False, lo=0, hi=90, axis_title='GPU memory (GiB)', cat_title='bond dimension D', fmt='General')

# 6 ---------------------------------------------------------------------------------------------------------- where speed comes from
s = slide('Where our speed comes from (and the memory we save)',
          'Faster: GPU 25-54x per DMRG sweep, H100 vs CPU; stored tables 2.1x (24-spin kagome, 87.9 vs 42.5 ms per H v, '
          'a test run) and 2.2x (kagome 36 FTLM on one H100, 508 vs 236 s); this week 2.0x (48-site SU(2) torus D = 4000 full step, 4755 s '
          'a test run -> 2382 s a test run).  Less memory: symmetry 36 sites, 9.1e9 states with S_z = 0 vs blocks of 2e7-4e8 '
          '(methods-comparison 2026-11-22), i.e. 23-455x; SU(2) D = 4000 multiplets = 16,288 states (4.07x); FP32 vectors 2x (chain 42 block '
          '6,407,924,300 states on one card, pool 61.4 GiB); this week peak 68.4 -> 56.9 GiB (1.20x).  Generated code (one compiled kernel per '
          'lattice and symmetry) is part of every measured run and has no separate number.',
          'Each bar: how many times faster, or how many times less memory, with that idea than without it.')
range_bars(s, 0.6, 1.75, 6.0, 4.85, ['Everything on one GPU', 'Stored tables', "This week's DMRG work"],
           [25, 2.1, 2.0], [54, 2.2, 2.0], ['25–54×', '2.1–2.2×', '2.0×'], OURS, LIGHT, 'Faster', 'times faster', lo=0, hi=65, log=False)
range_bars(s, 6.85, 1.75, 6.0, 4.85, ['Lattice symmetry', 'SU(2) multiplets', 'Single precision', "This week's DMRG work"],
           [23, 4.07, 2.0, 1.2], [455, 4.07, 2.0, 1.2], ['20–450×', '4×', '2×', '1.2×  (−11 GB)'], ACC, ACC_LIGHT,
           'Less memory', 'times less memory', lo=0, hi=550, log=False)
caption(s, 'Light part of a bar: the range over lattices and sizes')

# 7 ---------------------------------------------------------------------------------------------------------- space for time
s = slide('Space for time: why a stored table is faster',
          '24-spin kagome YC6, 2S_z = 0, one CPU thread (<node>, a test run): on the fly 87.9 ms per H v, stored connections 42.5 ms with a '
          '247 MiB table (the vector is 2,704,156 x 8 B = 21.6 MB).  kagome 36 FTLM on one H100: 508 s on the fly vs 236 s stored (2026-11-22).  '
          'When the table does not fit, edc stores part of it (stored=partial).',
          'Finding the symmetry representative is the slow step. Do it once, keep the answer, and every step just reads memory.')
s.shapes.add_picture(os.path.join(HERE, 'store_vs_fly.png'), Inches(0.6), Inches(1.85), height=Inches(4.75))
pair(s, 7.0, 1.85, 5.8, 2.3, '24 spins, one H·v:  2.1× faster', ['computed on the fly', 'stored table'], [87.9, 42.5], 'General" ms"', 110)
pair(s, 7.0, 4.3, 5.8, 2.3, 'kagome 36 FTLM:  2.2× faster', ['computed on the fly', 'stored table'], [508, 236], 'General" s"', 640)
caption(s, 'Cost: memory. 24 spins: the table is 247 MiB, about 11 vectors')

# 8 ---------------------------------------------------------------------------------------------------------- vs XDiag
s = slide('Same CPU node: 8–24× faster than XDiag',
          'Time per Lanczos step, same symmetry block, same ground-state energy, 64-core Xeon Gold 6548Y+ node, 64 threads.  chain 36 and square 6x6 '
          '(k = 0): a test run / 4643627 / 4643628 (2026-11-21).  triangular 36 and kagome 36 Gamma, all symmetries: a test run vs XDiag 0.6 '
          '(2026-11-22).  Setup: XDiag 652 s / 258 s, ours 2.6 s / 3.9 s.')
text(s, 0.6, 1.12, 12.1, 0.5, 'Same machine, same symmetry block, same energy. Setup also takes seconds instead of minutes.', size=17, color=MUTED)
bars(s, 0.6, 1.75, 8.0, 4.75, ['chain 36  (9×)', 'square 6×6  (10×)', 'triangular 36  (24×)', 'kagome 36  (14×)'],
     [('XDiag 0.6', [5.434, 15.21, 2.81, 4.18], OTHER), ('ED compiler', [0.635, 1.567, 0.115, 0.291], OURS)],
     'General" s"', log=False, lo=0, hi=17, axis_title='time per Lanczos step (s)')
about(s, 8.9, 1.75, 3.85, 4.75, 'XDiag (2025)', [
    'Open-source ED library: C++ core, Julia wrapper, by Wietek and coworkers [1].',
    'Symmetry-adapted bases; distributed memory on thousands of CPU cores.',
    'Grew out of the sublattice-coding method of Wietek & Läuchli (2018) [2].'])
refs(s, [R_XDIAG, R_WL])

# 9 ---------------------------------------------------------------------------------------------------------- vs published
s = slide('One GPU vs published CPU runs: 100–500× less time',
          'Same Hamiltonian and symmetry block (periodic Heisenberg chain, zero momentum + reflection).  Published: XDiag table 1 (one node, Xeon '
          'Platinum 8360Y, 64 threads): 7.60 s and 131 s per step; lattice-symmetries (2x EPYC 7H12, 128 cores): 124.6 s per product, read from a '
          'figure.  Ours: one H100, a test run.  Different hardware: time for the same problem, not a pure method comparison.')
text(s, 0.6, 1.12, 12.1, 0.5, 'Their numbers are from the papers, on CPU nodes; ours on one H100. Different hardware, same problem.', size=17, color=MUTED)
for k, (head, v) in enumerate([('chain 36:  290× less time', [7.60, 0.026]), ('chain 40:  127× less time', [131, 1.03]),
                                ('chain 40 with spin flip:  500× less time', [124.6, 0.25])]):
    pair(s, 0.6, 1.75 + 1.6 * k, 8.0, 1.5, head, ['published (CPU node)', 'ED compiler (one H100)'], v, 'General" s"', v[0] * 1.3)
about(s, 8.9, 1.75, 3.85, 4.75, 'The published runs', [
    'XDiag paper [1]: one 64-thread node.',
    'lattice-symmetries (Westerhout & Chamberlain, 2023) [2]: distributed ED products written in Chapel, 128 cores.'])
refs(s, [R_XDIAG, R_LS])

# 10 --------------------------------------------------------------------------------------------------------- FTLM
s = slide('Same GPU: 6.8× faster finite-temperature Lanczos',
          'FTLM benchmark of arXiv:2607.17429 (kagome 36 (2,2), M = 0, 30 blocks, R = 8, 60 Lanczos steps), their program on the same H100: '
          '1616.21 s.  Ours: 236 s with stored tables, 508 s on the fly (2026-11-22).  Their paper reports 1013 s (FP32) and 665 s '
          '(FP16) on a larger B200.')
text(s, 0.6, 1.12, 12.1, 0.5, 'Thermodynamics of the 36-site kagome (30 symmetry blocks), their code and ours on the same H100.', size=17, color=MUTED)
bars(s, 0.6, 1.75, 8.0, 4.75, ['their code', 'ours, on the fly  (3.2×)', 'ours, stored tables  (6.8×)'],
     [('time (s)', [1616, 508, 236], OURS)], 'General" s"', log=False, lo=0, hi=1800, legend=False,
     point_colors=[OTHER, OURS, OURS], axis_title='total time (s)')
about(s, 8.9, 1.75, 3.85, 4.75, 'Ghassemi Tabrizi & Kühne', [
    'GPU finite-temperature Lanczos (MATLAB/CUDA) for spin models, first for workstations (2026) [2].',
    'Now with full space-group symmetry on one B200 GPU, up to the 5×8 square lattice [1].'])
refs(s, [R_GTK, R_GTK1])

# 11 --------------------------------------------------------------------------------------------------------- vs block2
s = slide('CPU DMRG vs block2, both SU(2): equal on one core, block2 1.5× on 8',
          'Kagome YC6 cylinder, 60 spins, singlet, time until the energy error is below 1e-4 J.  Our (j, k) SU(2) layer DMRG with the '
          'two-GEMM block contraction (su2_dmrg.py + su2_gemm.py, 450 multiplets) against block2 SU(2) (M = 700).  One thread on the Mac: '
          'ours 93 s, block2 113 s (to 3e-4: 74 / 63 s).  8 cores of a Xeon node: block2 167-179 s, ours 251-258 s (research/(internal)
          'results/2026-11-24_b2-vs-jk/README.md).  Our block loop is Python on one thread; two warm-up sweeps are 40 of the 93 s.  '
          'Earlier comparison with our U(1) layer engine (a test run, 32 threads): singlet block2 3.9x faster, triplet ours 5x faster '
          '(775 vs 3871 s), both sectors ours 3.1x.')
text(s, 0.6, 1.12, 12.1, 0.5, 'Same ingredients: SU(2) multiplets, two matrix products per block. block2 runs its block loop on all cores; ours on one.', size=17, color=MUTED)
bars(s, 0.6, 1.75, 8.0, 4.75, ['one core (Mac)', '8 cores (Xeon node)'],
     [('block2 SU(2)', [113, 173], OTHER), ('ED compiler SU(2)', [93, 254], OURS)],
     'General" s"', log=False, lo=0, hi=300, axis_title='singlet to 10⁻⁴ J (s); 8 cores: middle of two runs')
about(s, 8.9, 1.75, 3.85, 4.75, 'block2 (2023)', [
    'Open-source DMRG framework from Garnet Chan\'s group (Caltech) [1].',
    'C++ with a Python interface; quantum chemistry and lattice models; uses SU(2) spin symmetry.'])
refs(s, [R_B2])

# 12 --------------------------------------------------------------------------------------------------------- vs ITensor
s = slide('Same GPU: 11× faster than ITensor, with a lower energy',
          'Kagome YC6 cylinder, 60 spins, S_z = 0, D = 2400, same H100.  ITensorMPS.jl (dense, CUDA, retuned schedule): 646.2 s, E = -26.6445034634 '
          '(logs/21_itensor_D2400.log).  Ours (layer DMRG dmrg-move): 56.6 s, E = -26.64454775 (dmrg-gpu-r3/table.md).')
text(s, 0.6, 1.12, 12.1, 0.5, 'Kagome cylinder, 60 spins, D = 2400, one H100 for both. Lower energy = better.', size=17, color=MUTED)
bars(s, 0.6, 1.75, 8.0, 4.75, ['ITensor (CUDA)', 'ED compiler  (11×)'], [('time (s)', [646.2, 56.6], OURS)], 'General" s"',
     log=False, lo=0, hi=750, legend=False, point_colors=[OTHER, OURS], axis_title='time (s)')
about(s, 8.9, 1.75, 3.85, 4.75, 'ITensor (2020)', [
    'Tensor-network library by Fishman, White & Stoudenmire [1]; Julia (and C++).',
    'Widely used for DMRG; runs on GPUs through CUDA. Here: dense tensors, no symmetry.',
    'Energy: ours −26.64455, ITensor −26.64450.'])
refs(s, [R_IT])

# 13 --------------------------------------------------------------------------------------------------------- summer tools
s = slide("This summer's tools vs ED compiler",
          '24-spin kagome YC6 cylinder, 2S_z = 0, one Xeon Gold 6548Y+ node (<node>).  ED, one thread: SciPy CSR + eigsh 75.7 s (579 H v) vs ours '
          '5.8 s (112 H v); per H v 58.7 vs 42.5 ms.  DMRG, eight threads, time to 1e-8: TeNPy two-site chi = 1200 95.9 s vs ours D = 600 4.6 s (jobs '
          '4685221, 4685299; results/2026-11-24_summer-vs-edc/table.md, titled "Summer methods against ed-compiler").  Summer cuprate project '
          '(research-agents/Hubbard-model-hamiltonian): SciPy sparse Lanczos on Cu4O12 / Cu6 clusters, largest doped sector 201,376 states.')
text(s, 0.6, 1.12, 12.1, 0.5, 'SciPy and TeNPy, the tools of the summer cuprate work, on a 24-spin kagome cylinder, same node.', size=17, color=MUTED)
bars(s, 0.6, 1.75, 4.0, 4.75, ['SciPy', 'ED compiler'], [('ED, 1 thread (s)', [75.7, 5.8], OURS)], 'General" s"', log=False, lo=0, hi=90,
     legend=False, point_colors=[OTHER, OURS], axis_title='ED, one thread (s)')
bars(s, 4.75, 1.75, 4.0, 4.75, ['TeNPy', 'ED compiler'], [('DMRG, 8 threads (s)', [95.9, 4.6], OURS)], 'General" s"', log=False, lo=0, hi=110,
     legend=False, point_colors=[OTHER, OURS], axis_title='DMRG to 10⁻⁸ (s)')
about(s, 8.9, 1.75, 3.85, 4.75, 'Summer cuprate work', [
    'Cu₄O₁₂ / Cu₆ clusters with SciPy sparse Lanczos [1]: sectors up to 2×10⁵ states.',
    'ED compiler: one H100 handles blocks of 6×10⁹ states.',
    'TeNPy [2]: Python MPS library.'])
refs(s, [R_SCIPY, R_TENPY])

# 14 --------------------------------------------------------------------------------------------------------- this week
s = slide('This week: our own DMRG, 2× faster',
          '48-site kagome torus, SU(2) layer DMRG, the step D 3000 -> 4000 (4 expansion + 12 closing sweeps) from the same saved state.  Production '
          '2026-11-26: solves 1946 s, moves 1404 s, environments 1400 s, total 4755 s, pool peak 68.4 GiB.  main 2026-11-28: '
          '1281 / 796 / 300 s, total 2382 s, 56.9 GiB.  Final energies -20.83661287 vs -20.83661368.',
          '48-site kagome torus, D = 4000: same energy, half the time, 11 GB less GPU memory.')
bars(s, 0.6, 1.85, 8.6, 4.9, ['Nov 26', 'Nov 28'],
     [('solve', [1946, 1281], OURS), ('moves', [1404, 796], LIGHT), ('environments', [1400, 300], OTHER)],
     '0', log=False, lo=0, hi=5000, stacked=True, gap=45, axis_title='time for the D = 4000 step (s)')
stat(s, 9.7, 2.3, 3.3, '2.0×', '4755 s → 2382 s, whole step')
stat(s, 9.7, 3.9, 3.3, '−11 GB', 'GPU memory (68 → 57 GB)', color=ACC)

# 15 --------------------------------------------------------------------------------------------------------- summary
s = slide('Summary of the comparisons',
          'Speed-up = their time / our time for the same problem, same machine except the published runs.  block2: SU(2) against SU(2), singlet, '
          '8 cores 173 / 254 s = 0.68x (one core 1.2x); with our U(1) engine singlet + triplet 3.1x.  XDiag: kagome 36 Gamma block; range 8.6-24x over four lattices.',
          'Biggest gains where symmetry and the GPU combine. On a multi-core CPU, block2 is still faster for a singlet.')
bars(s, 0.6, 1.85, 12.1, 4.9,
     ['block2 (CPU, SU(2) singlet, 8 cores)', 'FTLM GPU code (same H100)', 'ITensor (same H100)', 'SciPy (same node)', 'XDiag (same node)',
      'TeNPy (same node)', 'published CPU runs (other hardware)'],
     [('speed-up', [0.68, 6.8, 11.4, 13.1, 14.4, 20.8, 127], OURS)], 'General"×"', log=False, lo=0, hi=140, legend=False,
     point_colors=[OTHER] + [OURS] * 5 + [OTHER], axis_title='speed-up (×); below 1: they are faster')

# 16 --------------------------------------------------------------------------------------------------------- why CPUs
s = slide('Why most ED still runs on CPUs',
          'Time per state for one H v (methods-comparison 2026-11-22, published time / dimension): Wietek-Läuchli kagome 48, 8.4e10 states, 258 s on '
          '10,240 cores = 3.1 ns; XDiag chain 40, 1.7e9 states, 131 s on 64 threads = 76 ns; ours kagome 36 J1-J2 block, 3.6e8 states, 0.148 s on one '
          'H100 = 0.41 ns.  Vectors of 48-50 spins: 0.2-2.6 TB.',
          'Per state, one H100 is faster than 10,240 CPU cores were in 2018 — but the record sizes need terabytes of memory.')
bars(s, 0.6, 1.85, 6.6, 4.3, ['kagome 48, 10,240 cores (2018)', 'chain 40, 64 threads (2025)', 'kagome 36, one H100 (ours)'],
     [('ns per state', [3.1, 76, 0.41], OURS)], 'General" ns"', log=False, lo=0, hi=85, legend=False, point_colors=[OTHER, OTHER, OURS],
     axis_title='time per state per H·v (ns)')
about(s, 7.6, 1.85, 5.15, 4.3, 'Reasons', [
    'Memory: 48–50 spins need 0.2–2.6 TB per vector; a CPU cluster has it, one GPU has 80–192 GB.',
    'Symmetry lookups are integer, branchy work that CPUs do well.',
    'Supercomputers (e.g. Fugaku) and mature MPI codes are CPU-based.',
    'Fast double precision exists only on data-center GPUs (H100, B200).'])
refs(s, [R_WL, R_XDIAG], y=6.3, h=1.05)

# 17 --------------------------------------------------------------------------------------------------------- record sizes
s = slide('How large can ED go today?',
          'Largest clusters reported: Wietek & Läuchli 2018: up to 50 spins (square 50, 3,456 cores per the paper\'s table); Läuchli, Sudan & Moessner '
          '2019: kagome 48, sectors up to 5e11; Nakano & Sakai 2022: Shastry-Sutherland 44 and 48 (Fugaku); XDiag 2025: 42 sites with S_z only on '
          '18,432 processes; Ghassemi Tabrizi & Kühne 2026: square 5x8 = 40 on one B200 (FTLM); ours: chain 42 (6.4e9-state block, FP32) and kagome 36 '
          'on one H100.',
          'Records: 48–50 spins on CPU supercomputers. One GPU: about 40–42 spins.')
bars(s, 0.6, 1.75, 8.2, 3.75,
     ['Wietek & Läuchli 2018 (CPU cluster)', 'Läuchli et al. 2019, kagome (CPU)', 'Nakano & Sakai 2022, Fugaku (CPU)',
      'XDiag 2025, S_z only (18,432 processes)', 'Ghassemi Tabrizi & Kühne 2026 (one B200)', 'ED compiler (one H100)'],
     [('spins', [50, 48, 48, 42, 40, 42], OURS)], '0', log=False, lo=0, hi=55, legend=False,
     point_colors=[OTHER, OTHER, OTHER, OTHER, OTHER, OURS], axis_title='largest number of spins')
about(s, 9.1, 1.75, 3.65, 3.75, 'Next for us', [
    '42 spins with full symmetry: ~10⁹ states per block, fits one card.',
    'Kagome 48: 8×10¹⁰ states, 0.34 TB per vector in FP32: several GPUs (multi-GPU nodes on ACCESS).'])
refs(s, [R_WL, R_LSM, R_NS, R_XDIAG, R_GTK], y=5.62, h=1.75)

# 18 --------------------------------------------------------------------------------------------------------- memory speed
s = slide('Our ED product already runs at memory speed',
          'Effective rates from ed-compiler notes/LOG.md section 53 and notes/2026-11-27_performance-audit.md section 3: stored product 1.03e11 '
          'entries/s on one H100 for blocks that do not fit in cache (kagome 36, triangular 36), 1.46e11 for a block whose vector fits in the 50 MB '
          'L2 cache (square 32, 9.5 MB); each entry is a random read of one 32-byte memory sector, so 1.03e11 x 32 B = 3.3 TB/s and 1.46e11 x 32 B '
          '= 4.7 TB/s.  Layout engine pair stage: 234 GB in 0.093 s = 2.9 TB/s, 97 % of the copy rate.  Peak HBM bandwidth: H100 SXM 3.35 TB/s, '
          'H200 4.8 TB/s, B200 8 TB/s.  ACCESS: H200 on NCSA Delta (delta.ncsa.illinois.edu/delta-allocations); B200 on Georgia Tech Nexus, '
          'ACCESS-allocated, listed as coming soon (operations.access-ci.org/node/978).  B300: 288 GB, 8 TB/s, FP64 about 1.4 TFLOPS vs 40 for '
          'B200 (Tom\'s Hardware spec table, not an NVIDIA datasheet); not found on ACCESS.',
          'The product is limited by how fast memory can be read, not by arithmetic. To go faster we need faster memory.')
bars(s, 0.6, 1.85, 7.6, 4.75, ['stored product, large block', 'stored product, block in L2 cache', 'layout engine, pair stage',
                               'H100 memory (peak)', 'H200 memory (peak)', 'B200 memory (peak)'],
     [('TB/s', [3.3, 4.7, 2.9, 3.35, 4.8, 8.0], OURS)], 'General" TB/s"', log=False, lo=0, hi=9, legend=False,
     point_colors=[OURS, OURS, OURS, OTHER, OTHER, OTHER], axis_title='effective memory speed (TB/s)')
about(s, 8.5, 1.85, 4.25, 4.75, 'Faster cards through ACCESS', [
    'H200 (NCSA Delta): 4.8 TB/s, 141 GB. Available now.',
    'B200 (Georgia Tech Nexus): 8 TB/s, ~180 GB. Listed as coming soon.',
    'B300: 8 TB/s but very weak double precision, so not for our DMRG.'])

# 19 --------------------------------------------------------------------------------------------------------- budget
s = slide('Compute budget: last week on the cluster, and on ACCESS H200',
          'the cluster sacct, user <user>, 2026-11-21 21:34 to 2026-11-28 21:34 (the cluster local time): 734.5 GPU-hours (general-gpu 535.7, general-short '
          '183.9, general-interactive 14.9), 8,876 CPU core-hours, 2,340 GPU jobs.  H200: same compute as H100, 4.8 vs 3.35 TB/s, so the same work '
          'takes 515-735 H200-hours (bandwidth-bound parts up to 1.43x faster).  ACCESS exchange (allocations.access-ci.org exchange calculator, read '
          '2026-11-27): 1,000 credits = 5 H200-hours on Delta (H200 charge factor 3), so 1 H200-hour = 200 credits; last week = 103k-147k credits.  '
          'Tiers: Explore 400k, Discover 1.5M, Accelerate 3M credits.  Weeks below use the upper value (147k per week).',
          'Last week we used 735 GPU-hours on the cluster. On ACCESS H200 that is about 515–735 H200-hours, 100k–150k credits.')
bars(s, 0.6, 1.85, 6.3, 4.75, ['last 7 days on the cluster (H100)', 'same work on H200'],
     [('GPU-hours', [734.5, 735], OURS)], '0', log=False, lo=0, hi=900, legend=False, point_colors=[OTHER, OURS],
     axis_title='GPU-hours per week')
bars(s, 7.2, 1.85, 5.6, 4.75, ['Explore (400k)', 'Discover (1.5M)', 'Accelerate (3M)'],
     [('weeks', [2.7, 10.2, 20.4], OURS)], 'General" weeks"', log=False, lo=0, hi=24, legend=False, point_colors=[OURS, OURS, OURS],
     axis_title='weeks of last week\'s pace per ACCESS allocation')
caption(s, 'H200 bar: upper value; bandwidth-bound work would need about 515 H200-hours (1.43× faster memory)')

prs.save(OUT); print('saved', OUT, len(prs.slides), 'slides')
