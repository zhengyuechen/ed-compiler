#!/usr/bin/env python3
"""ED compiler vs other packages: a short white deck with native charts (python-pptx).  Numbers from
research/ed-compiler-benchmarks/BENCHMARK.md and the source files cited in the speaker notes."""
import sys, os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from lxml import etree

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OURS = RGBColor(0x1F, 0x6F, 0x8B); OTHER = RGBColor(0xA0, 0xA7, 0xB4); ACC = RGBColor(0xE0, 0x7A, 0x2F)
DARK = RGBColor(0x1F, 0x29, 0x37); MUTED = RGBColor(0x4B, 0x55, 0x63); GRID = RGBColor(0xE5, 0xE7, 0xEB); LIGHT = RGBColor(0x9C, 0xC3, 0xD3)
FONT = 'Calibri'

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, runs, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = anchor
    lines = runs if isinstance(runs, list) else [runs]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        parts = line if isinstance(line, tuple) else ((line, {}),)
        for t, o in parts:
            r = p.add_run(); r.text = t; f = r.font; f.name = FONT; f.size = Pt(o.get('size', size)); f.bold = o.get('bold', bold)
            f.color.rgb = o.get('color', color); f.italic = o.get('italic', False)
        if i: p.space_before = Pt(6)
    return tb


def slide(title, note, explain=None):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.42, 12.1, 0.7, title, size=30, bold=True)
    if explain:
        text(s, 0.6, 1.12, 12.1, 0.5, explain, size=17, color=MUTED)
    s.notes_slide.notes_text_frame.text = note
    return s


def style_axis_text(axis, size=13):
    axis.tick_labels.font.size = Pt(size); axis.tick_labels.font.name = FONT; axis.tick_labels.font.color.rgb = MUTED
    axis.format.line.color.rgb = GRID


def log_axis(axis, lo=None, hi=None):
    sc = axis._element.find(qn('c:scaling'))
    lb = etree.SubElement(sc, qn('c:logBase')); lb.set('val', '10'); sc.remove(lb); sc.insert(0, lb)
    if lo is not None: axis.minimum_scale = lo
    if hi is not None: axis.maximum_scale = hi


def bars(s, x, y, w, h, cats, series, fmt, horizontal=True, log=True, lo=None, hi=None, legend=True, point_colors=None,
         label_size=13, gap=55, overlap=-8, stacked=False, axis_title=None):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    kind = (XL_CHART_TYPE.BAR_STACKED if stacked else XL_CHART_TYPE.BAR_CLUSTERED) if horizontal else \
           (XL_CHART_TYPE.COLUMN_STACKED if stacked else XL_CHART_TYPE.COLUMN_CLUSTERED)
    gf = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd); ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(13); ch.font.color.rgb = MUTED
    plot = ch.plots[0]; plot.gap_width = gap
    if not stacked: plot.overlap = overlap
    for (name, vals, col), ser in zip(series, plot.series):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col; ser.format.line.fill.background()
        ser.invert_if_negative = False
        dl = ser.data_labels; dl.show_value = True; dl.number_format = fmt; dl.number_format_is_linked = False
        dl.font.size = Pt(label_size); dl.font.name = FONT
        dl.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if stacked else DARK
        dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    if point_colors:
        ser = plot.series[0]
        for i, col in enumerate(point_colors):
            pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = col
    va = ch.value_axis; ca = ch.category_axis
    style_axis_text(va); style_axis_text(ca, 15)
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = GRID
    va.tick_labels.number_format = 'General'; va.tick_labels.number_format_is_linked = False
    if log: log_axis(va, lo, hi)
    else:
        if lo is not None: va.minimum_scale = lo
        if hi is not None: va.maximum_scale = hi
    if horizontal: ca.reverse_order = True
    if axis_title:
        va.has_title = True; va.axis_title.text_frame.text = axis_title
        r = va.axis_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(13); r.font.name = FONT; r.font.color.rgb = MUTED; r.font.bold = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(14); ch.legend.font.name = FONT; ch.legend.font.color.rgb = DARK
    return ch


def lines(s, x, y, w, h, cats, series, log=True, lo=None, hi=None, axis_title=None, cat_title=None, legend=True, fmt=None):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals, *_ in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd); ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(13); ch.font.color.rgb = MUTED
    for spec, ser in zip(series, ch.plots[0].series):
        name, vals, col = spec[:3]; dash = spec[3] if len(spec) > 3 else False
        ser.format.line.color.rgb = col; ser.format.line.width = Pt(3); ser.smooth = False
        if dash:
            ser.format.line.dash_style = MSO_LINE.DASH; ser.marker.style = XL_MARKER_STYLE.NONE
        else:
            ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 9
            ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col; ser.marker.format.line.color.rgb = col
        if fmt and not dash:
            dl = ser.data_labels; dl.show_value = True; dl.number_format = fmt; dl.number_format_is_linked = False
            dl.font.size = Pt(13); dl.font.name = FONT; dl.font.color.rgb = DARK; dl.position = XL_LABEL_POSITION.ABOVE
    va = ch.value_axis; ca = ch.category_axis
    style_axis_text(va); style_axis_text(ca, 14)
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = GRID
    va.tick_labels.number_format = 'General'; va.tick_labels.number_format_is_linked = False
    if log: log_axis(va, lo, hi)
    else:
        if lo is not None: va.minimum_scale = lo
        if hi is not None: va.maximum_scale = hi
    for ax, t in ((va, axis_title), (ca, cat_title)):
        if t:
            ax.has_title = True; ax.axis_title.text_frame.text = t
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(14); r.font.name = FONT; r.font.color.rgb = MUTED; r.font.bold = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(14); ch.legend.font.name = FONT; ch.legend.font.color.rgb = DARK
    return ch


def stat(s, x, y, w, big, small, color=OURS):
    text(s, x, y, w, 0.9, big, size=44, bold=True, color=color)
    text(s, x, y + 0.85, w, 0.6, small, size=15, color=MUTED)


def caption(s, t):
    text(s, 0.6, 6.85, 12.1, 0.35, t, size=12, color=MUTED)


# 1 -------------------------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
text(s, 0.9, 1.6, 11.5, 1.2, 'ED compiler: how fast is it?', size=46, bold=True)
text(s, 0.9, 2.75, 11.5, 0.6, 'Exact diagonalization and DMRG, compared with other packages on CPU and GPU', size=20, color=MUTED)
stat(s, 0.9, 4.15, 3.6, '14×', 'vs XDiag, same CPU node')
stat(s, 4.9, 4.15, 3.6, '11×', 'vs ITensor, same H100')
stat(s, 8.9, 4.15, 3.6, '2.0×', 'our own DMRG, this week', color=ACC)
text(s, 0.9, 6.55, 11.5, 0.4, 'Zhengyue Chen · Ran Lab · November 28, 2026', size=15, color=MUTED)
s.notes_slide.notes_text_frame.text = ('14x: kagome 36 (2,2),(-2,4) Gamma block, time per Lanczos step 4.18 s (XDiag 0.6) vs 0.291 s (ours), same 64-core '
    'the cluster node type (methods-comparison 2026-11-22, a test run). 11x: YC6 60 spins D=2400, ITensorMPS.jl CUDA 646.2 s vs ours 56.6 s on H100. '
    '2.0x: 48-site SU(2) torus D 3000->4000 step 4755 s -> 2382 s.')

# 2 -------------------------------------------------------------------------------------------------- ED
s = slide('Exact diagonalization (ED)',
          'Dimensions: C(N, N/2) states with S_z = 0; one block with all lattice symmetries and spin flip is roughly C(N, N/2)/(24 N) '
          '(kagome tori with the full point group; less symmetric tori give larger blocks).  Lanczos needs only H|psi> on vectors of one block.',
          'Keep every basis state exactly. Symmetry splits H into blocks; Lanczos only needs H|ψ⟩ inside one block.')
s.shapes.add_picture(os.path.join(HERE, 'ed_blocks.png'), Inches(0.7), Inches(1.95), height=Inches(4.75))
from math import comb
Ns = [12, 18, 24, 30, 36, 42, 48]
lines(s, 6.2, 1.85, 6.6, 4.95, [str(n) for n in Ns],
      [('all S_z = 0 states', [comb(n, n // 2) for n in Ns], OTHER), ('one symmetry block', [comb(n, n // 2) / (24 * n) for n in Ns], OURS)],
      lo=1, hi=1e14, axis_title='number of states', cat_title='number of spins N')

# 3 -------------------------------------------------------------------------------------------------- DMRG
s = slide('DMRG',
          'Energy error vs D: kagome YC6 cylinder, 60 spins, S_z = 0, K = 0, our GPU layer DMRG first version (dmrg-solve), a test run; error against the '
          'best energy of that study.  D: kept states per bond.',
          'Wavefunction = a chain of D×D matrices. Larger D: more accurate, but time ∝ D³ and memory ∝ D².')
s.shapes.add_picture(os.path.join(HERE, 'mps_chain.png'), Inches(0.7), Inches(2.35), width=Inches(6.0))
lines(s, 7.0, 1.85, 5.8, 4.95, ['300', '600', '1200', '2400'],
      [('energy error', [3.31e-3, 6.49e-4, 1.13e-4, 1.23e-5], OURS)], lo=1e-5, hi=1e-2,
      axis_title='energy error (J)', cat_title='bond dimension D', legend=False, fmt='0.0E+0')
caption(s, '60-spin kagome cylinder, one H100')

# 4 -------------------------------------------------------------------------------------------------- CPU vs GPU
s = slide('CPU vs GPU',
          'Same DMRG state (kagome YC6 60 spins, S_z = 0, K = 0), one closing sweep: CPU engine 32 threads on a 64-core Xeon Gold 6548Y+ node '
          '(<node>) vs H100 (<node>), a test run / 4680350 (cross-node).  Matrix-product throughput at D = 2400: CPU 319 GFLOP/s, '
          'H100 5328 GFLOP/s.  CPU node memory: Slurm RealMemory 928,415 MB.',
          'GPU: thousands of simple cores and very fast memory, but only 80 GB. CPU node: 64 cores, ~0.9 TB memory.')
bars(s, 0.6, 1.85, 7.4, 4.9, ['D = 1200', 'D = 2400'],
     [('64-core CPU node', [114.40, 464.84], OTHER), ('one H100', [4.58, 8.63], OURS)],
     '0.#" s"', lo=1, hi=1000, axis_title='one DMRG sweep (s)')
stat(s, 8.7, 2.1, 4.2, '25–54×', 'faster DMRG sweep on the GPU')
stat(s, 8.7, 3.55, 4.2, '17×', 'more TFLOP/s achieved (5.3 vs 0.3)', color=MUTED)
stat(s, 8.7, 5.0, 4.2, '80 GB', 'GPU memory (CPU node: ~0.9 TB)', color=ACC)

# 5 -------------------------------------------------------------------------------------------------- memory
s = slide('GPU memory is the limit',
          'Left: memory of one vector = states x bytes: kagome 36 (2,2),(-2,4) Gamma block 63,044,766 x 8 B; chain 40 block 1,723,176,308 x 8 B; '
          'chain 42 block 6,407,924,300 x 4 B (FP32); kagome 48 block ~2.8e10 x 8 B (methods-comparison 2026-11-22).  Lanczos keeps 2-3 vectors.  '
          'Right: device memory-pool peak, YC6 60 spins, dmrg-solve, a test run.',
          'ED: Lanczos keeps 2–3 vectors on the card. DMRG: memory grows ∝ D², and D = 2400 already fills 80 GB.')
bars(s, 0.6, 1.85, 6.4, 4.9, ['kagome 36', 'chain 40', 'chain 42 (FP32)', 'kagome 48', 'one H100'],
     [('one vector (GB)', [0.50, 13.8, 25.6, 224, 80], OURS)], '0.#" GB"', lo=0.1, hi=1000, legend=False,
     point_colors=[OURS, OURS, OURS, OTHER, ACC], axis_title='ED: one vector (GB)')
lines(s, 7.3, 1.85, 5.5, 4.9, ['300', '600', '1200', '2400'],
      [('DMRG on the GPU', [1.13, 7.20, 33.4, 76.1], OURS), ('80 GB card', [80, 80, 80, 80], ACC, True)],
      log=False, lo=0, hi=90, axis_title='GPU memory (GiB)', cat_title='bond dimension D', fmt='0.#')

# 6 -------------------------------------------------------------------------------------------------- vs XDiag
s = slide('ED on the same CPU node: vs XDiag',
          'Time per Lanczos step, same symmetry block, same ground-state energy, 64-core Xeon Gold 6548Y+ node, 64 threads.  chain 36 and square 6x6 '
          '(k = 0): a test run / 4643627 / 4643628 (2026-11-21).  triangular 36 and kagome 36 Gamma, all symmetries: a test run vs XDiag 0.6 '
          '(2026-11-22).  Setup: XDiag 652 s / 258 s, ours 2.6 s / 3.9 s.  Sources: BENCHMARK.md comparison table; summary/2026-11-22_methods-comparison.md.',
          'Same 64-core node, same block, same energy: 8–24× faster per step, and setup in seconds instead of minutes.')
bars(s, 0.6, 1.85, 12.1, 4.9, ['chain 36', 'square 6×6', 'triangular 36', 'kagome 36'],
     [('XDiag 0.6', [5.434, 15.21, 2.81, 4.18], OTHER), ('ED compiler', [0.635, 1.567, 0.115, 0.291], OURS)],
     '[<1]0.000" s";0.00" s"', lo=0.01, hi=100, axis_title='time per Lanczos step (s)')

# 7 -------------------------------------------------------------------------------------------------- vs published
s = slide('One GPU vs published CPU runs',
          'Same Hamiltonian and symmetry block (periodic Heisenberg chain, zero momentum + reflection).  Published: XDiag table 1 (one node, '
          'Xeon Platinum 8360Y, 64 threads): 7.60 s and 131 s per step; lattice-symmetries (2x EPYC 7H12, 128 cores): 124.6 s per product, read '
          'from a figure.  Ours: one H100, a test run.  Different hardware: this is time for the same problem, not a pure method comparison.',
          'Same Hamiltonian and symmetry block, their numbers from the papers. Different hardware: 100–500× less time.')
bars(s, 0.6, 1.85, 12.1, 4.9, ['chain 36', 'chain 40', 'chain 40 + spin flip'],
     [('published (CPU node)', [7.60, 131, 124.6], OTHER), ('ED compiler (one H100)', [0.026, 1.03, 0.25], OURS)],
     '[<1]0.000" s";0.0" s"', lo=0.01, hi=1000, axis_title='time per H·v (s)')

# 8 -------------------------------------------------------------------------------------------------- FTLM
s = slide('Finite temperature on the same GPU',
          'FTLM benchmark of arXiv:2607.17429 (kagome 36 (2,2), M = 0, 30 blocks, R = 8, 60 Lanczos steps), their program on the same H100: '
          '1616.21 s.  Ours: 236 s with stored tables, 508 s computing on the fly (2026-11-22).  Their paper reports 1013 s (FP32) '
          'and 665 s (FP16) on a larger B200.',
          'Same H100, same benchmark (kagome 36, 30 blocks): 6.8× faster, 3.2× even without stored tables.')
bars(s, 0.6, 1.85, 9.0, 4.9, ['arXiv:2607.17429 code', 'ours, on the fly', 'ours, stored tables'],
     [('time (s)', [1616, 508, 236], OURS)], '0" s"', log=False, lo=0, hi=1800, legend=False,
     point_colors=[OTHER, OURS, OURS], axis_title='total time (s)')
stat(s, 10.0, 3.0, 3.0, '6.8×', 'faster on one H100')

# 9 -------------------------------------------------------------------------------------------------- vs block2
s = slide('DMRG on CPU: vs block2',
          'Kagome YC6 cylinder, 60 spins, time until the energy error is below 1e-4 J, 64 threads each.  block2 SU(2): singlet 134 s, triplet '
          '3871 s (a test run, <node>).  Ours (CPU layer DMRG, 5bcfef1, a test run, <node>): singlet 523 s, sum 1298 s, so triplet '
          '775 s (difference).  Different nodes of the same type (block2 calibration: <node> about 4 % slower).',
          'Kagome cylinder, 60 spins, time to 10⁻⁴ J: block2 wins the singlet, we win the triplet (3× overall).')
bars(s, 0.6, 1.85, 12.1, 4.9, ['singlet', 'triplet', 'both'],
     [('block2 SU(2)', [134, 3871, 4005], OTHER), ('ED compiler', [523, 775, 1298], OURS)],
     '0" s"', lo=10, hi=10000, axis_title='time to 10⁻⁴ J (s)')

# 10 ------------------------------------------------------------------------------------------------- vs ITensor
s = slide('DMRG on GPU: vs ITensor',
          'Kagome YC6 cylinder, 60 spins, S_z = 0, D = 2400, same H100.  ITensorMPS.jl (dense, CUDA, retuned schedule): 646.2 s, '
          'E = -26.6445034634 (logs/21_itensor_D2400.log).  Ours (layer DMRG dmrg-move): 56.6 s, E = -26.64454775 (dmrg-gpu-r3/table.md).',
          'Same H100, same model and D: 11× faster, and a lower (better) energy.')
bars(s, 0.6, 1.85, 9.0, 4.9, ['ITensor (CUDA)', 'ED compiler'], [('time (s)', [646.2, 56.6], OURS)], '0.0" s"',
     log=False, lo=0, hi=750, legend=False, point_colors=[OTHER, OURS], axis_title='time (s)')
stat(s, 10.0, 2.3, 3.0, '11×', 'faster')
stat(s, 10.0, 3.9, 3.0, 'lower E', '−26.64455 vs −26.64450', color=MUTED)

# 11 ------------------------------------------------------------------------------------------------- small systems
s = slide('Small systems: vs SciPy and TeNPy',
          '24-spin kagome YC6 cylinder, 2S_z = 0, one Xeon Gold 6548Y+ node (<node>).  ED, one thread: SciPy CSR + eigsh 75.7 s '
          '(579 H·v) vs ours 5.8 s (112 H·v); per H·v 58.7 vs 42.5 ms.  DMRG, eight threads, time to 1e-8: TeNPy two-site chi = 1200 95.9 s vs '
          'ours D = 600 4.6 s (a test run; ed-compiler-benchmarks/results/2026-11-24_summer-vs-edc/table.md).',
          '24-spin kagome cylinder on one node. SciPy needs 5× more H·v steps; TeNPy needs longer to reach 10⁻⁸.')
bars(s, 0.6, 1.85, 5.9, 4.9, ['SciPy', 'ED compiler'], [('ED, 1 thread (s)', [75.7, 5.8], OURS)], '0.0" s"', log=False, lo=0, hi=90,
     legend=False, point_colors=[OTHER, OURS], axis_title='ED, one thread (s)')
bars(s, 6.9, 1.85, 5.9, 4.9, ['TeNPy', 'ED compiler'], [('DMRG, 8 threads (s)', [95.9, 4.6], OURS)], '0.0" s"', log=False, lo=0, hi=110,
     legend=False, point_colors=[OTHER, OURS], axis_title='DMRG to 10⁻⁸, 8 threads (s)')

# 12 ------------------------------------------------------------------------------------------------- this week
s = slide('This week: our own DMRG, 2× faster',
          '48-site kagome torus, SU(2) layer DMRG, the step D 3000 -> 4000 (4 expansion + 12 closing sweeps) from the same saved state.  '
          'Production 2026-11-26: solves 1946 s, moves 1404 s, environments 1400 s, total 4755 s, pool peak 68.4 GiB.  '
          'main 2026-11-28: 1281 / 796 / 300 s, total 2382 s, 56.9 GiB.  Final energies -20.83661287 vs -20.83661368.  '
          'Changes: far terms on the GPU, stacked through term, GPU SVD, new gather kernel (engine-perf README sections 7-11).',
          '48-site torus, D = 4000 step: same energy, half the time, 11 GB less GPU memory.')
bars(s, 0.6, 1.85, 8.6, 4.9, ['Nov 26', 'Nov 28'],
     [('solve', [1946, 1281], OURS), ('moves', [1404, 796], LIGHT), ('environments', [1400, 300], OTHER)],
     '0', log=False, lo=0, hi=5000, stacked=True, gap=45, axis_title='time for the D = 4000 step (s)')
stat(s, 9.7, 2.3, 3.3, '2.0×', '4755 s → 2382 s, whole step')
stat(s, 9.7, 3.9, 3.3, '−11 GB', 'GPU memory (68 → 57 GB)', color=ACC)

# 13 ------------------------------------------------------------------------------------------------- summary
s = slide('Summary',
          'Speed-up = their time / our time for the same problem.  Same machine except the published runs.  block2: singlet alone 0.26x '
          '(block2 faster), sum of singlet and triplet 3.1x.  XDiag: kagome 36 Gamma block, range 8.6-24x over four lattices.',
          'Biggest gains where symmetry and the GPU combine. Limits: block2 is faster for an easy singlet; one card holds 80 GB.')
bars(s, 0.6, 1.85, 12.1, 4.9,
     ['block2 (CPU, singlet + triplet)', 'FTLM GPU code (same H100)', 'ITensor (same H100)', 'SciPy (same node)', 'XDiag (same node)',
      'TeNPy (same node)', 'published CPU runs (other hardware)'],
     [('speed-up', [3.1, 6.8, 11.4, 13.1, 14.4, 20.8, 127], OURS)], '0.#"×"', lo=1, hi=1000, legend=False,
     point_colors=[OURS] * 6 + [OTHER], axis_title='speed-up (×)')

prs.save(OUT); print('saved', OUT, len(prs.slides), 'slides')
