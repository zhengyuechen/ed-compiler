#!/usr/bin/env python3
"""docs/figures/speedups.svg: time of another package / time of ed-compiler on the same problem and the same machine
(numbers of docs/BENCHMARKS.md).  Plain SVG, no plotting library; mid-grey text reads on light and dark pages."""
import os

ROWS = [  # label, detail, their seconds, our seconds (2026-12-07, main 3ca6403)
    ('TeNPy', 'DMRG to 1e-8, 24-spin kagome cylinder, same CPU node', 93.44, 4.07),
    ('ITensor (CUDA)', 'DMRG D = 2400, 60-spin kagome cylinder, same H100', 640.3, 42.4),
    ('XDiag 0.6', 'ED ground state, chain 36, same 64-core node', 536.91, 38.61),
    ('block2, SU(2)', 'DMRG triplet, 60-spin kagome cylinder, 8 cores', 2232.5, 169.5),
    ('SciPy', 'ED, 24-spin kagome cylinder, one thread', 75.51, 8.44),
    ('GPU FTLM code', 'finite-T Lanczos, kagome 36, same H100', 1531.79, 226.3),
    ('XDiag 0.6', 'ED ground state, kagome 36, fastest settings of both', 146.39, 45.13),
    ('block2, SU(2)', 'DMRG singlet to 1e-4, 8 cores', 155.96, 68.2),
    ('block2, SU(2)', 'DMRG singlet to 1e-4, 64 cores', 122.68, 78.2),
]
W, left, right, top, row = 880, 410, 70, 16, 46
xmax = 24.0
H = top + row * len(ROWS) + 44
sx = lambda v: left + (W - left - right) * v / xmax
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
       '<style>.t{fill:#6e7781;font-size:14px}.d{fill:#8c959f;font-size:11.5px}.v{fill:#6e7781;font-size:13px;font-weight:600}'
       '.g{stroke:#8c959f;stroke-opacity:.35}</style>']
for x in (0, 5, 10, 15, 20):
    out.append(f'<line class="g" x1="{sx(x):.1f}" y1="{top}" x2="{sx(x):.1f}" y2="{top + row * len(ROWS)}"/>')
    out.append(f'<text class="d" x="{sx(x):.1f}" y="{top + row * len(ROWS) + 16}" text-anchor="middle">{x}×</text>')
out.append(f'<line x1="{sx(1):.1f}" y1="{top - 4}" x2="{sx(1):.1f}" y2="{top + row * len(ROWS) + 2}" stroke="#cf222e" stroke-width="1.5" stroke-dasharray="4 3"/>')
for i, (name, detail, them, us) in enumerate(ROWS):
    r = them / us; y = top + row * i
    colour = '#2f81f7' if r >= 1 else '#8c959f'
    out.append(f'<text class="t" x="{left - 12}" y="{y + 19}" text-anchor="end">{name}</text>')
    out.append(f'<text class="d" x="{left - 12}" y="{y + 35}" text-anchor="end">{detail}</text>')
    out.append(f'<rect x="{sx(0):.1f}" y="{y + 9}" width="{sx(r) - sx(0):.1f}" height="24" rx="3" fill="{colour}"/>')
    out.append(f'<text class="v" x="{sx(r) + 8:.1f}" y="{y + 26}">{r:.1f}×</text>')
out.append(f'<text class="d" x="{W / 2:.1f}" y="{H - 6}" text-anchor="middle">speed-up = their time / ed-compiler time '
           '(dashed line: equal; grey bar: the other package is faster)</text>')
out.append('</svg>')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'speedups.svg'), 'w').write('\n'.join(out) + '\n')
print('written')
