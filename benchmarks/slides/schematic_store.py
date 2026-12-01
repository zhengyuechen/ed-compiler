import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OURS = '#1F6F8B'; GRAY = '#A0A7B4'; DARK = '#1F2937'; ACC = '#E07A2F'; LIGHT = '#DCEBF1'; LG = '#EEF0F3'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 15})
fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=220)

def box(x, y, w, h, t, fc, tc=DARK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec='none'))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', color=tc, fontsize=14, fontweight='bold' if bold else 'normal')

def arrow(x1, y1, x2, y2, c=DARK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16, lw=1.8, color=c))

# on the fly: every Lanczos step, every state
ax.text(0.1, 5.3, 'On the fly: every step, for every state', fontsize=15, fontweight='bold', color=DARK)
xs = [0.1, 1.85, 3.6, 5.35]; labels = ['flip a\nspin pair', 'find its\nsymmetry\nrepresentative', 'look up\nits index', 'add\nH·v entry']
for i, (x, t) in enumerate(zip(xs, labels)):
    box(x, 3.55, 1.5, 1.35, t, LG if i != 1 else '#F8E3D3', DARK)
    if i < 3: arrow(x + 1.52, 4.22, xs[i + 1] - 0.03, 4.22, GRAY)
ax.text(4.35, 3.15, 'slow part: searching the symmetry group', fontsize=13, color=ACC, ha='center')
# stored: once
ax.text(0.1, 2.2, 'Stored table: do the search once, keep the result', fontsize=15, fontweight='bold', color=DARK)
box(0.1, 0.45, 2.4, 1.35, 'table:\n(target, value)\nfor every state', LIGHT, DARK)
arrow(2.55, 1.12, 3.55, 1.12, OURS)
box(3.6, 0.45, 3.25, 1.35, 'every step: just read\nthe table in order', OURS, 'white', bold=True)
ax.set_xlim(0, 7.0); ax.set_ylim(0.2, 5.6); ax.axis('off')
fig.savefig('store_vs_fly.png', bbox_inches='tight', facecolor='white'); plt.close(fig); print('ok')
