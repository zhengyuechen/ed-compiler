import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
OURS = '#1F6F8B'; GRAY = '#A0A7B4'; DARK = '#1F2937'; ACC = '#E07A2F'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 15})

# 1. ED: the Hamiltonian splits into symmetry blocks; Lanczos only applies H to a vector
fig, ax = plt.subplots(figsize=(6, 5.2), dpi=220)
n = 100; blocks = [34, 24, 18, 12, 8, 4]; o = 0
for i, b in enumerate(blocks):
    ax.add_patch(Rectangle((o, n - o - b), b, b, fc=OURS if i == 0 else '#9CC3D3', ec='white', lw=1.5))
    o += b
ax.add_patch(Rectangle((0, 0), n, n, fill=False, lw=1.8, ec=DARK, zorder=5))
ax.text(17, n - 17, 'one\nsymmetry\nblock', ha='center', va='center', color='white', fontsize=14, fontweight='bold')
ax.text(70, 72, '0', fontsize=40, color=GRAY, ha='center', va='center'); ax.text(28, 22, '0', fontsize=40, color=GRAY, ha='center', va='center')
ax.text(n / 2, -7, 'H in a symmetry-adapted basis', ha='center', fontsize=15, color=DARK)
ax.set_xlim(-2, n + 2); ax.set_ylim(-12, n + 2); ax.set_aspect('equal'); ax.axis('off')
fig.savefig('ed_blocks.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# 2. DMRG: matrix product state on a chain, bonds of size D
fig, ax = plt.subplots(figsize=(9, 3.0), dpi=220)
N = 8
for i in range(N):
    x = i * 1.2
    ax.add_patch(Circle((x, 0), 0.32, fc=OURS, ec='white', lw=2, zorder=3))
    ax.plot([x, x], [-0.32, -0.95], color=DARK, lw=2, zorder=1)
    ax.text(x, -1.22, r'$s_{%d}$' % (i + 1), ha='center', va='center', fontsize=15, color=DARK)
    if i < N - 1:
        ax.plot([x + 0.32, x + 0.88], [0, 0], color=DARK, lw=2.5, zorder=1)
        if i in (2, 3):
            ax.text(x + 0.6, 0.22, 'D', ha='center', va='bottom', fontsize=17, color=ACC, fontweight='bold')
ax.text(4.2, 0.95, 'each circle: a matrix of size D x D (per spin state)', ha='center', fontsize=14, color=DARK)
ax.set_xlim(-0.6, (N - 1) * 1.2 + 0.6); ax.set_ylim(-1.5, 1.3); ax.set_aspect('equal'); ax.axis('off')
fig.savefig('mps_chain.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
print('ok')
