#!/usr/bin/env python3
"""Check of thermo_run.py + thermo_post.py for the XXZ model in a field along z (any N, odd or even).

  H = sum_shells J_s sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)] - h sum_i S^z_i

brute  : every S_z sector of the full 2^N space built from the bond list and diagonalised densely (N <= 14).
dense  : thermo_run.py with every symmetry block diagonalised densely (exact, through the block decomposition).
ftlm   : thermo_run.py with Lanczos chains in every block larger than --dense-ftlm.
For each field h and temperature T it compares E, C, S, chi (per site) and m.  brute vs dense must agree to 1e-9
(this checks blocks, multiplicities, mirror sectors and the field shift); ftlm vs exact is reported together with the
half-difference error estimate of thermo_post.

Usage: check_thermo_xxz.py KIND A1x,A1y,A2x,A2y J1[,J2] ALPHA [--brute] [--ftlm] [--device cpu|gpu] [--R spec] [--NL n]
       [--dense-ftlm n] [--work DIR]
Prints one JSON line per comparison; exit code 1 if brute and dense disagree."""
import sys, os, json, math, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT); sys.path.insert(0, HERE)
import edc.lattice.clusters as L
import thermo_post as TP

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
ap.add_argument('--brute', action='store_true'); ap.add_argument('--ftlm', action='store_true')
ap.add_argument('--device', default='cpu'); ap.add_argument('--R', default='0:16'); ap.add_argument('--NL', type=int, default=120)
ap.add_argument('--dense-ftlm', type=int, default=0); ap.add_argument('--work', default='.')
args = ap.parse_args()
a = [int(v) for v in args.vectors.split(',')]; J = [float(v) for v in args.J.split(',')]
cl = L.LatticeCluster(args.kind, (a[0], a[1]), (a[2], a[3])); N = cl.N
TEMPS = np.array([0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0])
FIELDS = [0.0, 0.5*sum(J), 1.5*sum(J), 3.0*sum(J)]
tag = f'{args.kind}{N}_J{"_".join(f"{v:g}" for v in J)}_a{args.alpha:g}'
os.makedirs(args.work, exist_ok=True)


def brute_levels():
    """[(M, eigenvalues)] for every N_up (both halves of the spectrum, no symmetry)."""
    bonds = [(b0, b1, Jv) for sh, Jv in enumerate(J, start=1) if Jv for b0, b1 in cl.bonds(sh)]
    out = []
    for nup in range(N+1):
        states = np.array([s for s in range(1 << N) if bin(s).count('1') == nup], dtype=np.int64)
        idx = {int(s): i for i, s in enumerate(states)}
        n = len(states); H = np.zeros((n, n))
        for i, s in enumerate(states):
            for b0, b1, Jv in bonds:
                u0, u1 = (s >> b0) & 1, (s >> b1) & 1
                H[i, i] += Jv*(0.25 if u0 == u1 else -0.25)
                if u0 != u1:
                    H[idx[int(s ^ ((1 << b0) | (1 << b1)))], i] += 0.5*Jv*args.alpha
        out.append((nup-N/2, np.linalg.eigvalsh(H)))
    return out


def thermo_from_levels(levels, T, h):
    Ms = np.concatenate([np.full(len(E), M) for M, E in levels]); Es = np.concatenate([E for M, E in levels])
    Eh = Es-h*Ms; E0 = Eh.min(); res = {k: [] for k in ('E', 'C', 'S', 'chi', 'm')}
    for t in T:
        p = np.exp(-(Eh-E0)/t); z = p.sum(); p /= z
        e1 = (p*Eh).sum(); e2 = (p*Eh*Eh).sum(); m1 = (p*Ms).sum(); m2 = (p*Ms*Ms).sum()
        res['E'].append(e1/N); res['C'].append((e2-e1*e1)/(t*t)/N); res['S'].append((math.log(z)+(e1-E0)/t)/N)
        res['chi'].append((m2-m1*m1)/t/N); res['m'].append(m1/(N/2))
    return {k: np.array(v) for k, v in res.items()}, E0


def run(dense, out):
    if os.path.exists(out):
        os.remove(out)
    cmd = [sys.executable, os.path.join(HERE, 'thermo_run.py'), args.kind, args.vectors, args.J, '--out', out, '--device', args.device,
           '--dense', str(dense), '--alpha', repr(args.alpha), '--R', args.R, '--NL', str(args.NL)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr); raise SystemExit(f'thermo_run failed: {" ".join(cmd)}')
    return TP.load([out])


def compare(name, ref, test, err=None):
    worst = {}
    for h in FIELDS:
        a, Ea = ref(h); b, Eb = test(h)
        for k in a:
            d = np.abs(a[k]-b[k]); i = int(np.argmax(d))
            rec = worst.setdefault(k, (0.0, None, None, None))
            if d[i] >= rec[0]:
                worst[k] = (float(d[i]), h, float(TEMPS[i]), float(err(h)[k][i]) if err else None)
        worst['E0'] = max(worst.get('E0', (0.0,))[0], abs(Ea-Eb)/N), None, None, None
    print(json.dumps(dict(check=name, case=tag, N=N, alpha=args.alpha, J=J,
                          worst={k: dict(diff=v[0], h=v[1], T=v[2], half_diff=v[3]) for k, v in worst.items()})), flush=True)
    return max(v[0] for v in worst.values())


dense_full = run(10**9, os.path.join(args.work, f'{tag}_dense.jsonl'))
summ = dense_full.summary()
print(json.dumps(dict(case=tag, N=N, blocks=summ['blocks'], dense_blocks=summ['dense_blocks'],
                      ln_weight_per_site_minus_ln2=summ['ln_total_weight_per_site']-math.log(2))), flush=True)
dthermo = lambda h: dense_full.thermo(TEMPS, h)
bad = False
if args.brute:
    lv = brute_levels()
    worst = compare('brute_vs_dense', lambda h: thermo_from_levels(lv, TEMPS, h), dthermo)
    bad = worst > 1e-9
if args.ftlm:
    f = run(args.dense_ftlm, os.path.join(args.work, f'{tag}_ftlm.jsonl'))
    half = lambda h: {k: 0.5*np.abs(f.thermo(TEMPS, h, 0)[0][k]-f.thermo(TEMPS, h, 1)[0][k]) for k in ('E', 'C', 'S', 'chi', 'm')}
    compare('dense_vs_ftlm', dthermo, lambda h: f.thermo(TEMPS, h), half)
sys.exit(1 if bad else 0)
