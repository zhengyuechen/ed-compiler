#!/usr/bin/env python3
"""Thermodynamics from thermo_run.py output (all S_z sectors with N_up >= N/2; the sectors with N_up < N/2 are their
mirror images; for odd N, M = N_up - N/2 is half-integer and every sector has a mirror image).  Every block contributes levels (E, w): a dense block its eigenvalues with weight mult; a Lanczos chain
the Ritz values of its tridiagonal matrix with weight mult * dim / R * |first component|^2.  In a field h along z the
level of a sector with magnetisation M = N_up - N/2 moves to E - h M.
  Z = sum w exp(-(E - h M)/T),  C = (<H^2> - <H>^2)/T^2,  S = ln Z + <H>/T,  chi = (<M^2> - <M>^2)/T,  m = <M>/(N/2)
(per site where it says so; k_B = 1, g mu_B = 1).  The chains are also split into two halves (even and odd chain index)
and everything is computed from each half alone: the difference of the halves shows the statistical error.
Statistical error from typicality (<k>_sigma): a normalised random vector r of a block of D levels estimates D <r|A|r> =
tr A with covariance cov(A, B) = (D tr AB - tr A tr B) / (D + 1) for complex vectors and twice that, over D + 2, for real
vectors (real blocks and real forms).  With A, B = f(H) for f = e^{-d/T} times 1, d, d^2, M, M^2 (d = E - h M - E0, both
signs of M from the same chains), the traces come from the block's own Ritz values and weights; levels that --fix gives
their exact weight carry no error and are left out; a block of multiplicity m and R chains adds m^2 cov / R.  The
errors of C, S, chi and m follow to first order in the five sums.
Jackknife (<k>_jack): every chain of every Lanczos block is left out in turn (the other blocks unchanged); the half
difference is one sample of it.
Without --fix both are the statistical error (27 sites, four independent runs: run-to-run spread / jackknife = 0.82).
With --fix both are too small: which levels get the exact weight depends on the chains themselves, and neither estimate
sees that (27 sites, four independent runs, T 0.1-1, h 0-2: spread / jackknife 1.85 median, 1.3-2.4 interquartile).
For --fix runs take the spread of independent runs (--seed of thermo_run.py), or about twice the jackknife.
--fix leaves out blocks of nosym runs (records with 'nosym', from thermo_run.py --nosym or --disorder): there a level
that the lattice symmetry makes d-fold degenerate lies inside one block, a random start vector sees one vector of it, and
--fix would count it once instead of d times (27-site torus: C(T = 0.5 K) 1.840 with, 1.969 without, 1.965 with symmetry
blocks).  It says on stderr how many blocks and which files it left out.  --fix-nosym fixes them as well: only when no
level is degenerate inside a block, e.g. a disorder realization.

Usage: thermo_post.py out.json file.jsonl [...] [--T lo:hi:n] [--h h1,h2,..] [--allow-missing] [--fix [--fix-nosym]]
As a module: load(files) -> Data; Data.thermo(T, h, which='all')."""
import sys, json, math, argparse
import numpy as np
from scipy.linalg import eigh_tridiagonal
if __package__:
    from .thermo_records import read_records
else:
    from thermo_records import read_records


class IncompleteTrace(AssertionError):
    """Only missing weight, never conflicting or excess weight."""


class Data:
    def __init__(self, files, allow_missing=False, fix=False, fix_nosym=False):
        self.fix = fix; self.fix_nosym = fix_nosym; self._pairs = {}; self.fixed_levels = 0; self._fixed = {}
        recs = {}; src = {}
        for r, f in read_records(files):
            key = (r['nup'], r['block'])
            if key in recs and recs[key] != r:
                raise ValueError(f'conflicting FTLM block {key} in {src[key]} and {f}')
            if key in recs:
                raise ValueError(f'duplicate FTLM block {key} in {src[key]} and {f}')
            recs[key] = r
            src[key] = f
        if not recs:
            raise ValueError('no complete FTLM records')
        self.run = next(iter(recs.values())).get('run')
        self.recs = recs
        # nosym blocks hold degenerate levels whole: --fix would count them once (see the module docstring)
        self.unfixed = sorted(k for k, r in recs.items() if fix and not fix_nosym and r.get('nosym') and 'alphas' in r)
        if self.unfixed:
            print(f"note: --fix left out {len(self.unfixed)} nosym blocks (degenerate levels; --fix-nosym to fix them) in "
                  f"{', '.join(sorted({src[k] for k in self.unfixed}))}", file=sys.stderr)
        self.N = N = next(iter(recs.values()))['N']; self.J = next(iter(recs.values()))['J']
        if any(not (N+1)//2 <= n <= N or b < 0 for n, b in recs):
            raise ValueError('block outside the trace')
        self.missing = []
        for nup in range((N+1)//2, N+1):
            tot = sum(r['mult']*r['dim'] for (n, _), r in recs.items() if n == nup)
            if tot > math.comb(N, nup):
                raise ValueError(f'excess trace weight in sector {nup}')
            if tot != math.comb(N, nup):
                self.missing.append((nup, tot, math.comb(N, nup)))
        if not allow_missing and self.missing:
            raise IncompleteTrace(f'incomplete sectors (nup, found, expected): {self.missing}')
        self._flat = {}

    def levels(self, which='all'):
        """[(M, E, w)] for which = 'all', 0 (even chains) or 1 (odd chains)."""
        out = []
        N = self.N
        for (nup, _), r in sorted(self.recs.items()):
            if not r['dim']:
                continue
            M = nup-N//2 if N % 2 == 0 else nup-N/2                      # half-integer for odd N (keys of even N unchanged)
            if 'eigs' in r:
                out.append((M, np.array(r['eigs']), np.full(len(r['eigs']), float(r['mult']))))
                continue
            ch = list(range(r['R'])) if which == 'all' else [c for c in range(r['R']) if c % 2 == which]
            if not ch:
                ch = list(range(r['R']))
            w0 = r['mult']*r['dim']/len(ch)
            pairs = self._ritz(r)
            for c in ch:
                E, p = pairs[c]
                out.append((M, E, w0*p))
        return out

    def _ritz(self, r):
        """Ritz values and weights |first component|^2 of every chain of a block.  With self.fix: a Ritz value that
        every chain of the block has found (agreement within 1e-7) is a converged level; its weight, summed over the
        copies a chain holds of it, is replaced by its expectation 1/dim (a normalised eigenvector has squared overlap
        1/dim with a random vector on average).  This removes the statistical error of the levels that dominate at low
        temperature; it assumes that such a level is not degenerate inside its block, so blocks of nosym runs are left
        out unless self.fix_nosym."""
        key = (r['nup'], r['block'])
        if key in self._pairs:
            return self._pairs[key]
        pairs = []
        for A, B in zip(r['alphas'], r['betas']):
            A = np.array(A); B = np.array(B)
            scale = max(1.0, np.abs(A).max())
            cut = np.nonzero(B[:-1] < 1e-10*scale)[0]
            m = int(cut[0])+1 if len(cut) else len(A)
            E, U = eigh_tridiagonal(A[:m], B[:m-1])
            pairs.append([E, U[0]**2])
        nfix = 0
        if self.fix and len(pairs) > 1 and (self.fix_nosym or not r.get('nosym')):
            E0s = pairs[0][0]; tol = 1e-7*max(1.0, abs(E0s[0]))
            cand = []
            for x in E0s[:40]:
                if cand and abs(x-cand[-1]) < tol:
                    continue
                if all(np.abs(E-x).min() < tol for E, _ in pairs[1:]):
                    cand.append(float(x))
            for x in cand:
                for E, p in pairs:
                    sel = np.abs(E-x) < tol
                    p[sel] = (1.0/r['dim'])/sel.sum()
            nfix = len(cand)
            self._fixed[key] = (cand, tol)
        self.fixed_levels += nfix
        self._pairs[key] = pairs
        return pairs

    def flat(self, which='all'):
        """(M, E, w) as flat arrays over all levels, both signs of M."""
        if which not in self._flat:
            lv = self.levels(which)
            sg = lambda M: (1, -1) if M else (1,)
            self._flat[which] = (np.concatenate([np.full(len(E), s*M) for M, E, w in lv for s in sg(M)]).astype(float),
                                 np.concatenate([E for M, E, w in lv for s in sg(M)]),
                                 np.concatenate([w for M, E, w in lv for s in sg(M)]))
        return self._flat[which]

    def thermo(self, T, h=0.0, which='all'):
        """dict of arrays over T at field h: E, C, S, chi (per site), m = <M>/(N/2); and the lowest level E0."""
        Ms, Es, Ws = self.flat(which)
        N = self.N
        Eh = Es-h*Ms
        E0 = Eh.min()
        res = dict(E=[], C=[], S=[], chi=[], m=[])
        for t in np.atleast_1d(T):
            p = Ws*np.exp(-(Eh-E0)/t); z = p.sum(); p /= z
            e1 = (p*Eh).sum(); e2 = (p*Eh*Eh).sum(); m1 = (p*Ms).sum(); m2 = (p*Ms*Ms).sum()
            res['E'].append(e1/N); res['C'].append((e2-e1*e1)/(t*t)/N); res['S'].append((math.log(z)+(e1-E0)/t)/N)
            res['chi'].append((m2-m1*m1)/t/N); res['m'].append(m1/(N/2))
        return {k: np.array(v) for k, v in res.items()}, float(E0)

    def thermo_err(self, T, h=0.0):
        """dict of arrays over T at field h: the typicality estimate of the standard error of E, C, S, chi and m (per site,
        as in thermo())."""
        T = np.atleast_1d(np.asarray(T, float)); nT = len(T); N = self.N
        Ms, Es, Ws = self.flat('all'); Eh = Es - h*Ms; E0 = Eh.min()
        d = Eh - E0; x = np.exp(-d[:, None]/T[None, :])*Ws[:, None]
        S = np.stack([x.sum(0), (x*d[:, None]).sum(0), (x*d[:, None]**2).sum(0), (x*Ms[:, None]).sum(0), (x*Ms[:, None]**2).sum(0)])
        cov = np.zeros((nT, 5, 5))
        for (nup, _), r in sorted(self.recs.items()):
            if not r['dim'] or 'eigs' in r:
                continue
            M = nup - N//2 if N % 2 == 0 else nup - N/2
            pairs = self._ritz(r); R = len(pairs); D = r['dim']
            E = np.concatenate([e for e, _ in pairs]); w = D*np.concatenate([p for _, p in pairs])/R
            if (r['nup'], r['block']) in self._fixed:
                cand, tol = self._fixed[(r['nup'], r['block'])]; keep = np.ones(len(E), bool)
                for e0 in cand:
                    keep &= np.abs(E - e0) >= tol
                E, w = E[keep], w[keep]
            F = np.zeros((5, len(E), nT))
            for sg in ((1, -1) if M else (1,)):
                dd = E - h*sg*M - E0; ex = np.exp(-dd[:, None]/T[None, :])
                F[0] += ex; F[1] += ex*dd[:, None]; F[2] += ex*dd[:, None]**2; F[3] += ex*sg*M; F[4] += ex*M*M
            tr = np.einsum('k,akt->at', w, F); trff = np.einsum('k,akt,bkt->tab', w, F, F)
            real = bool(r.get('real')) or bool(r.get('real_form'))
            c = (D*trff - np.einsum('at,bt->tab', tr, tr))/(D + (2.0 if real else 1.0))*(2.0 if real else 1.0)
            cov += r['mult']**2*c/R
        Z, Z1, Z2, ZM, ZM2 = S; o = np.zeros(nT); T2 = T*T
        grads = dict(E=np.stack([-Z1/Z**2, 1/Z, o, o, o])/N,
                     C=np.stack([-Z2/Z**2 + 2*Z1**2/Z**3, -2*Z1/Z**2, 1/Z, o, o])/(T2*N),
                     S=np.stack([1/Z - Z1/(Z**2*T), 1/(Z*T), o, o, o])/N,
                     chi=np.stack([-ZM2/Z**2 + 2*ZM**2/Z**3, o, o, -2*ZM/Z**2, 1/Z])/(T*N),
                     m=np.stack([-ZM/Z**2, o, o, 1/Z, o])/(N/2))
        return {k: np.sqrt(np.maximum(np.einsum('at,tab,bt->t', g, cov, g), 0.0)) for k, g in grads.items()}

    def thermo_jack(self, T, h=0.0):
        """dict of arrays over T at field h: jackknife standard error of E, C, S, chi, m (leave one chain out per block)."""
        T = np.atleast_1d(np.asarray(T, float)); nT = len(T); N = self.N
        Ms, Es, Ws = self.flat('all'); E0 = (Es - h*Ms).min()
        def sums(M, E, w):
            out = np.zeros((5, nT))
            for sg in ((1, -1) if M else (1,)):
                d = E - h*sg*M - E0; x = np.exp(-d[:, None]/T[None, :])*w[:, None]
                out += np.stack([x.sum(0), (x*d[:, None]).sum(0), (x*d[:, None]**2).sum(0), sg*M*x.sum(0), M*M*x.sum(0)])
            return out
        def quant(S):
            Z, Z1, Z2, ZM, ZM2 = S; e1 = Z1/Z
            return dict(E=(e1 + E0)/N, C=(Z2/Z - e1**2)/(T*T)/N, S=(np.log(Z) + e1/T)/N, chi=(ZM2/Z - (ZM/Z)**2)/T/N, m=(ZM/Z)/(N/2))
        tot = np.zeros((5, nT)); per = []
        for (nup, _), r in sorted(self.recs.items()):
            if not r['dim']:
                continue
            M = nup - N//2 if N % 2 == 0 else nup - N/2
            if 'eigs' in r:
                tot += sums(M, np.array(r['eigs']), np.full(len(r['eigs']), float(r['mult']))); continue
            pairs = self._ritz(r); w0 = r['mult']*r['dim']
            ch = np.array([sums(M, E, w0*p) for E, p in pairs]); m = ch.mean(0); tot += m; per.append((ch, m))
        var = {k: np.zeros(nT) for k in ('E', 'C', 'S', 'chi', 'm')}
        for ch, m in per:
            R = len(ch)
            if R < 2:
                continue
            q = [quant(tot - m + (R*m - ch[c])/(R - 1)) for c in range(R)]
            for k in var:
                a = np.array([x[k] for x in q]); var[k] += (R - 1)/R*((a - a.mean(0))**2).sum(0)
        return {k: np.sqrt(v) for k, v in var.items()}

    def summary(self):
        Ms, Es, Ws = self.flat('all')
        lv = self.levels('all')
        W = Ws.sum(); m1 = (Ws*Es).sum()/W; m2 = (Ws*Es*Es).sum()/W
        return dict(N=self.N, J=self.J, run=self.run, blocks=len(self.recs), lanczos_blocks=sum('alphas' in r for r in self.recs.values()),
                    dense_blocks=sum('eigs' in r for r in self.recs.values()), missing=self.missing,
                    E_min_by_M={str(M): float(min(E.min() for m_, E, w in lv if m_ == M)) for M in sorted({m_ for m_, _, _ in lv})},
                    ln_total_weight_per_site=math.log(W)/self.N,           # must be ln 2
                    var_H_infinite_T_per_site=(m2-m1*m1)/self.N)           # Heisenberg bonds: 3/16 sum J_b^2 / N


def load(files, allow_missing=False, fix=False, fix_nosym=False):
    return Data(files, allow_missing, fix, fix_nosym)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('files', nargs='+')
    ap.add_argument('--T', default='0.01:10:241'); ap.add_argument('--h', default='0')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--fix', action='store_true', help='exact weight for the levels every chain of a block has converged')
    ap.add_argument('--fix-nosym', action='store_true',
                    help='--fix also for blocks of nosym runs (left out by default: a level degenerate by the lattice '
                         'symmetry lies in one block and would count once); only when no level is degenerate inside a '
                         'block, e.g. a disorder realization')
    args = ap.parse_args()
    d = load(args.files, args.allow_missing, args.fix, args.fix_nosym)
    if args.fix:
        print('note: with --fix the _jack and _sigma errors are about 2x too small (see the module docstring)', file=sys.stderr)
    lo, hi, n = args.T.split(':'); T = np.geomspace(float(lo), float(hi), int(n))
    hs_ = [float(v) for v in args.h.split(',')]
    out = d.summary(); out['T'] = T.tolist(); out['fields'] = {}
    for h in hs_:
        full, E0 = d.thermo(T, h)
        a, _ = d.thermo(T, h, 0); b, _ = d.thermo(T, h, 1)
        sig = d.thermo_err(T, h); jk = d.thermo_jack(T, h)
        out['fields'][str(h)] = dict(E0=E0, **{k: v.tolist() for k, v in full.items()},
                                     **{k+'_half_diff': (0.5*np.abs(a[k]-b[k])).tolist() for k in full},
                                     **{k+'_sigma': v.tolist() for k, v in sig.items()},
                                     **{k+'_jack': v.tolist() for k, v in jk.items()})
    from nou1_records import check_paths, export
    check_paths([args.out] + args.files, None)
    export(args.out, out)
    f0 = out['fields'][str(hs_[0])]
    C = np.array(f0['C']); i = int(np.argmax(np.where(T > 0.3, C, -1)))
    print(f"N {out['N']} J {out['J']} blocks {out['blocks']} (Lanczos {out['lanczos_blocks']}, dense {out['dense_blocks']}) missing {out['missing']}")
    print(f"ln(total weight)/N {out['ln_total_weight_per_site']:.12f} (ln 2 = {math.log(2):.12f})")
    print(f"var(H)/N at infinite T {out['var_H_infinite_T_per_site']:.6f}")
    print(f"lowest level by M: {dict(list(out['E_min_by_M'].items())[:4])}")
    print(f"h = {hs_[0]}: main maximum of C/N: T = {T[i]:.4f}, C/N = {C[i]:.5f}; half difference there {f0['C_half_diff'][i]:.2e}, "
          f"typicality error {f0['C_sigma'][i]:.2e}, jackknife {f0['C_jack'][i]:.2e}")
