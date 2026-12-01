#!/usr/bin/env python3
"""Independent occupation-basis checks; run on cluster, not on the Mac.

The occupation basis below reverses the library's site labels. Translations and
projectors are constructed explicitly, independently of SubEngine tables.
"""
import argparse
import itertools
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import eigsh
import edc_lattices as lattice
import edc_hubbard_sym as hs
import edc_dsf as dsf

TOL = 1e-10
NORM_TOL = 1e-12


def result(name, value, limit, ok=None):
    passed = value <= limit if ok is None else ok
    print(f'{"PASS" if passed else "FAIL"} {name}: {value:.12g}, tolerance {limit:.1e}', flush=True)
    return bool(passed)


def host(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def permute(state, perm):
    return sum(((state >> i) & 1) << j for i, j in enumerate(perm))


class FullBasis:
    def __init__(self, cl, J, nup=None):
        self.cl = cl; n = cl.N
        # Independent bit labels: full-basis bit i represents original site N-1-i.
        self.original = list(reversed(range(n)))
        self.bit = {old: i for i, old in enumerate(self.original)}
        self.states = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(n), n//2 if nup is None else nup)), dtype=np.uint64)
        self.lookup = {int(s): i for i, s in enumerate(self.states)}
        self.translations = []
        for j in range(cl.m):
            for i in range(cl.n1):
                p = []
                for old in self.original:
                    sub, x, y = cl.where(old)
                    p.append(self.bit[cl.site(sub, x+i, y+j)])
                self.translations.append((i, j, p))
        rows, cols, data = [], [], []
        bonds = [(self.bit[a], self.bit[b], coupling) for shell, coupling in enumerate(J, 1)
                 if coupling for a, b in cl.bonds(shell)]
        for col, state in enumerate(self.states):
            s = int(state); diag = 0.
            for a, b, coupling in bonds:
                za = (s >> a) & 1; zb = (s >> b) & 1
                diag += coupling*(za-.5)*(zb-.5)
                if za != zb:
                    rows.append(self.lookup[s ^ (1 << a) ^ (1 << b)])
                    cols.append(col); data.append(coupling/2)
            rows.append(col); cols.append(col); data.append(diag)
        self.H = coo_matrix((data, (rows, cols)), shape=(len(self.states),)*2).tocsr()

    def translate(self, vector, p):
        out = np.zeros_like(vector, dtype=complex)
        for index, s in enumerate(self.states):
            out[self.lookup[permute(int(s), p)]] = vector[index]
        return out

    def projector(self, eng):
        # P_k|r> = |G|^-1 sum_g chi(g)^* |g r>; divide by its norm.
        rows, cols, data = [], [], []
        for col, packed in enumerate(host(eng.arrs['ST'] if eng.device == 'cpu' else eng.dev['ST'])[:eng.dim]):
            packed = int(packed)
            state = sum(((packed >> eng._new[old]) & 1) << self.bit[old] for old in range(self.cl.N))
            amplitudes = {}
            for i, j, perm in self.translations:
                s = permute(state, perm)
                amplitudes[s] = amplitudes.get(s, 0j) + np.exp(1j*(eng.momentum[0]*i+eng.momentum[1]*j))
            norm = np.sqrt(sum(abs(z)**2 for z in amplitudes.values()))
            if norm < 1e-8:
                raise RuntimeError('stored representative has zero projector')
            for s, z in amplitudes.items():
                rows.append(self.lookup[s]); cols.append(col); data.append(z/norm)
        return csc_matrix((data, (rows, cols)), shape=(len(self.states), eng.dim))

    def diagonal(self, q):
        cl = self.cl
        phase = [np.exp(1j*np.dot(q, np.asarray(cl.position(old), float))) for old in self.original]
        return np.array([sum(phase[i]*(((int(s) >> i) & 1)-.5) for i in range(cl.N)) for s in self.states])

    def flip(self, target, q, vector, sign):
        out = np.zeros(len(target.states), complex)
        phase = [np.exp(1j*np.dot(q, np.asarray(self.cl.position(old), float))) for old in self.original]
        for i, state in enumerate(self.states):
            s = int(state)
            for a in range(self.cl.N):
                if ((s >> a) & 1) == (0 if sign == 1 else 1):
                    out[target.lookup[s ^ (1 << a)]] += phase[a]*vector[i]
        return out


def clusters():
    return [(lattice.LatticeCluster('kagome', (3, 0), (0, 2)), (1.,), [(2*np.pi/3, 0.)]),
            (lattice.LatticeCluster('square', (4, 0), (0, 4)), (1., .5),
             [(np.pi/2, 0.), (np.pi/2, np.pi/2)])]


def grouped(poles, weights, threshold, weight_cutoff):
    out = []
    for pole, weight in sorted(zip(poles, weights)):
        if out and abs(pole-out[-1][0]) < threshold:
            e, w = out[-1]; out[-1] = (e, w+weight)
        else:
            out.append((pole, weight))
    return [(e, w) for e, w in out if w > weight_cutoff]


def run(cl, couplings, qs, args):
    device = args.device
    print(f'\n{cl.kind}: A1={tuple(cl.M[:, 0])} A2={tuple(cl.M[:, 1])}, N={cl.N}, J={couplings}', flush=True)
    full = FullBasis(cl, couplings)
    # Independently establish the full ground state and check that it is isolated.
    vals, vecs = eigsh(full.H, k=2, which='SA', tol=args.solver_tol, maxiter=args.maxiter)
    order = np.argsort(vals); vals, vecs = vals[order], vecs[:, order]
    if vals[1]-vals[0] < args.degeneracy_tol:
        print('FAIL full ground state is degenerate; no unique sector/vector comparison', flush=True)
        return False
    ref = vecs[:, 0]
    phases = []
    for direction in ((1, 0), (0, 1)):
        p = next((p for i, j, p in full.translations if (i, j) == direction), None)
        if p is None:
            raise RuntimeError('translation generator missing')
        phases.append(np.vdot(ref, full.translate(ref, p)))
    k = tuple(float((-np.angle(z)) % (2*np.pi)) for z in phases)
    k = min(cl.momenta(), key=lambda v: np.linalg.norm(np.exp(1j*np.array(v))-np.exp(1j*np.array(k))))
    print(f'ground E={vals[0]:.15g}, k={k}; q values={qs}', flush=True)
    ok = all(result('translation eigenvalue modulus', abs(abs(z)-1), TOL) for z in phases)
    model = cl.heisenberg(*couplings)
    src = dsf.TranslationSector(model, cl.N//2, cl, k, device=device, stored=False)
    hs.lanczos(src, tol=args.solver_tol, maxit=args.maxiter, rtol=args.solver_tol)
    psi, E0, residual = hs.ground_state_vector(src)
    P = full.projector(src); expanded = P @ host(psi)
    overlap = np.vdot(ref, expanded)
    ref = ref.astype(complex)*overlap/abs(overlap)
    ok &= result('ground vector max abs', np.max(abs(expanded-ref)), TOL)
    ok &= result('ground residual', residual, TOL)
    ok &= result('ground energy', abs(E0-vals[0]), TOL)
    transverse_full = {sign: FullBasis(cl, couplings, cl.N//2+sign) for sign in (1, -1)}
    for q in qs:
        target = dsf.target_momentum(k, q)
        dst = dsf.TranslationSector(model, cl.N//2, cl, target, device=device, top=src.top, stored=False)
        Q = full.projector(dst)
        exact = full.diagonal(q)*ref
        projection = Q.conj().T @ exact
        phi = dsf.sz_q(src, dst, q, psi)
        hp = host(phi)
        print(f'  q={q}, k+q={target}, target dim={dst.dim}', flush=True)
        ok &= result('phi max abs', np.max(abs(hp-projection)), TOL)
        ok &= result('phi relative norm', np.linalg.norm(hp-projection)/np.linalg.norm(projection), TOL)
        # The complex source vector itself, back in the full basis, against S^z_q applied point by point (complex phases
        # exp(i q.r_i)) to the SAME ground-state vector restored from the sector code: no projection on this side.
        same = full.diagonal(q)*expanded
        phi_full = Q @ hp
        ok &= result('source vector in full basis vs S^z_q (same restored ground state), max abs', np.max(abs(phi_full-same)), TOL)
        ok &= result('source vector in full basis, relative norm', np.linalg.norm(phi_full-same)/np.linalg.norm(same), TOL)
        ok &= result('S^z_q|0> outside sector k+q, relative', np.linalg.norm(same-Q @ (Q.conj().T @ same))/np.linalg.norm(same), TOL)
        norm = np.vdot(exact, exact).real
        spec = dsf.spectrum(dst, phi, E0)
        ok &= result('spectral norm relative', abs(spec['norm2']-norm)/norm, NORM_TOL)
        ok &= result('sum rule relative', abs(sum(spec['weights'])-norm)/norm, NORM_TOL)
        full_moment = np.vdot(exact, full.H @ exact).real - E0*norm
        ok &= result('first moment versus full basis', abs(spec['first_moment']-full_moment), TOL)
        ok &= result('direct first moment versus full basis', abs(spec['direct_first_moment']-full_moment), TOL)
        wrong = dsf.TranslationSector(model, cl.N//2, cl, tuple(np.asarray(k)-np.asarray(q)), device=device, top=src.top, stored=False)
        W = full.projector(wrong)
        wrong_projection = W.conj().T @ exact
        # A nonzero signal in the correct sector must vanish in the wrong sector.
        wrong_norm = np.linalg.norm(wrong_projection)/np.linalg.norm(exact)
        ok &= result('wrong-sign projection relative', wrong_norm, TOL)
        # Deliberately apply the representative shortcut in the wrong sector:
        # it must disagree with the independently projected full vector.
        source_states = host(src.arrs['ST'] if device == 'cpu' else src.dev['ST'])[:src.dim]
        wrong_states = wrong.arrs['ST'] if device == 'cpu' else wrong.dev['ST']
        wrong_host = host(wrong_states)[:wrong.dim]
        lookup = {int(s): host(psi)[i] for i, s in enumerate(source_states)}
        factors = host(dsf._form_factor(wrong, wrong_states[:wrong.dim], q))
        naive_wrong = factors*np.array([lookup.get(int(s), 0.) for s in wrong_host])
        separation = np.linalg.norm(naive_wrong-wrong_projection)/np.linalg.norm(exact)
        ok &= result('wrong-sign shortcut error (must exceed threshold)', separation, TOL, separation > TOL)
        wrong_full = W @ naive_wrong
        wsep = np.linalg.norm(wrong_full-same)/np.linalg.norm(same)
        ok &= result('wrong-sign source vector in full basis vs S^z_q|0> (must exceed 0.1)', wsep, 0.1, wsep > 0.1)
        # Full-basis Hamiltonian projected with explicit projector, independent of engine matvec.
        Hq = (Q.conj().T @ (full.H @ Q)).tocsr()
        count = min(args.reference_eigenpairs, dst.dim-2)
        if count < 6:
            raise RuntimeError('target sector too small for six levels')
        eigenvalues, eigenvectors = eigsh(Hq, k=count, which='SA', tol=args.solver_tol, maxiter=args.maxiter)
        exact_weights = abs(eigenvectors.conj().T @ projection)**2
        observed = grouped(spec['poles'], spec['weights'], args.degeneracy_tol, args.weight_cutoff)
        expected = grouped(eigenvalues-E0, exact_weights, args.degeneracy_tol, args.weight_cutoff)
        if len(expected) < 6 or len(observed) < 6:
            print(f'FAIL six nonzero poles available: exact={len(expected)} lanczos={len(observed)}', flush=True)
            ok = False
        elif expected[5][0] >= max(eigenvalues)-E0-args.degeneracy_tol:
            print('FAIL reference eigenpairs truncate the sixth degenerate level', flush=True)
            ok = False
        else:
            for i, ((a, b), (x, y)) in enumerate(zip(observed[:6], expected[:6]), 1):
                print(f'  level {i}: pole={a:.15g} exact={x:.15g}, weight={b:.15g} exact={y:.15g}', flush=True)
                ok &= result(f'pole {i}', abs(a-x), TOL)
                ok &= result(f'weight {i}', abs(b-y), TOL)
        for sign in (1, -1):
            tf = transverse_full[sign]
            td = dsf.TranslationSector(model, cl.N//2+sign, cl, target, device=device, top=src.top, stored=False)
            tq = tf.projector(td)
            transverse = full.flip(tf, q, expanded, sign)
            tp = host(dsf.spm_q(src, td, q, psi, sign))
            restored = tq @ tp
            tn = np.linalg.norm(transverse)
            label = 'S+' if sign == 1 else 'S-'
            ok &= result(f'{label} restored max abs', np.max(abs(restored-transverse)), TOL)
            ok &= result(f'{label} restored relative norm', np.linalg.norm(restored-transverse)/tn, TOL)
            proj = tq.conj().T @ transverse
            ok &= result(f'{label} outside target sector', np.linalg.norm(transverse-tq @ proj)/tn, TOL)
            tw = dsf.TranslationSector(model, cl.N//2+sign, cl, tuple(np.asarray(k)-np.asarray(q)), device=device, top=src.top, stored=False)
            wq = tf.projector(tw)
            sep = np.linalg.norm(transverse-wq @ (wq.conj().T @ transverse))/tn
            ok &= result(f'{label} k-q negative control (must exceed 0.1)', sep, .1, sep > .1)
            ts = dsf.spectrum(td, dsf.spm_q(src, td, q, psi, sign), E0)
            hq = (tq.conj().T @ (tf.H @ tq)).tocsr()
            count = min(args.reference_eigenpairs, td.dim-2)
            ev, evec = eigsh(hq, k=count, which='SA', tol=args.solver_tol, maxiter=args.maxiter)
            expected_t = grouped(ev-E0, abs(evec.conj().T @ proj)**2, args.degeneracy_tol, args.weight_cutoff)
            observed_t = grouped(ts['poles'], ts['weights'], args.degeneracy_tol, args.weight_cutoff)
            if len(expected_t) < 6 or len(observed_t) < 6 or expected_t[5][0] >= max(ev)-E0-args.degeneracy_tol:
                print(f'FAIL {label} six complete nonzero levels', flush=True); ok = False
            else:
                for j, ((a, b), (x, y)) in enumerate(zip(observed_t[:6], expected_t[:6]), 1):
                    ok &= result(f'{label} pole {j}', abs(a-x), TOL)
                    ok &= result(f'{label} weight {j}', abs(b-y), TOL)
            if sign == 1:
                back = tf.flip(full, tuple(-np.asarray(q)), transverse, -1)
                ok &= result('S-(-q) S+(q) full-basis structure', abs(np.vdot(expanded, back)-np.vdot(tp, tp)), TOL)
                z = grouped(spec['poles'], 2*spec['weights'], args.degeneracy_tol, args.weight_cutoff)
                plus = grouped(ts['poles'], ts['weights'], args.degeneracy_tol, args.weight_cutoff)
                # A finite Lanczos run has unconverged and repeated ("ghost") Ritz values at the top of its spectrum, so the
                # two runs are compared on their six lowest weighted levels (converged, as the full-basis checks show) and on
                # the exact sum rule 2 sum w_zz = sum w_+- of a singlet; the counts of all grouped Ritz values are not compared.
                ok &= result('isotropy total weight 2 S^zz vs S^+-, relative', abs(2*sum(spec['weights'])-sum(ts['weights']))/sum(ts['weights']), NORM_TOL)
                if len(z) < 6 or len(plus) < 6:
                    print(f'FAIL isotropy: fewer than six weighted levels z={len(z)} plus={len(plus)}', flush=True); ok = False
                else:
                    for j, ((a, b), (x, y)) in enumerate(zip(z[:6], plus[:6]), 1):
                        ok &= result(f'isotropy pole {j}', abs(a-x), TOL)
                        ok &= result(f'isotropy weight {j}', abs(b-y), TOL)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    ap.add_argument('--solver-tol', type=float, required=True, help='ground and reference eigensolver tolerance')
    ap.add_argument('--maxiter', type=int, required=True, help='ground and reference iteration limit')
    ap.add_argument('--reference-eigenpairs', type=int, required=True, help='number of low reference eigenpairs')
    ap.add_argument('--degeneracy-tol', type=float, required=True, help='energy tolerance for grouping degenerate poles')
    ap.add_argument('--weight-cutoff', type=float, required=True, help='minimum grouped spectral weight to compare')
    args = ap.parse_args()
    if args.solver_tol <= 0 or args.maxiter < 1 or args.reference_eigenpairs < 6 or args.degeneracy_tol <= 0 or args.weight_cutoff < 0:
        ap.error('invalid solver or spectral comparison settings')
    print(f'comparison settings: {args}', flush=True)
    ok = True
    for cl, J, qs in clusters():
        ok = run(cl, J, qs, args) and ok
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())
