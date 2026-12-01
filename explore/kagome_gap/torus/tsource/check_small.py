#!/usr/bin/env python3
"""the cluster stage 1: independent full-Hilbert-space sparse reference, then both engines.

The reference below imports neither gapcert nor edc_triplet_source. It uses
Kronecker site matrices, an independently enumerated operator, and translations
from cell/sublattice lookup, never torus_geom's translation permutations.
18b intentionally diagonalises the ENTIRE 43,758-state Sz=1 sector densely.
"""
import gc
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from explore.kagome_gap.torus.torus_geom import torus

HERE = Path(__file__).resolve().parent
# Norm2, R, w and momentum weights are first order in singlet error (~2 |O|^2 r/Delta).
# E_s, E_t and S2 are second order; r ~ 5e-10, Delta ~ 0.28 make 1e-10 too tight for the former.
SECOND_ORDER = 1e-10
FIRST_ORDER = 1e-8
ARCHIVED = {12: (-5.444875216971855, .3826683661246122),
            18: (-8.048270773540562, .28456717764174844)}
UP = sp.csr_matrix([[0., 0.], [1., 0.]])
Z = sp.diags([-1., 1.], format='csr')


def site_matrix(n, i, m):
    return sp.kron(sp.eye(1 << i, format='csr'),
                   sp.kron(m, sp.eye(1 << (n-1-i), format='csr'), format='csr'), format='csr')


def cell_key(t, x, y):
    (p, q), (r, s) = t['T1'], t['T2']; d = p*s-q*r
    return ((s*x-r*y) % abs(d), (p*y-q*x) % abs(d))


def ref_place(t, positions, shift=(0, 0)):
    lookup = {(cell_key(t, *c), a): i for i, (c, a) in enumerate(zip(t['cell'], t['sublattice']))}
    result = [lookup[(cell_key(t, x+shift[0], y+shift[1]), a)] for x, y, a in positions]
    if len(result) != len(set(result)):
        raise ValueError('rule does not fit on this torus')
    return result


def ref_region_bonds(t, positions):
    """Independent geometric lattice bonds and cell-lookup torus bonds."""
    offsets = np.array([[0., 0.], [.5, 0.], [0., .5]])
    metric = np.array([[1., .5], [.5, 1.]])
    coordinates = [np.array([x, y])+offsets[a] for x, y, a in positions]
    lattice = set()
    for i, j in itertools.combinations(range(len(positions)), 2):
        delta = coordinates[j]-coordinates[i]
        if abs(math.sqrt(float(delta @ metric @ delta))-.5) <= 1e-9:
            lattice.add((i, j))
    sites = ref_place(t, positions)
    bonds = {frozenset((a, b)) for a, b, *_ in t['bonds']}
    inner = {(i, j) for i, j in itertools.combinations(range(len(sites)), 2)
             if frozenset((sites[i], sites[j])) in bonds}
    selected = set(sites)
    return dict(lattice_bonds=[list(p) for p in sorted(lattice)],
                torus_bonds=[list(p) for p in sorted(inner)],
                wrap_bonds=[list(p) for p in sorted(inner-lattice)],
                missing_bonds=[list(p) for p in sorted(lattice-inner)],
                boundary_bonds=sum((a in selected) != (b in selected) for a, b, *_ in t['bonds']),
                wraps=bool(inner-lattice))


def characters(t):
    (p, q), (r, s) = t['T1'], t['T2']; d = p*s-q*r
    return sorted({(Fraction(s*i-q*j, d) % 1, Fraction(-r*i+p*j, d) % 1)
                   for i in range(abs(d)) for j in range(abs(d))})


def ref_translations(t):
    """Explicit full-space matrices: bit at x moves to x+R, with own lookup."""
    n = t['N']; states = np.arange(1 << n, dtype=np.int64)
    result = []
    for R in dict.fromkeys(tuple(c) for c in t['cell']):
        images = ref_place(t, [[x, y, a] for (x, y), a in zip(t['cell'], t['sublattice'])], R)
        target = np.zeros_like(states)
        for i, j in enumerate(images):
            target |= ((states >> (n-1-i)) & 1) << (n-1-j)
        result.append((R, sp.csr_matrix((np.ones(len(states)), (target, states)), shape=(len(states),)*2)))
    return result


def ref_momentum(vectors, translations, ks):
    norm = float(np.vdot(vectors, vectors).real)
    result = {}
    for k in ks:
        projected = np.zeros_like(vectors, dtype=complex)
        for R, T in translations:
            phase = np.exp(2j*np.pi*float(k[0]*R[0]+k[1]*R[1]))
            projected += phase*(T @ vectors)/len(translations)
        result[tuple(str(x) for x in k)] = float(np.vdot(projected, projected).real/norm)
    return result


def ref_operator(t, data, directory):
    """Explicit sparse matrix, independently of the sector gather/GEMM path."""
    n = t['N']; k = len(data['positions']); spec = data['operator']
    if 'terms' in spec:
        local = sp.csr_matrix((1 << k,)*2, dtype=complex)
        for coef, factors in spec['terms']:
            term = sp.eye(1 << k, format='csr', dtype=complex)
            for i, kind in factors:
                term = term @ site_matrix(k, i, {'+': UP, '-': UP.T, 'z': Z}[kind])
            local += complex(coef)*term
        local = local.toarray()
    else:
        with np.load(directory/spec['dense'], allow_pickle=False) as z:
            local = z[spec.get('key', 'O')].copy()
    counts = np.array([i.bit_count() for i in range(1 << k)])
    a, b = np.nonzero(local)
    delta = set((counts[a]-counts[b]).tolist())
    assert len(delta) == 1 and next(iter(delta)) in (0, 1)
    dsz = next(iter(delta))
    shifts = list(dict.fromkeys(tuple(c) for c in t['cell'])) if data['placements'] == 'all' else [(0, 0)]
    momentum = tuple(Fraction(str(x)) for x in data.get('momentum', [0, 0]))
    if data['placements'] == 'all' and any((momentum[0]*v[0]+momentum[1]*v[1]).denominator != 1 for v in (t['T1'], t['T2'])):
        raise ValueError('momentum not allowed on this torus')
    O = sp.csr_matrix((1 << n,)*2, dtype=complex)
    for R in shifts:
        A = ref_place(t, data['positions'], R); rest = [i for i in range(n) if i not in A]
        spectator = np.arange(1 << len(rest), dtype=np.int64); bases = np.zeros_like(spectator)
        for j, i in enumerate(rest):
            bases |= ((spectator >> j) & 1) << (n-1-i)
        parts = []
        for row, col in zip(a, b):
            rbits = sum(((int(row) >> (k-1-j)) & 1) << (n-1-i) for j, i in enumerate(A))
            cbits = sum(((int(col) >> (k-1-j)) & 1) << (n-1-i) for j, i in enumerate(A))
            parts.append(sp.coo_matrix((np.full(len(bases), local[row, col]), (bases | rbits, bases | cbits)), shape=O.shape))
        embedded = sum(parts, sp.csr_matrix(O.shape, dtype=complex)).tocsr()
        phase = np.exp(2j*np.pi*float(momentum[0]*R[0]+momentum[1]*R[1])) if data['placements'] == 'all' else 1.
        O += phase*embedded
    return O, dsz, len(shifts)*float(np.linalg.norm(local, 2))


def independent_reference(t):
    n = t['N']; dim = 1 << n
    print(f'reference N={n}: full sparse H, S2 and translations', flush=True)
    raising = [site_matrix(n, i, UP) for i in range(n)]
    z = [site_matrix(n, i, Z) for i in range(n)]
    H = sp.csr_matrix((dim, dim))
    for i, j, weight in t['bonds']:
        H += weight*(.25*(z[i] @ z[j])+.5*(raising[i] @ raising[j].T+raising[i].T @ raising[j]))
    Sp = sum(raising, sp.csr_matrix((dim, dim))); Sz = sum(z, sp.csr_matrix((dim, dim)))*.5
    S2 = (Sp.T @ Sp + Sz @ Sz + Sz).tocsr()
    del raising, z, Sz
    counts = np.fromiter((i.bit_count() for i in range(dim)), dtype=np.int8, count=dim)
    iz = np.flatnonzero(counts == n//2); it = np.flatnonzero(counts == n//2+1)
    Hz = H[iz][:, iz]; s2z = S2[iz][:, iz]
    e, U = eigsh(Hz, k=8, which='SA', tol=1e-13, v0=np.random.default_rng(42).normal(size=len(iz)))
    order = np.argsort(e); e, U = e[order], U[:, order]
    selected = np.abs(e-e[0]) <= 1e-9
    assert selected.sum() < 8, 'lowest singlet level was not enclosed by k=8 spectrum'
    spin = np.einsum('ij,ij->j', U[:, selected], s2z @ U[:, selected])
    assert np.max(np.abs(spin)) < SECOND_ORDER, spin
    V = np.zeros((dim, int(selected.sum()))); V[iz] = U[:, selected]; Es = float(e[0])
    del Hz, U, s2z
    Ht = H[it][:, it]
    print(f'reference N={n}: COMPLETE dense Sz=1 eigensolve, dimension={len(it)}', flush=True)
    if n == 18:
        # cuSOLVER syevd refuses n = 43758 (CUSOLVER_STATUS_INVALID_VALUE, a test run): dense LAPACK on the host
        # instead, full Householder reduction of the whole sector, eigenpairs 0..63 returned (MRRR subset).
        from scipy.linalg import eigh as dense_eigh
        et_host, Ut = dense_eigh(Ht.toarray(), subset_by_index=[0, 63], driver='evr'); mask = np.abs(et_host-et_host[0]) <= 1e-9
        assert mask.sum() < 64, 'lowest triplet level not enclosed by the 64 lowest dense eigenpairs'
        Ut_host = Ut[:, mask].copy(); del Ut
    else:
        et_host, Ut = np.linalg.eigh(Ht.toarray()); mask = np.abs(et_host-et_host[0]) <= 1e-9
        Ut_host = Ut[:, mask].copy(); del Ut
    spin_t = np.einsum('ij,ij->j', Ut_host, S2[it][:, it] @ Ut_host)
    assert np.max(np.abs(spin_t-2)) < SECOND_ORDER, spin_t
    T = np.zeros((dim, Ut_host.shape[1])); T[it] = Ut_host
    Et = float(et_host[0])
    assert abs(Es-ARCHIVED[n][0]) <= 1e-9
    assert abs(Et-Es-ARCHIVED[n][1]) <= 1e-9
    return dict(H=H, S2=S2, Sp=Sp, V=V, T=T, Es=Es, Et=Et,
                translations=ref_translations(t), ks=characters(t), singlet_spectrum=e.tolist(),
                triplet_degeneracy=int(mask.sum()), triplet_S2=spin_t.tolist())


def span_range(F, G):
    values, U = np.linalg.eigh(G)
    keep = values > 1e-12*max(values.max(), 1e-300)
    W = U[:, keep]/np.sqrt(values[keep])
    eigen = np.linalg.eigvalsh(W.conj().T @ F @ W)
    return [float(eigen[0]), float(eigen[-1])]


def ref_measure(t, ref, data):
    O, dsz, bound = ref_operator(t, data, HERE/'rules')
    b0 = O @ ref['V']; del O
    norms = np.sum(np.abs(b0)**2, axis=0)
    ratios = np.sqrt(norms)/bound; zero = ratios <= 1e-10
    b = ref['Sp'] @ b0 if dsz == 0 else b0
    q = np.sum(np.abs(b)**2, axis=0)
    s2 = [float(np.vdot(b[:, i], ref['S2'] @ b[:, i]).real/q[i]) if not zero[i] and q[i] else None for i in range(len(q))]
    original_s2 = [float(np.vdot(b0[:, i], ref['S2'] @ b0[:, i]).real/norms[i]) if not zero[i] else None for i in range(len(q))]
    pure = [not zero[i] and s2[i] is not None and abs(s2[i]-2) <= 1e-8 and abs(original_s2[i]-2) <= 1e-8 for i in range(len(q))]
    mixzero = math.sqrt(float(norms.mean()))/bound <= 1e-10
    result = dict(Es=ref['Es'], Et=ref['Et'], d=ref['V'].shape[1], dt=ref['T'].shape[1],
        norms=norms.tolist(), norm_mix=float(norms.mean()), zero=zero.tolist(), mixzero=mixzero,
        s2=s2, spin1=pure,
        s2_mix=float(sum(norms[i]*original_s2[i] for i in range(len(q)) if not zero[i])/sum(norms[~zero])) if not mixzero else None,
        spin1_mix=bool(not mixzero and all(z or p for z, p in zip(zero, pure))),
        momentum=[ref_momentum(b0[:, i:i+1], ref['translations'], ref['ks']) if not zero[i] else {} for i in range(len(q))],
        momentum_mix=ref_momentum(b0[:, ~zero], ref['translations'], ref['ks']) if not mixzero else {},
        singlet_momentum=ref_momentum(ref['V'], ref['translations'], ref['ks']), R=None, w=None)
    if not mixzero and all(z or p for z, p in zip(zero, pure)):
        G = b.conj().T @ b; F = b.conj().T @ (ref['H'] @ b)-ref['Es']*G
        Q = ref['T'].conj().T @ b; Pt = Q.conj().T @ Q
        for name, matrix in (('R', F), ('w', Pt)):
            result[name] = dict(mixture=float(np.trace(matrix).real/np.trace(G).real),
                range=span_range(matrix, G), per_state=[float(matrix[i, i].real/G[i, i].real) if not zero[i] else None for i in range(len(q))])
    return result


class Comparisons:
    def __init__(self):
        self.records = []; self.maximum = {}; self.first_failure = None

    def check(self, item, quantity, value, reference, relative=False, tol=SECOND_ORDER):
        if value is None or reference is None:
            diff = 0. if value is reference else math.inf
        elif isinstance(value, bool) or isinstance(reference, bool):
            diff = 0. if value == reference else math.inf
        else:
            diff = abs(float(value)-float(reference))
            if relative:
                diff /= max(abs(float(reference)), 1e-300)
        passed = diff <= tol
        record = dict(item=item, quantity=quantity, value=value, reference=reference,
                      difference=diff if math.isfinite(diff) else None, tolerance=tol,
                      relative=relative, passed=passed)
        self.records.append(record)
        self.maximum[quantity] = max(self.maximum.get(quantity, 0.), diff)
        if not passed and self.first_failure is None:
            self.first_failure = record
        print(f'{"PASS" if passed else "FAIL"} {item} {quantity}: value={value} reference={reference} difference={diff:.4g}', flush=True)

    def weights(self, item, value, reference):
        actual = {tuple(x['k']): x['weight'] for x in value}
        for k in reference:
            self.check(item, 'momentum '+','.join(k), actual.get(k), reference[k], tol=FIRST_ORDER)
        self.check(item, 'momentum count', len(actual), len(reference), tol=0)


def compare_measure(c, item, result, ref):
    c.check(item, 'E_s', result['singlet']['E_s'], ref['Es'], tol=SECOND_ORDER)
    c.check(item, 'singlet degeneracy', result['singlet']['degeneracy'], ref['d'], tol=0)
    c.weights(item+' singlet', result['singlet']['momentum_weights'], ref['singlet_momentum'])
    mix = result['source']['mixture']
    c.check(item, 'norm mixture', mix['norm2'], ref['norm_mix'], relative=not ref['mixzero'], tol=FIRST_ORDER)
    c.check(item, 'zero mixture', mix['zero'], ref['mixzero'], tol=0)
    c.check(item, 'S2 mixture', mix['S2'], ref['s2_mix'], tol=SECOND_ORDER)
    c.check(item, 'spin1 mixture', mix['spin1'], ref['spin1_mix'], tol=0)
    for i, src in enumerate(result['source']['per_state']):
        c.check(item+f'[{i}]', 'norm', src['norm2'], ref['norms'][i], relative=not ref['zero'][i], tol=FIRST_ORDER)
        c.check(item+f'[{i}]', 'zero', src['zero'], ref['zero'][i], tol=0)
        c.check(item+f'[{i}]', 'S2', src['S2'], ref['s2'][i], tol=SECOND_ORDER)
        c.check(item+f'[{i}]', 'spin1', src['spin1'], ref['spin1'][i], tol=0)
        c.weights(item+f'[{i}]', src['momentum_weights'], ref['momentum'][i])
    c.weights(item+' mix', mix['momentum_weights'], ref['momentum_mix'])
    for name in ('R', 'w'):
        expected = ref[name]; actual = result[name]
        if expected is None:
            c.check(item, name+' unavailable', actual is None, True, tol=0)
            continue
        if actual is None:
            c.check(item, name+' available', False, True, tol=0)
            continue
        c.check(item, name+' mixture', actual['mixture'], expected['mixture'], tol=FIRST_ORDER)
        for i, (a, b) in enumerate(zip(actual['range'], expected['range'])):
            c.check(item, name+f' range[{i}]', a, b, tol=FIRST_ORDER)
        for i, (a, b) in enumerate(zip(actual['per_state'], expected['per_state'])):
            c.check(item, name+f' per-state[{i}]', a, b, tol=FIRST_ORDER)
    if ref['w'] is not None and result['w'] is not None:
        rt = result['triplet_reference']
        c.check(item, 'E_t', rt['E_t'], ref['Et'], tol=SECOND_ORDER)
        c.check(item, 'triplet degeneracy', rt['degeneracy'], ref['dt'], tol=0)
        kr = result['w']['krylov']
        c.check(item, 'w_krylov mixture', kr['mixture'], ref['w']['mixture'], tol=FIRST_ORDER)
        for i, (r, w) in enumerate(zip(kr['per_state'], ref['w']['per_state'])):
            c.check(item, f'w_krylov[{i}]', r['value'] if r else None, w, tol=FIRST_ORDER)


def check_site_up_sum_rule(c, item, mixture, norms):
    c.check(item+' mixture', 'site_up sum rule norm2 = 1/2', mixture, .5, tol=FIRST_ORDER)
    for i, norm in enumerate(norms):
        c.check(item+f'[{i}]', 'site_up sum rule norm2 = 1/2', norm, .5, tol=FIRST_ORDER)


def main():
    options = dict(a.split('=', 1) for a in sys.argv[1:]); out = Path(options.get('out', 'check_small.json'))
    out.parent.mkdir(parents=True, exist_ok=True)
    c = Comparisons(); output = dict(comparisons=c.records, tori={})
    def save():
        output.update(maximum_difference={k: v if math.isfinite(v) else None for k, v in c.maximum.items()}, first_failure=c.first_failure)
        out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    for vec in (((2, 0), (0, 2)), ((2, -2), (-2, -1))):
        t = torus(*vec, order='rows'); n = t['N']
        try:
            ref = independent_reference(t)
        except Exception:
            output.setdefault('exceptions', []).append(dict(item=f'N{n} independent reference', traceback=traceback.format_exc()))
            c.check(f'N{n}', 'independent reference execution', False, True, tol=0)
            save(); break
        output['tori'][str(n)] = dict(E_s=ref['Es'], gap=ref['Et']-ref['Es'],
            singlet_spectrum=ref['singlet_spectrum'], triplet_degeneracy=ref['triplet_degeneracy'],
            triplet_S2=ref['triplet_S2'], singlet_residual={}, results={})
        # This import is used only by the comparison driver, after the
        # independent full-space ED reference has been constructed.
        import edc_triplet_source as ts
        # Test the active-translation sign directly with a projected state,
        # including every complex character on the tilted 18b torus.
        rng = np.random.default_rng(17)
        probe = rng.normal(size=1 << n)
        for k in ref['ks']:
            pk = sum(np.exp(2j*np.pi*float(k[0]*R[0]+k[1]*R[1]))*(T @ probe)
                     for R, T in ref['translations'])/len(ref['translations'])
            for axis in ((1, 0), (0, 1)):
                image = ref_place(t, [[x, y, a] for (x, y), a in zip(t['cell'], t['sublattice'])], axis)
                states = np.arange(1 << n, dtype=np.int64); target = np.zeros_like(states)
                for i, j in enumerate(image):
                    target |= ((states >> (n-1-i)) & 1) << (n-1-j)
                translated = np.empty_like(pk); translated[target] = pk
                expected = np.exp(-2j*np.pi*float(k[0]*axis[0]+k[1]*axis[1]))*pk
                c.check(f'N{n} k={k} axis={axis}', 'translation sign',
                        np.linalg.norm(translated-expected)/np.linalg.norm(pk), 0.)
        files = ['site_up', 'site_z', 'stot_up', 'bowtie_rank1', 'bowtie_rank1_dense', 'not_spin1']
        cases = [(name, None) for name in files]+[('sub0_wave', k) for k in ref['ks']]
        for name, k in cases:
            path = HERE/'rules'/f'{name}.json'
            data = json.loads(path.read_text())
            if k is not None:
                data['momentum'] = [str(x) for x in k]
            label = name+(' k='+','.join(str(x) for x in k) if k is not None else '')
            expected = ref_measure(t, ref, data)
            if name == 'site_up':
                check_site_up_sum_rule(c, f'N{n} reference {label}', expected['norm_mix'], expected['norms'])
            for device in ('gpu', 'cpu'):
                print(f'measure N={n} {device} {label}', flush=True)
                rule = ts.load_rule(path)
                if k is not None:
                    rule = ts.with_momentum(rule, k)
                try:
                    result = ts.measure(*vec, rule, device=device)
                except Exception:
                    output.setdefault('exceptions', []).append(dict(item=f'N{n} {device} {label}', traceback=traceback.format_exc()))
                    c.check(f'N{n} {device} {label}', 'measurement execution', False, True, tol=0)
                    save(); gc.collect()
                    continue
                output['tori'][str(n)]['results'][device+' '+label] = result
                residuals = output['tori'][str(n)]['singlet_residual']
                residuals[device] = max(residuals.get(device, 0.), max(result['singlet']['residuals']))
                compare_measure(c, f'N{n} {device} {label}', result, expected)
                if name == 'site_up':
                    check_site_up_sum_rule(c, f'N{n} {device} {label}', result['source']['mixture']['norm2'],
                                          [src['norm2'] for src in result['source']['per_state']])
                if name == 'bowtie_rank1':
                    c.check(f'N{n} {device} {label}', 'measure region record',
                            result['rule'].get('region') == ts.region_bonds(t, data['positions']), True, tol=0)
                if name == 'sub0_wave':
                    # Gamma singlet -> precisely the requested momentum.
                    singlet_gamma = next(x['weight'] for x in result['singlet']['momentum_weights'] if x['k'] == ['0', '0'])
                    if singlet_gamma >= 1-FIRST_ORDER and not result['source']['mixture']['zero']:
                        weights = {tuple(x['k']): x['weight'] for x in result['source']['mixture']['momentum_weights']}
                        c.check(f'N{n} {device} {label}', 'rule momentum sign', weights[tuple(str(x) for x in k)], 1., tol=FIRST_ORDER)
                if name == 'not_spin1':
                    print('not_spin1:', result['status'], '(accidentally pure)' if result['source']['mixture']['spin1'] else '', flush=True)
                del result
                gc.collect()
                if device == 'gpu':
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
                save()
        for device in ('gpu', 'cpu'):
            records = output['tori'][str(n)]['results']
            residual = output['tori'][str(n)]['singlet_residual'].get(device)
            print(f'N={n} {device} singlet maximum residual: {residual}', flush=True)
            for a, b in (('site_z', 'site_up'), ('bowtie_rank1_dense', 'bowtie_rank1')):
                for quantity in ('R', 'w'):
                    qa = records.get(device+' '+a, {}).get(quantity)
                    qb = records.get(device+' '+b, {}).get(quantity)
                    if qa and qb:
                        c.check(f'N{n} {device} {a} == {b}', quantity, qa['mixture'], qb['mixture'], tol=SECOND_ORDER)
                    else:
                        c.check(f'N{n} {device} {a} == {b}', quantity+' available', False, True, tol=0)
            dense = records.get(device+' bowtie_rank1_dense'); terms = records.get(device+' bowtie_rank1')
            if dense and terms:
                c.check(f'N{n} {device} dense == terms', 'norm', dense['source']['mixture']['norm2'], terms['source']['mixture']['norm2'], relative=True, tol=SECOND_ORDER)
            stot = records.get(device+' stot_up')
            if stot:
                c.check(f'N{n} {device} stot_up', 'zero required', stot['source']['mixture']['zero'], True, tol=0)
            if n == 12:
                bad = ts.with_momentum(ts.load_rule(HERE/'rules'/'sub0_wave.json'), ('1/3', '1/3'))
                result = ts.measure(*vec, bad, device=device)
                c.check(f'N12 {device}', 'disallowed momentum refused', result['status'] == 'momentum not allowed on this torus', True, tol=0)
                output['tori'][str(n)]['results'][device+' disallowed'] = result
            # Test region unwrapping across periodic boundaries, including
            # negative coordinates, distinctness and disconnected rejection.
            positions = [[0, 0, 0], [0, 0, 1], [0, 0, 2], [-1, 0, 1], [0, -1, 2]]
            ring = [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]]
            for region_name, region_positions, bond_count in (('bowtie', positions, 6), ('ring', ring, 3)):
                item = f'N{n} {device} {region_name}'
                expected_region = ref_region_bonds(t, region_positions)
                actual_region = ts.region_bonds(t, region_positions)
                c.check(item, 'lattice bond count', len(expected_region['lattice_bonds']), bond_count, tol=0)
                for field in ('lattice_bonds', 'torus_bonds', 'wrap_bonds', 'missing_bonds', 'boundary_bonds', 'wraps'):
                    c.check(item, 'region '+field, actual_region[field] == expected_region[field], True, tol=0)
                c.check(item, 'region no missing bonds', len(actual_region['missing_bonds']), 0, tol=0)
                if n == 12 and region_name == 'ring':
                    c.check(item, 'ring wraps', actual_region['wraps'], True, tol=0)
                    c.check(item, 'ring wrap pairs', actual_region['wrap_bonds'] == [[0, 3]], True, tol=0)
            sites = ref_place(t, positions)
            c.check(f'N{n} {device}', 'place signed shifts', ts.place(t, positions) == sites, True, tol=0)
            lifted = ts.region_positions(t, sites)
            c.check(f'N{n} {device}', 'BFS round trip', ts.place(t, lifted, t['cell'][sites[0]]) == sites, True, tol=0)
            bonds = {frozenset((i, j)) for i, j, *_ in t['bonds']}
            far = next(i for i in range(1, n) if frozenset((0, i)) not in bonds)
            disconnected = False
            try:
                ts.region_positions(t, [0, far])
            except ValueError as exc:
                disconnected = 'not connected' in str(exc)
            c.check(f'N{n} {device}', 'disconnected region refused', disconnected, True, tol=0)
            duplicate = ts._rule('duplicate', [[0, 0, 0], [*t['T1'], 0]],
                                 np.kron(np.array([[0., 0.], [1., 0.]]), np.eye(2)), 'one', (0, 0))
            rejected = ts.measure(*vec, duplicate, device=device)
            c.check(f'N{n} {device}', 'duplicate sites refused', rejected['status'] == 'rule does not fit on this torus', True, tol=0)
        save(); del ref; gc.collect()
    print('maximum differences:', json.dumps(output['maximum_difference']), flush=True)
    print('first failure:', json.dumps(c.first_failure), flush=True)
    raise SystemExit(1 if c.first_failure else 0)


if __name__ == '__main__':
    main()
