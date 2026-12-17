"""End-to-end accuracy fixture. Lift actual U(1) and SU(2) states to all 924 M=0 configurations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'explore'/'su2ed')]
from physical_vectors import diagnostics, subspace_error
from edc.ed.sub import SubEngine
from edc.hubbard.sym import ground_state_vector, lanczos
from su2ed_proto import KagomeSU2
from test_proto import full_h, coupled_states


def fixture(target):
    coupled = KagomeSU2((2, 0), (0, 2), Stot=0)
    cl = coupled.cl
    h, conf, ix = full_h(cl, 6)
    ev, V = np.linalg.eigh(h.toarray())
    assert len(ev) == 924 and ev[1] - ev[0] > 1e-6
    # At M=0, S^2 = S^- S^+. Off-diagonal entries exchange one up and one down.
    bits = (conf[:, None] >> np.arange(12)) & 1
    spin2 = (bits @ bits.T == 5) + 6. * np.eye(len(ev))
    def translate(p):
        dest = np.searchsorted(conf, bits @ (1 << np.asarray(p)))
        return lambda v: v[np.argsort(dest)]
    trans = {'Tx': (translate(cl.tx), 1), 'Ty': (translate(cl.ty), 1)}
    # Build a character projector independently of SubEngine's orbit tables.
    perms, chars, _ = cl.group((0., 0.), 'X2')
    chars = np.asarray(chars, complex).conj()
    dest = np.searchsorted(conf, bits @ (1 << np.asarray(perms)).T)
    def project(v):
        return ((v[dest] + v[::-1][dest]) @ chars) / (2 * len(chars))
    eng = SubEngine(cl.heisenberg(1.), 6, cl, (0., 0.), 'X2', 1, device='cpu',
                    stored=False, store_states=True)
    uE, _, _ = lanczos(eng, small=0, tol=1e-12, rtol=1e-12, maxit=500, seed=42)
    u, _, _ = ground_state_vector(eng, refine=0)
    original = ((eng.arrs['ST'].astype(np.int64)[:, None] >> np.arange(12)) & 1) @ (1 << np.asarray(eng._order))
    reps = np.searchsorted(conf, original)
    cols = np.eye(eng.dim)[None, :, :]
    # Project all representatives in one matrix product. Avoid a loop over either states or group operations.
    delta = np.zeros((len(ev), eng.dim))
    delta[reps] = cols[0]
    lift = np.einsum('igj,g->ij', delta[dest]+delta[::-1][dest], chars, optimize=True)
    lift /= np.linalg.norm(lift, axis=0)
    assert np.linalg.norm(lift.conj().T @ lift-np.eye(eng.dim)) < 1e-11
    sE, s = np.linalg.eigh(coupled.dense())
    Phi = coupled_states(coupled, conf, ix)
    ext, W = eigsh(h, k=1, which='SA', tol=1e-13, v0=np.random.default_rng(42).normal(size=len(ev)))
    def assess(v, e, ref=ev[0], spin=0, translations=trans, proj=project):
        return diagnostics(v, float(e), h.dot, 1., ref, spin2.dot, spin, translations, proj, target)
    rows = {}
    for name, e, v in [('dense', ev[0], V[:, 0]), ('scipy', ext[0], W[:, 0]),
                       ('sub', uE, lift @ u), ('su2', sE[0], Phi @ s[:, 0])]:
        q = assess(v, e)
        q.update(energy=float(e), vector_error=subspace_error(V[:, :1], v[:, None]))
        print(name, q, file=sys.stderr)
        assert q['ground_match'] and q['vector_error'] < target
        rows[name] = q
    # Select the lowest degenerate M=0 eigenspace, rotate its basis and replace one member.
    j = int(np.flatnonzero(np.diff(ev) < 1e-10)[0])
    Z = V[:, np.abs(ev-ev[j]) < 1e-10]
    rotated = Z @ np.linalg.qr(np.random.default_rng(82).normal(size=(Z.shape[1], Z.shape[1])))[0]
    replaced = rotated.copy()
    replaced[:, 0] = V[:, 0]
    rot, wrong = subspace_error(Z, rotated), subspace_error(Z, replaced)
    assert rot < target and wrong > .99
    g = V[:, 0]
    negatives = dict(excited=assess(Phi @ s[:, 1], sE[1]), wrong_spin=assess(g, ev[0], spin=1),
                     wrong_irrep=assess(g, ev[0], proj=lambda v: v-project(v)),
                     wrong_k=assess(g, ev[0], translations=dict(trans, Tx=(trans['Tx'][0], -1))),
                     no_reference=assess(g, ev[0], ref=None))
    assert negatives['excited']['eigenpair_ok'] and negatives['excited']['energy_error'] > 1e-9
    assert negatives['no_reference']['ground_match'] is None
    assert all(q['eigenpair_ok'] and not q['ground_match'] for q in negatives.values())
    assert all(not negatives[name]['sector_ok'] for name in ('wrong_spin', 'wrong_irrep', 'wrong_k'))
    return dict(case='K12', nup=6, J=[1.], target=target, seed=42, energies_search_domain='all M=0',
                dimensions=dict(dense=len(ev), sub=eng.dim, su2=coupled.dim), physical=rows,
                degeneracy=dict(energy=float(ev[j]), rank=Z.shape[1], rotated=rot, replaced=wrong),
                negative_controls=negatives)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target', type=float, default=1e-8, choices=[1e-6, 1e-8, 1e-10])
    args = ap.parse_args()
    print(json.dumps(fixture(args.target), allow_nan=False))
