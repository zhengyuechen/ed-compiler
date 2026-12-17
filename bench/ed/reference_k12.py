"""Two CPU reference lanes for verified.py. No performance comparison across different search spaces."""
from pathlib import Path
import sys

import numpy as np


def run_reference(row, met):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'explore' / 'su2ed'))
    from su2ed_proto import KagomeSU2
    from test_proto import full_h, coupled_states
    from edc.lattice.clusters import LatticeCluster
    from physical_vectors import diagnostics
    case, cfg = row['case'], row['config']
    su = cfg['backend'] == 'su2'
    row.update(engine='KagomeSU2' if su else 'full_h', device='cpu', solver='numpy.linalg.eigh',
               search_domain='S=0, Gamma' if su else 'M=0', comparison='accuracy_only')
    with met.phase('model'):
        cl = LatticeCluster('kagome', *case['periods'])
    with met.phase('basis'):
        if su:
            eng = KagomeSU2(*case['periods'], Stot=0)
        else:
            H, conf, ix = full_h(cl, case['nup'])
    with met.phase('connectivity'):
        A = eng.dense() if su else H.toarray()
        row['memory']['components'].update(one_vector=8*len(A), connectivity=A.nbytes,
                                            communication=0, workspace=None, basis=None)
    if len(A) != case['dim']:
        return 'wrong_sector'
    with met.phase('warmup'):
        x = np.random.default_rng(cfg['seed']).normal(size=len(A))
        A @ x
    with met.phase('matvec'):
        A @ x
    with met.phase('solve'):
        ev, V = np.linalg.eigh(A)
        energy = float(ev[0])
        row['stop'] = 'dense'
    with met.phase('reconstruction'):
        if su:
            H, conf, ix = full_h(cl, case['nup'])
            v = coupled_states(eng, conf, ix) @ V[:, 0]
        else:
            v = V[:, 0]
    with met.phase('verification'):
        bits = (conf[:, None] >> np.arange(cl.N)) & 1
        spin2 = (bits @ bits.T == 5) + 6. * np.eye(len(conf))
        def translate(p):
            ind = np.argsort(bits @ (1 << np.asarray(p)))
            return lambda state: state[ind]
        perms, chars, _ = cl.group((0., 0.), case['irrep'])
        dest = np.searchsorted(conf, bits @ (1 << np.asarray(perms)).T)
        def project(state):
            return (state[dest] + state[::-1][dest]) @ np.conj(chars) / (2 * len(chars))
        q = diagnostics(v, energy, H.dot, case['J'][0], case['reference'], spin2.dot, 0,
                        dict(Tx=(translate(cl.tx), 1), Ty=(translate(cl.ty), 1)), project,
                        cfg['target'], cfg['energy_atol'])
        row['quality'].update(q, energy=energy, dimension=len(A), physical_dimension=len(v),
                              rayleigh=float(np.vdot(v, H @ v).real/np.vdot(v, v).real))
