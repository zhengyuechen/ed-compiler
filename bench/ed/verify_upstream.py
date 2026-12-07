"""Check modified DMRG paths against a pristine checkout, including full states."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.dmrg.layer as current


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('--output', default='research/automatic_layout/upstream_verification.json')
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('edc_dmrg_pristine', args.baseline/'edc_dmrg.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows = []
    cases = [('square12', 'square', 3, 4, 0., 1., 64),
             ('kagome16_far_xxz', 'kagome', 3, 2, .2, .7, 96),
             ('kagome60', 'kagome', 7, 3, 0., 1., 96)]
    for name, kind, lx, ly, j2, delta, D in cases:
        reference = None
        for module, mode in [(old, 'upstream'), (current, 'baseline'),
                             (current, 'cached'), (current, 'planned')]:
            lattice = (module.square_cylinder if kind == 'square' else module.kagome_cylinder)(lx, ly, J2=j2)
            model = module.Model(lattice, Delta=delta)
            options = {} if mode == 'upstream' else {'contraction': mode}
            energy, eng, info = module.ground_state(model, D, seed=0, **options)
            digest = hashlib.sha256()
            for plan, tensor in zip(eng.plan, eng.M):
                digest.update(plan.DL.tobytes()); digest.update(plan.DR.tobytes())
                digest.update(tensor.tobytes())
            signature = (energy, info['energies'], info['products'], digest.hexdigest())
            if reference is None:
                reference = signature
            assert signature == reference, (name, mode, 'differs from upstream trajectory/state')
            row = dict(case=name, mode=mode, energy=energy, products=info['products'], state_sha256=signature[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
            del eng
    Path(args.output).write_text(json.dumps(dict(scope='bitwise equivalence; no timing claim', results=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
