"""Check permutation-derived momentum images against explicit spin-basis products."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'explore'/'su2ed')]
from su2ed_proto import KagomeSU2
from su2ed_pg import PointGroup
from su2ed_adapt import AdaptedBasis


def check(periods):
    h = KagomeSU2(*periods)
    p = h.part
    def action(blocked):
        tic = time.perf_counter()
        pg = PointGroup(h, blocked=blocked, log=lambda *_: None)
        ab = AdaptedBasis(h, PG=pg, log=lambda *_: None)
        signed = {(g, a, t): ab.monomial(g, a, t) for g in pg.ops for a in range(3) for t in p.tS}
        return pg, signed, time.perf_counter()-tic
    ref, old, t0 = action(False)
    new, cur, t1 = action(True)
    assert ref.kimg == new.kimg and ref.little == new.little
    worst = 0.
    for key in old:
        worst = max(worst, float(np.max(np.abs(ref.U(*key)-new.U(*key)))))
        for a, b in zip(old[key], cur[key]):
            np.testing.assert_array_equal(a, b)
    assert worst < 1e-10
    return dict(periods=periods, N=h.N, arrays=len(old), error=worst, dense=t0, blocked=t1)


if __name__ == '__main__':
    for periods in [((2, 0), (0, 2)), ((2, -2), (-2, -1)), ((2, 2), (-2, 2)),
                    ((2, 1), (-2, 4)), ((5, 0), (0, 2)), ((2, 2), (-2, 4)), ((2, 3), (-4, 1))]:
        print(json.dumps(check(periods)), flush=True)
