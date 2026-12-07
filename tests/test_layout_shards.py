"""Check the distributed-layout reference against the unchanged scalar product."""
import numpy as np
from types import SimpleNamespace
import edc.lattice.clusters as L
import edc.hubbard.sym as hs
from edc.ed.glayout import LayoutEngine
from edc.ed.layout_shards import SpectatorShardPlan, nondominated_reports


def guards_and_frontier():
    # Empty sectors must still charge per-rank structures before allocating them.
    empty = SimpleNamespace(device='cpu', expand='table', fold='table', expanded={},
                            dim=0, _lays={}, _bs={}, dtype=np.float64)
    try:
        SpectatorShardPlan(empty, ranks=1000, max_plan_bytes=4096)
    except ValueError as exc:
        assert 'max_plan_bytes' in str(exc)
    else:
        raise AssertionError('empty sectors must not bypass the per-rank memory guard')
    plan = SpectatorShardPlan(empty, ranks=4)
    assert plan.apply(np.zeros(0, np.float64)).shape == (0,)
    assert plan.report()['total_payload_values'] == 0

    # Perfectly balanced two- and four-rank cases have equal normalized imbalance
    # but different maximum work. Neither of this tradeoff pair dominates.
    two = dict(name='two', ranks=2, total_payload_values=10,
               pair_work_by_rank=[4, 4], pair_work_imbalance=1.)
    four = dict(name='four', ranks=4, total_payload_values=20,
                pair_work_by_rank=[2, 2, 2, 2], pair_work_imbalance=1.)
    dominated = dict(name='dominated', ranks=4, total_payload_values=20,
                     pair_work_by_rank=[4, 4, 0, 0], pair_work_imbalance=2.)
    assert {r['name'] for r in nondominated_reports([two, four, dominated])} == {'two', 'four'}


def run():
    guards_and_frontier()
    rng = np.random.default_rng(7381)
    worst = 0.0
    comparisons = 0
    seen_complex = False
    for kind, a, b in [('kagome', (3, 0), (0, 2)),
                       ('square', (4, 0), (0, 4)),
                       ('triangular', (2, 2), (-2, 4))]:
        cl = L.LatticeCluster(kind, a, b)
        model = cl.heisenberg(1.0, 0.17)
        sectors = hs.sectors(cl, cl.N//2, cl.N-cl.N//2)
        picked = []
        for sector in sectors:
            k, ir, fl, pops, _ = sector
            e = LayoutEngine(model, cl.N//2, cl, k, ir, fl, point_ops=pops)
            if e.dim == 0 or any(real == e.real for real in picked):
                continue
            picked.append(e.real)
            seen_complex |= not e.real
            x = rng.standard_normal(e.dim).astype(e.dtype)
            if not e.real:
                x += 1j*rng.standard_normal(e.dim)
            ref = np.empty_like(x)
            e.matvec(x, ref)
            for ranks in (1, 2, 4):
                for columns in ('contiguous', 'balanced'):
                    baseline = None
                    for ownership in ('contiguous', 'balanced-greedy'):
                        plan = SpectatorShardPlan(e, ranks, columns, ownership)
                        y = plan.apply(x)
                        err = float(np.max(np.abs(y-ref)))
                        worst = max(worst, err)
                        assert err < 2e-12, (kind, sector, ranks, columns, ownership, err)
                        report = plan.report()
                        assert report['unconstrained_owner_lower_bound_values'] <= report['total_payload_values']
                        assert max(report['owned_rows'])-min(report['owned_rows']) <= 1
                        assert report['pair_remote_reads'] == 0
                        assert 'Fixed shard decomposition' in report['lower_bound_scope']
                        assert 'Nominal pair-loop volume' in report['work_model']
                        assert report['maximum_pair_loop_work'] == max(report['pair_work_by_rank'])
                        if ranks == 1:
                            assert report['total_payload_values'] == 0
                        if baseline is None:
                            baseline = report['total_payload_values']
                        else:
                            assert report['total_payload_values'] <= baseline
                        comparisons += 1
            if len(picked) == 2:
                break
    assert seen_complex
    print({'comparisons': comparisons, 'maximum_absolute_error': worst,
           'complex_momentum_checked': seen_complex})


if __name__ == '__main__':
    run()
