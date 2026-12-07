"""Opt-in joint layout and scalar-dispatch selection for ordinary CPU ED.

The candidate family and symbolic counts come from ``edc.ed.autolayout``. Every
admitted layout is measured with both the original scalar matvec and the safe
native scalar wrapper when their memory guards permit. The existing default
layout is considered first. Only one large engine is retained at a time.

The deployment score is layout setup + strategy factory/first-use warmup +
expected_products * median resident product time. It assumes shared kernels
have been prepared. It is NOT total one-shot time: preparation, every pilot,
and rebuilding/warming the winner are charged separately and included in
``total_seconds_before_solve``. This bounded candidate search is not a global
layout optimum. The existing LayoutEngine defaults are never changed.

Memory guards cover layout construction, reserved vectors (at least two for
pilot x/y), and native private vectors/pointer metadata. They exclude Python/
compiler memory and later unreserved Krylov, reduced-basis or observable
allocations. They are not whole-job limits, and the original construction
admission does not transfer to a changed Hamiltonian after retune.
"""
from __future__ import annotations

import ctypes
import gc
import math
from operator import index
import time

import numpy as np

import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.ed.glayout_native as native


def _candidate_extra_bytes(candidate, strategy):
    if strategy == 'original' or not candidate['dimension']:
        return 0
    vector_bytes = 2*candidate['dimension']*(8 if candidate['real'] else 16)
    lays = candidate['layouts']
    metadata = len(lays)*ctypes.sizeof(native._LayoutRecord)
    metadata += np.dtype(np.uintp).itemsize*(2*sum(l['orbit_size'] for l in lays)+2*(2*candidate['w']+1))
    return int(vector_bytes+metadata)


def _live_extra_bytes(engine, strategy):
    if strategy == 'original' or not engine.dim or not engine._bs:
        return 0
    metadata = len(engine._bs)*ctypes.sizeof(native._LayoutRecord)
    metadata += np.dtype(np.uintp).itemsize*(2*sum(len(engine._lays[q].D) for q in engine._bs)+2*engine.P2)
    return int(2*engine.dim*np.dtype(engine.dtype).itemsize+metadata)


def _validate_retune_model(engine, model):
    """Check the fixed symmetry block before any engine or evidence mutation.

    LayoutEngine's aggregate coupling check alone can miss balanced changes
    inside a representative pair. Recover its actual site permutations from
    the stored part action and one-bit word images, then compare every bond.
    This work occurs only on retune, never in a product.
    """
    if model.n != engine.N:
        raise ValueError('retuned model must have the same number of sites as the engine')
    if np.any(model.h):
        raise ValueError('scalar execution retune requires zero fields')
    bonds = {q: tuple(map(float, v)) for q, v in model.bonds.items() if any(v)}
    if not bonds:
        return
    values = np.asarray(list(bonds.values()), dtype=np.float64)
    for g, destinations in enumerate(engine._PI):
        permutation = np.empty(engine.N, dtype=np.int64)
        for source, sites in enumerate(engine.parts):
            target = int(destinations[source])
            for bit, site in enumerate(sites):
                word = int(engine._WTT[g, target, 1 << bit])
                permutation[site] = engine.parts[target][word.bit_length()-1]
        transformed = [bonds.get(tuple(sorted((int(permutation[i]), int(permutation[j])))),
                                 (0., 0.)) for i, j in bonds]
        if not np.allclose(values, transformed, rtol=1e-12, atol=1e-13):
            raise ValueError('retuned Hamiltonian is not invariant under the engine site permutation group')


class _ScalarExecution:
    def __init__(self, engine, strategy, report, budget):
        self.engine, self.strategy, self.report, self.budget = engine, strategy, report, budget
        # Bind the class implementation, not a previously installed instance
        # dispatch. Neither this path nor native_matvec calls engine.matvec.
        self.original = gl.LayoutEngine.matvec.__get__(engine, type(engine))
        self._original_retune = gl.LayoutEngine.retune.__get__(engine, type(engine))
        self._fn = native.native_matvec(engine) if strategy == 'native' else self.original
        self.backend = 'cpu_native_serial_matvec' if strategy == 'native' else 'cpu_original_layout_matvec'
        self._initial_bonds = engine._bs
        self._initial_evidence = bool(report.get('timing_evidence_valid', False))
        self._retuned = False

    @property
    def timing_evidence_valid(self):
        changed = self._retuned or self.engine._bs is not self._initial_bonds
        valid = self._initial_evidence and not changed
        self.report['timing_evidence_valid'] = valid
        self.report['retuned_since_selection'] = changed
        if changed:
            self.report['construction_admission_valid_for_current_model'] = False
        return valid

    @property
    def workspace_bytes(self):
        return _live_extra_bytes(self.engine, self.strategy)

    @property
    def metadata_bytes(self):
        return int(getattr(self._fn, 'metadata_bytes', 0))

    @property
    def numeric_workspace_bytes(self):
        return int(getattr(self._fn, 'workspace_bytes', 0))

    @property
    def allocated_numeric_workspace_bytes(self):
        return int(getattr(self._fn, 'allocated_workspace_bytes', 0))

    def __call__(self, x, y, accumulate=False):
        _ = self.timing_evidence_valid
        need = self.workspace_bytes
        if need > self.budget:
            raise MemoryError(f'scalar execution requires {need} private vector/metadata bytes; '
                              f'its additional-workspace allowance is {self.budget}; reselect execution')
        result = self._fn(x, y, accumulate=accumulate)
        self.report['current_execution_private_bytes'] = need
        self.report['current_execution_metadata_bytes'] = self.metadata_bytes
        return result

    def retune(self, model):
        _validate_retune_model(self.engine, model)
        try:
            return self._original_retune(model)
        finally:
            self._retuned = True
            _ = self.timing_evidence_valid


def install_scalar_execution(engine, strategy, report, workspace_budget_bytes):
    """Install an already chosen scalar strategy and return ``engine``.

    This helper does not construct or validate a layout. Its budget covers only
    strategy-private numeric vectors plus steady pointer metadata. The caller must
    separately validate the engine construction. A cached report should set
    ``timing_evidence_valid=False``; installing it does not claim fresh timing.
    Sequential retunes remain numerically correct, mark timing/admission stale,
    and are subject to the private-workspace check at the next product.
    Models with changed site count, nonzero fields or broken site symmetry are
    rejected before mutating the engine or its timing evidence.
    The original strategy retains LayoutEngine's contiguous, distinct,
    exact-dtype array contract; the native strategy handles copying when needed.
    Caller alias/dtype/stride conversions and retune metadata-refresh transients
    are not covered; ordinary contiguous, distinct solver vectors avoid copies.
    """
    if not isinstance(engine, gl.LayoutEngine):
        raise TypeError('scalar execution requires a LayoutEngine')
    if engine.device != 'cpu' or engine.expand != 'table' or engine.fold != 'table':
        raise ValueError('scalar execution supports CPU table/table layouts only')
    if strategy not in ('original', 'native'):
        raise ValueError('scalar strategy must be original or native')
    budget = index(workspace_budget_bytes)
    if budget < 0 or _live_extra_bytes(engine, strategy) > budget:
        raise MemoryError('selected scalar execution exceeds its private vector/metadata allowance')
    dispatch = _ScalarExecution(engine, strategy, report, budget)
    engine.original_matvec = dispatch.original
    engine.matvec = dispatch
    engine.retune = dispatch.retune
    engine.execution_selection_report = report
    report.update(selected_strategy=strategy, selected_backend=dispatch.backend,
                  execution_workspace_budget_bytes=budget,
                  execution_workspace_budget_scope='strategy-private numeric vectors and steady pointer metadata only; engine construction validated separately; alias/dtype/stride copies and retune metadata-refresh transients excluded',
                  retuned_since_selection=False,
                  construction_admission_valid_for_current_model=True)
    _ = dispatch.timing_evidence_valid
    return engine


def _prepare_shared(real):
    handles, variants = [], []
    for code_dtype in (np.uint8, np.uint16):
        for strategy, factory in (('original', gl._cpu_library), ('native', native._library)):
            start = time.perf_counter()
            handles.append(factory(real, code_dtype))
            variants.append(dict(strategy=strategy, real=bool(real), code_dtype=np.dtype(code_dtype).name,
                                 seconds=time.perf_counter()-start))
    return handles, variants


def _vectors(engine, seed):
    x = np.empty(engine.dim, engine.dtype)
    np.random.default_rng(seed).standard_normal(out=x.view(np.float64))
    y = np.empty_like(x)
    y.fill(0)
    return x, y


def _sample(fn, x, y, calls, deadline):
    # Ordinary Lanczos uses accumulation. Reset outside the measured interval
    # so the bounded repeated pilot has a controlled starting output.
    y.fill(0)
    start, completed = time.perf_counter(), 0
    for _ in range(calls):
        fn(x, y, accumulate=True)
        completed += 1
        if time.perf_counter() >= deadline:
            break
    return (time.perf_counter()-start)/completed, completed


def _measure_products(engine, candidate, layout_setup, expected_products, repeats,
                      sample_seconds, max_calls, deadline, seed):
    """All large references stay in this frame and are released before return."""
    vector_start = time.perf_counter()
    x, y = _vectors(engine, seed)
    vector_setup = time.perf_counter()-vector_start
    functions, rows = {}, {}
    for strategy in ('original', 'native'):
        admission = candidate['strategy_admission'][strategy]
        if not admission['eligible']:
            continue
        start = time.perf_counter()
        # Measure the same safe dispatch as the installed solve path, including
        # its private-budget and evidence bookkeeping, not a bare-kernel proxy.
        fn = _ScalarExecution(engine, strategy, {'timing_evidence_valid': True},
                              admission['private_bytes'])
        factory_seconds = time.perf_counter()-start
        y.fill(0)
        start = time.perf_counter()
        fn(x, y, accumulate=True)
        first_use = time.perf_counter()-start
        y.fill(0)
        start = time.perf_counter()
        fn(x, y, accumulate=True)
        calibration = max(time.perf_counter()-start, 1e-9)
        functions[strategy] = fn
        rows[strategy] = dict(candidate_id=candidate['candidate_id'], strategy=strategy,
                              layout_setup_seconds=layout_setup,
                              factory_preparation_seconds=factory_seconds,
                              first_use_seconds=first_use,
                              calibration_seconds=calibration,
                              setup_seconds=layout_setup+factory_seconds+first_use,
                              pilot_vector_setup_seconds=vector_setup,
                              target_calls_per_sample=min(max_calls, max(1, math.ceil(sample_seconds/calibration))),
                              samples_seconds=[], calls_per_sample=[],
                              private_numeric_bytes=fn.numeric_workspace_bytes,
                              metadata_bytes=int(getattr(fn, 'metadata_bytes', 0)))
    names = list(functions)
    for repeat in range(repeats):
        if repeat and time.perf_counter() >= deadline:
            break
        for strategy in (names if repeat % 2 == 0 else names[::-1]):
            row = rows[strategy]
            seconds, calls = _sample(functions[strategy], x, y,
                                     row['target_calls_per_sample'], deadline)
            row['samples_seconds'].append(seconds)
            row['calls_per_sample'].append(calls)
    result = []
    for strategy in names:
        row = rows[strategy]
        median = float(np.median(row['samples_seconds']))
        row.update(median_product_seconds=median, completed_samples=len(row['samples_seconds']),
                   deployment_score_seconds=row['setup_seconds']+expected_products*median)
        result.append(row)
    return result


def choose_execution(model, nup, cl, k, irrep, flip=0, *, point_ops=None,
                     device='cpu', expected_products=200,
                     memory_budget_bytes=512*2**20, max_layouts=4,
                     tuning_seconds=30., repeats=5, sample_seconds=.01,
                     max_calls_per_sample=100, reserve_vectors=4,
                     chunk=65536, seed=9217, **discovery):
    """Return an engine with selected scalar execution and a complete report.

    The soft tuning budget includes common compilation, pilot engine builds,
    warmups and samples. A build/call is indivisible; at least the first eligible
    layout is completed with one sample per admitted strategy. The baseline is
    first whenever its original scalar strategy passes the guards.
    """
    start = time.perf_counter()
    if device != 'cpu':
        raise ValueError('joint execution selection currently supports CPU only')
    expected_products, memory_budget_bytes = index(expected_products), index(memory_budget_bytes)
    max_layouts, repeats, max_calls_per_sample = index(max_layouts), index(repeats), index(max_calls_per_sample)
    reserve_vectors, chunk = index(reserve_vectors), index(chunk)
    if expected_products < 0 or memory_budget_bytes <= 0 or max_layouts < 1 or repeats < 1 or max_calls_per_sample < 1:
        raise ValueError('invalid execution-selection count or memory budget')
    if reserve_vectors < 2 or chunk < 1:
        raise ValueError('at least two reserved vectors and a positive chunk are required')
    if not math.isfinite(tuning_seconds) or tuning_seconds <= 0 or not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError('timing budgets must be finite and positive')
    candidates = auto.analyze_candidates(model, nup, cl, k, irrep, flip,
                                        point_ops=point_ops, memory_budget_bytes=memory_budget_bytes,
                                        reserve_vectors=reserve_vectors, chunk=chunk, **discovery)
    for c in candidates:
        admissions = {}
        for strategy in ('original', 'native'):
            extra = _candidate_extra_bytes(c, strategy)
            need = c['guarded_peak_bytes']+extra
            reasons = list(c.get('rejections', []))
            if need > memory_budget_bytes and 'construction_memory_guard' not in reasons:
                reasons.append('execution_private_memory_guard')
            admissions[strategy] = dict(eligible=c['eligible'] and need <= memory_budget_bytes,
                                        guarded_peak_bytes=need, private_bytes=extra,
                                        rejections=reasons)
        c['strategy_admission'] = admissions
    eligible = [c for c in candidates if c['strategy_admission']['original']['eligible']]
    if not eligible:
        raise ValueError('no layout/strategy passes the construction memory/index guards')
    baseline = next((c for c in eligible if c['baseline']), None)
    ranked = sorted(eligible, key=lambda c: c['estimated_cpu_traffic_bytes'])
    shortlist = (([baseline] if baseline else [])+[c for c in ranked if c is not baseline])[:max_layouts]
    planning_seconds = time.perf_counter()-start
    pilot_start = time.perf_counter()
    prepare_start = time.perf_counter()
    handles, variants = _prepare_shared(eligible[0]['real'])
    preparation_seconds = time.perf_counter()-prepare_start
    deadline = pilot_start+tuning_seconds
    kwargs = dict(device='cpu', point_ops=point_ops, reserve_vectors=reserve_vectors, chunk=chunk)
    measurements, completed = [], []
    for c in shortlist:
        if completed and time.perf_counter() >= deadline:
            break
        build_start = time.perf_counter()
        e = gl.LayoutEngine(model, nup, cl, k, irrep, flip, parts=c['parts'], **kwargs)
        setup = time.perf_counter()-build_start
        if e.dim != c['dimension'] or sum(e.expanded.values()) != c['expanded_entries']:
            raise ArithmeticError('symbolic layout counts differ from the constructed engine')
        measurements.extend(_measure_products(e, c, setup, expected_products, repeats,
                                             sample_seconds, max_calls_per_sample, deadline,
                                             seed+c['candidate_id']))
        completed.append(c['candidate_id'])
        del e
        gc.collect()
    pilot_seconds = time.perf_counter()-pilot_start
    winner = min(measurements, key=lambda r: (r['deployment_score_seconds'], r['candidate_id'], r['strategy'] != 'original'))
    selected = next(c for c in eligible if c['candidate_id'] == winner['candidate_id'])
    report = dict(policy='measured_joint_layout_scalar', selected_candidate_id=selected['candidate_id'],
                  selected_parts=selected['parts'], selected_strategy=winner['strategy'],
                  baseline_candidate_id=baseline['candidate_id'] if baseline else None,
                  expected_products=expected_products, deployment_score_seconds=winner['deployment_score_seconds'],
                  deployment_score_scope='layout construction + strategy factory and discarded first-use warmup + expected_products times median resident product; shared preparation and search/rebuild overhead are additional',
                  candidates=candidates, measurements=measurements,
                  planned_candidate_ids=[c['candidate_id'] for c in shortlist],
                  completed_candidate_ids=completed,
                  skipped_candidates=[dict(candidate_id=c['candidate_id'], reason=('tuning_time_budget' if c in shortlist else 'max_layouts_shortlist'))
                                      for c in eligible if c['candidate_id'] not in completed],
                  planning_seconds=planning_seconds, common_preparation_seconds=preparation_seconds,
                  common_preparation_variants=variants, common_preparation_included_in_pilot=True,
                  product_mode='accumulate=True; output reset outside each timed sample',
                  measured_dispatch_includes_runtime_guards=True,
                  pilot_seconds=pilot_seconds, memory_budget_bytes=memory_budget_bytes,
                  reserved_vectors=reserve_vectors,
                  memory_budget_scope='CPU layout construction plus reserved vectors (at least two for pilot x/y) plus strategy-private numeric vectors/steady pointer metadata; excludes Python/compiler memory, alias/dtype/stride copies, retune metadata-refresh transients, and later unreserved reduced-basis/Krylov/observable allocations',
                  whole_job_memory_limit=False, time_budget_seconds=tuning_seconds,
                  time_budget_is_soft=True,
                  time_budget_scope='common preparation plus pilot builds, warmups and samples; first eligible layout and one sample per admitted strategy always complete',
                  max_large_engines_retained=1, timing_evidence_valid=True,
                  search_scope='bounded exact-count candidate family crossed with two scalar implementations; not a global layout optimum')
    final_start = time.perf_counter()
    engine = gl.LayoutEngine(model, nup, cl, k, irrep, flip, parts=selected['parts'], **kwargs)
    report['final_engine_setup_seconds'] = time.perf_counter()-final_start
    install_start = time.perf_counter()
    install_scalar_execution(engine, winner['strategy'], report,
                             memory_budget_bytes-selected['guarded_peak_bytes'])
    report['final_strategy_install_seconds'] = time.perf_counter()-install_start
    warm_start = time.perf_counter()
    x, y = _vectors(engine, seed)
    engine.matvec(x, y, accumulate=True)
    del x, y
    report['final_warmup_seconds'] = time.perf_counter()-warm_start
    report['final_setup_seconds'] = time.perf_counter()-final_start
    report['total_seconds_before_solve'] = time.perf_counter()-start
    report['one_shot_expected_seconds_including_pilot'] = report['total_seconds_before_solve']+expected_products*winner['median_product_seconds']
    # Keep prepared library handles alive until all construction has finished.
    del handles
    return engine, report
