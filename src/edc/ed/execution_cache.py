"""Explicit JSON choice reuse for the joint CPU ED execution planner.

Only a validated layout/dispatch choice and historical timing evidence are
stored. No basis tables, executable code, vectors, or numerical results are
deserialized. A hit repeats the exact symbolic layout and memory/index checks,
constructs one fresh engine, and installs the chosen live scalar strategy.

The key includes the exact Hamiltonian, symmetry action/characters, geometry,
selection options, relevant source hashes, compiler identity, CPU affinity and
declared thread settings. Shared-host load and actual runtime thread overrides
are not represented: a hit is historical calibration, never a new timing claim.
The explicit cache file is replaced atomically. Malformed, stale, or oversized
records cause a fresh selection; a write failure is reported without losing a
successfully constructed engine.
"""
from __future__ import annotations

import datetime
import hashlib
import inspect
import json
import math
from operator import index
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

import edc
import edc.ed.autolayout as auto
import edc.ed.execution as execution
import edc.ed.glayout as gl


FORMAT_VERSION = 1
MAX_CACHE_BYTES = 2**20
_SOURCES = ('edc/__init__.py', 'edc/lattice/square.py', 'edc/lattice/clusters.py', 'edc/ed/glayout.py',
            'edc/ed/glayout_native.py', 'edc/ed/autolayout.py', 'edc/ed/execution.py',
            'edc/ed/execution_cache.py')
_THREAD_ENV = ('OMP_NUM_THREADS', 'OMP_DYNAMIC', 'OMP_PROC_BIND', 'OMP_PLACES',
               'OMP_SCHEDULE', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _json_value(value):
    """Canonical option values, including exact floating-point bit patterns."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, float):
        return {'float_hex': value.hex()}
    if isinstance(value, complex):
        return {'complex_hex': [value.real.hex(), value.imag.hex()]}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda t: str(t[0]))}
    raise TypeError(f'unsupported execution-cache option type: {type(value).__name__}')


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _options(model, nup, cl, k, irrep, flip, kwargs):
    bound = inspect.signature(execution.choose_execution).bind(model, nup, cl, k, irrep, flip, **kwargs)
    bound.apply_defaults()
    opts = dict(bound.arguments)
    for name in ('model', 'nup', 'cl', 'k', 'irrep', 'flip'):
        opts.pop(name)
    if isinstance(opts['point_ops'], (set, frozenset)):
        opts['point_ops'] = sorted(opts['point_ops'])
    if opts['device'] != 'cpu':
        raise ValueError('cached execution selection supports CPU only')
    for name in ('expected_products', 'memory_budget_bytes', 'max_layouts', 'repeats',
                 'max_calls_per_sample', 'reserve_vectors', 'chunk', 'seed'):
        opts[name] = index(opts[name])
    if opts['expected_products'] < 0 or opts['seed'] < 0:
        raise ValueError('expected_products and seed must be nonnegative')
    if min(opts[n] for n in ('memory_budget_bytes', 'max_layouts', 'repeats',
                            'max_calls_per_sample', 'chunk')) < 1 or opts['reserve_vectors'] < 2:
        raise ValueError('invalid execution-cache count or memory budget')
    if any(not math.isfinite(opts[n]) or opts[n] <= 0 for n in ('tuning_seconds', 'sample_seconds')):
        raise ValueError('timing budgets must be finite and positive')
    return opts


def _environment():
    cpu = platform.processor()
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    try:
        p = subprocess.run([edc.CC[0], '--version'], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=5, check=False)
        compiler = p.stdout.splitlines()[0] if p.stdout else f'exit={p.returncode}'
    except (OSError, subprocess.TimeoutExpired) as exc:
        compiler = type(exc).__name__
    return dict(system=platform.system(), machine=platform.machine(), cpu=cpu,
                python=list(sys.version_info[:3]), numpy=np.__version__,
                compiler_command=list(edc.CC), compiler_identity=compiler,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                declared_thread_environment={n: os.environ.get(n) for n in _THREAD_ENV})


def _fingerprint(model, nup, cl, k, irrep, flip, opts):
    perms, chars = auto._group(cl, k, irrep, opts['point_ops'])
    root = Path(__file__).resolve().parents[2]                        # src/ (the sources are named from there)
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in _SOURCES}
    env = _environment()
    positions = ([cl.where(i) for i in range(cl.N)] if hasattr(cl, 'where') else
                 np.asarray(cl.coord).tolist() if hasattr(cl, 'coord') else None)
    body = dict(format=FORMAT_VERSION,
                model=dict(n=model.n, fields=np.asarray(model.h).tolist(),
                           bonds=[list(q)+list(v) for q, v in sorted(model.bonds.items())]),
                sector=dict(nup=nup, k=k, irrep=irrep, flip=flip),
                geometry=dict(type=type(cl).__module__+'.'+type(cl).__qualname__, N=cl.N,
                              M=getattr(cl, 'M', None), positions=positions),
                permutations=perms, characters=chars, options=opts,
                source_sha256=hashes, environment=env)
    return dict(key=_digest(_json_value(body)), source_sha256=hashes, environment=env)


def _read(path, fingerprint):
    try:
        if path.stat().st_size > MAX_CACHE_BYTES:
            return None, 'oversized_cache'
        record = json.loads(path.read_text())
    except FileNotFoundError:
        return None, 'missing'
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None, 'unreadable_or_invalid_json'
    if not isinstance(record, dict) or record.get('format_version') != FORMAT_VERSION:
        return None, 'format_mismatch'
    stored_fingerprint = record.get('fingerprint')
    if not isinstance(stored_fingerprint, dict) or stored_fingerprint.get('key') != fingerprint['key']:
        return None, 'signature_mismatch'
    decision = record.get('decision')
    try:
        if not isinstance(record.get('calibration'), dict):
            return None, 'invalid_calibration'
        _digest(record['calibration'])  # reject nonfinite or excessively nested records
        if not isinstance(decision, dict) or record.get('decision_sha256') != _digest(decision):
            return None, 'invalid_decision_checksum'
        if decision.get('strategy') not in ('original', 'native'):
            return None, 'unsupported_strategy'
        parts = decision['parts']
        if not isinstance(parts, list) or not all(isinstance(p, list) for p in parts):
            return None, 'invalid_parts'
        if not all(type(site) is int for part in parts for site in part):
            return None, 'invalid_parts'
    except (TypeError, ValueError, KeyError, RecursionError):
        return None, 'invalid_decision'
    return record, 'hit'


def _write(path, record):
    data = json.dumps(record, indent=2, allow_nan=False)+'\n'
    if len(data.encode()) > MAX_CACHE_BYTES:
        raise ValueError('execution cache record exceeds the declared file-size bound')
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', prefix=path.name+'.',
                                         suffix='.tmp', dir=path.parent, delete=False) as f:
            name = f.name
            f.write(data)
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def _admit_record(record, model, nup, cl, k, irrep, flip, opts):
    # Reuse the public exact-count guard; a stored count is never trusted.
    candidates = auto.analyze_candidates(
        model, nup, cl, k, irrep, flip, point_ops=opts['point_ops'],
        memory_budget_bytes=opts['memory_budget_bytes'],
        reserve_vectors=opts['reserve_vectors'], chunk=opts['chunk'], **opts['discovery'])
    decision = record['decision']
    candidate = next((c for c in candidates if c['parts'] == decision['parts']), None)
    if candidate is None or not candidate['eligible']:
        return None, candidates, 'cached_layout_no_longer_admitted'
    if candidate['dimension'] != decision.get('dimension') or candidate['real'] != decision.get('real'):
        return None, candidates, 'cached_dimension_or_dtype_mismatch'
    private = execution._candidate_extra_bytes(candidate, decision['strategy'])
    if candidate['guarded_peak_bytes']+private > opts['memory_budget_bytes']:
        return None, candidates, 'cached_strategy_memory_rejection'
    return candidate, candidates, 'hit'


def choose_execution_cached(model, nup, cl, k, irrep, flip=0, *, cache_path, **kwargs):
    """Reuse an explicit matching choice, otherwise call ``choose_execution``.

    The exact model and all selection options are part of the key. A different
    expected product count, coupling, symmetry sector, source version or target
    configuration triggers a miss. Construction and strategy memory limits are
    rechecked before replay. The returned report always distinguishes current
    setup cost from historical timing evidence.
    """
    total_start = time.perf_counter()
    opts = _options(model, nup, cl, k, irrep, flip, kwargs)
    path = Path(cache_path).expanduser()
    fingerprint = _fingerprint(model, nup, cl, k, irrep, flip, opts)
    record, reason = _read(path, fingerprint)
    candidate, candidates = None, []
    if record is not None:
        candidate, candidates, reason = _admit_record(record, model, nup, cl, k, irrep, flip, opts)
    lookup_seconds = time.perf_counter()-total_start
    if candidate is not None:
        decision = record['decision']
        report = dict(policy='cached_joint_layout_scalar', cache_hit=True, cache_status='hit',
                      cache_path=str(path), cache_lookup_validation_seconds=lookup_seconds,
                      cache_fingerprint=fingerprint['key'],
                      cached_calibration=record['calibration'],
                      selected_candidate_id=candidate['candidate_id'], selected_parts=candidate['parts'],
                      selected_strategy=decision['strategy'],
                      baseline_candidate_id=next((c['candidate_id'] for c in candidates if c['baseline']), None),
                      expected_products=opts['expected_products'],
                      deployment_score_seconds=record['calibration'].get('deployment_score_seconds'),
                      deployment_score_scope='historical calibration from the matching cache record; not a current timing measurement',
                      candidates=candidates, measurements=[],
                      planning_seconds=lookup_seconds, common_preparation_seconds=0., pilot_seconds=0.,
                      memory_budget_bytes=opts['memory_budget_bytes'], reserved_vectors=opts['reserve_vectors'],
                      memory_budget_scope='current symbolic CPU construction guard plus reserved vectors and strategy-private vectors/metadata; excludes Python/compiler memory and later unreserved solver allocations',
                      whole_job_memory_limit=False, timing_evidence_valid=False,
                      calibration_is_current_measurement=False,
                      time_budget_is_soft=True, max_large_engines_retained=1,
                      search_scope='reuse one prior bounded-search choice after current signature and exact-count admission checks')
        start = time.perf_counter()
        engine = gl.LayoutEngine(model, nup, cl, k, irrep, flip, device='cpu',
                                 point_ops=opts['point_ops'], parts=candidate['parts'],
                                 reserve_vectors=opts['reserve_vectors'], chunk=opts['chunk'])
        report['final_engine_setup_seconds'] = time.perf_counter()-start
        if engine.dim != candidate['dimension'] or sum(engine.expanded.values()) != candidate['expanded_entries']:
            raise ArithmeticError('cached layout counts differ from reconstructed engine')
        install_start = time.perf_counter()
        execution.install_scalar_execution(engine, decision['strategy'], report,
                                           opts['memory_budget_bytes']-candidate['guarded_peak_bytes'])
        report['final_strategy_install_seconds'] = time.perf_counter()-install_start
        warm_start = time.perf_counter()
        x = np.zeros(engine.dim, engine.dtype)
        y = np.empty_like(x)
        engine.matvec(x, y)
        del x, y
        report['final_warmup_seconds'] = time.perf_counter()-warm_start
        report['final_setup_seconds'] = time.perf_counter()-start
        report['total_seconds_before_solve'] = time.perf_counter()-total_start
        return engine, report

    engine, report = execution.choose_execution(model, nup, cl, k, irrep, flip, **kwargs)
    selector_seconds = report['total_seconds_before_solve']
    decision = dict(parts=report['selected_parts'], strategy=report['selected_strategy'],
                    dimension=int(engine.dim), real=bool(engine.real))
    record = dict(format_version=FORMAT_VERSION, fingerprint=fingerprint,
                  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  decision=decision, decision_sha256=_digest(decision),
                  calibration=dict(expected_products=opts['expected_products'],
                                   deployment_score_seconds=report['deployment_score_seconds'],
                                   measurements=report['measurements'],
                                   scope='historical warm resident measurements; shared-host load can change'))
    write_start = time.perf_counter()
    write_error = None
    try:
        _write(path, record)
    except (OSError, ValueError) as exc:
        write_error = f'{type(exc).__name__}: {exc}'
    report.update(cache_hit=False, cache_status=reason, cache_path=str(path),
                  cache_fingerprint=fingerprint['key'],
                  cache_lookup_validation_seconds=lookup_seconds,
                  selector_total_seconds_before_solve=selector_seconds,
                  cache_write_seconds=time.perf_counter()-write_start,
                  cache_write_error=write_error, calibration_is_current_measurement=True,
                  total_seconds_before_solve=time.perf_counter()-total_start)
    selected = next(row for row in report['measurements']
                    if row['candidate_id'] == report['selected_candidate_id']
                    and row['strategy'] == report['selected_strategy'])
    report['one_shot_expected_seconds_including_pilot'] = (
        report['total_seconds_before_solve']
        + opts['expected_products']*selected['median_product_seconds'])
    return engine, report
