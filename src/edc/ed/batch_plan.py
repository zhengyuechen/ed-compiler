"""Opt-in, measured CPU batch choice on one already selected LayoutEngine.

``choose_batched(engine, R)`` compares native serial and fused batching on the
same layout and full batch width. It does not change ``LayoutEngine.batched``.
The objective is median resident batch time. Compilation, first use, pilot data,
and any reconstruction are reported separately and included in total pilot cost;
paying that cost for a single batch is usually unattractive.

``workspace_budget_bytes`` admits persistent *numeric work buffers only*. It
excludes the existing engine, native metadata, caller arrays, and temporary
copies for strided/aliased/converted caller inputs. Pilot X/Y arrays have their
own explicit budget. Neither is a whole-job memory limit. Retune invalidates
timing evidence; the retained callable uses the live Hamiltonian and checks its
current buffer requirement before every call. GPU selection is unsupported.
"""
from operator import index
import gc
import math
import time

import numpy as np


def _required_buffers(engine, R, strategy):
    if not engine.dim or not R or not engine._bs:
        return 0
    itemsize = np.dtype(engine.dtype).itemsize
    if strategy == 'native':
        return 2*engine.dim*itemsize
    if R == 1:
        return 0  # the existing batched(1) path reuses scalar engine buffers
    return 2*R*max((engine._lays[q].nexp for q in engine._bs), default=0)*itemsize


def _construct(engine, R, strategy):
    if strategy == 'native':
        from edc.ed.glayout_native import native_batch
        return native_batch(engine, R)
    return engine.batched(R)


def _sample(fn, X, Y, calls, deadline):
    """At least one indivisible call; check the soft deadline between calls."""
    start = time.perf_counter()
    completed = 0
    for _ in range(calls):
        fn(X, Y)
        completed += 1
        if time.perf_counter() >= deadline:
            break
    return (time.perf_counter()-start)/completed, completed


class SelectedBatch:
    """A live numerical callable with timing evidence tied to its pilot model.

    Reading ``timing_evidence_valid`` or calling this object refreshes that field
    in the returned report. The report is otherwise a serializable snapshot.
    """
    def __init__(self, engine, R, strategy, fn, report, buffer_budget, timed):
        self.engine, self.R, self.strategy = engine, R, strategy
        self._fn, self.report, self._buffer_budget = fn, report, buffer_budget
        self._pilot_bonds = engine._bs  # retain identity so a later id cannot be reused
        self._timed = timed
        self.backend = fn.backend

    @property
    def workspace_bytes(self):
        return _required_buffers(self.engine, self.R, self.strategy)

    @property
    def allocated_workspace_bytes(self):
        return int(getattr(self._fn, 'allocated_workspace_bytes', 0))

    @property
    def timing_evidence_valid(self):
        retuned = self.engine._bs is not self._pilot_bonds
        valid = self._timed and not retuned
        self.report['timing_evidence_valid'] = valid
        self.report['retuned_since_pilot'] = retuned
        return valid

    def __call__(self, X, Y, accumulate=False):
        self.timing_evidence_valid
        required = self.workspace_bytes
        self.report['current_required_buffer_bytes'] = required
        if required > self._buffer_budget:
            raise MemoryError(f'current batch requires {required} persistent numeric-buffer bytes; '
                              f'workspace budget is {self._buffer_budget}; reselect with a suitable budget')
        result = self._fn(X, Y, accumulate=accumulate)
        self.report['current_allocated_buffer_bytes'] = self.allocated_workspace_bytes
        self.report['current_native_metadata_bytes'] = getattr(self._fn, 'metadata_bytes', None)
        return result


def choose_batched(engine, R, *, workspace_budget_bytes=256*2**20,
                   pilot_array_budget_bytes=64*2**20, repeats=5,
                   sample_seconds=.01, time_budget_seconds=1.,
                   max_calls_per_sample=100, seed=17031):
    """Return ``(SelectedBatch, report)`` for a fixed CPU table/table layout.

    If only one strategy fits the buffer budget, choose it without a timing
    claim or pilot arrays. Otherwise compare both on the full requested width.
    Hold both workspaces and interleave samples when their sum fits the buffer
    budget; otherwise sample sequentially, freeing one before warming the other.

    ``time_budget_seconds`` is a soft warmup/sampling-phase budget, excluding
    common compilation and pilot-array allocation. Each admitted strategy gets
    at least one sample; individual calls cannot be interrupted. Raw sample
    counts and every overhead are returned. No unverified subsampling is used.
    """
    total_start = time.perf_counter()
    if engine.device != 'cpu' or engine.expand != 'table' or engine.fold != 'table':
        raise ValueError('batch selection requires a CPU table/table LayoutEngine; no GPU timing path exists')
    R = index(R)
    workspace_budget_bytes, pilot_array_budget_bytes = index(workspace_budget_bytes), index(pilot_array_budget_bytes)
    repeats, max_calls_per_sample = index(repeats), index(max_calls_per_sample)
    if R < 0 or workspace_budget_bytes < 0 or pilot_array_budget_bytes < 0:
        raise ValueError('batch width and memory budgets must be nonnegative')
    if repeats < 1 or max_calls_per_sample < 1 or not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError('repeats, calls and sample duration must be positive')
    if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
        raise ValueError('time budget must be finite and positive')
    initial_bonds = engine._bs
    rows = []
    for name in ('native', 'fused'):
        need = _required_buffers(engine, R, name)
        rows.append(dict(strategy=name, required_buffer_bytes=need,
                         admitted=need <= workspace_budget_bytes,
                         rejection=None if need <= workspace_budget_bytes else 'persistent_numeric_buffer_budget'))
    admitted = [r for r in rows if r['admitted']]
    if not admitted:
        raise ValueError('neither native nor fused batching fits the persistent numeric-buffer budget')
    trivial = not engine.dim or not R or not engine._bs
    measured = len(admitted) == 2 and not trivial
    pilot_bytes = 2*engine.dim*R*np.dtype(engine.dtype).itemsize if measured else 0
    if pilot_bytes > pilot_array_budget_bytes:
        raise ValueError(f'full-width pilot X/Y require {pilot_bytes} bytes; pilot_array_budget_bytes is '
                         f'{pilot_array_budget_bytes}; increase the explicit budget (no subsampling was performed)')
    report = dict(policy='measured_batch_on_fixed_layout', batch_width=R, dimension=int(engine.dim),
                  objective='median resident full-batch seconds; excludes one-time pilot overhead from ranking',
                  workspace_budget_bytes=workspace_budget_bytes,
                  buffer_budget_scope='persistent numeric work buffers only; excludes engine storage, native metadata, caller arrays and conversion/alias copies',
                  pilot_array_budget_bytes=pilot_array_budget_bytes, pilot_array_bytes=int(pilot_bytes),
                  preexisting_engine_setup_included=False,
                  whole_job_memory_limit=False, time_budget_seconds=time_budget_seconds,
                  time_budget_is_soft=True,
                  time_budget_scope='warmup and sampling only; common compilation and pilot arrays excluded; at least one sample per admitted strategy',
                  requested_repeats=repeats, sample_seconds=sample_seconds,
                  candidates=rows, common_preparation_seconds=0., pilot_array_setup_seconds=0.,
                  sampling_phase_seconds=0., final_reconstruction_seconds=0.,
                  timing_evidence_valid=False, retuned_since_pilot=False,
                  retune_policy='old timing becomes stale; live numerical callable remains valid subject to renewed buffer admission',
                  report_status_refresh='on selected callable execution or reading timing_evidence_valid')
    functions = {}
    prepare_start = time.perf_counter()
    for row in admitted:
        if trivial and row['strategy'] != 'fused':
            continue
        start = time.perf_counter()
        fn = _construct(engine, R, row['strategy'])
        row['factory_preparation_seconds'] = time.perf_counter()-start
        row['backend'] = fn.backend
        row['native_reported_preparation_seconds'] = getattr(fn, 'preparation_seconds', None)
        row['metadata_bytes'] = getattr(fn, 'metadata_bytes', None)
        if int(fn.workspace_bytes) != row['required_buffer_bytes']:
            raise RuntimeError('backend buffer requirement differs from admission estimate')
        functions[row['strategy']] = fn
    report['common_preparation_seconds'] = time.perf_counter()-prepare_start
    if not measured:
        name = 'fused' if trivial else admitted[0]['strategy']
        fn = functions.pop(name)
        report.update(selected_strategy=name,
                      selection_basis='empty_operation' if trivial else 'only_strategy_admitted_by_buffer_budget',
                      sampling_order='none', peak_numeric_buffer_bytes_during_pilot=0,
                      first_use_allocation_pending=bool(fn.workspace_bytes),
                      total_pilot_seconds=time.perf_counter()-total_start)
        return SelectedBatch(engine, R, name, fn, report, workspace_budget_bytes, False), report

    array_start = time.perf_counter()
    X = np.empty((engine.dim, R), engine.dtype)
    Y = np.empty_like(X)
    np.random.default_rng(seed).standard_normal(out=X.view(np.float64))
    report['pilot_array_setup_seconds'] = time.perf_counter()-array_start
    held = sum(r['required_buffer_bytes'] for r in admitted)
    interleaved = held <= workspace_budget_bytes
    report['sampling_order'] = 'interleaved' if interleaved else 'sequential_for_buffer_budget'
    report['peak_numeric_buffer_bytes_during_pilot'] = held if interleaved else max(r['required_buffer_bytes'] for r in admitted)
    by_name = {r['strategy']: r for r in admitted}
    phase_start = time.perf_counter()

    def warm(name, fn):
        row = by_name[name]
        start = time.perf_counter()
        fn(X, Y)
        row['first_use_seconds'] = time.perf_counter()-start
        start = time.perf_counter()
        fn(X, Y)
        elapsed = max(time.perf_counter()-start, 1e-9)
        row['calibration_seconds'] = elapsed
        row['target_calls_per_sample'] = min(max_calls_per_sample, max(1, math.ceil(sample_seconds/elapsed)))
        row['samples_seconds'] = []
        row['calls_per_sample'] = []
        row['allocated_buffer_bytes'] = int(fn.allocated_workspace_bytes)
        row['metadata_bytes'] = getattr(fn, 'metadata_bytes', None)

    def sample(name, fn, deadline):
        row = by_name[name]
        elapsed, calls = _sample(fn, X, Y, row['target_calls_per_sample'], deadline)
        row['samples_seconds'].append(elapsed)
        row['calls_per_sample'].append(calls)
        if engine._bs is not initial_bonds:
            raise RuntimeError('engine was retuned during the batch pilot; repeat selection on a fixed Hamiltonian')

    if interleaved:
        for name, fn in functions.items():
            warm(name, fn)
        deadline = phase_start+time_budget_seconds
        names = list(functions)
        for repeat in range(repeats):
            if repeat and time.perf_counter() >= deadline:
                break
            for name in (names if repeat % 2 == 0 else names[::-1]):
                sample(name, functions[name], deadline)
    else:
        # Pop each function so its warmed buffers are freed before the next one.
        for name in list(functions):
            fn = functions.pop(name)
            deadline = time.perf_counter()+time_budget_seconds/len(admitted)
            warm(name, fn)
            for repeat in range(repeats):
                if repeat and time.perf_counter() >= deadline:
                    break
                sample(name, fn, deadline)
            del fn
            # The fused callable closes over itself for workspace attributes.
            # Break those unreachable cycles before admitting the next workspace.
            gc.collect()
    report['sampling_phase_seconds'] = time.perf_counter()-phase_start
    for row in admitted:
        row['median_batch_seconds'] = float(np.median(row['samples_seconds']))
        row['completed_samples'] = len(row['samples_seconds'])
    best = min(admitted, key=lambda row: (row['median_batch_seconds'], row['required_buffer_bytes']))
    name = best['strategy']
    if interleaved:
        selected = functions.pop(name)
        functions.clear()
        fn = None  # release the last warmup-loop reference to the losing callable
        gc.collect()
    else:
        start = time.perf_counter()
        selected = _construct(engine, R, name)
        selected(X, Y)
        report['final_reconstruction_seconds'] = time.perf_counter()-start
    if engine._bs is not initial_bonds:
        raise RuntimeError('engine was retuned during the batch pilot')
    report.update(selected_strategy=name, selection_basis='minimum_measured_median_among_admitted_strategies',
                  first_use_allocation_pending=False, timing_evidence_valid=True,
                  current_required_buffer_bytes=_required_buffers(engine, R, name),
                  current_allocated_buffer_bytes=int(selected.allocated_workspace_bytes),
                  current_native_metadata_bytes=getattr(selected, 'metadata_bytes', None),
                  total_pilot_seconds=time.perf_counter()-total_start)
    return SelectedBatch(engine, R, name, selected, report, workspace_budget_bytes, True), report
