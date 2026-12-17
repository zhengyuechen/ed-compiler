"""Acceptance rules and instrumented, single-device phases for verified.py."""
import contextlib
import math
import resource
import sys
import threading
import time


def reject(row):
    """Return the first failed acceptance condition. Missing observations cannot pass."""
    q, m, cfg = row['quality'], row['memory'], row['config']
    if row['device'] != cfg['device']:
        return 'wrong_device'
    if row['device'] == 'gpu':
        if (not m.get('samples') or not m.get('allocation_events') or m.get('sample_error')
                or any(m.get(k) is None for k in ('peak_allocated', 'peak_reserved', 'sampled_device_peak'))):
            return 'missing_telemetry'
        if m['peak_allocated'] > m['peak_reserved']:
            return 'bad_telemetry'
        limit = cfg.get('pool_bytes')
        if limit and m['peak_reserved'] > limit:
            return 'budget_exceeded'
    if cfg.get('table_bytes') is not None:
        payload = m.get('components', {}).get('connectivity')
        if payload is None or payload > cfg['table_bytes']:
            return 'table_budget'
    if not q.get('sector_ok'):
        return 'wrong_sector'
    if row['stop'] in (None, 'iteration_limit'):
        return 'incomplete'
    if cfg.get('start') == 'matched' and not row.get('initial', {}).get('checked'):
        return 'initial_state'
    if cfg.get('task') == 'energy':
        if not math.isfinite(q.get('energy', math.nan)) or not math.isfinite(q.get('energy_error', math.nan)):
            return 'invalid_energy'
        return None if 0 <= q['energy_error'] <= cfg['energy_atol'] else 'energy'
    for name in ('norm', 'energy', 'rayleigh', 'residual', 'energy_error'):
        if not math.isfinite(q.get(name, math.nan)):
            return 'invalid_eigenpair'
    if abs(q['norm'] - 1) > 1e-9:
        return 'bad_norm'
    if not 0 <= q['residual'] <= cfg['target']:
        return 'residual'
    if not 0 <= q['energy_error'] <= cfg['energy_atol']:
        return 'energy'
    return None


def memory_record():
    return dict(peak_allocated=None, peak_reserved=None, sampled_device_peak=None,
                host_peak_rss=None, allocation_events=0, samples=[], components={},
                sample_period_s=0.01, phase_peaks={})


class Metrics:
    """A process owns one engine. Timed intervals include any compilation within them."""
    def __init__(self, row):
        self.row = row
        self.mem = row['memory']
        self.t = row['time_s']
        self.t.update({k: None for k in ('model', 'basis', 'connectivity', 'warmup', 'matvec',
                                        'solve', 'reconstruction', 'verification', 'compilation_nested',
                                        'planning_nested')})
        self.current = 'initialization'
        self.start = time.perf_counter()
        self.cp = None
        self.thread = None
        self.hook = None
        self.stopped = threading.Event()

    def observe_pool(self):
        used, reserved = self.pool.used_bytes(), self.pool.total_bytes()
        m = self.mem
        m['allocation_events'] += 1
        m['peak_allocated'] = max(m['peak_allocated'] or 0, used)
        m['peak_reserved'] = max(m['peak_reserved'] or 0, reserved)
        phase = m['phase_peaks'].setdefault(self.current, [0, 0])
        phase[0], phase[1] = max(phase[0], used), max(phase[1], reserved)

    def sample(self):
        free, total = self.cp.cuda.runtime.memGetInfo()
        self.mem['samples'].append([time.perf_counter() - self.start, self.current, total - free])

    def poll(self):
        try:
            self.cp.cuda.Device(0).use()
            while not self.stopped.wait(self.mem['sample_period_s']):
                self.sample()
        except Exception as error:
            self.mem['sample_error'] = repr(error)

    def gpu(self, cp, limit):
        from cupy.cuda.memory_hook import MemoryHook
        self.cp = cp
        cp.cuda.Device(0).use()
        self.pool = cp.get_default_memory_pool()
        if limit:
            self.pool.set_limit(size=limit)
        self.mem['pool_limit'] = self.pool.get_limit()
        owner = self

        class HighWater(MemoryHook):
            name = 'FTLMEDHighWater'

            def malloc_postprocess(self, **event):
                if event['mem_ptr']:
                    owner.observe_pool()

        self.hook = HighWater()
        self.hook.__enter__()
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def nested_timer(self, obj, name, key):
        # Isolated worker. Instrument the actual planner and compiler calls, including cache misses.
        if not hasattr(obj, name):
            return
        fn = getattr(obj, name)
        self.t[key] = 0.0
        self.row.setdefault('instrumentation', {})[name] = 0

        def measure(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.t[key] += time.perf_counter() - start
                self.row['instrumentation'][name] += 1

        setattr(obj, name, measure)

    def sync(self):
        if self.cp is not None:
            self.cp.cuda.Device(0).synchronize()
            self.sample()

    @contextlib.contextmanager
    def phase(self, key):
        self.current = key
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.t[key] = time.perf_counter() - start
            self.current = 'between'

    def close(self):
        if self.thread:
            self.stopped.set()
            self.thread.join()
        if self.hook:
            self.hook.__exit__(None, None, None)
        if self.mem['samples']:
            self.mem['samples'].sort()
            self.mem['sampled_device_peak'] = max(x[2] for x in self.mem['samples'])
        scale = 1 if sys.platform == 'darwin' else 1024
        self.mem['host_peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
