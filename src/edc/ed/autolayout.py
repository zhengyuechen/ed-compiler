"""Bounded, symbolic partition planning for ``edc.ed.glayout.LayoutEngine``.

The existing default partition is retained as the baseline. Additional partitions
come from modular lattice colorings and block systems of the site-permutation
group. Planning never enumerates spin configurations: weighted Burnside counts
give exact expanded-layout sizes and pair-transition counts from permutation
cycles. These counts also work with spin flip at half filling.

``policy='estimated'`` ranks a documented traffic proxy, not predicted timings.
``policy='measured'`` constructs a bounded shortlist on CPU and ranks measured
setup + expected_matvecs * median_matvec_time. Tuning and final reconstruction
are explicitly reported; they are not hidden from one-shot cost. The returned
engine uses a different basis for different partitions: compare spectra or
physical observables, never raw vectors across partitions.

The memory guard deliberately overestimates the principal NumPy allocations of
the current CPU table/table backend, including construction workspace and all
spectator tables. It is a preflight screen, not an operating-system RSS limit.
Only one engine is kept at a time. GPU scheduling is outside this module's scope.
"""
from __future__ import annotations

import gc
import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np

import edc.ed.glayout as gl


def _canonical(parts):
    return tuple(sorted(tuple(sorted(int(t) for t in q)) for q in parts))


def _group(cl, k, irrep, point_ops):
    if point_ops is None:
        p, c, _ = cl.group(k, irrep)
    elif hasattr(cl, 'irrep_table'):
        p, c, _ = cl.group(k, irrep, allowed=point_ops)
    else:
        import edc.lattice.square as el
        ops = [o for o in cl.little_group(k) if o in el.IRREPS[irrep] and o in point_ops]
        p, c, _ = cl.group(k, irrep, ops)
    return np.asarray(p, dtype=np.int64), np.asarray(c, dtype=complex)


def discover_partitions(cl, perms, *, max_parts=8, max_spectator_bits=24,
                        max_pair_bits=30, max_candidates=96):
    """Polynomial-size proposal search over sites, never Hilbert states.

    The finite proposal family is not an exhaustive search of block systems.
    Group-closure proposals use the orbit of a site pair under the supplied
    complete permutation group. The old first-valid partition is first.
    """
    N = int(cl.N)
    if not 3 <= max_parts <= 8 or max_candidates < 1:
        raise ValueError('require 3 <= max_parts <= 8 and max_candidates >= 1')
    perms = np.asarray(perms, dtype=np.int64)
    if perms.ndim != 2 or perms.shape[1] != N:
        raise ValueError('permutation array has the wrong shape')
    if N > 256 or len(perms) > 4096:
        raise ValueError('site/group search exceeds the bounded planner limits')
    target = np.arange(N)
    if any(not np.array_equal(np.sort(p), target) for p in perms):
        raise ValueError('not a site permutation')
    seen, out = set(), []

    def add(parts, origin, baseline=False):
        key = _canonical(parts)
        if key in seen:
            if baseline:
                for q in out:
                    if _canonical(q['parts']) == key:
                        q['baseline'] = True
            return
        seen.add(key)
        p = len(key)
        if not 3 <= p <= max_parts or len(set(map(len, key))) != 1:
            return
        w = len(key[0])
        if (p-2)*w > max_spectator_bits or 2*w > max_pair_bits:
            return
        if sorted(t for q in key for t in q) != list(range(N)):
            return
        if not gl.valid_parts(key, perms):
            return
        if len(out) < max_candidates:
            # Preserve baseline part order; otherwise canonicalize duplicates.
            chosen = parts if baseline else key
            out.append(dict(parts=[list(q) for q in chosen], origin=origin,
                            baseline=baseline, p=p, w=w))

    first = True
    for parts in gl.candidate_parts(cl, max_spectator_bits=max_spectator_bits):
        if gl.valid_parts(parts, perms):
            add(parts, 'existing_default' if first else 'existing_candidate', first)
            first = False

    pos = [cl.where(t) if hasattr(cl, 'where') else (0,)+tuple(cl.coord[t]) for t in range(N)]

    def colors(keys, origin):
        parts = {}
        for t, key in enumerate(keys):
            parts.setdefault(key, []).append(t)
        add(list(parts.values()), origin)

    # Linear quotients; merging basis sites is permitted, then checked exactly
    # against the full finite group, including torus wrapping and point actions.
    for m in range(2, max_parts+1):
        for a in range(m):
            for b in range(m):
                if math.gcd(math.gcd(a, b), m) != 1:
                    continue
                colors([(s, (a*x+b*y) % m) for s, x, y in pos],
                       f'basis_linear:m={m},a={a},b={b}')
                for c in range(m):
                    colors([(a*x+b*y+c*s) % m for s, x, y in pos],
                           f'mixed_linear:m={m},a={a},b={b},c={c}')
    for a in range(1, max_parts+1):
        for b in range(1, max_parts//a+1):
            colors([(s, x % a, y % b) for s, x, y in pos], f'basis_grid:{a}x{b}')
            colors([(x % a, y % b) for s, x, y in pos], f'merged_grid:{a}x{b}')

    # The equivalence closure of all images of a seed pair is G-invariant.
    # This finds non-geometric principal block systems of transitive groups.
    for a in range(N):
        if len(out) >= max_candidates:
            break
        for b in range(a+1, N):
            parent = list(range(N))

            def root(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for perm in perms:
                u, v = root(int(perm[a])), root(int(perm[b]))
                if u != v:
                    parent[v] = u
            parts = {}
            for t in range(N):
                parts.setdefault(root(t), []).append(t)
            add(list(parts.values()), f'group_pair_closure:{a},{b}')
    return out


def _cycles(perm):
    seen, lengths = set(), []
    for a in range(len(perm)):
        if a in seen:
            continue
        b, n = a, 0
        while b not in seen:
            seen.add(b)
            n += 1
            b = int(perm[b])
        lengths.append(n)
    return tuple(sorted(lengths))


@lru_cache(maxsize=4096)
def _fixed_polynomial(cycles, complement=False):
    """Exact count of fixed bit strings, by Hamming weight."""
    n = sum(cycles)
    if complement:
        out = [0]*(n+1)
        if all(c % 2 == 0 for c in cycles):
            out[n//2] = 2**len(cycles)
        return tuple(out)
    coeff = [1]
    for c in cycles:
        nxt = coeff+[0]*c
        for k, v in enumerate(coeff):
            nxt[k+c] += v
        coeff = nxt
    return tuple(coeff)


def _polydiv_monic(a, b):
    a = list(a)
    for k in range(len(a)-len(b), -1, -1):
        q = a[k+len(b)-1]
        for j, v in enumerate(b):
            a[k+j] -= q*v
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


@lru_cache(maxsize=256)
def _cyclotomic(n):
    # Construct x^n-1 / product_{d|n,d<n} Phi_d in exact integers.
    a = [-1]+[0]*(n-1)+[1]
    for d in range(1, n):
        if n % d:
            continue
        b = _cyclotomic(d)
        rem, quotient = list(a), [0]*(len(a)-len(b)+1)
        for k in range(len(quotient)-1, -1, -1):
            q = rem[k+len(b)-1]
            quotient[k] = q
            for j, v in enumerate(b):
                rem[k+j] -= q*v
        if any(rem):
            raise ArithmeticError('nonexact cyclotomic division')
        a = quotient
    return tuple(a)


def sector_dimension(perms, chars, nup, flip=0):
    """Integer character/Burnside count with cyclotomic cancellation.

    Characters are first recognized as roots of unity using the same tolerance
    and order limit as LayoutEngine. All subsequent trace sums are integers.
    """
    N = len(perms[0])
    if not 0 <= nup <= N or flip not in (-1, 0, 1) or (flip and 2*nup != N):
        raise ValueError('invalid charge or spin-flip sector')
    m = next((m for m in range(1, 257) if np.max(np.abs(chars**m-1)) < 1e-8), None)
    if m is None:
        raise ValueError('characters are not supported roots of unity')
    if flip == -1:
        m = math.lcm(m, 2)
    codes = np.rint(-np.angle(chars)*m/(2*np.pi)).astype(np.int64) % m
    if np.max(np.abs(np.exp(-2j*np.pi*codes/m)-chars)) >= 1e-8:
        raise ValueError('character root recognition failed')
    coeff = [0]*m
    for perm, code in zip(perms, codes):
        cy = _cycles(perm)
        coeff[int(code)] += _fixed_polynomial(cy)[nup]
        if flip:
            coeff[(int(code)+(m//2 if flip == -1 else 0)) % m] += _fixed_polynomial(cy, True)[nup]
    remainder = _polydiv_monic(coeff, _cyclotomic(m))
    den = len(perms)*(2 if flip else 1)
    if any(remainder[1:]) or remainder[0] % den or remainder[0] < 0:
        raise ValueError('characters do not give an integer projected dimension')
    return remainder[0]//den


def _comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def _partition_statistics(model, nup, perms, chars, flip, candidate,
                          reserve_vectors, chunk):
    parts = candidate['parts']
    p, w, N = len(parts), len(parts[0]), model.n
    where = {t: s for s, q in enumerate(parts) for t in q}
    PI = [[where[int(perm[q[0]])] for q in parts] for perm in perms]
    pairs = [(a, b) for a in range(p) for b in range(a+1, p)]
    representatives, orbits = {}, {}
    for q in pairs:
        if q in representatives:
            continue
        orb = sorted({tuple(sorted((pi[q[0]], pi[q[1]]))) for pi in PI})
        orbits[orb[0]] = orb
        representatives.update({t: orb[0] for t in orb})
    masks = {}
    for (i, j), (jx, jz) in model.bonds.items():
        if not (jx or jz):
            continue
        s, t = where[i], where[j]
        targets = [tuple(sorted((s, t)))] if s != t else [tuple(sorted((s, u))) for u in range(p) if u != s]
        for q in targets:
            masks.setdefault(q, set()).add((i, j))
    active = [q for q in sorted(masks) if representatives[q] == q]
    dim = sector_dimension(perms, chars, nup, flip)
    real = np.max(np.abs(chars.imag)) < 1e-10
    vs = 8 if real else 16
    nf = 2 if flip else 1
    layouts = []
    for q in active:
        sites = [t for s in range(p) if s not in q for t in parts[s]]
        idx = {t: i for i, t in enumerate(sites)}
        K = [g for g, pi in enumerate(PI) if {pi[q[0]], pi[q[1]]} == set(q)]
        signatures = Counter(_cycles([idx[int(perms[g, t])] for t in sites]) for g in K)
        E = F = R = 0
        for cy, mult in signatures.items():
            for comp in range(nf):
                f = _fixed_polynomial(cy, bool(comp))
                R += mult*sum(f)
                E += mult*sum(v*_comb(2*w, nup-k) for k, v in enumerate(f))
                F += mult*sum(v*2*_comb(2*w-2, nup-k-1) for k, v in enumerate(f))
        den = len(K)*nf
        if E % den or F % den or R % den:
            raise ArithmeticError('weighted Burnside count is not integral')
        layouts.append(dict(pair=list(q), orbit_size=len(orbits[q]),
                            stabilizer_order=den, entries=E//den,
                            spectator_orbits=R//den, nbonds=len(masks[q]),
                            transition_entries_per_bond=F//den))
    if not layouts:
        raise ValueError('model has no couplings')
    Et = sum(l['entries'] for l in layouts)
    Emax = max(l['entries'] for l in layouts)
    fold_entries = dim*sum(l['orbit_size'] for l in layouts)
    transitions = sum(l['nbonds']*l['transition_entries_per_bond'] for l in layouts)
    # CPU pair kernel streams x plus read/modify/write y for each bond.
    # Cache reuse and Python/FFI dispatch are intentionally not modeled.
    traffic = (6+6*vs)*Et + 3*vs*transitions + (6+3*vs)*fold_entries
    NS, NW = 1 << ((p-2)*w), 1 << w
    words = 8*len(perms)*p*NW + 32*(2*w+2)*NW + 32*(1 << (2*w))
    spectators = sum((96+8*(p-2)+12*l['stabilizer_order'])*NS for l in layouts)
    maps = 6*(Et+fold_entries) + 6*dim + 2*65536*8
    buffers = 2*Emax*vs + reserve_vectors*dim*vs
    workspace = 24*layouts[0]['entries'] + min(chunk, Emax)*(256+80*p)
    peak_bound = words+spectators+maps+buffers+workspace
    return dict(candidate, dimension=dim, real=bool(real), layouts=layouts,
                expanded_entries=Et, transition_entries=transitions,
                estimated_cpu_traffic_bytes=int(traffic),
                guarded_peak_bytes=int(peak_bound),
                memory_terms=dict(words=int(words), spectators=int(spectators),
                                  maps=int(maps), buffers_and_vectors=int(buffers),
                                  construction_workspace=int(workspace)))


def analyze_candidates(model, nup, cl, k, irrep, flip=0, *, point_ops=None,
                       memory_budget_bytes=512*2**20, reserve_vectors=4,
                       chunk=65536, **discovery):
    """Return symbolic candidates, memory rejections, and baseline identity."""
    if model.n != cl.N or np.any(model.h):
        raise ValueError('require matching sites and zero fields, as LayoutEngine')
    if memory_budget_bytes <= 0 or reserve_vectors < 2 or chunk < 1:
        raise ValueError('invalid planner budget')
    perms, chars = _group(cl, k, irrep, point_ops)
    # Check every transformed bond, not just equality of sums of couplings.
    bonds = {q: tuple(map(float, v)) for q, v in model.bonds.items() if any(v)}
    for perm in perms:
        for (i, j), v in bonds.items():
            q = tuple(sorted((int(perm[i]), int(perm[j]))))
            if not np.allclose(v, bonds.get(q, (0.0, 0.0)), rtol=1e-12, atol=1e-13):
                raise ValueError('Hamiltonian is not invariant under the requested group')
    candidates = discover_partitions(cl, perms, **discovery)
    result = []
    for c in candidates:
        row = _partition_statistics(model, nup, perms, chars, flip, c,
                                    reserve_vectors, chunk)
        reasons = []
        if row['guarded_peak_bytes'] > memory_budget_bytes:
            reasons.append('construction_memory_guard')
        if max(l['entries'] for l in row['layouts']) >= 2**32:
            reasons.append('layout_uint32_index_limit')
        if row['dimension'] >= 2**32-1:
            reasons.append('compact_row_uint32_index_limit')
        row['eligible'] = not reasons
        row['rejections'] = reasons
        row['rejection'] = ','.join(reasons) if reasons else None
        result.append(row)
    result.sort(key=lambda c: (not c['baseline'], c['estimated_cpu_traffic_bytes']))
    for i, c in enumerate(result):
        c['candidate_id'] = i
    return result


def measure_matvec(engine, *, repeats=5, min_sample_seconds=0.015, seed=9182):
    """Median of wall-clock batches after warmup; no minimum-time cherry pick."""
    if repeats < 1 or min_sample_seconds <= 0:
        raise ValueError('timing requires positive repeats and sample duration')
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(engine.dim)
    if not engine.real:
        x = x+1j*rng.standard_normal(engine.dim)
    x = np.asarray(x, dtype=engine.dtype)
    y = np.zeros_like(x)
    engine.matvec(x, y)
    start = time.perf_counter()
    engine.matvec(x, y)
    first = max(time.perf_counter()-start, 1e-7)
    batch = min(2000, max(1, math.ceil(min_sample_seconds/first)))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(batch):
            engine.matvec(x, y)
        samples.append((time.perf_counter()-start)/batch)
    return dict(median_seconds=float(np.median(samples)), samples_seconds=samples,
                calls_per_sample=batch, repeats=repeats)


def choose_layout(model, nup, cl, k, irrep, flip=0, *, point_ops=None,
                  policy='estimated', expected_matvecs=200,
                  memory_budget_bytes=512*2**20, max_measured_candidates=4,
                  tuning_seconds=30.0, reserve_vectors=4, chunk=65536,
                  timing_repeats=5, **discovery):
    """Return ``(engine, report)``; CPU only, default behavior is unchanged.

    A time budget is checked between indivisible builds, so it is a soft cap.
    Measured ranking includes each candidate's build time after shared-kernel
    preparation. Both phase-code widths are prepared before timing candidates,
    so the first candidate does not uniquely pay common compilation costs.
    Preparation is reported separately and included in total tuning time.
    Discovery and tuning
    overhead remain separately visible and must be charged to a one-shot use.
    The winning engine is rebuilt after tuning to keep memory bounded.
    """
    if policy not in ('estimated', 'measured') or expected_matvecs < 0:
        raise ValueError('invalid policy or expected_matvecs')
    if max_measured_candidates < 1 or tuning_seconds <= 0 or timing_repeats < 1:
        raise ValueError('invalid timing budget')
    start = time.perf_counter()
    candidates = analyze_candidates(model, nup, cl, k, irrep, flip,
                                    point_ops=point_ops, memory_budget_bytes=memory_budget_bytes,
                                    reserve_vectors=reserve_vectors, chunk=chunk, **discovery)
    planning_seconds = time.perf_counter()-start
    eligible = [c for c in candidates if c['eligible']]
    if not eligible:
        raise ValueError('no candidate passes the planner memory/index guard')
    baseline = next((c for c in eligible if c['baseline']), None)
    ranked = sorted(eligible, key=lambda c: c['estimated_cpu_traffic_bytes'])
    selected = ranked[0]
    measured = []
    tune_start = time.perf_counter()
    common_preparation_seconds = 0.0
    common_preparation_variants = []
    prepared_libraries = []
    kwargs = dict(device='cpu', point_ops=point_ops, chunk=chunk,
                  reserve_vectors=reserve_vectors)
    if policy == 'measured':
        # Code width depends on stabilizer sizes discovered during basis
        # construction. Warm both possibilities for this sector's scalar type.
        # Retain the handles through tuning and final reconstruction.
        prepare_start = time.perf_counter()
        real = bool(eligible[0]['real'])
        for code_dtype in (np.uint8, np.uint16):
            prepared_libraries.append(gl._cpu_library(real, code_dtype))
            common_preparation_variants.append(dict(real=real, code_dtype=np.dtype(code_dtype).name))
        common_preparation_seconds = time.perf_counter()-prepare_start
        shortlist = ([baseline] if baseline else [])+[c for c in ranked if c is not baseline]
        for c in shortlist[:max_measured_candidates]:
            if measured and time.perf_counter()-tune_start >= tuning_seconds:
                break
            build_start = time.perf_counter()
            e = gl.LayoutEngine(model, nup, cl, k, irrep, flip, parts=c['parts'], **kwargs)
            setup = time.perf_counter()-build_start
            if e.dim != c['dimension']:
                raise ArithmeticError('symbolic dimension differs from constructed engine')
            timing = measure_matvec(e, repeats=timing_repeats)
            measured.append(dict(candidate_id=c['candidate_id'], setup_seconds=setup,
                                 timing=timing,
                                 setup_plus_expected_matvec_seconds=setup+expected_matvecs*timing['median_seconds']))
            del e
            gc.collect()
        winner = min(measured, key=lambda r: r['setup_plus_expected_matvec_seconds'])
        selected = next(c for c in eligible if c['candidate_id'] == winner['candidate_id'])
    tuning_elapsed = time.perf_counter()-tune_start
    build_start = time.perf_counter()
    engine = gl.LayoutEngine(model, nup, cl, k, irrep, flip, parts=selected['parts'], **kwargs)
    final_setup = time.perf_counter()-build_start
    report = dict(policy=policy, estimated_policy_is_heuristic=True,
                  expected_matvecs=expected_matvecs, memory_budget_bytes=memory_budget_bytes,
                  planning_seconds=planning_seconds, tuning_seconds=tuning_elapsed,
                  common_preparation_seconds=common_preparation_seconds,
                  common_preparation_variants=common_preparation_variants,
                  common_preparation_included_in_tuning=True,
                  final_setup_seconds=final_setup,
                  total_seconds_before_solve=time.perf_counter()-start,
                  selected_candidate_id=selected['candidate_id'],
                  baseline_candidate_id=baseline['candidate_id'] if baseline else None,
                  candidates=candidates, measurements=measured,
                  time_budget_is_soft=True, backend='cpu_table_table')
    return engine, report
