"""A CPU reference and exact traffic model for spectator-sharded layout ED.

This module does NOT implement MPI/CUDA or predict multi-GPU speed.  It partitions
the *existing* table/table LayoutEngine into virtual devices, performs pair
products locally, and explicitly gathers/reduces the compact-vector values that
cross device boundaries.  Counts describe one Hx, assuming perfect aggregation of
repeated requests across layouts.  They exclude indices, protocols, reductions
inside Lanczos, and network topology.  They are useful optimistic payload counts,
not measured network traffic.

Plans enumerate the engine's small-system maps.  Their construction is not a
scalable replacement for symbolic distributed planning at billions of states.
"""
from dataclasses import dataclass
import ctypes
import numpy as np


@dataclass
class Shard:
    pair: tuple
    nup_pair: int
    rank: int
    columns: np.ndarray
    nrows: int
    source_rows: np.ndarray
    expansion_codes: np.ndarray
    folds: list
    source_cache_indices: np.ndarray = None


def contiguous_owners(size, ranks):
    """Contiguous balanced ownership, including empty ranks for small sectors."""
    if size == 0:
        return np.zeros(0, dtype=np.int32)
    return np.minimum(np.arange(size, dtype=np.int64) * ranks // size,
                      ranks - 1).astype(np.int32)


class SpectatorShardPlan:
    """Pair-local layout decomposition with selectable compact-row ownership.

    column_policy='contiguous' splits each magnetization class into contiguous
    spectator columns. 'balanced' greedily assigns entire columns by their pair
    row count, separately for each pair layout. No pair matvec crosses a shard.
    ownership='balanced-greedy' minimizes a request-incidence heuristic subject
    to balanced compact-vector ownership; it falls back to contiguous ownership
    if the heuristic would increase total payload.
    """
    def __init__(self, engine, ranks=2, column_policy='contiguous',
                 ownership='contiguous', max_entries=10_000_000,
                 max_plan_bytes=512*2**20):
        if engine.device != 'cpu' or engine.expand != 'table' or engine.fold != 'table':
            raise ValueError('reference requires a CPU table/table LayoutEngine')
        if not isinstance(ranks, int) or ranks < 1:
            raise ValueError('ranks must be a positive integer')
        if column_policy not in ('contiguous', 'balanced'):
            raise ValueError('unknown column policy')
        if ownership not in ('contiguous', 'balanced-greedy'):
            raise ValueError('unknown compact ownership policy')
        entries = sum(engine.expanded.values())
        if entries > max_entries:
            raise ValueError('reference enumeration exceeds max_entries')
        fold_entries = engine.dim * sum(len(engine._lays[q].D) for q in engine._bs)
        # Includes duplicated index arrays, temporary incidence matrices, and
        # rank-sized arrays/containers even when the symmetry sector is empty.
        # The rank allowance is a conservative estimate, not a portable exact
        # Python-object count. Excludes the existing engine and apply()'s vector
        # workspace. This is a preflight guard, not an operating-system RSS limit.
        self.rank_metadata_bytes_guard = 1024*ranks
        self.plan_bytes_guard = int(40*entries + 48*fold_entries +
                                    48*engine.dim*ranks + self.rank_metadata_bytes_guard)
        if self.plan_bytes_guard > max_plan_bytes:
            raise ValueError('reference plan exceeds max_plan_bytes guard')
        self.engine, self.ranks = engine, ranks
        self.column_policy, self.ownership = column_policy, ownership
        self.dim = engine.dim
        self.shards = []
        self._pairs = tuple(sorted(engine._bs))
        self._work = np.zeros(ranks, dtype=np.int64)
        self._layout_work = []
        source_lists, target_lists = [[] for _ in range(ranks)], [[] for _ in range(ranks)]
        for pair in self._pairs:
            lay = engine._layout(pair)
            assignments = self._column_assignments(lay)
            pair_work = np.zeros(ranks, dtype=np.int64)
            for n2 in range(engine.P2):
                nrows, cols = int(engine._NROW[n2]), int(lay._Mc[n2])
                if not nrows or not cols:
                    continue
                start, stop = int(lay._BASE[n2]), int(lay._BASE[n2+1])
                mapping = lay.P[start:stop].reshape(nrows, cols)
                codes = lay.PC[start:stop].reshape(nrows, cols)
                col_owner = assignments[n2]
                for rank in range(ranks):
                    selected = np.flatnonzero(col_owner == rank)
                    if len(selected) == 0:
                        continue
                    p = np.ascontiguousarray(mapping[:, selected]).ravel()
                    pc = np.ascontiguousarray(codes[:, selected]).ravel()
                    source_lists[rank].append(p[p < self.dim].astype(np.int64))
                    position = np.full(cols, -1, dtype=np.int64)
                    position[selected] = np.arange(len(selected))
                    folds = []
                    for f, fc in zip(lay.F, lay.FC):
                        rows = np.flatnonzero((f >= start) & (f < stop))
                        local = f[rows].astype(np.int64) - start
                        keep = col_owner[local % cols] == rank
                        rows, local = rows[keep], local[keep]
                        indices = (local // cols) * len(selected) + position[local % cols]
                        folds.append((rows, indices, fc[rows].copy()))
                        target_lists[rank].append(rows)
                    self.shards.append(Shard(pair, n2, rank, selected, nrows, p, pc, folds))
                    pair_work[rank] += nrows * len(selected) * engine._bs[pair]['nb']
            self._work += pair_work
            self._layout_work.append(pair_work)
        def union(chunks):
            return np.unique(np.concatenate(chunks)) if chunks else np.zeros(0, np.int64)
        self.requests = [union(v) for v in source_lists]
        self.produces = [union(v) for v in target_lists]
        self.owner = contiguous_owners(self.dim, ranks)
        self._greedy_selected = False
        if ownership == 'balanced-greedy' and self.dim:
            proposed = self._balanced_owners()
            if self._remote_count(proposed) <= self._remote_count(self.owner):
                self.owner = proposed
                self._greedy_selected = True
        self.owned = [np.flatnonzero(self.owner == r) for r in range(ranks)]
        self._owner_offset = np.empty(self.dim, np.int64)
        for rows in self.owned:
            self._owner_offset[rows] = np.arange(len(rows))
        for shard in self.shards:
            valid = shard.source_rows < self.dim
            ix = np.zeros(len(valid), np.int64)
            ix[valid] = np.searchsorted(self.requests[shard.rank], shard.source_rows[valid])
            shard.source_cache_indices = ix
            shard.folds = [(rows, ii, cc, np.searchsorted(self.produces[shard.rank], rows))
                           for rows, ii, cc in shard.folds]

    def _column_assignments(self, lay):
        result = {}
        if self.column_policy == 'contiguous':
            return {n2: contiguous_owners(int(lay._Mc[n2]), self.ranks)
                    for n2 in range(self.engine.P2)}
        load = np.zeros(self.ranks, np.int64)
        # Largest indivisible columns first. Preserve stable ordering on ties.
        order = sorted(range(self.engine.P2), key=lambda n: -int(self.engine._NROW[n]))
        for n2 in order:
            weight, count = int(self.engine._NROW[n2]), int(lay._Mc[n2])
            assignment = np.empty(count, np.int32)
            for col in range(count):
                rank = int(np.argmin(load))
                assignment[col] = rank
                load[rank] += weight
            result[n2] = assignment
        return result

    def _incidence(self):
        score = np.zeros((self.dim, self.ranks), np.int8)
        for rank in range(self.ranks):
            score[self.requests[rank], rank] += 1
            score[self.produces[rank], rank] += 1
        return score

    def _remote_count(self, owner):
        return sum(int(np.count_nonzero(owner[rows] != rank))
                   for lists in (self.requests, self.produces)
                   for rank, rows in enumerate(lists))

    def _balanced_owners(self):
        score = self._incidence()
        capacity = np.bincount(contiguous_owners(self.dim, self.ranks), minlength=self.ranks)
        # Assign rows with the fewest equally good owner choices first.
        maximum = score.max(axis=1)
        ties = (score == maximum[:, None]).sum(axis=1)
        order = np.lexsort((np.arange(self.dim), ties, -maximum))
        owner = np.empty(self.dim, np.int32)
        for row in order:
            available = np.flatnonzero(capacity)
            best = available[score[row, available] == score[row, available].max()]
            rank = int(best[np.argmax(capacity[best])])
            owner[row] = rank
            capacity[rank] -= 1
        return owner

    def report(self):
        if tuple(sorted(self.engine._bs)) != self._pairs:
            raise ValueError('retune changed active pair layouts; rebuild the shard plan')
        n = self.dim
        inbound = [int(np.count_nonzero(self.owner[rows] != r))
                   for r, rows in enumerate(self.requests)]
        outbound = [int(np.count_nonzero(self.owner[rows] != r))
                    for r, rows in enumerate(self.produces)]
        full = n * (self.ranks - 1)
        total = sum(inbound) + sum(outbound)
        score = self._incidence()
        lower = int(score.sum() - score.max(axis=1).sum()) if n else 0
        def imbalance(work):
            return float(work.max() * self.ranks / work.sum()) if work.sum() else 1.0
        work = {q: np.zeros(self.ranks, np.int64) for q in self._pairs}
        for s in self.shards:
            work[s.pair][s.rank] += s.nrows*len(s.columns)*self.engine._bs[s.pair]['nb']
        total_work = sum(work.values(), np.zeros(self.ranks, np.int64))
        return dict(ranks=self.ranks, dimension=n, column_policy=self.column_policy,
                    ownership=self.ownership, greedy_selected=self._greedy_selected,
                    input_payload_values=sum(inbound), output_payload_values=sum(outbound),
                    input_by_receiver=inbound, output_by_producer=outbound,
                    total_payload_values=total, payload_bytes=total*np.dtype(self.engine.dtype).itemsize,
                    allgather_input_values=full,
                    payload_over_one_input_allgather=(total/full if full else None),
                    unconstrained_owner_lower_bound_values=lower,
                    lower_bound_scope=('Fixed shard decomposition and request/produce sets only; minimum scalar payload '
                                       'over single-owner compact-row assignments without a balance constraint, with perfect '
                                       'aggregation. Excludes alternative decompositions, algebraic pruning, recomputation, '
                                       'compression, and other communication protocols.'),
                    owned_rows=[len(x) for x in self.owned],
                    requested_rows=[len(x) for x in self.requests],
                    produced_rows=[len(x) for x in self.produces],
                    pair_work_by_rank=total_work.tolist(),
                    pair_work_imbalance=imbalance(total_work),
                    maximum_pair_loop_work=int(total_work.max()),
                    work_model=('Nominal pair-loop volume: sum(nrows*ncolumns*nbonds). This is not the number of '
                                'flippable transitions, FLOPs, or measured runtime; it excludes expansion, folding, '
                                'dispatch, and communication.'),
                    worst_layout_work_imbalance=max(map(imbalance, work.values()), default=1.0),
                    preflight_plan_bytes_guard=self.plan_bytes_guard,
                    preflight_rank_metadata_bytes_guard=self.rank_metadata_bytes_guard,
                    memory_guard_scope='plan construction only; excludes pre-existing engine and apply vector workspace',
                    pair_remote_reads=0,
                    count_scope='aggregated scalar payload per Hx; no metadata/protocol/topology/Lanczos costs',
                    execution='single-process CPU reference; no measured distributed speed')

    def apply(self, x):
        """Execute with explicitly gathered input caches and reduced partial outputs."""
        e = self.engine
        if tuple(sorted(e._bs)) != self._pairs:
            raise ValueError('retune changed active pair layouts; rebuild the shard plan')
        x = np.asarray(x)
        if x.shape != (self.dim,) or x.dtype != e.dtype:
            raise ValueError('x must be a one-dimensional vector with the engine dtype')
        owned_values = [x[rows].copy() for rows in self.owned]
        caches = []
        for rows in self.requests:
            vals = np.empty(len(rows), e.dtype)
            for rank in range(self.ranks):
                sel = self.owner[rows] == rank
                vals[sel] = owned_values[rank][self._owner_offset[rows[sel]]]
            caches.append(vals)
        partials = [np.zeros(len(rows), e.dtype) for rows in self.produces]
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        I64 = ctypes.c_int64
        for shard in self.shards:
            rank, n2 = shard.rank, shard.nup_pair
            valid = shard.source_rows < self.dim
            X = np.zeros(len(valid), e.dtype)
            X[valid] = e._TE[shard.expansion_codes[valid]] * caches[rank][shard.source_cache_indices[valid]]
            Y = np.empty_like(X)
            b = e._bs[shard.pair]
            e._clib.pair(P(X), P(Y), P(e._kW[n2]), P(e._kOFF[n2]), P(e._kIDX),
                         P(b['MASK']), P(b['JXY']), P(b['JZ']), ctypes.c_int(b['nb']),
                         I64(len(shard.columns)), I64(shard.nrows), ctypes.c_int(e.w),
                         ctypes.c_double(b['dsum']))
            for rows, indices, codes, target in shard.folds:
                np.add.at(partials[rank], target, e._TF[codes] * Y[indices])
        y = np.zeros(self.dim, e.dtype)
        for rows, vals in zip(self.produces, partials):
            np.add.at(y, rows, vals)
        return y


def nondominated_reports(reports):
    """Pareto frontier of payload versus maximum nominal work on one rank.

    Compare reports for the same physics task and precision. Using absolute
    nominal pair-loop work, rather than the normalized imbalance, permits
    comparisons across rank counts and layout representations. An actual
    machine's link and compute timings are still required to select fastest time.
    """
    def costs(r):
        return r['total_payload_values'], max(r['pair_work_by_rank'], default=0)
    def dominates(a, b):
        ca, cb = costs(a), costs(b)
        return all(x <= y for x, y in zip(ca, cb)) and any(x < y for x, y in zip(ca, cb))
    return [r for r in reports if not any(dominates(other, r) for other in reports)]
