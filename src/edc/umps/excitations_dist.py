"""Split A: one cell layer per rank; only environment blocks cross the link.

Per product, for L=2, roots left=0/right=1 (each item is one device message):
  left: open_left(1)->0: LX0; affine step(1): LB,LX ->1, LB,LX ->0;
        each GMRES transfer(1): LB ->1, LB ->0; store bond 1: LB,LX ->1.
  right: overlap step(0): R1 ->0, R1 ->1; each GMRES transfer(0), for BOTH
         solves: R1 ->0, R1 ->1; open step(0): R1,RB ->0, RY ->1;
         affine step(0): R1,RB,RY ->0, R1,RB,RY ->1;
         store bond 1: R1,RB,RY ->0.
Thus 21 + 2*(left GMRES calls + both right GMRES calls) messages, including the
final residual products in GMRES. No B, U_B, phi, or excitation vector is sent.
Scalar collectives carry Lanczos dots and GMRES control, never bond norms.

Programs yield owner steps. After fetching LX0, sequential runs left then right;
interleaved pairs left(0) with right(1), then left(1) with right(0). All inputs move in program order, owners compute
locally, then all outputs move in program order. Opposite blocking sends never
meet: a root sends while its owner receives. Only one step uses a rank's shared
scratch at a time. A future edc.link adapter implements just Link.
"""
import queue, threading
import numpy as np
import cupy as cp


class Link:
    rank: int
    size: int

    def send(self, arr, peer):
        raise NotImplementedError

    def recv(self, out, peer):
        raise NotImplementedError

    def allreduce_sum(self, x):
        raise NotImplementedError

    def barrier(self):
        raise NotImplementedError


class SoloLink(Link):
    rank = 0; size = 1

    def send(self, arr, peer):
        raise RuntimeError('SoloLink.send')

    def recv(self, out, peer):
        raise RuntimeError('SoloLink.recv')

    def allreduce_sum(self, x):
        return x

    def barrier(self):
        pass


class PairLink(Link):
    """One-card testing; counters/records count device sends, scalar collectives separately."""
    size = 2

    @classmethod
    def make(cls):
        qs = [queue.Queue(), queue.Queue()]; sync = threading.Barrier(2); sums = [None, None]
        return tuple(cls(r, qs, sync, sums) for r in range(2))

    def __init__(self, rank, qs, sync, sums):
        self.rank = rank; self.qs = qs; self.sync = sync; self.sums = sums
        self.messages = self.bytes = self.received = self.received_bytes = self.reductions = self.barriers = 0
        self.records = []; self.label = ''

    def send(self, arr, peer):
        assert peer == 1-self.rank
        copy = arr.copy(); cp.cuda.get_current_stream().synchronize(); self.qs[peer].put(copy)
        self.messages += 1; self.bytes += arr.nbytes
        self.records.append(dict(name=self.label, peer=peer, bytes=arr.nbytes))

    def recv(self, out, peer):
        assert peer == 1-self.rank
        arr = self.qs[self.rank].get()
        if arr is None:
            raise RuntimeError('PairLink peer aborted')
        assert out.shape == arr.shape and out.dtype == arr.dtype, 'link shape/dtype mismatch'
        out[...] = arr; cp.cuda.get_current_stream().synchronize()
        self.received += 1; self.received_bytes += out.nbytes

    def allreduce_sum(self, x):
        self.reductions += 1
        self.sums[self.rank] = x; self.sync.wait(); value = self.sums[0]+self.sums[1]; self.sync.wait()
        return value

    def barrier(self):
        self.barriers += 1
        cp.cuda.get_current_stream().synchronize(); self.sync.wait()

    def abort(self):
        self.sync.abort()                                             # a failed test must not strand the other thread
        self.qs[1-self.rank].put(None)


class EdcLinkAdapter(Link):
    """One edc.link endpoint per process (phase 2) behind the Link API.  edc.link copies on the legacy stream, which does not
    wait for a non-blocking stream: the caller's stream is synchronised before every send.  recv copies into `out` on the
    caller's stream.  Seconds spent inside send/recv/reductions are kept for the report."""
    size = 2

    def __init__(self, endpoint):
        self.ep = endpoint; self.rank = int(endpoint.rank); self.device = int(getattr(endpoint, 'device', 0))
        self.messages = self.bytes = self.received = self.received_bytes = self.reductions = self.barriers = 0
        self.records = []; self.label = ''; self.seconds = dict(send=0.0, recv=0.0, reduce=0.0, barrier=0.0)

    def send(self, arr, peer):
        import time
        assert peer == 1-self.rank
        t = time.perf_counter(); cp.cuda.get_current_stream().synchronize(); self.ep.send(arr, tag=0); self.seconds['send'] += time.perf_counter()-t
        self.messages += 1; self.bytes += arr.nbytes; self.records.append(dict(name=self.label, peer=peer, bytes=arr.nbytes))

    def recv(self, out, peer):
        import time
        assert peer == 1-self.rank
        # edc.link allocates its landing buffer from the caller's pool and fills it on the legacy stream: on a non-blocking
        # stream that block may still be read by queued kernels (stream-ordered reuse), so finish them first (
        # rank 0 gave a different product on the second application of the same vector, 5e-4)
        t = time.perf_counter(); cp.cuda.get_current_stream().synchronize(); self.ep.recv(tag=0, out=out); self.seconds['recv'] += time.perf_counter()-t
        self.received += 1; self.received_bytes += out.nbytes

    def allreduce_sum(self, x):
        """edc.link reduces only equal dtypes and shapes, while a root's broadcast pairs e.g. a float with the other rank's 0:
        every value travels as (re, im, real-flag, complex-flag) in float64 (a test run stopped on the mismatch).  The sum
        is commutative, so both ranks get the same bits; the result is complex, float or int as the widest input."""
        import time
        if isinstance(x, cp.ndarray):
            x = x.item()
        z = complex(x); isc = isinstance(x, (complex, np.complexfloating)); isf = isc or isinstance(x, (float, np.floating))
        t = time.perf_counter(); v = self.ep.allreduce(np.array([z.real, z.imag, float(isf), float(isc)]), op='sum')
        self.seconds['reduce'] += time.perf_counter()-t; self.reductions += 1
        if v[3] > 0:
            return complex(v[0], v[1])
        return float(v[0]) if v[2] > 0 else int(round(v[0]))

    def barrier(self):
        import time
        t = time.perf_counter(); cp.cuda.get_current_stream().synchronize(); self.ep.barrier(); self.seconds['barrier'] += time.perf_counter()-t; self.barriers += 1

    def abort(self):
        try:
            self.ep.close()
        except Exception:
            pass


def ownership(L, own, link):
    link = SoloLink() if link is None else link; own = set(range(L)) if own is None else set(own)
    if link.size == 1:
        assert own == set(range(L)), 'SoloLink owns every layer'
    else:
        assert L == link.size == 2 and own == {link.rank}, 'split A: rank l owns layer l'
    return own, link


class Step:
    def __init__(self, root, owner, name, fn, args, ins, outs, dtype):
        self.root = root; self.owner = owner; self.name = name; self.fn = fn; self.args = args
        self.ins = ins; self.outs = outs; self.dtype = dtype; self.result = None


class Program:
    def __init__(self, link, root, dtype=np.float64):
        self.link = link; self.root = root; self.here = link.rank == root; self.dtype = dtype

    def scalar(self, x):
        return self.link.allreduce_sum(x if self.here else 0)

    def call(self, owner, name, fn, args=(), ins=(), outs=()):
        result = yield Step(self.root, owner, name, fn, args, ins, outs, self.dtype)
        return result if self.here else (None,)*len(outs)

    def gmres(self, apply, b, x0=None, tol=1e-12, restart=60, maxiter=40):
        """ug.gmres arithmetic, with only its apply suspended; iterates stay at root."""
        from edc.umps.vumps import orth2
        n = int(self.scalar(b.size if self.here else 0)); nb = float(cp.linalg.norm(b)) if self.here else None
        if self.scalar(int(n == 0 or nb == 0) if self.here else 0):
            return (cp.zeros_like(b) if self.here else None), 0.0
        x = (cp.zeros_like(b) if x0 is None else x0.astype(b.dtype, copy=True)) if self.here else None
        has_x0 = self.scalar(int(x0 is not None)); m = min(restart, n)
        for cycle in range(maxiter):
            ax = yield from (apply(x) if cycle or has_x0 else _value(None))
            r = (b-ax if cycle or has_x0 else b.copy()) if self.here else None
            beta = float(cp.linalg.norm(r)) if self.here else None
            if self.scalar(int(beta <= tol*nb) if self.here else 0):
                return x, self.scalar(beta/nb if self.here else 0)
            if self.here:
                V = cp.empty((m+1, n), dtype=b.dtype); V[0] = r/beta
                H = np.zeros((m+1, m), dtype=np.complex128 if cp.iscomplexobj(b) else np.float64)
            for j in range(m):
                w = yield from apply(V[j] if self.here else None)
                if self.here:
                    w, c, h = orth2(V, j+1, w); H[:j+1, j] = c; H[j+1, j] = h; k = j+1
                    e = np.zeros(k+1, dtype=H.dtype); e[0] = beta
                    y, *_ = np.linalg.lstsq(H[:k+1, :k], e, rcond=None); res = float(np.linalg.norm(H[:k+1, :k] @ y-e))
                done = self.scalar(int(h <= 1e-14*beta or res <= tol*nb) if self.here else 0)
                if done:
                    break
                if self.here:
                    V[j+1] = w/h
            if self.here:
                x = x + V[:k].T @ cp.asarray(y.astype(b.dtype if cp.iscomplexobj(b) else np.float64)); del V
            if self.scalar(int(res <= tol*nb) if self.here else 0):
                break
        ax = yield from apply(x)
        return x, self.scalar(float(cp.linalg.norm(ax-b))/nb if self.here else 0)


def _value(x):
    return x
    yield                                                            # a conditional yield-from with no owner step


def run(link, *programs):
    active = list(programs); values = [None]*len(active); result = [None]*len(active)
    while any(g is not None for g in active):
        batch = []
        for i, g in enumerate(active):
            if g is None:
                continue
            try:
                batch.append((i, g.send(values[i])))
            except StopIteration as end:
                result[i] = end.value; active[i] = None
        for _, s in batch:                                            # identical transfer order even on blocking links
            s.local = s.args if link.rank == s.root else None
            if s.root != s.owner:
                if link.rank == s.owner:
                    s.local = tuple(cp.empty(max(1, n), s.dtype) for n in s.ins)
                for j in range(len(s.ins)):
                    _move(link, s.root, s.owner, s.local[j] if s.local is not None else None, s.name+':in'+str(j))
        for _, s in batch:
            if link.rank == s.owner:
                s.result = tuple(s.fn(*s.local))
        for i, s in batch:
            if s.root != s.owner:
                if link.rank == s.root:
                    s.result = tuple(cp.empty(max(1, n), s.dtype) for n in s.outs)
                for j in range(len(s.outs)):
                    _move(link, s.owner, s.root, s.result[j] if s.result is not None else None, s.name+':out'+str(j))
            values[i] = s.result if link.rank == s.root else None
    return result


def _move(link, src, dst, arr, name):
    if hasattr(link, 'label'):
        link.label = name
    if link.rank == src:
        link.send(arr, dst)
    elif link.rank == dst:
        link.recv(arr, src)


def random_slice(xp, total, start, stop, real, seed, fp32=False):
    dt = (np.float32 if real else np.complex64) if fp32 else (np.float64 if real else np.complex128)
    v = xp.empty(stop-start, dt); rng = np.random.default_rng(seed) if xp is np else xp.random.default_rng(seed)
    for i in range(0, stop, 1 << 26):
        c = min(1 << 26, total-i); a = rng.standard_normal(c) if real else rng.standard_normal(c)+1j*rng.standard_normal(c)
        lo, hi = max(i, start), min(i+c, stop)
        if hi > lo:
            v[lo-start:hi-start] = a[lo-i:hi-i]
        del a
    return v


def environments(g, tol):
    import time
    import edc.umps.slab as us
    import edc.dmrg.gpu as e2
    t0 = time.perf_counter(); L = g.L; g._env_version = getattr(g, '_env_version', 0)+1
    g.LH = [None]*L; g.GL = [None]*L; g.RH = [None]*L; g.GR = [None]*L; g._left = [None]*L
    gw = g._growth() if g.grouped_growth else None
    for l in sorted(g.own):
        if gw:
            gw[l].load_left(g.AL[l]); gw[l].load_right(g.AR[l])
        if g.batched:
            g.BTL[l].load(g.AL[l], g.T[l].m2u(g.AL[l])); g.BTR[l].load(g.AR[l], g.T[l].m2u(g.AR[l]))

    def program(left):
        root = 0 if left else 1; q = Program(g.link, root); order = list(range(L)) if left else list(range(L-1, -1, -1))
        hs = [max(1, int(p.LHoff[-1])) for p in g.P]; ss = [max(1, int(p.GLoff[-1])) for p in g.P]
        if not left:
            hs = [max(1, int(g.P[(b-1) % L].RHoff[-1])) for b in range(L)]
            ss = [max(1, int(g.P[(b-1) % L].GRoff[-1])) for b in range(L)]
        one = g._eye(0) if q.here else None
        rho, = yield from q.call(0, 'bg.rho', lambda: (g._rho(left),), outs=(hs[0],))

        def grow(l, h, s):
            if gw:
                return gw[l].grow_left(h, s) if left else gw[l].grow_right(h, s)
            fn = (us.grow_left if left else us.grow_right) if getattr(g, 'slab_cap', None) else (e2.grow_left_dev if left else e2.grow_right_dev)
            args = (g._slab_buffer(),) if getattr(g, 'slab_cap', None) else ()
            return fn(g.geo.model, g.geo.tables, g.geo.r0+l, g.P[l], g.AL[l] if left else g.AR[l], h, s, *args)

        def save(b, h, s):
            if left:
                g.LH[b], g.GL[b] = h, s; g._left[b] = (h, s)
            else:
                g.RH[b], g.GR[b] = h, s
            return ()

        def chain(h, s, store=False):
            for l in order:
                b, n = (l, (l+1) % L) if left else ((l+1) % L, l)
                if store:
                    yield from q.call(l, 'bg.store', lambda h, s, b=b: save(b, h, s), (h, s), (hs[b], ss[b]))
                h, s = yield from q.call(l, 'bg.grow', lambda h, s, l=l: grow(l, h, s), (h, s), (hs[b], ss[b]), (hs[n], ss[n]))
            return h, s

        z = cp.zeros(hs[0]) if q.here else None; zs = cp.zeros(ss[0]) if q.here else None
        _, s0 = yield from chain(z, zs); b, _ = yield from chain(z, s0)
        energy = q.scalar(float(rho @ b) if q.here else 0)

        def lhs(v):
            x = v
            for l in order:
                b, n = (l, (l+1) % L) if left else ((l+1) % L, l)
                def transfer(x, l=l):
                    return ((g.BTL[l] if left else g.BTR[l]).apply(x) if g.batched else (g._tl(l, g.AL[l], x) if left else g._tr(l, g.AR[l], x)),)
                x, = yield from q.call(l, 'bg.transfer', transfer, (x,), (hs[b],), (hs[n],))
            return v-x+one*(rho @ v) if q.here else None

        name = '_lx0' if left else '_rx0'; x0 = getattr(g, name, None)
        x0 = x0 if x0 is not None and x0.size == hs[0] else None
        h0, res = yield from q.gmres(lhs, b-energy*one if q.here else None, x0, tol)
        if q.here:
            setattr(g, name, h0)
        end, _ = yield from chain(h0, s0, True)
        if left and q.here:
            g._dLH = end-h0
        return energy, res

    a, = run(g.link, program(True)); b, = run(g.link, program(False))
    g.e = 0.5*(a[0]+b[0]); g.env_info = dict(eL=a[0], eR=b[0], residual_left=a[1], residual_right=b[1], seconds=time.perf_counter()-t0)
    return g.e


def regularizers(ex):
    q = Program(ex.link, 1)
    def load():
        ex.rR, = yield from q.call(0, 'construction.rR', lambda: (ex.rR,), outs=(int(ex.oR1[0][-1]) or 1,))
    run(ex.link, load())
    if ex.link.rank == 0:
        ex.rR = None


def excitation_envs(ex, B, UB, p, tol):
    dt = np.result_type(B[ex.link.rank].dtype, np.float64 if abs(np.sin(p)) < 1e-14 else np.complex128)
    LB = [None]*2; LX = [None]*2; R1s = [None]*2; RBs = [None]*2; RYs = [None]*2
    ls = [int(o[-1]) or 1 for o in ex.oLB]; xs = [int(o[-1]) or 1 for o in ex.oLX]
    rs = [int(o[-1]) or 1 for o in ex.oR1]; ys = [int(o[-1]) or 1 for o in ex.oRY]
    reg = ex.trivial and ex.regularize

    def open_left():
        q = Program(ex.link, 0, dt); ph = np.exp(-1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph
        lx0, = yield from q.call(1, 'left.open', lambda: (ph*ex._open_left(1, UB[1]),), outs=(xs[0],))
        return lx0

    lx0, = run(ex.link, open_left())                                 # align the first heavy steps on opposite owners

    def left():
        q = Program(ex.link, 0, dt); ph = np.exp(-1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph
        x = cp.zeros(ls[0], dtype=dt) if q.here else None; lx = lx0

        def step(l, x, lx):
            return (yield from q.call(l, 'left.affine', lambda x, lx: ex._left_step(l, x, lx, B[l], UB[l]), (x, lx), (ls[l], xs[l]), (ls[(l+1) % 2], xs[(l+1) % 2])))

        for l in range(2):
            x, lx = yield from step(l, x, lx)

        def lhs(v):
            y = v
            for l in range(2):
                def transfer(y, l=l):
                    return (ex.BL[l].apply(y) if ex.batched else ex._left_step(l, y, None, transfer_only=True)[0],)
                y, = yield from q.call(l, 'left.transfer', transfer, (y,), (ls[l],), (ls[(l+1) % 2],))
            if q.here:
                if reg:
                    y = y-ex.rL*cp.vdot(ex.rL, v)
                return v-ph*y

        rhs = ph*x if q.here else None
        if q.here and reg:
            rhs = rhs-ex.rL*cp.vdot(ex.rL, rhs)
        x, res = yield from q.gmres(lhs, rhs, tol=tol); ex.residuals.append(res); lx = lx0
        for l in range(2):
            def save(x, lx, l=l):
                LB[l], LX[l] = x, lx; return ()
            yield from q.call(l, 'left.store', save, (x, lx), (ls[l], xs[l]))
            if l < 1:
                x, lx = yield from step(l, x, lx)
        return LB, LX

    def right():
        q = Program(ex.link, 1, dt); ph = np.exp(1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph
        x = cp.zeros(rs[0], dtype=dt) if q.here else None

        def overlap(l, x):
            return (yield from q.call(l, 'right.overlap', lambda x: (ex._right_step(l, x, B=B[l], UB=UB[l], overlap_only=True)[0],), (x,), (rs[(l+1) % 2],), (rs[l],)))

        def step(l, a, b, c):
            n = (l+1) % 2
            return (yield from q.call(l, 'right.affine', lambda a, b, c: ex._right_step(l, a, b, c, B[l], UB[l]), (a, b, c), (rs[n], rs[n], ys[n]), (rs[l], rs[l], ys[l])))

        def proj(b):
            return b-ex.rR*cp.vdot(ex.rR, b) if reg else b

        def lhs(v):
            y = v
            for l in (1, 0):
                def transfer(y, l=l):
                    return (ex.BR[l].apply(y) if ex.batched else ex._right_step(l, y, overlap_only=True)[0],)
                y, = yield from q.call(l, 'right.transfer', transfer, (y,), (rs[(l+1) % 2],), (rs[l],))
            if q.here:
                if reg:
                    y = y-ex.rR*cp.vdot(ex.rR, v)
                return v-ph*y

        for l in (1, 0):
            x, = yield from overlap(l, x)
        r1, res = yield from q.gmres(lhs, proj(ph*x) if q.here else None, tol=tol); ex.residuals.append(res)
        x, = yield from overlap(1, r1)
        zero = cp.zeros_like(x) if q.here else None
        ry, = yield from q.call(0, 'right.open', lambda x, z: (ph*ex._right_step(0, x, z, None, B[0], UB[0])[2],), (x, zero), (rs[1], rs[1]), (ys[0],))
        a, b, c = r1, (cp.zeros_like(r1) if q.here else None), ry
        for l in (1, 0):
            a, b, c = yield from step(l, a, b, c)
        rb, res = yield from q.gmres(lhs, proj(ph*b) if q.here else None, tol=tol); ex.residuals.append(res)
        a, b, c = r1, rb, ry
        for l in (1, 0):
            n = (l+1) % 2
            def save(a, b, c, n=n):
                R1s[n], RBs[n], RYs[n] = a, b, c; return ()
            yield from q.call(l, 'right.store', save, (a, b, c), (rs[n], rs[n], ys[n]))
            if l > 0:
                a, b, c = yield from step(l, a, b, c)
        return R1s, RBs, RYs

    if ex.schedule == 'interleaved':
        return run(ex.link, left(), right())
    a, = run(ex.link, left()); b, = run(ex.link, right())
    return a, b
