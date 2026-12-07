#!/usr/bin/env python3
"""H x of a symmetry-free S_z sector on several GPUs of one node, with BULK exchanges between the cards (prototype).

Layout.  The sites are split into four words: two distributed words D1, D2 of n1, n2 sites with NO bond between D1 and
D2, and the rest, split into RH (nh sites) and RL (nl sites).  The vector is a set of chunks, one per pair (d1, d2) of
configurations of D1 and D2; a chunk holds every configuration of the rest with k = nup - |d1| - |d2| up spins, ordered
by sub-classes of the number ph of up spins in RH, then rank(rh), then rank(rl) (rl fastest).  Every chunk with the same
k has the same internal order.  The vector lives in two layouts:
    L1: chunk (d1, d2) on card owner1(d1): the bonds that do not touch D1 (D2-D2, D2-R, R-R) act inside one card;
    L2: chunk (d1, d2) on card owner2(d2): the bonds that touch D1 (D1-D1, D1-R) act inside one card.
Every bond lies in one of the two sets because no bond joins D1 and D2.  On card g the chunks of L1 are ordered by
(owner2(d2), d1, d2) and on card h those of L2 by (owner1(d1), d1, d2), so the chunks that go from g to h form ONE
contiguous range on both sides, in the same order.  One product is
    forward exchange   X (L1) -> X2 (L2): one contiguous copy per pair of cards (all-to-all of large buffers);
    L1 kernel          Y  = H_1 X   (bonds without D1), on every card;
    L2 kernel          Y2 = H_2 X2  (bonds touching D1), on every card;
    back exchange      Y2 (L2) -> R (L1): one contiguous copy per pair of cards;
    add                Y += R.
The forward exchange and the L1 kernel are independent (copy engines and SMs), so they can overlap.  With one card
both layouts coincide (same order) and the product is the two kernels on one vector.
The owners come from a greedy balance of the number of entries (Wietek and Laeuchli, PRE 98, 033309 (2018), distribute
by a prefix and exchange in bulk; here the exchange is a transpose between two prefix choices).

Kernels are generated per layout with every bond written out (as explore/stream3/stream3g.py); the thread grid is
(entries of a chunk, chunks of one class (|d1|, |d2|)); sums in double precision; vectors in FP64 or FP32.
Exchange: 'peer' (cudaMemcpyPeerAsync over NVLink, one stream per pair) or 'nccl' (grouped send/recv).
XXZ couplings on any bond graph; no fields; one vector per pass.
"""
import math, time
import numpy as np

_DOT_ROWS = 1 << 20      # rows of the first stage of dot()


# ------------------------------------------------------------------ host side: parts, tables, chunks
def bonds_of(model):
    """(i, j, Jxy, Jz) of an edc.SpinHalfModel (no fields)."""
    assert not np.any(np.asarray(model.h)), 'fields are not written'
    return [(int(i), int(j), float(v[0]), float(v[1])) for (i, j), v in sorted(model.bonds.items()) if v[0] or v[1]]


def _ball(adj, start, size, allowed):
    seen, order, q = {start}, [start], [start]
    while q and len(order) < size:
        nq = []
        for a in q:
            for b in sorted(adj[a]):
                if b in allowed and b not in seen:
                    seen.add(b); order.append(b); nq.append(b)
                    if len(order) == size:
                        return order
        q = nq
    return order if len(order) == size else None


def choose_parts(N, bonds, nd, nl=None):
    """D1, D2 (nd sites each, compact, no bond between them), RH, RL.  Among the starts, the D1 with fewest bonds."""
    adj = [set() for _ in range(N)]
    for i, j, *_ in bonds:
        adj[i].add(j); adj[j].add(i)
    best = None
    for s0 in range(N):
        D1 = _ball(adj, s0, nd, set(range(N)))
        if D1 is None:
            continue
        forb = set(D1) | {b for a in D1 for b in adj[a]}
        allowed = set(range(N)) - forb
        if len(allowed) < nd:
            continue
        dist = {s: 0 for s in D1}; q = list(D1)                         # graph distance from D1
        while q:
            nq = []
            for a in q:
                for b in adj[a]:
                    if b not in dist:
                        dist[b] = dist[a]+1; nq.append(b)
            q = nq
        for s1 in sorted(allowed, key=lambda s: (-dist.get(s, 99), s)):
            D2 = _ball(adj, s1, nd, allowed)
            if D2 is not None:
                break
        else:
            continue
        n_b1 = sum(1 for i, j, *_ in bonds if i in D1 or j in D1)
        if best is None or n_b1 < best[0]:
            best = (n_b1, sorted(D1), sorted(D2))
    if best is None:
        raise ValueError(f'no two sets of {nd} sites without a bond between them')
    D1, D2 = best[1], best[2]
    rest = [s for s in range(N) if s not in D1 and s not in D2]
    nl = len(rest)//2 if nl is None else nl
    return D1, D2, rest[:len(rest)-nl], rest[len(rest)-nl:]


def _word_tables(n):
    w = np.arange(1 << n, dtype=np.int64); pc = np.zeros(1 << n, np.int64)
    for c in range(n):
        pc += (w >> c) & 1
    IDX = np.zeros(1 << n, np.int32); lows = []
    for p in range(n+1):
        m = pc == p; IDX[m] = np.arange(int(m.sum())); lows.append(w[m])
    LOW = np.concatenate(lows).astype(np.uint32)
    LOFF = np.concatenate([[0], np.cumsum([len(x) for x in lows])[:-1]]).astype(np.int32)
    return IDX, LOW, LOFF, pc


def _greedy_owner(weights, P):
    """Largest weight first to the least loaded card (ties: lowest card)."""
    load = [0]*P; own = np.zeros(len(weights), np.int32)
    for a in sorted(range(len(weights)), key=lambda a: (-weights[a], a)):
        g = min(range(P), key=lambda g: (load[g], g)); own[a] = g; load[g] += int(weights[a])
    return own


class Plan:
    """Parts, words, chunks, owners, orders and launch lists of one sector for P cards (host only)."""

    def __init__(self, N, bonds, nup, P, nd=6, parts=None):
        self.N, self.nup, self.P, self.bonds = N, nup, P, bonds
        D1, D2, RH, RL = parts if parts is not None else choose_parts(N, bonds, nd)
        self.D1, self.D2, self.RH, self.RL = list(D1), list(D2), list(RH), list(RL)
        assert sorted(self.D1+self.D2+self.RH+self.RL) == list(range(N))
        s1, s2 = set(D1), set(D2)
        assert not any((i in s1 and j in s2) or (i in s2 and j in s1) for i, j, *_ in bonds), 'a bond joins D1 and D2'
        self.n1, self.n2, self.nh, self.nl = len(D1), len(D2), len(RH), len(RL); self.nr = self.nh+self.nl
        C = math.comb
        self.dim = C(N, nup)
        self.IDXH, self.LOWH, self.LOFFH, _ = _word_tables(self.nh)
        self.IDXL, self.LOWL, self.LOFFL, _ = _word_tables(self.nl)
        nh, nl, nr = self.nh, self.nl, self.nr
        self.CNTL = np.zeros(nl+3, np.int32); self.CNTL[1:nl+2] = [C(nl, p) for p in range(nl+1)]     # CNTL[p+1]
        self.SUB = np.zeros((nr+3, nh+3), np.int64)                     # SUB[k+1][ph+1]: start of sub-class ph in a chunk of k
        for k in range(nr+1):
            acc = 0
            for ph in range(nh+2):
                self.SUB[k+1][ph+1] = acc
                if ph <= nh and 0 <= k-ph <= nl:
                    acc += C(nh, ph)*C(nl, k-ph)
            assert acc == C(nr, k)
        pc1 = np.array([bin(a).count('1') for a in range(1 << self.n1)]); pc2 = np.array([bin(a).count('1') for a in range(1 << self.n2)])
        def Sk(k):
            return C(nr, k) if 0 <= k <= nr else 0
        w1 = [C(N-self.n1, nup-int(p)) if 0 <= nup-int(p) <= N-self.n1 else 0 for p in pc1]
        w2 = [C(N-self.n2, nup-int(p)) if 0 <= nup-int(p) <= N-self.n2 else 0 for p in pc2]
        self.own1, self.own2 = _greedy_owner(w1, P), _greedy_owner(w2, P)
        ch = [(d1, d2, nup-int(pc1[d1])-int(pc2[d2])) for d1 in range(1 << self.n1) for d2 in range(1 << self.n2)]
        ch = [(d1, d2, k, Sk(k)) for d1, d2, k in ch if 0 <= k <= nr]
        assert sum(c[3] for c in ch) == self.dim
        self.chunks = ch
        self.CHOFF1 = np.full(1 << (self.n1+self.n2), -1, np.int64); self.CHOFF2 = self.CHOFF1.copy()
        self.n_loc1, self.n_loc2 = [0]*P, [0]*P
        self.SEG1 = np.zeros((P, P+1), np.int64); self.SEG2 = np.zeros((P, P+1), np.int64)
        self.launch1, self.launch2 = [], []
        for lay in (1, 2):
            for g in range(P):
                if lay == 1:
                    mine = sorted((c for c in ch if self.own1[c[0]] == g), key=lambda c: (self.own2[c[1]], c[0], c[1]))
                    peer_of = lambda c: self.own2[c[1]]
                else:
                    mine = sorted((c for c in ch if self.own2[c[1]] == g), key=lambda c: (self.own1[c[0]], c[0], c[1]))
                    peer_of = lambda c: self.own1[c[0]]
                TAB = self.CHOFF1 if lay == 1 else self.CHOFF2; SEG = self.SEG1 if lay == 1 else self.SEG2
                off = 0; offs = []
                for h in range(P):
                    SEG[g][h] = off
                    seg = [c for c in mine if peer_of(c) == h]
                    for c in seg:
                        TAB[(c[0] << self.n2) | c[1]] = off; offs.append((c, off)); off += c[3]
                SEG[g][P] = off
                (self.n_loc1 if lay == 1 else self.n_loc2)[g] = off
                cls = {}
                for c, o in offs:
                    cls.setdefault((int(pc1[c[0]]), int(pc2[c[1]])), []).append((c[0], c[1], o, c[2], c[3]))
                L = []
                for key in sorted(cls):
                    lst = cls[key]; k, S = lst[0][3], lst[0][4]
                    if S == 0:
                        continue
                    L.append(dict(k=k, S=S, CD1=np.array([x[0] for x in lst], np.int32), CD2=np.array([x[1] for x in lst], np.int32),
                                  COFF=np.array([x[2] for x in lst], np.int64)))
                (self.launch1 if lay == 1 else self.launch2).append(L)
        for g in range(P):
            for h in range(P):
                assert self.SEG1[g][h+1]-self.SEG1[g][h] == self.SEG2[h][g+1]-self.SEG2[h][g]
        self.bonds1 = [b for b in bonds if b[0] not in s1 and b[1] not in s1]
        self.bonds2 = [b for b in bonds if b[0] in s1 or b[1] in s1]

    def info(self):
        traffic = sum(int(self.SEG1[g][h+1]-self.SEG1[g][h]) for g in range(self.P) for h in range(self.P) if g != h)
        return dict(N=self.N, nup=self.nup, dim=self.dim, P=self.P, D1=self.D1, D2=self.D2, RH=self.RH, RL=self.RL,
                    bonds_L1=len(self.bonds1), bonds_L2=len(self.bonds2), entries_L1=self.n_loc1, entries_L2=self.n_loc2,
                    moved_fraction=traffic/self.dim, launches=[len(self.launch1[0]), len(self.launch2[0])])

    # -------------------------------------------------------------- codes of the entries (host, small sectors)
    def codes(self, lay, g):
        out = np.zeros((self.n_loc1 if lay == 1 else self.n_loc2)[g], np.int64)
        def dep(w, sites):
            w = np.asarray(w, np.int64); r = np.zeros_like(w)
            for t, s in enumerate(sites):
                r |= ((w >> t) & 1) << s
            return r
        for L in (self.launch1 if lay == 1 else self.launch2)[g]:
            k, S = L['k'], L['S']
            q = np.arange(S); ph = np.searchsorted(self.SUB[k+1][1:], q, side='right')-1
            pl = k-ph; cl = self.CNTL[pl+1].astype(np.int64); q2 = q-self.SUB[k+1][ph+1]; ih = q2//cl; il = q2-ih*cl
            rh = self.LOWH[self.LOFFH[ph]+ih]; rl = self.LOWL[self.LOFFL[pl]+il]
            rest = dep(rh, self.RH) | dep(rl, self.RL)
            for d1, d2, o in zip(L['CD1'], L['CD2'], L['COFF']):
                out[o:o+S] = rest | dep(d1, self.D1) | dep(d2, self.D2)
        return out


# ------------------------------------------------------------------ kernel generation
def _shells(bonds):
    sh = sorted({(b[2], b[3]) for b in bonds})
    return sh, {s: i for i, s in enumerate(sh)}


def generate(plan, lay, T):
    """CUDA source of the kernel of layout lay (1: bonds without D1, moving word D2; 2: bonds touching D1, moving D1)."""
    bonds = plan.bonds1 if lay == 1 else plan.bonds2
    word = {}
    for nm, sites in (('D1', plan.D1), ('D2', plan.D2), ('RH', plan.RH), ('RL', plan.RL)):
        for t, s in enumerate(sites):
            word[s] = (nm, t)
    M = 'D2' if lay == 1 else 'D1'
    rank = {M: 0, 'RH': 1, 'RL': 2}
    shells, sid = _shells(bonds)
    NH, NL, N2 = plan.nh, plan.nl, plan.n2
    tab = (lambda e: f'CHOFF[((long long)d1 << {N2}) | ({e})]') if lay == 1 else (lambda e: f'CHOFF[((long long)({e}) << {N2}) | d2]')
    mv = 'd2' if lay == 1 else 'd1'
    kinds = set()
    body = []
    count = [0]*len(shells)
    for a, b, jxy, jz in bonds:
        wa, wb = word[a], word[b]
        assert wa[0] in rank and wb[0] in rank, (a, b, wa, wb)
        if rank[wa[0]] > rank[wb[0]]:
            wa, wb = wb, wa
        s = sid[(jxy, jz)]; count[s] += 1
        va = {M: mv, 'RH': 'rh', 'RL': 'rl'}[wa[0]]; vb = {M: mv, 'RH': 'rh', 'RL': 'rl'}[wb[0]]
        ma, mb = 1 << wa[1], 1 << wb[1]
        key = (wa[0], wb[0]); kinds.add(key)
        if wa[0] == wb[0]:
            m = ma | mb
            if key == ('RL', 'RL'):
                j = f'rowb + IDXL[rl ^ {m}u]'
            elif key == ('RH', 'RH'):
                j = f'subb + (long long)IDXH[rh ^ {m}u] * cl + il'
            else:
                j = f'{tab(f"{mv} ^ {m}u")} + q'
        elif key == ('RH', 'RL'):
            j = (f'(u ? (cbase + SKm + (long long)IDXH[rh ^ {ma}u] * clp + IDXL[rl ^ {mb}u]) : '
                 f'(cbase + SKp + (long long)IDXH[rh ^ {ma}u] * clm + IDXL[rl ^ {mb}u]))')
        elif key == (M, 'RL'):
            j = (f'{tab(f"{mv} ^ {ma}u")} + (u ? (SKKp[ph] + (long long)ih * clp) : (SKKm[ph] + (long long)ih * clm)) + IDXL[rl ^ {mb}u]')
        elif key == (M, 'RH'):
            j = (f'{tab(f"{mv} ^ {ma}u")} + (u ? SKKp[ph + 1] : SKKm[ph - 1]) + (long long)IDXH[rh ^ {mb}u] * cl + il')
        else:
            raise AssertionError(key)
        body.append(f'  {{ const unsigned u = ({va} >> {wa[1]}) & 1u; if (u != (({vb} >> {wb[1]}) & 1u)) {{ anti{s}++; '
                    f'acc{s} += (double)X[{j}]; }} }}')
    o = [f'''
extern "C" __global__ void hl{lay}(const {T}* __restrict__ X, {T}* __restrict__ Y, int S, int k,
    const int* __restrict__ CD1, const int* __restrict__ CD2, const long long* __restrict__ COFF,
    const long long* __restrict__ CHOFF, const long long* __restrict__ SUB, const int* __restrict__ CNTL0,
    const unsigned* __restrict__ LOWH, const int* __restrict__ LOFFH, const unsigned* __restrict__ LOWL,
    const int* __restrict__ LOFFL, const int* __restrict__ IDXH, const int* __restrict__ IDXL, int accumulate) {{
  const int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= S) return;
  const int c = blockIdx.y;
  const unsigned d1 = CD1[c], d2 = CD2[c]; const long long cbase = COFF[c];
  const int* CNTL = CNTL0 + 1;
  const long long* SK = SUB + (long long)(k + 1) * {NH + 3} + 1;
  int ph = k - {NL} > 0 ? k - {NL} : 0; while (q >= SK[ph + 1]) ph++;
  const int pl = k - ph; const int cl = CNTL[pl];
  const int q2 = q - (int)SK[ph]; const int ih = q2 / cl, il = q2 - ih * cl;
  const unsigned rh = LOWH[LOFFH[ph] + ih], rl = LOWL[LOFFL[pl] + il];
  const long long subb = cbase + SK[ph], rowb = subb + (long long)ih * cl;
  (void)d1; (void)d2; (void)rowb; (void)subb; (void)rh; (void)rl;
''']
    if ('RH', 'RL') in kinds:
        o.append('  const long long SKm = SK[ph - 1], SKp = SK[ph + 1];\n')
    if ('RH', 'RL') in kinds or (M, 'RL') in kinds:
        o.append('  const long long clp = CNTL[pl + 1], clm = CNTL[pl - 1];\n')
    if (M, 'RL') in kinds or (M, 'RH') in kinds:
        # the moving word loses an up spin (u = 1): k + 1; gains one: k - 1
        o.append(f'  const long long* SKKp = SK + {NH + 3}; const long long* SKKm = SK - {NH + 3};\n')
    o.append('  ' + ' '.join(f'int anti{s} = 0; double acc{s} = 0.0;' for s in range(len(shells))) + '\n')
    o += [x + '\n' for x in body]
    diag = ' + '.join(f'{0.25*jz!r} * (double)({count[s]} - 2 * anti{s})' for s, (jxy, jz) in enumerate(shells)) or '0.0'
    off = ' + '.join(f'{0.5*jxy!r} * acc{s}' for s, (jxy, jz) in enumerate(shells)) or '0.0'
    o.append(f'''  const long long me = cbase + q;
  double y = ({diag}) * (double)X[me] + {off};
  if (accumulate) y += (double)Y[me];
  Y[me] = ({T})y;
}}
''')
    return ''.join(o)


EXTRA = r'''
__device__ __forceinline__ unsigned long long smix(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
extern "C" __global__ void codes1(unsigned long long* OUT, XTYPE* XH, int S, int k,
    const int* __restrict__ CD1, const int* __restrict__ CD2, const long long* __restrict__ COFF,
    const long long* __restrict__ SUB, const int* __restrict__ CNTL0,
    const unsigned* __restrict__ LOWH, const int* __restrict__ LOFFH, const unsigned* __restrict__ LOWL,
    const int* __restrict__ LOFFL, unsigned long long seed) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= S) return;
  const int c = blockIdx.y;
  const unsigned d1 = CD1[c], d2 = CD2[c]; const long long cbase = COFF[c];
  const int* CNTL = CNTL0 + 1;
  const long long* SK = SUB + (long long)(k + 1) * (NHH + 3) + 1;
  int ph = k - NLL > 0 ? k - NLL : 0; while (q >= SK[ph + 1]) ph++;
  const int pl = k - ph; const int cl = CNTL[pl];
  const int q2 = q - (int)SK[ph]; const int ih = q2 / cl, il = q2 - ih * cl;
  const unsigned rh = LOWH[LOFFH[ph] + ih], rl = LOWL[LOFFL[pl] + il];
  unsigned long long s = 0;
DEPOSIT
  if (OUT) OUT[cbase + q] = s;
  if (XH) XH[cbase + q] = (XTYPE)((double)(smix(s ^ seed) >> 11) * (1.0 / 9007199254740992.0) - 0.5);
}
'''


def generate_extra(plan, T='double'):
    dep = []
    for nm, sites in (('d1', plan.D1), ('d2', plan.D2), ('rh', plan.RH), ('rl', plan.RL)):
        for t, s in enumerate(sites):
            dep.append(f'  s |= (unsigned long long)(({nm} >> {t}) & 1u) << {s};')
    return EXTRA.replace('XTYPE', T).replace('NHH', str(plan.nh)).replace('NLL', str(plan.nl)).replace('DEPOSIT', '\n'.join(dep))


# ------------------------------------------------------------------ the engine
class MultiGPU:
    """Product and Lanczos of one S_z sector on the cards `devices` (vectors in layout L1, one piece per card)."""

    def __init__(self, model_or_bonds, N, nup, devices=(0,), fp32=False, nd=6, parts=None, exchange='peer', block=256):
        import cupy as cp
        self.cp = cp
        bonds = bonds_of(model_or_bonds) if hasattr(model_or_bonds, 'bonds') else list(model_or_bonds)
        self.devices = list(devices); P = self.P = len(self.devices)
        t0 = time.perf_counter()
        self.plan = pl = Plan(N, bonds, nup, P, nd=nd, parts=parts)
        self.t_plan = time.perf_counter()-t0
        self.dim, self.fp32, self.block, self.exchange = pl.dim, fp32, block, exchange
        self.dt = np.float32 if fp32 else np.float64
        T = 'float' if fp32 else 'double'
        self.src = generate(pl, 1, T) + generate(pl, 2, T) + generate_extra(pl, T)
        if P > 1:
            for a in self.devices:
                with cp.cuda.Device(a):
                    for b in self.devices:
                        if a != b:
                            try:
                                cp.cuda.runtime.deviceEnablePeerAccess(b)
                            except cp.cuda.runtime.CUDARuntimeError:
                                pass
        self.d = []
        t0 = time.perf_counter()
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                mod = cp.RawModule(code=self.src, options=('-std=c++17',))
                tb = {nm: cp.asarray(getattr(pl, nm)) for nm in ('CHOFF1', 'CHOFF2', 'SUB', 'CNTL', 'LOWH', 'LOFFH', 'LOWL', 'LOFFL', 'IDXH', 'IDXL')}
                L1 = [dict(L, CD1=cp.asarray(L['CD1']), CD2=cp.asarray(L['CD2']), COFF=cp.asarray(L['COFF'])) for L in pl.launch1[g]]
                L2 = [dict(L, CD1=cp.asarray(L['CD1']), CD2=cp.asarray(L['CD2']), COFF=cp.asarray(L['COFF'])) for L in pl.launch2[g]]
                dv = dict(mod=mod, k1=mod.get_function('hl1'), k2=mod.get_function('hl2'), codes=mod.get_function('codes1'), tb=tb, L1=L1, L2=L2,
                          comp=cp.cuda.Stream(non_blocking=True), comm=[cp.cuda.Stream(non_blocking=True) for _ in range(P)])
                half, load = ([], []), [0, 0]
                for L in sorted(L1, key=lambda L: -L['S']*len(L['CD1'])):
                    w = 0 if load[0] <= load[1] else 1; half[w].append(L); load[w] += L['S']*len(L['CD1'])
                dv['L1half'] = half
                if P > 1:
                    dv['X2'] = cp.empty(max(pl.n_loc1[g], pl.n_loc2[g], 1), self.dt)
                    dv['Y2'] = cp.empty(max(pl.n_loc2[g], 1), self.dt)
                self.d.append(dv)
        for a in self.devices:
            cp.cuda.Device(a).synchronize()
        self.t_setup = time.perf_counter()-t0
        self.n_loc = list(pl.n_loc1)
        self.esz = np.dtype(self.dt).itemsize
        if exchange == 'nccl' and P > 1:
            from cupy.cuda import nccl
            self.nccl = nccl
            self.comms = nccl.NcclCommunicator.initAll(self.devices)
        self.add = cp.ElementwiseKernel('T r', 'T y', 'y = y + r', 'mg_add')
        self.last = {}

    # -------------------------------------------------------------- pieces
    def _launch(self, g, lay, X, Y, accumulate, which=None):
        cp = self.cp; dv = self.d[g]; tb = dv['tb']
        kern = dv['k1'] if lay == 1 else dv['k2']; tab = tb['CHOFF1'] if lay == 1 else tb['CHOFF2']
        Ls = dv['L1'] if lay == 1 else dv['L2']
        if which is not None:                       # one of two halves of the L1 classes (balanced by entries)
            Ls = dv['L1half'][which]
        for L in Ls:
            S = L['S']; grid = ((S+self.block-1)//self.block, len(L['CD1']))
            kern(grid, (self.block,), (X, Y, np.int32(S), np.int32(L['k']), L['CD1'], L['CD2'], L['COFF'], tab, tb['SUB'], tb['CNTL'],
                                       tb['LOWH'], tb['LOFFH'], tb['LOWL'], tb['LOFFL'], tb['IDXH'], tb['IDXL'], np.int32(1 if accumulate else 0)),
                 stream=dv['comp'])

    def _sync(self):
        for a in self.devices:
            self.cp.cuda.Device(a).synchronize()

    def _exchange(self, back):
        """forward: X (L1 pieces) -> X2 (L2); back: Y2 (L2) -> X2 used as the L1 receive buffer."""
        cp, pl, P, es = self.cp, self.plan, self.P, self.esz
        if self.exchange == 'nccl':
            nc = self.nccl
            dtype = nc.NCCL_FLOAT32 if self.fp32 else nc.NCCL_FLOAT64
            nc.groupStart()
            for g, a in enumerate(self.devices):
                st = self.d[g]['comm'][0]
                for h in range(P):
                    if h == g:
                        continue
                    if not back:          # send my L1 range for h, receive h's L1 range for me into my L2
                        s0, s1 = pl.SEG1[g][h], pl.SEG1[g][h+1]; r0, r1 = pl.SEG2[g][h], pl.SEG2[g][h+1]
                        src, dst = self._x[g], self.d[g]['X2']
                    else:
                        s0, s1 = pl.SEG2[g][h], pl.SEG2[g][h+1]; r0, r1 = pl.SEG1[g][h], pl.SEG1[g][h+1]
                        src, dst = self.d[g]['Y2'], self.d[g]['X2']
                    if s1 > s0:
                        self.comms[g].send(src.data.ptr+int(s0)*es, int(s1-s0), dtype, h, st.ptr)
                    if r1 > r0:
                        self.comms[g].recv(dst.data.ptr+int(r0)*es, int(r1-r0), dtype, h, st.ptr)
            nc.groupEnd()
            for g, a in enumerate(self.devices):            # the local block
                with cp.cuda.Device(a):
                    if not back:
                        s0, s1, r0 = pl.SEG1[g][g], pl.SEG1[g][g+1], pl.SEG2[g][g]; src, dst = self._x[g], self.d[g]['X2']
                    else:
                        s0, s1, r0 = pl.SEG2[g][g], pl.SEG2[g][g+1], pl.SEG1[g][g]; src, dst = self.d[g]['Y2'], self.d[g]['X2']
                    if s1 > s0:
                        cp.cuda.runtime.memcpyAsync(dst.data.ptr+int(r0)*es, src.data.ptr+int(s0)*es, int(s1-s0)*es,
                                                    cp.cuda.runtime.memcpyDeviceToDevice, self.d[g]['comm'][1 % P].ptr)
            return
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                for h, b in enumerate(self.devices):
                    if not back:   # g sends its L1 range for h into h's L2 range for g
                        s0, s1, r0 = pl.SEG1[g][h], pl.SEG1[g][h+1], pl.SEG2[h][g]; src, dst = self._x[g], self.d[h]['X2']
                    else:          # g sends its L2 range for h into h's L1 receive buffer
                        s0, s1, r0 = pl.SEG2[g][h], pl.SEG2[g][h+1], pl.SEG1[h][g]; src, dst = self.d[g]['Y2'], self.d[h]['X2']
                    n = int(s1-s0)*es
                    if n == 0:
                        continue
                    st = self.d[g]['comm'][h].ptr
                    if h == g:
                        cp.cuda.runtime.memcpyAsync(dst.data.ptr+int(r0)*es, src.data.ptr+int(s0)*es, n, cp.cuda.runtime.memcpyDeviceToDevice, st)
                    else:
                        cp.cuda.runtime.memcpyPeerAsync(dst.data.ptr+int(r0)*es, b, src.data.ptr+int(s0)*es, a, n, st)

    def matvec(self, xs, ys, accumulate=False, mode='overlap', timing=False):
        """ys[g] (+)= (H x)[pieces of L1 on card g].  mode: 'serial' (phases one after the other, timed), 'overlap'
        (forward exchange concurrent with the L1 kernel) or 'split' (half of the L1 classes during the forward exchange,
        the other half during the back exchange)."""
        cp, P = self.cp, self.P
        tm = {}
        self._sync()
        t0 = time.perf_counter()
        if P == 1:
            with cp.cuda.Device(self.devices[0]):
                self._launch(0, 1, xs[0], ys[0], accumulate)
                if timing:
                    self._sync(); tm['L1'] = time.perf_counter()-t0
                self._launch(0, 2, xs[0], ys[0], True)
            self._sync(); t1 = time.perf_counter()
            if timing:
                tm['L2'] = t1-t0-tm['L1']
            tm['total'] = t1-t0; self.last = tm
            return ys
        self._x = xs
        if mode == 'serial':
            self._exchange(False); self._sync(); t1 = time.perf_counter(); tm['fwd'] = t1-t0
            for g, a in enumerate(self.devices):
                with cp.cuda.Device(a):
                    self._launch(g, 1, xs[g], ys[g], accumulate)
            self._sync(); t2 = time.perf_counter(); tm['L1'] = t2-t1
        else:
            self._exchange(False)
            for g, a in enumerate(self.devices):
                with cp.cuda.Device(a):
                    self._launch(g, 1, xs[g], ys[g], accumulate, which=0 if mode == 'split' else None)
            self._sync(); t2 = time.perf_counter(); tm['fwd+L1a' if mode == 'split' else 'fwd+L1'] = t2-t0
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                self._launch(g, 2, self.d[g]['X2'], self.d[g]['Y2'], False)
        self._sync(); t3 = time.perf_counter(); tm['L2'] = t3-t2
        self._exchange(True)
        if mode == 'split':
            for g, a in enumerate(self.devices):
                with cp.cuda.Device(a):
                    self._launch(g, 1, xs[g], ys[g], accumulate, which=1)
        self._sync(); t4 = time.perf_counter(); tm['back+L1b' if mode == 'split' else 'back'] = t4-t3
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                with self.d[g]['comp']:
                    self.add(self.d[g]['X2'][:self.n_loc[g]], ys[g])
        self._sync(); t5 = time.perf_counter(); tm['add'] = t5-t4; tm['total'] = t5-t0
        self.last = tm
        self._x = None                              # do not keep the caller's input alive (a stale reference cost one extra piece per card)
        return ys

    # -------------------------------------------------------------- vectors
    def empty(self):
        out = []
        for g, a in enumerate(self.devices):
            with self.cp.cuda.Device(a):
                out.append(self.cp.empty(max(self.n_loc[g], 1), self.dt))
        return out

    def hashed(self, seed=0, codes=False):
        """Vector with entry f(code of the state) in [-1/2, 1/2) (independent of the layout); optionally the codes."""
        cp = self.cp; xs, cs = [], []
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                dv = self.d[g]; tb = dv['tb']
                x = cp.empty(max(self.n_loc[g], 1), self.dt); c = cp.empty(max(self.n_loc[g], 1), cp.uint64) if codes else None
                for L in dv['L1']:
                    S = L['S']; grid = ((S+self.block-1)//self.block, len(L['CD1']))
                    dv['codes'](grid, (self.block,), (c if codes else np.uint64(0), x, np.int32(S), np.int32(L['k']), L['CD1'], L['CD2'], L['COFF'],
                                                    tb['SUB'], tb['CNTL'], tb['LOWH'], tb['LOFFH'], tb['LOWL'], tb['LOFFL'], np.uint64(seed)))
                xs.append(x); cs.append(c)
        self._sync()
        return (xs, cs) if codes else xs

    def dot(self, A, B):
        cp = self.cp; tot = 0.0
        if not hasattr(self, '_rdot'):
            self._rdot = cp.ReductionKernel('T x, T y', 'float64 z', '(double)x * (double)y', 'a + b', 'z = a', '0', 'mg_ddot')
            self._axpy = cp.ElementwiseKernel('T x, float64 a', 'T y', 'y = (T)((double)y + a * (double)x)', 'mg_axpy')
            self._scal = cp.ElementwiseKernel('float64 a', 'T y', 'y = (T)(a * (double)y)', 'mg_scal')
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                n = self.n_loc[g]; m = n//_DOT_ROWS*_DOT_ROWS    # two stages: a reduction to one scalar runs in ONE block
                if m:                                              # (1.6 s against 11 ms for 1.9e9 doubles on an H100)
                    tot += float(self._rdot(A[g][:m].reshape(_DOT_ROWS, -1), B[g][:m].reshape(_DOT_ROWS, -1), axis=1).sum())
                if n > m:
                    tot += float(self._rdot(A[g][m:n], B[g][m:n]))
        return tot

    def time_matvec(self, reps=3, mode='overlap'):
        xs = self.hashed(1); ys = self.empty()
        self.matvec(xs, ys, mode=mode)
        best, bt = np.inf, None
        for _ in range(reps):
            self.matvec(xs, ys, mode=mode, timing=True)
            if self.last['total'] < best:
                best, bt = self.last['total'], dict(self.last)
        del xs, ys
        return best, bt

    def ground_energy(self, tol=1e-12, maxit=600, seed=7, stable=3, mode='overlap'):
        """Two-vector Lanczos (as edc.ed.sub.SubEngine.ground_energy_multi); vectors in layout L1, one piece per card."""
        from scipy.linalg import eigvalsh_tridiagonal
        cp = self.cp; t0 = time.perf_counter()
        v = self.hashed(seed); u = self.empty()
        self.dot(v, v)
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                u[g].fill(0)
        nrm = math.sqrt(self.dot(v, v))
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                self._scal(1.0/nrm, v[g])
        A, B = [], []; e_old = None; hits = 0; tmv = 0.0
        for it in range(1, maxit+1):
            t1 = time.perf_counter(); self.matvec(v, u, accumulate=True, mode=mode); tmv += time.perf_counter()-t1
            al = self.dot(v, u)
            for g, a in enumerate(self.devices):
                with cp.cuda.Device(a):
                    self._axpy(v[g], -al, u[g])
            be = math.sqrt(self.dot(u, u)); A.append(al); B.append(be)
            e = eigvalsh_tridiagonal(np.array(A), np.array(B[:-1]), select='i', select_range=(0, 0))[0] if it > 1 else al
            ok = e_old is not None and abs(e-e_old) < tol*max(1.0, abs(e))
            hits = hits+1 if ok else 0
            if hits >= stable or be < 1e-12:
                return e, it, time.perf_counter()-t0, tmv
            e_old = e
            for g, a in enumerate(self.devices):
                with cp.cuda.Device(a):
                    self._scal(1.0/be, u[g]); self._scal(-be, v[g])
            v, u = u, v
        return e_old, it, time.perf_counter()-t0, tmv
