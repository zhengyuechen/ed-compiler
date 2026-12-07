#!/usr/bin/env python3
"""The matrix-product problems of the far ("through") term of the layer DMRG on the device (gpu_far.py), numpy only, so that
they can be checked on a machine without a GPU.

For a plan p of layer r (edc.dmrg.layer.Plan) with far terms, as in through_half of edc.dmrg.layer.py:
  (A) for every right label jt, far term t with source right label js = srcRp[jt, NNR+t], and layer state s with both row
      slabs present and srcLq[it, NNL+t] = is (it = ul[jt, s], is = ul[js, s]):
          Sb_jt[rows of s, block t]  =  QLfar_t[it] (D_it x D_is)  .  U_js[rows of s] (D_is x D_js)
  (B) for every right label jt:   oT_jt (R_jt x D_jt)  =  Sb_jt (R_jt x WTH_jt)  .  PRfar_jt (WTH_jt x D_jt)
A problem is (ptrA, ldA, ptrB, ldB, ptrC, ldC, m, n, k): row-major C (m x n) = A (m x k) B (k x n), pointers in bytes from
the given base addresses (FP64).  problems() is vectorised; problems_loop() is the literal transcription of the C loops,
kept as the reference for check()."""
import numpy as np


def layout(p):
    NTRp, NNR = p.c.NTRp, p.c.NNR
    wn = p.wstRp.reshape(p.nR, NTRp)[:, NNR].astype(np.int64) if (NTRp and p.c.NTH) else p.WRp.astype(np.int64)   # no far term: every column is near
    WTH = np.where(p.WRp > wn, p.WRp - wn, 0).astype(np.int64)
    Sboff = np.concatenate([[0], np.cumsum(p.R.astype(np.int64)*WTH)])
    return dict(wn=wn, WTH=WTH, Sboff=Sboff)


def problems(p, lay, qb, ub, sbb, pb, tb, d=8):
    S, nth, NTRp, NTLq, NNR, NNL = p.c.S, p.c.NTH, p.c.NTRp, p.c.NTLq, p.c.NNR, p.c.NNL; i64 = lambda x: np.asarray(x, dtype=np.int64)
    wn, WTH, Sboff = lay['wn'], lay['WTH'], lay['Sboff']
    DL, DR, R, Qoff, Uoff, Poff, WLq = (i64(x) for x in (p.DL, p.DR, p.R, p.Qoff, p.Uoff, p.Poff, p.WLq))
    srcRp, wstRp = i64(p.srcRp).reshape(p.nR, NTRp), i64(p.wstRp).reshape(p.nR, NTRp); srcLq, wstLq = i64(p.srcLq).reshape(p.nL, NTLq), i64(p.wstLq).reshape(p.nL, NTLq)
    rst, ul = i64(p.rst).reshape(p.nR, S), i64(p.ul).reshape(p.nR, S)
    JT, T = np.meshgrid(np.arange(p.nR), np.arange(nth), indexing='ij'); JT, T = JT.ravel(), T.ravel()
    JS = srcRp[JT, NNR + T]
    ok = (DR[JT] > 0) & (R[JT] > 0) & (WTH[JT] > 0) & (JS >= 0); JT, T, JS = JT[ok], T[ok], JS[ok]
    ok = DR[JS] > 0; JT, T, JS = JT[ok], T[ok], JS[ok]
    RT, RS, IT, IS = rst[JT], rst[JS], ul[JT], ul[JS]
    mask = (RT >= 0) & (RS >= 0)
    mask &= srcLq[np.where(mask, IT, 0), NNL + T[:, None]] == IS
    pi, s = np.nonzero(mask); jt, tt, js = JT[pi], T[pi], JS[pi]; rt, rs, it, is_ = RT[pi, s], RS[pi, s], IT[pi, s], IS[pi, s]
    W = WTH[jt]; w0 = wstRp[jt, NNR + tt] - wn[jt]
    A = np.stack([qb + d*(Qoff[it] + wstLq[it, NNL + tt]), WLq[it], ub + d*(Uoff[js] + rs*DR[js]), DR[js],
                  sbb + d*(Sboff[jt] + rt*W + w0), W, DL[it], DR[js], DL[is_]], axis=1) if len(pi) else np.zeros((0, 9), np.int64)
    jb = np.nonzero((DR > 0) & (R > 0) & (WTH > 0))[0]
    B = np.stack([sbb + d*Sboff[jb], WTH[jb], pb + d*(Poff[jb] + wn[jb]*DR[jb]), DR[jb], tb + d*Uoff[jb], DR[jb], R[jb], DR[jb], WTH[jb]], axis=1) if len(jb) else np.zeros((0, 9), np.int64)
    return A, B


def layout_left(p):
    """For thl_build (growth of the right environment): per left label the number of near rows wnq of the right stack of
    the left bond and the far rows WTHq; offsets of the buffers Sbq_i (WTHq_i x C_i)."""
    NTLq, NNL = p.c.NTLq, p.c.NNL
    wnq = p.wstLq.reshape(p.nL, NTLq)[:, NNL].astype(np.int64) if (NTLq and p.c.NTH) else p.WLq.astype(np.int64)
    WTHq = np.where(p.WLq > wnq, p.WLq - wnq, 0).astype(np.int64)
    return dict(wnq=wnq, WTHq=WTHq, Sbqoff=np.concatenate([[0], np.cumsum(WTHq*p.C.astype(np.int64))]))


def thl_problems(p, layq, mb, prb, sbb, d=8):
    """thl_build of edc.dmrg.layer.py as problems with a coefficient: for target left label it, far term t with source left label
    is = srcLq[it, NNL+t], layer state s with both column slabs present and srcRp[jt, NNR+t] = js (jt = mr[it, s],
    js = mr[is, s]):   Sbq_it[block t rows, column slab s] = cf_t * M_is[:, slab s] (D_is x D_js) . PRfar_t[jt] (D_js x D_jt).
    Returns (problems (n x 9, int64), alpha (n, float))."""
    S, nth, NTRp, NTLq, NNR, NNL = p.c.S, p.c.NTH, p.c.NTRp, p.c.NTLq, p.c.NNR, p.c.NNL; i64 = lambda x: np.asarray(x, dtype=np.int64)
    if not nth:
        return np.zeros((0, 9), np.int64), np.zeros(0)
    wnq, WTHq, Sbqoff = layq['wnq'], layq['WTHq'], layq['Sbqoff']
    DL, DR, C, Moff, Poff = (i64(x) for x in (p.DL, p.DR, p.C, p.Moff, p.Poff)); cf = np.asarray(p.cfth, dtype=np.float64)
    srcRp, wstRp = i64(p.srcRp).reshape(p.nR, NTRp), i64(p.wstRp).reshape(p.nR, NTRp); srcLq, wstLq = i64(p.srcLq).reshape(p.nL, NTLq), i64(p.wstLq).reshape(p.nL, NTLq)
    cst, mr = i64(p.cst).reshape(p.nL, S), i64(p.mr).reshape(p.nL, S)
    IT, T = np.meshgrid(np.arange(p.nL), np.arange(nth), indexing='ij'); IT, T = IT.ravel(), T.ravel()
    IS = srcLq[IT, NNL + T]
    ok = (DL[IT] > 0) & (C[IT] > 0) & (WTHq[IT] > 0) & (IS >= 0); IT, T, IS = IT[ok], T[ok], IS[ok]
    ok = DL[IS] > 0; IT, T, IS = IT[ok], T[ok], IS[ok]
    CT, CS, JT, JS = cst[IT], cst[IS], mr[IT], mr[IS]
    mask = (CT >= 0) & (CS >= 0)
    mask &= srcRp[np.where(mask, JT, 0), NNR + T[:, None]] == JS
    pi, s = np.nonzero(mask); it, tt, is_ = IT[pi], T[pi], IS[pi]; ct, cs, jt, js = CT[pi, s], CS[pi, s], JT[pi, s], JS[pi, s]
    Ct = C[it]; w0 = wstLq[it, NNL + tt] - wnq[it]
    A = np.stack([mb + d*(Moff[is_] + cs), C[is_], prb + d*(Poff[jt] + wstRp[jt, NNR + tt]*DR[jt]), DR[jt],
                  sbb + d*(Sbqoff[it] + w0*Ct + ct), Ct, DL[is_], DR[jt], DR[js]], axis=1) if len(pi) else np.zeros((0, 9), np.int64)
    return A, cf[tt]


def problems_loop(p, lay, qb, ub, sbb, pb, tb, d=8):
    S, nth, NTRp, NTLq, NNR, NNL = p.c.S, p.c.NTH, p.c.NTRp, p.c.NTLq, p.c.NNR, p.c.NNL
    wn, WTH, Sboff = lay['wn'], lay['WTH'], lay['Sboff']; A, B = [], []
    f = lambda x: np.asarray(x).reshape(-1)                            # the C code indexes flat arrays
    srcRp, wstRp, srcLq, wstLq, rst, ul = (f(x) for x in (p.srcRp, p.wstRp, p.srcLq, p.wstLq, p.rst, p.ul))
    for jt in range(p.nR):
        Dj, Rj, W = int(p.DR[jt]), int(p.R[jt]), int(WTH[jt])
        if not (Dj and Rj and W):
            continue
        for t in range(nth):
            js = int(srcRp[jt*NTRp + NNR + t])
            if js < 0 or not p.DR[js]:
                continue
            Djs = int(p.DR[js]); w0 = int(wstRp[jt*NTRp + NNR + t]) - int(wn[jt])
            for s in range(S):
                rt, rs = int(rst[jt*S + s]), int(rst[js*S + s])
                if rt < 0 or rs < 0:
                    continue
                it, is_ = int(ul[jt*S + s]), int(ul[js*S + s])
                if int(srcLq[it*NTLq + NNL + t]) != is_:
                    continue
                A.append((qb + d*(int(p.Qoff[it]) + int(wstLq[it*NTLq + NNL + t])), int(p.WLq[it]), ub + d*(int(p.Uoff[js]) + rs*Djs), Djs,
                          sbb + d*(int(Sboff[jt]) + rt*W + w0), W, int(p.DL[it]), Djs, int(p.DL[is_])))
        B.append((sbb + d*int(Sboff[jt]), W, pb + d*(int(p.Poff[jt]) + int(wn[jt])*Dj), Dj, tb + d*int(p.Uoff[jt]), Dj, Rj, Dj, W))
    return np.array(A, dtype=np.int64).reshape(-1, 9), np.array(B, dtype=np.int64).reshape(-1, 9)


def through_host(p, lay, Q, U, P):
    """The far term computed from the problem lists with numpy (host), in the U layout: a check of the lists against
    the C library's heff without a GPU."""
    A, B = problems(p, lay, 0, 0, 0, 0, 0, d=1); Sb = np.zeros(max(1, int(lay['Sboff'][-1]))); oT = np.zeros(p.size)
    for pa, la, pb_, lb, pc, lc, m, n, k in A:
        if m and n and k:
            Sb_v = np.lib.stride_tricks.as_strided(Sb[pc:], (m, n), (8*lc, 8)); Sb_v[...] = np.lib.stride_tricks.as_strided(Q[pa:], (m, k), (8*la, 8)) @ np.lib.stride_tricks.as_strided(U[pb_:], (k, n), (8*lb, 8))
    for pa, la, pb_, lb, pc, lc, m, n, k in B:
        if m and n and k:
            oT[pc:pc + m*n] = (Sb[pa:pa + m*k].reshape(m, k) @ P[pb_:pb_ + k*n].reshape(k, n)).ravel()
    return oT


def check(engine_dir):
    """48-site torus, S_z = 1, K = 1, D <= 200 on the host engine: (1) vectorised lists = loop lists, row by row, for
    every layer; (2) the far term from the lists (numpy) + the near part of the C library = the C library's heff."""
    import sys, os
    sys.path.insert(0, engine_dir); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import edc.dmrg.layer as ed, edc.dmrg.gpu_stub as stub
    from torus_layers import kagome_torus
    model = ed.Model(kagome_torus(4, 4, ed=ed)); E, eng, rows = stub.run(model, 200, 25, 1, cls=ed.DMRG, sweeps=2, log=None); rng = np.random.default_rng(3); worst = 0.0
    for r in range(eng.n):
        p = eng.plan[r]
        if p.c.NTH:
            lay = layout(p); a1, b1 = problems(p, lay, 1000, 2000, 3000, 4000, 5000); a2, b2 = problems_loop(p, lay, 1000, 2000, 3000, 4000, 5000)
            same = np.array_equal(a1[np.lexsort(a1.T[::-1])], a2[np.lexsort(a2.T[::-1])]) and np.array_equal(b1, b2)
            v = rng.standard_normal(p.size); full = np.zeros(p.size); U = np.empty(p.size); oU = np.empty(p.size)
            LH, GL, RH, GR, QL, PR = (ed._p(x) for x in (eng.LH[r], eng.GL[r], eng.RH[r+1], eng.GR[r+1], eng.Q[r], eng.P[r+1]))
            eng.lib.heff(p.ref, LH, GL, RH, GR, QL, PR, ed._p(v), ed._p(full), ed._p(U), ed._p(oU))
            nth = p.c.NTH; p.c.NTH = 0; near = np.zeros(p.size); eng.lib.heff(p.ref, LH, GL, RH, GR, QL, PR, ed._p(v), ed._p(near), ed._p(U), ed._p(oU)); p.c.NTH = nth
            Uv = np.empty(p.size); eng.lib.m2u(p.ref, ed._p(v), ed._p(Uv)); oT = through_host(p, lay, eng.Q[r], Uv, eng.P[r+1]); far = np.zeros(p.size)
            eng.lib.u2m(p.ref, ed._p(oT), ed._p(far), 1)
            diff = float(np.abs(near + far - full).max()/np.abs(full).max()); worst = max(worst, diff)
            print(f'layer {r}: {len(a1)} problems (A), {len(b1)} (B); vectorised = loop: {same}; near + far from the lists against heff: {diff:.1e}', flush=True)
            assert same and diff < 1e-12
        if r < eng.n - 1:
            eng.move_right(r, 200, 0.0)
    # growth of the environments: far columns of GL (grow_left) and far rows of GR (grow_right) from the lists, against the C library
    st = lambda buf, off, shape, ld: np.lib.stride_tricks.as_strided(buf[off:], shape, (8*ld, 8))
    for r in range(eng.n - 1, 0, -1):
        eng.move_left(r, 200, 0.0)
    for r in range(eng.n - 1):
        p = eng.plan[r]; lib = eng.lib
        if p.c.NTH:
            M = eng.M[r]; U = np.empty(p.size); phi = np.zeros(p.size); pU = np.empty(p.size)
            lib.left_half(p.ref, ed._p(eng.LH[r]), ed._p(eng.GL[r]), ed._p(M), ed._p(phi)); lib.m2u(p.ref, ed._p(M), ed._p(U)); lib.m2u(p.ref, ed._p(phi), ed._p(pU)); lib.hr_u(p.ref, ed._p(U), ed._p(pU))
            GL = np.zeros(max(1, int(p.GLoffR[-1]))); LH = np.zeros(max(1, int(p.RHoff[-1]))); Qn = np.zeros(max(1, int(p.QoffR[-1])))
            lib.grow_left(p.ref, ed._p(U), ed._p(pU), ed._p(eng.Q[r]), ed._p(GL), ed._p(p.GLoffR), ed._p(LH), ed._p(p.RHoff), ed._p(Qn), ed._p(p.QoffR))
            lay = layout(p); A, _ = problems(p, lay, 0, 0, 0, 0, 0, d=1); Sb = np.zeros(max(1, int(lay['Sboff'][-1]))); Q = eng.Q[r]; worst_l = 0.0
            for pa, la, pb_, lb, pc, lc, m, n, k in A:
                st(Sb, pc, (m, n), lc)[...] = st(Q, pa, (m, k), la) @ st(U, pb_, (k, n), lb)
            for j in range(p.nR):
                Dj, Rj, Wp = int(p.DR[j]), int(p.R[j]), int(p.WRp[j])
                if Dj and Rj and Wp > lay['wn'][j]:
                    Wt = int(lay['WTH'][j]); mine = U[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(Rj, Dj).T @ Sb[int(lay['Sboff'][j]):int(lay['Sboff'][j+1])].reshape(Rj, Wt)
                    ref = GL[int(p.GLoffR[j]):int(p.GLoffR[j+1])].reshape(Dj, Wp)[:, int(lay['wn'][j]):]
                    worst_l = max(worst_l, float(np.abs(mine - ref).max()/max(1e-300, np.abs(GL).max()))); size_l = locals().get('size_l', 0.0) + float((ref**2).sum())
            print(f'layer {r}: far columns of GL from the lists against grow_left: {worst_l:.1e} (squared norm of those columns {locals().get("size_l", 0.0):.3e})', flush=True); size_l = 0.0; assert worst_l < 1e-12
        eng.move_right(r, 200, 0.0)
    for r in range(eng.n - 1, 0, -1):
        p = eng.plan[r]; lib = eng.lib
        if p.c.NTH:
            M = eng.M[r]; U = np.empty(p.size); oU = np.empty(p.size); phi = np.empty(p.size)
            lib.m2u(p.ref, ed._p(M), ed._p(U)); lib.right_half(p.ref, ed._p(eng.RH[r+1]), ed._p(eng.GR[r+1]), ed._p(U), ed._p(oU)); lib.hr_u(p.ref, ed._p(U), ed._p(oU)); lib.u2m(p.ref, ed._p(oU), ed._p(phi), 0)
            GR = np.zeros(max(1, int(p.GRoffL[-1]))); RH = np.zeros(max(1, int(p.LHoff[-1]))); Pn = np.zeros(max(1, int(p.PoffL[-1])))
            lib.grow_right(p.ref, ed._p(M), ed._p(phi), ed._p(eng.P[r+1]), ed._p(GR), ed._p(p.GRoffL), ed._p(RH), ed._p(p.LHoff), ed._p(Pn), ed._p(p.PoffL))
            layq = layout_left(p); A, al = thl_problems(p, layq, 0, 0, 0, d=1); Sbq = np.zeros(max(1, int(layq['Sbqoff'][-1]))); PR = eng.P[r+1]; worst_r = 0.0
            for (pa, la, pb_, lb, pc, lc, m, n, k), a_ in zip(A, al):
                st(Sbq, pc, (m, n), lc)[...] = a_*(st(M, pa, (m, k), la) @ st(PR, pb_, (k, n), lb))
            for i in range(p.nL):
                Di, Ci, Wq = int(p.DL[i]), int(p.C[i]), int(p.WLq[i])
                if Di and Ci and Wq > layq['wnq'][i]:
                    Wt = int(layq['WTHq'][i]); mine = Sbq[int(layq['Sbqoff'][i]):int(layq['Sbqoff'][i+1])].reshape(Wt, Ci) @ M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, Ci).T
                    ref = GR[int(p.GRoffL[i]):int(p.GRoffL[i+1])].reshape(Wq, Di)[int(layq['wnq'][i]):]
                    worst_r = max(worst_r, float(np.abs(mine - ref).max()/max(1e-300, np.abs(GR).max()))); size_r = locals().get('size_r', 0.0) + float((ref**2).sum())
            print(f'layer {r}: far rows of GR from the lists against grow_right: {worst_r:.1e} (squared norm of those rows {locals().get("size_r", 0.0):.3e})', flush=True); size_r = 0.0; assert worst_r < 1e-12
        eng.move_left(r, 200, 0.0)
    print('ok, largest relative difference', worst)


if __name__ == '__main__':
    import sys, os
    check(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
