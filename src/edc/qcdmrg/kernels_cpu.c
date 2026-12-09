/* CPU reference kernels of the fermion QC-DMRG (edc.qcdmrg): block-sparse environments, the two-site effective
   Hamiltonian, White's density-matrix correction, and batched LAPACK SVDs and symmetric eigensolvers.  Every matrix block is row-major and contiguous; Python passes the offset and
   index tables.  The OpenMP threads each run single-threaded BLAS/LAPACK on their own blocks. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef void (*dgemm_t)(const char*, const char*, const int*, const int*, const int*, const double*, const double*,
                        const int*, const double*, const int*, const double*, double*, const int*);
typedef void (*dgesdd_t)(const char*, const int*, const int*, double*, const int*, double*, double*, const int*, double*,
                         const int*, double*, const int*, int*, int*);
typedef void (*dgesvd_t)(const char*, const char*, const int*, const int*, double*, const int*, double*, double*,
                         const int*, double*, const int*, double*, const int*, int*);
typedef void (*dsyevd_t)(const char*, const char*, const int*, double*, const int*, double*, double*, const int*, int*,
                         const int*, int*);
static dgemm_t dgemm_f;
static dgesdd_t dgesdd_f;
static dgesvd_t dgesvd_f;
static dsyevd_t dsyevd_f;
static long long BAD;                       /* structural mismatches seen by the kernels (should stay zero) */

void set_lapack(void *g, void *sdd, void *svd, void *evd) {
  dgemm_f = (dgemm_t)g; dgesdd_f = (dgesdd_t)sdd; dgesvd_f = (dgesvd_t)svd; dsyevd_f = (dsyevd_t)evd;
}
void set_threads(int n) { omp_set_num_threads(n); }
long long bad_count(int reset) { long long b = BAD; if (reset) BAD = 0; return b; }

#define NSLOT 4
#define NTHR 1024
static double *POOL[NTHR][NSLOT];
static size_t CAP[NTHR][NSLOT];
static double *ws(int slot, size_t need) {
  int t = omp_get_thread_num();
  if (need < 1) need = 1;
  if (t >= NTHR) return NULL;
  if (need > CAP[t][slot]) {
    double *p = (double*)realloc(POOL[t][slot], sizeof(double)*need);
    if (!p) return NULL;
    POOL[t][slot] = p; CAP[t][slot] = need;
  }
  return POOL[t][slot];
}

/* row-major C[m x n] = alpha op(A) op(B) + beta C (op(A) is m x k) */
static void mm(char ta, char tb, int64_t m, int64_t n, int64_t k, double alpha, const double *A, int64_t lda,
               const double *B, int64_t ldb, double beta, double *C, int64_t ldc) {
  if (m <= 0 || n <= 0) return;
  int M = (int)m, N = (int)n, Kk = (int)k, la = (int)(lda > 0 ? lda : 1), lb = (int)(ldb > 0 ? ldb : 1), lc = (int)ldc;
  if (Kk <= 0) {
    for (int64_t i = 0; i < m; i++) for (int64_t j = 0; j < n; j++) C[i*ldc+j] = (beta == 0.0) ? 0.0 : beta*C[i*ldc+j];
    return;
  }
  dgemm_f(&tb, &ta, &N, &M, &Kk, &alpha, B, &lb, A, &la, &beta, C, &lc);
}

/* L'[b](r', r) = sum_{e -> b} w_e A(l', so)^T L[a](l', l) A(l, si), with l the left label of (r, si), l' the bra of
   (a, l), r' the bra of (b, r).  Environments: block (channel, ket label) at off[ch*n + ket], bra label bra[ch*n + ket]. */
void grow_left(int nl, int nr, int nb, const int64_t *Aoff, const int *Aright, const int *Aleft,
               const int64_t *dl, const int64_t *dr, const int64_t *Loff, const int *Lbra, const double *L,
               const int64_t *eptr, const int *ea, const int *eso, const int *esi, const double *ew,
               const int64_t *Noff, const int *Nbra, double *N, const double *A) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int64_t x = 0; x < (int64_t)nb*nr; x++) {
    if (Noff[x] < 0) continue;
    int b = (int)(x / nr), r = (int)(x % nr), rp = Nbra[x];
    double *out = N + Noff[x];
    memset(out, 0, sizeof(double)*dr[rp]*dr[r]);
    for (int64_t e = eptr[b]; e < eptr[b+1]; e++) {
      int a = ea[e], so = eso[e], si = esi[e];
      int l = Aleft[r*4+si];
      if (l < 0) continue;
      int64_t lo = Loff[(int64_t)a*nl+l];
      if (lo < 0) continue;
      int lp = Lbra[(int64_t)a*nl+l];
      int64_t ai = Aoff[l*4+si], ao = Aoff[lp*4+so];
      if (ai < 0 || ao < 0) continue;
      if (Aright[lp*4+so] != rp) {
        #pragma omp atomic
        BAD++;
        continue;
      }
      double *T = ws(0, (size_t)(dl[lp]*dr[r]));
      mm('N', 'N', dl[lp], dr[r], dl[l], 1.0, L+lo, dl[l], A+ai, dr[r], 0.0, T, dr[r]);
      mm('T', 'N', dr[rp], dr[r], dl[lp], ew[e], A+ao, dr[rp], T, dr[r], 1.0, out, dr[r]);
    }
  }
}

/* N[a](l', l) = sum_{a -> e} w_e B(l', so) R[b](r', r) B(l, si)^T, r the right label of (l, si), r' the bra of (b, r) */
void grow_right(int nl, int nr, int na, const int64_t *Boff, const int *Bright,
                const int64_t *dl, const int64_t *dr, const int64_t *Roff, const int *Rbra, const double *R,
                const int64_t *eptr, const int *eb, const int *eso, const int *esi, const double *ew,
                const int64_t *Noff, const int *Nbra, double *N, const double *B) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int64_t x = 0; x < (int64_t)na*nl; x++) {
    if (Noff[x] < 0) continue;
    int a = (int)(x / nl), l = (int)(x % nl), lp = Nbra[x];
    double *out = N + Noff[x];
    memset(out, 0, sizeof(double)*dl[lp]*dl[l]);
    for (int64_t e = eptr[a]; e < eptr[a+1]; e++) {
      int b = eb[e], so = eso[e], si = esi[e];
      int64_t bi = Boff[l*4+si];
      if (bi < 0) continue;
      int r = Bright[l*4+si];
      int64_t ro = Roff[(int64_t)b*nr+r];
      if (ro < 0) continue;
      int rp = Rbra[(int64_t)b*nr+r];
      int64_t bo = Boff[lp*4+so];
      if (bo < 0) continue;
      if (Bright[lp*4+so] != rp) {
        #pragma omp atomic
        BAD++;
        continue;
      }
      double *T = ws(0, (size_t)(dr[rp]*dl[l]));
      mm('N', 'T', dr[rp], dl[l], dr[r], 1.0, R+ro, dr[r], B+bi, dr[r], 0.0, T, dl[l]);
      mm('N', 'N', dl[lp], dl[l], dr[rp], ew[e], B+bo, dr[rp], T, dl[l], 1.0, out, dl[l]);
    }
  }
}

/* Stage 1 of the two-site matvec: X[a, t] = L[a](l', l) theta_t for every theta block t = (l, s1, s2) (t = 16 l + 4 s1 +
   s2) and channel a of the left cut. */
void heff_x(int nl, int nt, const int64_t *toff, const int64_t *tcols, const int64_t *dl,
            const int64_t *Loff, const int *Lbra, const double *L, const int64_t *Xoff, int64_t nx, double *X,
            const double *th) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (int64_t x = 0; x < nx; x++) {
    if (Xoff[x] < 0) continue;
    int a = (int)(x / nt), t = (int)(x % nt), l = t / 16;
    int64_t lo = Loff[(int64_t)a*nl+l];
    int lp = Lbra[(int64_t)a*nl+l];
    mm('N', 'N', dl[lp], tcols[t], dl[l], 1.0, L+lo, dl[l], th+toff[t], tcols[t], 0.0, X+Xoff[x], tcols[t]);
  }
}

/* Stages 2 and 3: y_t' = sum_b (sum_{(a, s1 s2) -> (b, s1' s2')} c X[a, (l' - d_a, s1, s2)]) R[b](r', r)^T for every output
   block t' = (l', s1', s2') with right label r'.  The combined two-site terms come grouped by the output pair (pptr, 16
   pairs), then by b (gb, gptr), with the input channel a, input pair s = 4 s1 + s2 and coefficient c. */
void heff_y(int nl, int nr, int nt, const int64_t *toff, const int *tr, const int64_t *dl, const int64_t *dr,
            const int *invL, const int *invR, const int64_t *Roff, const double *R, const int64_t *Xoff, const double *X,
            const int64_t *pptr, const int *gb, const int64_t *gptr, const int *ga, const int *gs, const double *gc,
            double *y) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int tp = 0; tp < nt; tp++) {
    if (toff[tp] < 0) continue;
    int lp = tp / 16, pair = tp % 16, rp = tr[tp];
    double *out = y + toff[tp];
    memset(out, 0, sizeof(double)*dl[lp]*dr[rp]);
    for (int64_t g = pptr[pair]; g < pptr[pair+1]; g++) {
      int b = gb[g], r = invR[(int64_t)b*nr+rp];
      if (r < 0) continue;
      int64_t ro = Roff[(int64_t)b*nr+r];
      if (ro < 0) continue;
      int64_t sz = dl[lp]*dr[r];
      double *Y = ws(1, (size_t)sz);
      int any = 0;
      for (int64_t j = gptr[g]; j < gptr[g+1]; j++) {
        int a = ga[j], l = invL[(int64_t)a*nl+lp];
        if (l < 0) continue;
        int t = l*16 + gs[j];
        int64_t xo = Xoff[(int64_t)a*nt+t];
        if (xo < 0) continue;
        if (tr[t] != r) {
          #pragma omp atomic
          BAD++;
          continue;
        }
        const double *xs = X + xo; double c = gc[j];
        if (!any) { for (int64_t i = 0; i < sz; i++) Y[i] = c*xs[i]; any = 1; }
        else { for (int64_t i = 0; i < sz; i++) Y[i] += c*xs[i]; }
      }
      if (any) mm('N', 'T', dl[lp], dr[rp], dr[r], 1.0, Y, dr[r], R+ro, dr[r], 1.0, out, dr[rp]);
    }
  }
}

/* Diagonal of the two-site effective Hamiltonian (the Davidson preconditioner): only terms with s = s', d_a = d_b = 0. */
void heff_diag(int nl, int nr, int nt, const int64_t *toff, const int *tr, const int64_t *dl, const int64_t *dr,
               const int *invL, const int64_t *Loff, const double *L, const int *invR, const int64_t *Roff,
               const double *R, const int64_t *pptr, const int *gb, const int64_t *gptr, const int *ga, const int *gs,
               const double *gc, double *y) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int tp = 0; tp < nt; tp++) {
    if (toff[tp] < 0) continue;
    int lp = tp / 16, pair = tp % 16, rp = tr[tp];
    int64_t m = dl[lp], n = dr[rp];
    double *out = y + toff[tp];
    memset(out, 0, sizeof(double)*m*n);
    for (int64_t g = pptr[pair]; g < pptr[pair+1]; g++) {
      int b = gb[g];
      if (invR[(int64_t)b*nr+rp] != rp) continue;
      int64_t ro = Roff[(int64_t)b*nr+rp];
      if (ro < 0) continue;
      for (int64_t j = gptr[g]; j < gptr[g+1]; j++) {
        if (gs[j] != pair) continue;
        int a = ga[j];
        if (invL[(int64_t)a*nl+lp] != lp) continue;
        int64_t lo = Loff[(int64_t)a*nl+lp];
        if (lo < 0) continue;
        double c = gc[j];
        for (int64_t i = 0; i < m; i++) {
          double li = c*L[lo + i*m + i];
          for (int64_t k = 0; k < n; k++) out[i*n+k] += li*R[ro + k*n + k];
        }
      }
    }
  }
}

/* theta_(l, s1, s2) = A1(l, s1) A2(m, s2), m the right label of (l, s1) */
void form_theta(int nt, const int64_t *toff, const int *tr, const int64_t *dl, const int64_t *dm, const int64_t *dr,
                const int64_t *A1off, const int *A1right, const int64_t *A2off, const int *A2right,
                const double *A1, const double *A2, double *th) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (int t = 0; t < nt; t++) {
    if (toff[t] < 0) continue;
    int l = t / 16, s1 = (t / 4) % 4, s2 = t % 4, r = tr[t];
    double *out = th + toff[t];
    memset(out, 0, sizeof(double)*dl[l]*dr[r]);
    int64_t o1 = A1off[l*4+s1];
    if (o1 < 0) continue;
    int m = A1right[l*4+s1];
    int64_t o2 = A2off[m*4+s2];
    if (o2 < 0) continue;
    if (A2right[m*4+s2] != r) {
      #pragma omp atomic
      BAD++;
      continue;
    }
    mm('N', 'N', dl[l], dr[r], dm[m], 1.0, A1+o1, dm[m], A2+o2, dr[r], 0.0, out, dr[r]);
  }
}

/* n submatrices rows[i] x cols[i]: dst[do + r dld + c] = src[so + r sld + c] (times scale[rs + r] if rs >= 0, times
   scale[cs + c] if cs >= 0).  The destinations must not overlap. */
void copy_sub(int64_t n, const int64_t *so, const int64_t *sld, const int64_t *dof, const int64_t *dld,
              const int64_t *rows, const int64_t *cols, const int64_t *rs, const int64_t *cs, const double *scale,
              const double *src, double *dst) {
  #pragma omp parallel for schedule(dynamic, 16)
  for (int64_t i = 0; i < n; i++) {
    for (int64_t r = 0; r < rows[i]; r++) {
      const double *a = src + so[i] + r*sld[i];
      double *b = dst + dof[i] + r*dld[i];
      double f = rs[i] >= 0 ? scale[rs[i]+r] : 1.0;
      if (cs[i] >= 0) { const double *g = scale + cs[i]; for (int64_t c = 0; c < cols[i]; c++) b[c] = f*a[c]*g[c]; }
      else if (f != 1.0) { for (int64_t c = 0; c < cols[i]; c++) b[c] = f*a[c]; }
      else memcpy(b, a, sizeof(double)*cols[i]);
    }
  }
}

/* Y_i = X_i M_i for n blocks (X_i rows[i] x k[i] at xoff, M_i k[i] x ncol[i] at moff, Y_i at yoff) */
void rmul_blocks(int64_t n, const int64_t *xoff, const int64_t *rows, const int64_t *k, const int64_t *moff,
                 const int64_t *ncol, const int64_t *yoff, const double *X, const double *M, double *Y) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (int64_t i = 0; i < n; i++)
    mm('N', 'N', rows[i], ncol[i], k[i], 1.0, X+xoff[i], k[i], M+moff[i], ncol[i], 0.0, Y+yoff[i], ncol[i]);
}

/* SVD of n row-major matrices A_i (m[i] x c[i] at aoff, destroyed): A_i = U_i diag(S_i) VT_i with k_i = min(m_i, c_i),
   U_i m x k at uoff, S_i at soff, VT_i k x c at voff.  dgesdd, then dgesvd if it fails.  Returns the failures. */
int batch_svd(int n, const int64_t *m, const int64_t *c, const int64_t *aoff, double *A, const int64_t *uoff, double *U,
              const int64_t *soff, double *S, const int64_t *voff, double *VT) {
  int fails = 0;
  #pragma omp parallel for schedule(dynamic, 1) reduction(+:fails)
  for (int i = 0; i < n; i++) {
    /* the row-major m x c matrix is the column-major c x m matrix A^T = V S U^T: LAPACK's U is our VT, its VT our U */
    int M = (int)c[i], N = (int)m[i], K = M < N ? M : N, lda = M > 0 ? M : 1, ldu = lda, ldvt = K > 0 ? K : 1, info = 0;
    if (K <= 0) continue;
    double *a = A + aoff[i], *s = S + soff[i], *u = VT + voff[i], *vt = U + uoff[i];
    size_t len = (size_t)M*N;
    double *keep = (double*)malloc(sizeof(double)*len);
    memcpy(keep, a, sizeof(double)*len);
    int *iw = (int*)malloc(sizeof(int)*8*(size_t)K);
    double q; int lw = -1;
    dgesdd_f("S", &M, &N, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lw, iw, &info);
    lw = (int)q + 1;
    double *w = (double*)malloc(sizeof(double)*lw);
    dgesdd_f("S", &M, &N, a, &lda, s, u, &ldu, vt, &ldvt, w, &lw, iw, &info);
    free(w);
    if (info != 0) {
      memcpy(a, keep, sizeof(double)*len);
      lw = -1; info = 0;
      dgesvd_f("S", "S", &M, &N, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lw, &info);
      lw = (int)q + 1;
      w = (double*)malloc(sizeof(double)*lw);
      dgesvd_f("S", "S", &M, &N, a, &lda, s, u, &ldu, vt, &ldvt, w, &lw, &info);
      free(w);
      if (info != 0) fails++;
    }
    free(iw); free(keep);
  }
  return fails;
}

/* White's correction of the reduced density matrix at the middle cut of a split (one side): for every output middle
   label q (outs[z], dimension msz[q], output block n x n at doff[z])
       D_q = sum_b chw[b] P_b P_b^T,   P_b[(l', so), j] = sum_{e: b, so} ew[e] E[ea[e]](l', l) Phi[(l, esi[e]), j],
   with l the ket of the bra l' in channel ea[e] (Einv), E[a](l', l) the environment block (bra x ket) at Eoff, and
   Phi the source factor of the middle label q - charge(b) (shift[b nmid + q], offset phioff, phik columns; -1 if
   absent).  Blocks (l, s) of the side are flat keys 4 l + s: their middle label bmid, their row offset boff inside it,
   and the keys of every middle label in bptr/blist.  Phi is (rows x k, ld k) when tphi = 0 and its transpose
   (k x rows, ld rows) when tphi = 1.  Left side: E = L of the left cut, edges W[p] grouped by the right channel;
   right side: E = R of the right cut, edges W[p+1] grouped by the left channel. */
void pert_acc(int nl, int nmid, int nout, const int *outs, const int64_t *doff, const int64_t *msz,
              const int64_t *bptr, const int *blist, const int64_t *boff, const int *bmid, const int64_t *dl,
              int nch, const int *shift, const double *chw, const int64_t *phioff, const int64_t *phik, int tphi,
              const double *phi, const int64_t *eptr, const int *ea, const int *eso, const int *esi, const double *ew,
              const int64_t *Eoff, const int *Einv, const double *E, double *out) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int z = 0; z < nout; z++) {
    int q = outs[z];
    int64_t n = msz[q];
    double *D = out + doff[z];
    memset(D, 0, sizeof(double)*n*n);
    for (int b = 0; b < nch; b++) {
      if (chw[b] == 0.0) continue;
      int src = shift[(int64_t)b*nmid + q];
      if (src < 0 || phioff[src] < 0) continue;
      int64_t k = phik[src];
      if (k <= 0) continue;
      double *P = ws(2, (size_t)(n*k));
      memset(P, 0, sizeof(double)*n*k);
      int any = 0;
      for (int64_t i = bptr[q]; i < bptr[q+1]; i++) {
        int fl = blist[i], lp = fl / 4, so = fl % 4;
        int64_t ro = boff[fl];
        for (int64_t e = eptr[b]; e < eptr[b+1]; e++) {
          if (eso[e] != so) continue;
          int a = ea[e], si = esi[e];
          int l = Einv[(int64_t)a*nl + lp];
          if (l < 0) continue;
          int64_t eo = Eoff[(int64_t)a*nl + l];
          if (eo < 0) continue;
          int fi = l*4 + si;
          if (bmid[fi] != src) {
            #pragma omp atomic
            BAD++;
            continue;
          }
          if (tphi)
            mm('N', 'T', dl[lp], k, dl[l], ew[e], E+eo, dl[l], phi + phioff[src] + boff[fi], msz[src], 1.0, P + ro*k, k);
          else
            mm('N', 'N', dl[lp], k, dl[l], ew[e], E+eo, dl[l], phi + phioff[src] + boff[fi]*k, k, 1.0, P + ro*k, k);
          any = 1;
        }
      }
      if (any) mm('N', 'T', n, n, k, chw[b], P, k, P, k, 1.0, D, n);
    }
  }
}

/* C_i = alpha op(A_i) op(B_i) + beta C_i for n row-major blocks (op(A_i) m x k, op(B_i) k x nn) */
void gemm_blocks(int64_t n, int ta, int tb, const int64_t *m, const int64_t *nn, const int64_t *k, double alpha,
                 const int64_t *aoff, const int64_t *lda, const int64_t *boff, const int64_t *ldb, double beta,
                 const int64_t *coff, const int64_t *ldc, const double *A, const double *B, double *C) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (int64_t i = 0; i < n; i++)
    mm(ta ? 'T' : 'N', tb ? 'T' : 'N', m[i], nn[i], k[i], alpha, A+aoff[i], lda[i], B+boff[i], ldb[i], beta, C+coff[i], ldc[i]);
}

/* Eigenpairs of n symmetric row-major matrices (N_i = sz[i], at off[i], overwritten) by dsyevd, eigenvalues in
   descending order at woff[i].  rows = 0: the matrix becomes U (U[r, j] = component r of eigenvector j); rows = 1: U^T
   (row j = eigenvector j).  Returns the failures. */
int batch_eigh(int n, const int64_t *sz, const int64_t *off, double *A, const int64_t *woff, double *W, int rows) {
  int fails = 0;
  #pragma omp parallel for schedule(dynamic, 1) reduction(+:fails)
  for (int i = 0; i < n; i++) {
    int N = (int)sz[i], info = 0, lw = -1, liw = -1, qi = 0;
    if (N <= 0) continue;
    double *a = A + off[i], *w = W + woff[i], q = 0.0;
    double *ev = (double*)malloc(sizeof(double)*N);
    dsyevd_f("V", "L", &N, a, &N, ev, &q, &lw, &qi, &liw, &info);
    lw = (int)q + 1; liw = qi + 1;
    double *work = (double*)malloc(sizeof(double)*lw);
    int *iw = (int*)malloc(sizeof(int)*liw);
    dsyevd_f("V", "L", &N, a, &N, ev, work, &lw, iw, &liw, &info);
    free(work); free(iw);
    if (info != 0) { fails++; free(ev); continue; }
    /* column-major Z: component r of eigenvector c (ascending) at a[r + c N] */
    size_t len = (size_t)N*N;
    double *z = (double*)malloc(sizeof(double)*len);
    memcpy(z, a, sizeof(double)*len);
    for (int j = 0; j < N; j++) {
      const double *col = z + (size_t)(N-1-j)*N;
      w[j] = ev[N-1-j];
      if (rows) memcpy(a + (size_t)j*N, col, sizeof(double)*N);
      else for (int r = 0; r < N; r++) a[(size_t)r*N + j] = col[r];
    }
    free(z); free(ev);
  }
  return fails;
}

/* One stable counting-sort pass: out = the permutation in reordered by key[in[i]] (0 <= key < range).  Passes from the
   least to the most significant key give np.lexsort. */
void csort(int64_t n, const int64_t *key, int64_t range, const int64_t *in, int64_t *out) {
  int64_t *cnt = (int64_t*)calloc((size_t)range + 1, sizeof(int64_t));
  for (int64_t i = 0; i < n; i++) cnt[key[in[i]] + 1]++;
  for (int64_t v = 0; v < range; v++) cnt[v + 1] += cnt[v];
  for (int64_t i = 0; i < n; i++) out[cnt[key[in[i]]]++] = in[i];
  free(cnt);
}

/* For keys (-1 = none) and sizes: the offset of every item inside its key's group (items in order, -1 for none) and the
   total tot[key] of every group. */
void group_off(int64_t m, const int64_t *keys, const int64_t *sizes, int64_t nk, int64_t *within, int64_t *tot) {
  memset(tot, 0, (size_t)nk*sizeof(int64_t));
  for (int64_t i = 0; i < m; i++) {
    int64_t g = keys[i];
    if (g < 0) { within[i] = -1; continue; }
    within[i] = tot[g]; tot[g] += sizes[i];
  }
}

/* Environment layout of a bond (n labels nu, nd, k with dims; table: label code -> index, -1 if absent) for the channel
   charges q (nch x 3): bra[c n + x] = index of x + q_c, inv[c n + x] = index of x - q_c (-1 if absent), off[c n + x] the
   offset of the block d[bra] x d[x] in channel-major order (-1 if absent).  Returns the total size. */
int64_t env_layout(int nch, int n, const int64_t *nu, const int64_t *nd, const int64_t *k, const int64_t *dims,
                   const int64_t *q, int64_t Nu, int64_t Nd, int64_t Nc, const int64_t *add, const int64_t *neg,
                   const int *table, int *bra, int *inv, int64_t *off) {
  int64_t tot = 0;
  for (int c = 0; c < nch; c++) {
    int64_t q0 = q[3*c], q1 = q[3*c+1], kp = q[3*c+2], km = neg[q[3*c+2]];
    for (int x = 0; x < n; x++) {
      int64_t i = (int64_t)c*n + x, u = nu[x] + q0, v = nd[x] + q1;
      int b = -1, s = -1;
      if (u >= 0 && u <= Nu && v >= 0 && v <= Nd) b = table[(u*(Nd+1) + v)*Nc + add[k[x]*Nc + kp]];
      u = nu[x] - q0; v = nd[x] - q1;
      if (u >= 0 && u <= Nu && v >= 0 && v <= Nd) s = table[(u*(Nd+1) + v)*Nc + add[k[x]*Nc + km]];
      bra[i] = b; inv[i] = s;
      if (b >= 0) { off[i] = tot; tot += dims[b]*dims[x]; } else off[i] = -1;
    }
  }
  return tot;
}

/* One stable counting-sort pass of block indices by their ket (which = 0: blk % n) or bra (which = 1: bra[blk]). */
static void sort_blocks(int64_t m, const int64_t *in, int64_t *out, int n, int which, const int *bra) {
  int64_t *cnt = (int64_t*)calloc((size_t)n + 1, sizeof(int64_t));
  for (int64_t i = 0; i < m; i++) cnt[(which ? bra[in[i]] : in[i] % n) + 1]++;
  for (int v = 0; v < n; v++) cnt[v + 1] += cnt[v];
  for (int64_t i = 0; i < m; i++) out[cnt[which ? bra[in[i]] : in[i] % n]++] = in[i];
  free(cnt);
}

/* The present blocks (off >= 0, and keep[channel] when keep is given) of an environment layout with nch channels and n
   labels, sorted by (ket, bra, channel) (mode 0), (bra, ket, channel) (mode 1) or (ket, channel) (mode 2) into out;
   tmp has room for as many.  Returns their number. */
int64_t block_order(int nch, int n, const int64_t *off, const int *bra, const uint8_t *keep, int mode, int64_t *out,
                    int64_t *tmp) {
  int64_t m = 0;
  for (int64_t i = 0; i < (int64_t)nch*n; i++)
    if (off[i] >= 0 && (!keep || keep[i / n])) tmp[m++] = i;
  if (mode == 0) { sort_blocks(m, tmp, out, n, 1, bra); memcpy(tmp, out, (size_t)m*sizeof(int64_t)); sort_blocks(m, tmp, out, n, 0, bra); }
  else if (mode == 1) { sort_blocks(m, tmp, out, n, 0, bra); memcpy(tmp, out, (size_t)m*sizeof(int64_t)); sort_blocks(m, tmp, out, n, 1, bra); }
  else sort_blocks(m, tmp, out, n, 0, bra);
  return m;
}

/* Hermitian folding: of the blocks blk (channel a = blk / n, ket x = blk % n, bra y) of the channels not computed (comp[a]
   = 0) with an adjoint at this cut, those whose partner block (adj[a], ket y) exists with bra x, in order: the block,
   a, x, y and the partner.  Returns their number. */
int64_t fold_pairs(int64_t m, const int64_t *blk, int n, const uint8_t *comp, const int64_t *adj, const int *bra,
                   const int64_t *off, int64_t *ob, int64_t *oa, int64_t *ox, int64_t *oy, int64_t *op) {
  int64_t c = 0;
  for (int64_t i = 0; i < m; i++) {
    int64_t b = blk[i], a = b / n, x = b % n;
    if (comp[a] || adj[a] < 0) continue;
    int64_t y = bra[b], part = adj[a]*n + y;
    if (off[part] < 0 || bra[part] != x) continue;
    ob[c] = b; oa[c] = a; ox[c] = x; oy[c] = y; op[c] = part; c++;
  }
  return c;
}
