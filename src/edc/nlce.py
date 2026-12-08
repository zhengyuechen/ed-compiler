#!/usr/bin/env python3
"""Site-based numerical linked-cluster expansion (NLCE) for spin-1/2 XXZ models on the triangular lattice, in a field
along z: thermodynamics per site in the thermodynamic limit, order by order in the number of sites of the clusters.

Clusters.  A cluster is a connected set of lattice sites with every nearest-neighbour bond between them.  Clusters are
generated order by order by adding one neighbouring site, and identified up to translation and the twelve point-group
operations of the triangular lattice (canonical form: the smallest sorted coordinate tuple over the twelve images, each
translated to its minimum).  The lattice constant L(c), the number of embeddings per site, is the number of distinct
images.  A cluster's subclusters are its connected proper subsets; their multiplicities give the weights by
inclusion-exclusion,
        W(c) = P(c) - sum_{s proper, connected subset of c} W(s),      P/N (thermodynamic limit) = sum_c L(c) W(c),
for every extensive property P: here ln Z, <H_h>, Var(H_h), <M>, Var(M), with H_h = H - h M, M = S^z_total.

Topological reduction.  The Hamiltonian of a cluster depends only on its bond graph, so clusters with isomorphic graphs
have the same spectra and the same subcluster multiplicities.  The clusters of every order are grouped by a canonical
form of the graph (individualisation and refinement, exhaustive; edges may carry colours, so a second kind of bond can be
added later), and the expansion is rewritten as
        P/N through order n = sum_g a_n(g) P(g),
with integer coefficients a_n(g) per graph g from the lattice constants and the subgraph multiplicities (computed once per
order, independent of the couplings, the temperatures and the field, and cached on disk).  A change of alpha, T or h
touches only the spectra.

Spectra.  H = J_z sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)] conserves S^z and is even under the global spin flip:
each graph is diagonalised (eigenvalues only, LAPACK dsyevd, one graph per OpenMP thread) in the sectors with
N_up >= N/2 (the others are mirror images), the S^z = 0 sector split by the flip parity.  Per sector the moments of the
Boltzmann weights on the temperature grid are kept (ln A_M, mean, variance); a field along z only shifts the levels by
-h M, so the sectors are combined with e^{h M / T} for every field.

Resummation.  The partial sums S_n (orders 1..n) are returned together with Wynn's epsilon of the last orders.

Usage (module): run(nmax, alpha, T, h) -> (dict with the partial sums per order: C, S, m, chi per site; counts of
clusters per order).  run_reference(...) is the previous direct implementation (per geometric cluster, Python), kept as
the reference for tests.
Up-triangle expansion (kind='triangle', Rigol, Bryant and Singh 2007): clusters of up-triangles that share sites,
identified up to translation and the six operations that keep up-triangles up; a cluster's Hamiltonian holds the
bonds of its triangles only; order 0 is a single site and every cluster subtracts its sites and its connected proper
subsets of triangles; graphs are identified by the incidence graph of sites and triangles (the bonds alone do not show
which three-cycles are building blocks).  The partial sums run over orders 0..NMAX.
CLI: python -m edc.nlce NMAX ALPHA --out file.json [--kind site|triangle] [--T lo:hi:n] [--h lo:hi:n] [--no-cache]"""
import sys, os, json, math, argparse, time, ctypes, hashlib, itertools
import numpy as np

NEIGH = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))

# ------------------------------------------------------------------ native code
_C_SRC = r'''
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;
typedef void (*dsyevd_t)(char*, char*, int*, double*, int*, double*, double*, int*, int*, int*, int*);

#define MAXN 16          /* geometric clusters: a site is one byte (a << 4 | b), so coordinates and sizes below 16 */
#define MAXV 32          /* graphs: vertices (a triangle cluster: its sites and its triangles) */
#define KW 16            /* canonical code: 2 bits per vertex pair, 16 words = 512 pairs (32 vertices) */

/* ---------------------------------------------------------------- geometric clusters of the triangular lattice */
static int OPS[12][4]; static int NOP = 12; static int OPL[12] = {0,1,2,3,4,5,6,7,8,9,10,11}; static int KIND = 0;
static const int NB[6][2] = {{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1}};

static void init_ops(void)
{
    int M[4] = {1, 0, 0, 1};
    for (int r = 0; r < 6; r++) {
        OPS[2*r][0] = M[0]; OPS[2*r][1] = M[1]; OPS[2*r][2] = M[2]; OPS[2*r][3] = M[3];          /* M */
        OPS[2*r+1][0] = M[1]; OPS[2*r+1][1] = M[0]; OPS[2*r+1][2] = M[3]; OPS[2*r+1][3] = M[2];  /* M F */
        int n0 = -M[2], n1 = -M[3], n2 = M[0] + M[2], n3 = M[1] + M[3];                          /* R M */
        M[0] = n0; M[1] = n1; M[2] = n2; M[3] = n3;
    }
}

static void sort8(u8 *x, int n)
{
    for (int i = 1; i < n; i++) { u8 v = x[i]; int j = i - 1; while (j >= 0 && x[j] > v) { x[j+1] = x[j]; j--; } x[j+1] = v; }
}

/* canonical form (sorted bytes of the smallest image) and the number of distinct images */
static int canon_geo(const int *a, const int *b, int n, u8 *best)
{
    u8 img[12][MAXN];
    for (int oi = 0; oi < NOP; oi++) {
        int o = OPL[oi], qa[MAXN], qb[MAXN], ma = 1 << 30, mb = 1 << 30;
        for (int i = 0; i < n; i++) {
            qa[i] = OPS[o][0]*a[i] + OPS[o][1]*b[i]; qb[i] = OPS[o][2]*a[i] + OPS[o][3]*b[i];
            if (qa[i] < ma) ma = qa[i];
            if (qb[i] < mb) mb = qb[i];
        }
        for (int i = 0; i < n; i++) img[oi][i] = (u8)(((qa[i] - ma) << 4) | (qb[i] - mb));
        sort8(img[oi], n);
    }
    int bi = 0, L = 0;
    for (int o = 0; o < NOP; o++) {
        int dup = 0;
        for (int q = 0; q < o; q++) if (!memcmp(img[q], img[o], n)) { dup = 1; break; }
        if (!dup) L++;
        if (memcmp(img[o], img[bi], n) < 0) bi = o;
    }
    memcpy(best, img[bi], n);
    return L;
}

static void pack16(const u8 *c, int n, u64 *k0, u64 *k1)
{
    u8 buf[16]; memset(buf, 0, 16); memcpy(buf, c, n);
    u64 x = 0, y = 0;
    for (int i = 0; i < 8; i++) { x = (x << 8) | buf[i]; y = (y << 8) | buf[8+i]; }
    *k0 = x; *k1 = y;
}

static u64 mix(u64 h)
{
    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 31; return h;
}

typedef struct { u64 k0, k1; int n, idx; } GE;
static GE *GT = 0; static u64 GCAP = 0, GCNT = 0;
static u8 *GP[MAXN+1]; static int *GL[MAXN+1]; static long GN[MAXN+1], GC[MAXN+1];
static int *GCLS[MAXN+1];                      /* class (graph) of every geometric cluster */

static GE *gslot(u64 k0, u64 k1, int n)
{
    u64 m = GCAP - 1, i = mix(k0 * 0x9E3779B97F4A7C15ull ^ mix(k1 + (u64)n)) & m;
    while (GT[i].n) {
        if (GT[i].n == n && GT[i].k0 == k0 && GT[i].k1 == k1) return &GT[i];
        i = (i + 1) & m;
    }
    return &GT[i];
}

static void ggrow(void)
{
    GE *old = GT; u64 oc = GCAP;
    GCAP *= 2; GT = (GE*)calloc(GCAP, sizeof(GE));
    for (u64 i = 0; i < oc; i++) if (old[i].n) { GE *s = gslot(old[i].k0, old[i].k1, old[i].n); *s = old[i]; }
    free(old);
}

static void gadd(int n, const u8 *pts, int L)
{
    if (GN[n] == GC[n]) {
        GC[n] = GC[n] ? 2*GC[n] : 1024;
        GP[n] = (u8*)realloc(GP[n], GC[n]*n); GL[n] = (int*)realloc(GL[n], GC[n]*sizeof(int));
    }
    memcpy(GP[n] + GN[n]*n, pts, n); GL[n][GN[n]] = L; GN[n]++;
}

void nlce_free(void)
{
    for (int n = 0; n <= MAXN; n++) { free(GP[n]); free(GL[n]); free(GCLS[n]); GP[n] = 0; GL[n] = 0; GCLS[n] = 0; GN[n] = GC[n] = 0; }
    free(GT); GT = 0; GCAP = GCNT = 0;
}

/* every geometric cluster of 1..nmax sites; counts per order in cnt[1..nmax] */
int nlce_enumerate(int nmax, long *cnt, int kind)
{
    if (nmax < 1 || nmax > MAXN || kind < 0 || kind > 1 || (kind == 1 && nmax > 10)) return -1;
    nlce_free(); init_ops(); KIND = kind;
    if (kind == 1) { static const int d3[6] = {0, 1, 4, 5, 8, 9}; NOP = 6; for (int i = 0; i < 6; i++) OPL[i] = d3[i]; }
    else { NOP = 12; for (int i = 0; i < 12; i++) OPL[i] = i; }
    GCAP = 1 << 16; GT = (GE*)calloc(GCAP, sizeof(GE));
    u8 one = 0; gadd(1, &one, 1);
    { u64 k0, k1; pack16(&one, 1, &k0, &k1); GE *s = gslot(k0, k1, 1); s->k0 = k0; s->k1 = k1; s->n = 1; s->idx = 0; GCNT = 1; }
    for (int n = 2; n <= nmax; n++) {
        long np = GN[n-1]; int cap = 6*(n-1); const long CH = 8192;
        u8 *cand = (u8*)malloc(CH*cap*MAXN); int *cL = (int*)malloc(CH*cap*sizeof(int)); int *cc = (int*)malloc(CH*sizeof(int));
        for (long s0 = 0; s0 < np; s0 += CH) {
            long e0 = s0 + CH < np ? s0 + CH : np;
            #pragma omp parallel for schedule(dynamic, 64)
            for (long q = s0; q < e0; q++) {
                const u8 *p = GP[n-1] + q*(n-1);
                int a[MAXN], b[MAXN]; u8 occ[20][20], tried[20][20]; memset(occ, 0, sizeof occ); memset(tried, 0, sizeof tried);
                for (int i = 0; i < n-1; i++) { a[i] = p[i] >> 4; b[i] = p[i] & 15; occ[a[i]+2][b[i]+2] = 1; }
                int c = 0;
                for (int i = 0; i < n-1; i++)
                    for (int d = 0; d < 6; d++) {
                        int na = a[i] + NB[d][0], nb = b[i] + NB[d][1];
                        if (occ[na+2][nb+2] || tried[na+2][nb+2]) continue;
                        tried[na+2][nb+2] = 1; a[n-1] = na; b[n-1] = nb;
                        long slot = (q - s0)*cap + c;
                        cL[slot] = canon_geo(a, b, n, cand + slot*MAXN); c++;
                    }
                cc[q - s0] = c;
            }
            for (long q = s0; q < e0; q++)
                for (int c = 0; c < cc[q - s0]; c++) {
                    long slot = (q - s0)*cap + c; u64 k0, k1; pack16(cand + slot*MAXN, n, &k0, &k1);
                    GE *s = gslot(k0, k1, n);
                    if (!s->n) {
                        s->k0 = k0; s->k1 = k1; s->n = n; s->idx = (int)GN[n]; gadd(n, cand + slot*MAXN, cL[slot]);
                        if (++GCNT * 2 > GCAP) ggrow();
                    }
                }
        }
        free(cand); free(cL); free(cc);
    }
    for (int n = 1; n <= nmax; n++) cnt[n] = GN[n];
    return 0;
}

/* ---------------------------------------------------------------- canonical form of a graph with edge colours */
typedef struct { int n, ncol, have, nv0; u8 c[MAXV][MAXV]; u8 vc[MAXV]; u64 best[KW]; } CS;   /* vc: vertex colour 0, 1, ... */

static int refine(const CS *s, int *cid, int k)
{
    int n = s->n, ncol = s->ncol;
    static __thread int sig[MAXV][MAXV*3];
    for (;;) {
        int L = k*ncol, ord[MAXV], nid[MAXV];
        for (int v = 0; v < n; v++) {
            memset(sig[v], 0, L*sizeof(int));
            for (int u = 0; u < n; u++) if (s->c[v][u]) sig[v][cid[u]*ncol + s->c[v][u] - 1]++;
        }
        for (int v = 0; v < n; v++) ord[v] = v;
        for (int i = 1; i < n; i++) {                       /* order by (cell, counts per cell and colour) */
            int v = ord[i], j = i - 1;
            while (j >= 0) {
                int w = ord[j], r;
                if (cid[w] != cid[v]) r = cid[w] < cid[v] ? -1 : 1;
                else { r = 0; for (int t = 0; t < L; t++) if (sig[w][t] != sig[v][t]) { r = sig[w][t] < sig[v][t] ? -1 : 1; break; } }
                if (r <= 0) break;
                ord[j+1] = w; j--;
            }
            ord[j+1] = v;
        }
        int nk = 0;
        for (int i = 0; i < n; i++) {
            if (i > 0) {
                int w = ord[i-1], v = ord[i], same = cid[w] == cid[v];
                if (same) for (int t = 0; t < L; t++) if (sig[w][t] != sig[v][t]) { same = 0; break; }
                if (!same) nk++;
            }
            nid[ord[i]] = nk;
        }
        nk++;
        memcpy(cid, nid, n*sizeof(int));
        if (nk == k) return k;
        k = nk;
    }
}

static void leaf(CS *s, const int *cid)
{
    int inv[MAXV]; u64 code[KW]; memset(code, 0, sizeof code);
    for (int v = 0; v < s->n; v++) inv[cid[v]] = v;
    int p = 0;
    for (int i = 0; i < s->n; i++)
        for (int j = i + 1; j < s->n; j++, p++)
            code[p >> 5] |= (u64)(s->c[inv[i]][inv[j]] & 3) << (62 - 2*(p & 31));
    int better = !s->have;
    if (!better) for (int w = 0; w < KW; w++) if (code[w] != s->best[w]) { better = code[w] < s->best[w]; break; }
    if (better) { memcpy(s->best, code, sizeof code); s->have = 1; }
}

static void search(CS *s, int *cid, int k)
{
    k = refine(s, cid, k);
    if (k == s->n) { leaf(s, cid); return; }
    int cnt[MAXV]; memset(cnt, 0, sizeof cnt);
    for (int v = 0; v < s->n; v++) cnt[cid[v]]++;
    int t = 0; while (cnt[t] < 2) t++;
    for (int v = 0; v < s->n; v++) if (cid[v] == t) {
        int c2[MAXV];
        for (int u = 0; u < s->n; u++) c2[u] = cid[u] > t ? cid[u] + 1 : cid[u];
        for (int u = 0; u < s->n; u++) if (cid[u] == t && u != v) c2[u] = t + 1;
        search(s, c2, k + 1);
    }
}

static void canon_graph(CS *s, u64 *out)
{
    int cid[MAXV], k = 1; s->have = 0;
    for (int v = 0; v < s->n; v++) { cid[v] = s->vc[v]; if (s->vc[v] + 1 > k) k = s->vc[v] + 1; }
    search(s, cid, k);
    memcpy(out, s->best, KW*sizeof(u64));
}

/* canonical codes of arbitrary graphs (for tests and for other expansions): edges e[2*i], e[2*i+1] with colour col[i] */
int nlce_canon(int n, int ne, const int *e, const int *col, int ncol, u64 *out)
{
    if (n > MAXV || ncol > 3) return -1;
    CS s; memset(&s, 0, sizeof s); s.n = n; s.ncol = ncol;
    for (int i = 0; i < ne; i++) { s.c[e[2*i]][e[2*i+1]] = (u8)col[i]; s.c[e[2*i+1]][e[2*i]] = (u8)col[i]; }
    canon_graph(&s, out);
    return 0;
}

/* sites of a cluster of up-triangles (corner t: sites t, t + (1, 0), t + (0, 1)) and the three site indices of each */
static int tri_sites(const u8 *p, int n, u8 *site, int (*tri)[3])
{
    int ns = 0;
    for (int i = 0; i < n; i++) {
        int a = p[i] >> 4, b = p[i] & 15, va[3] = {a, a + 1, a}, vb[3] = {b, b, b + 1};
        for (int k = 0; k < 3; k++) {
            u8 c = (u8)((va[k] << 4) | vb[k]); int j = 0;
            while (j < ns && site[j] != c) j++;
            if (j == ns) site[ns++] = c;
            tri[i][k] = j;
        }
    }
    return ns;
}

/* nearest-neighbour adjacency of points (sites, or triangle corners) */
static void nn_adj(const u8 *p, int n, u32 *adj)
{
    for (int i = 0; i < n; i++) {
        adj[i] = 0;
        for (int j = 0; j < n; j++) {
            int da = (p[j] >> 4) - (p[i] >> 4), db = (p[j] & 15) - (p[i] & 15);
            for (int d = 0; d < 6; d++) if (da == NB[d][0] && db == NB[d][1]) { adj[i] |= 1u << j; break; }
        }
    }
}

/* the graph that fixes the Hamiltonian and the subclusters: site clusters: the bond graph; triangle clusters: the
   incidence graph of sites (colour 0) and triangles (colour 1), since the bonds alone do not show which three-cycles
   are building blocks */
static void geo_graph(const u8 *p, int n, CS *s)
{
    memset(s, 0, sizeof *s); s->ncol = 1;
    if (KIND == 1) {
        u8 site[3*MAXN]; int tri[MAXN][3]; int ns = tri_sites(p, n, site, tri);
        s->n = ns + n; s->nv0 = ns;
        for (int i = 0; i < n; i++) {
            s->vc[ns + i] = 1;
            for (int k = 0; k < 3; k++) { int j = tri[i][k]; s->c[j][ns + i] = s->c[ns + i][j] = 1; }
        }
        return;
    }
    s->n = n; s->nv0 = n;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            int da = (p[j] >> 4) - (p[i] >> 4), db = (p[j] & 15) - (p[i] & 15);
            for (int d = 0; d < 6; d++) if (da == NB[d][0] && db == NB[d][1]) { s->c[i][j] = s->c[j][i] = 1; break; }
        }
}

/* ---------------------------------------------------------------- graphs (topological classes) */
static long TK = 0, TC = 0; static int *TORD = 0, *TNS = 0; static long *TREP = 0; static long long *TL = 0;

typedef struct { u64 k[KW]; int nv, nv0, id; } CE;

/* group the clusters of every order by the canonical form of their graph; counts per order in tcnt[1..nmax] */
long nlce_classify(int nmax, long *tcnt)
{
    free(TORD); free(TNS); free(TREP); free(TL); TORD = 0; TNS = 0; TREP = 0; TL = 0; TK = TC = 0;
    for (int n = 1; n <= nmax; n++) {
        long m = GN[n]; u64 *codes = (u64*)malloc(m*KW*sizeof(u64)); int *nvq = (int*)malloc(2*m*sizeof(int));
        #pragma omp parallel for schedule(dynamic, 256)
        for (long q = 0; q < m; q++) {
            CS s; geo_graph(GP[n] + q*n, n, &s); canon_graph(&s, codes + q*KW); nvq[2*q] = s.n; nvq[2*q+1] = s.nv0;
        }
        u64 cap = 64; while (cap < 2*(u64)m) cap *= 2;
        CE *H = (CE*)malloc(cap*sizeof(CE)); for (u64 i = 0; i < cap; i++) H[i].id = -1;
        free(GCLS[n]); GCLS[n] = (int*)malloc(m*sizeof(int)); long t0 = TK;
        for (long q = 0; q < m; q++) {
            u64 *k = codes + q*KW, h = mix((u64)nvq[2*q]*131 + (u64)nvq[2*q+1]);
            for (int w = 0; w < KW; w++) h = mix(h ^ (k[w] + 0x9E3779B97F4A7C15ull*(w+1)));
            u64 i = h & (cap - 1);
            while (H[i].id >= 0 && (H[i].nv != nvq[2*q] || H[i].nv0 != nvq[2*q+1] || memcmp(H[i].k, k, KW*sizeof(u64)))) i = (i + 1) & (cap - 1);
            if (H[i].id < 0) {
                memcpy(H[i].k, k, KW*sizeof(u64)); H[i].nv = nvq[2*q]; H[i].nv0 = nvq[2*q+1]; H[i].id = (int)TK;
                if (TK == TC) {
                    TC = TC ? 2*TC : 1024;
                    TORD = (int*)realloc(TORD, TC*sizeof(int)); TNS = (int*)realloc(TNS, TC*sizeof(int));
                    TREP = (long*)realloc(TREP, TC*sizeof(long)); TL = (long long*)realloc(TL, TC*sizeof(long long));
                }
                TORD[TK] = n; TNS[TK] = nvq[2*q+1]; TREP[TK] = q; TL[TK] = 0; TK++;
            }
            GCLS[n][q] = H[i].id; TL[H[i].id] += GL[n][q];
        }
        tcnt[n] = TK - t0;
        free(H); free(codes); free(nvq);
    }
    return TK;
}

/* the graphs: order, summed lattice constant, sites of a representative cluster (MAXN bytes each) */
void nlce_classes(int *ord, long long *L, u8 *pts, int *nsites)
{
    for (long t = 0; t < TK; t++) {
        ord[t] = TORD[t]; L[t] = TL[t]; nsites[t] = TNS[t];
        memset(pts + t*MAXN, 0, MAXN); memcpy(pts + t*MAXN, GP[TORD[t]] + TREP[t]*TORD[t], TORD[t]);
    }
}

/* bonds of the representatives: eoff[TK+1], e[2*nbonds] */
long nlce_bonds(long *eoff, int *e)
{
    long ne = 0;
    for (long t = 0; t < TK; t++) {
        int n = TORD[t]; const u8 *p = GP[n] + TREP[t]*n;
        if (eoff) eoff[t] = ne;
        if (KIND == 1) {                                         /* the three bonds of every triangle */
            u8 site[3*MAXN]; int tri[MAXN][3]; tri_sites(p, n, site, tri);
            for (int i = 0; i < n; i++)
                for (int x = 0; x < 3; x++) for (int y = x + 1; y < 3; y++) {
                    int u = tri[i][x], v = tri[i][y];
                    if (e) { e[2*ne] = u < v ? u : v; e[2*ne+1] = u < v ? v : u; }
                    ne++;
                }
            continue;
        }
        u32 adj[MAXN]; nn_adj(p, n, adj);
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if ((adj[i] >> j) & 1u) { if (e) { e[2*ne] = i; e[2*ne+1] = j; } ne++; }
    }
    if (eoff) eoff[TK] = ne;
    return ne;
}

/* proper connected subclusters of every graph: (graph, subgraph, multiplicity) */
static int **SUB = 0; static int *SUBN = 0;

static int cmpi(const void *x, const void *y) { int a = *(const int*)x, b = *(const int*)y; return (a > b) - (a < b); }

long nlce_subsets(void)
{
    SUB = (int**)calloc(TK, sizeof(int*)); SUBN = (int*)calloc(TK, sizeof(int));
    #pragma omp parallel for schedule(dynamic, 1)
    for (long t = 0; t < TK; t++) {
        int n = TORD[t]; const u8 *p = GP[n] + TREP[t]*n;
        u32 adj[MAXN]; nn_adj(p, n, adj);                          /* sites, or triangles that share a site */
        u32 full = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
        int *ids = (int*)malloc(((size_t)1 << n)*sizeof(int)); long m = 0;
        for (u32 mask = 1; mask < full; mask++) {
            u32 seen = mask & (0u - mask), fr = seen;
            while (fr) { int i = __builtin_ctz(fr); fr &= fr - 1; u32 nb = adj[i] & mask & ~seen; seen |= nb; fr |= nb; }
            if (seen != mask) continue;
            int a[MAXN], b[MAXN], k = 0;
            for (int i = 0; i < n; i++) if ((mask >> i) & 1u) { a[k] = p[i] >> 4; b[k] = p[i] & 15; k++; }
            u8 c[MAXN]; canon_geo(a, b, k, c); u64 k0, k1; pack16(c, k, &k0, &k1);
            GE *g = gslot(k0, k1, k);
            ids[m++] = g->n ? GCLS[k][g->idx] : -1;
        }
        qsort(ids, m, sizeof(int), cmpi);
        int nd = 0; for (long i = 0; i < m; i++) if (i == 0 || ids[i] != ids[i-1]) nd++;
        int *o = (int*)malloc(2*(size_t)(nd ? nd : 1)*sizeof(int)); int r = -1;
        for (long i = 0; i < m; i++) { if (i == 0 || ids[i] != ids[i-1]) { r++; o[2*r] = ids[i]; o[2*r+1] = 0; } o[2*r+1]++; }
        SUB[t] = o; SUBN[t] = nd; free(ids);
    }
    long tot = 0; for (long t = 0; t < TK; t++) tot += SUBN[t];
    return tot;
}

void nlce_subsets_get(int *tt, int *ss, int *mm)
{
    long k = 0;
    for (long t = 0; t < TK; t++) {
        for (int i = 0; i < SUBN[t]; i++) { tt[k] = (int)t; ss[k] = SUB[t][2*i]; mm[k] = SUB[t][2*i+1]; k++; }
        free(SUB[t]);
    }
    free(SUB); free(SUBN); SUB = 0; SUBN = 0;
}

/* ---------------------------------------------------------------- spectra: moments per S^z sector */
static double binom(int n, int k) { double r = 1; for (int i = 1; i <= k; i++) r = r*(n - k + i)/i; return r; }

/* out[(u*MH + i)*nT*3 + t*3 + (0: ln A, 1: mean, 2: variance)] for N_up = ceil(n/2) + i; returns 0 or a LAPACK info */
int nlce_moments(int K, const int *nv, const long *eoff, const int *e, const int *ecol, const double *Jz, const double *Jxy,
                 int nT, const double *T, int MH, double *out, void *fptr, int nth)
{
    dsyevd_t dsyevd = (dsyevd_t)fptr;
    int nmx = 1; for (int u = 0; u < K; u++) if (nv[u] > nmx) nmx = nv[u];
    long dmax = 1; for (int n = 1; n <= nmx; n++) { long d = (long)binom(n, (n + 1)/2); if (d > dmax) dmax = d; }
    int bad = 0;
    if (nth < 1) nth = omp_get_max_threads();
    #pragma omp parallel num_threads(nth)
    {
        int *idx = (int*)malloc(((size_t)1 << nmx)*sizeof(int)); u32 *st = (u32*)malloc(dmax*sizeof(u32));
        double *H = (double*)malloc((size_t)dmax*dmax*sizeof(double)), *E = (double*)malloc(dmax*sizeof(double));
        char jz = 'N', up = 'L'; int dm = (int)dmax, lw = -1, liw = -1, info = 0; double wq; int iwq;
        dsyevd(&jz, &up, &dm, H, &dm, E, &wq, &lw, &iwq, &liw, &info);
        lw = (int)wq + 1; if (lw < 2*dm + 1) lw = 2*dm + 1; liw = iwq > 1 ? iwq : 1;
        double *work = (double*)malloc((size_t)lw*sizeof(double)); int *iwork = (int*)malloc((size_t)liw*sizeof(int));
        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < K; u++) {
            int n = nv[u]; u32 full = (1u << n) - 1u;
            for (int nup = (n + 1)/2; nup <= n; nup++) {
                long d = 0;
                for (u32 s = (1u << nup) - 1u; s <= full; ) {
                    st[d] = s; idx[s] = (int)d; d++;
                    if (s == 0) break;
                    u32 c = s & (0u - s), r = s + c; if (r == 0 || r > full) break;
                    s = (((r ^ s) >> 2) / c) | r;
                }
                long ne = 0; int split = (2*nup == n);
                int npar = split ? 2 : 1;
                for (int par = 0; par < npar; par++) {
                    double pf = par ? -1.0 : 1.0; long dd = 0;
                    if (split) { for (long k = 0; k < d; k++) if (st[k] < (st[k] ^ full)) idx[st[k]] = (int)dd++; }
                    else dd = d;
                    for (long k = 0; k < dd*dd; k++) H[k] = 0.0;
                    for (long k = 0, col = 0; k < d; k++) {
                        u32 s = st[k];
                        if (split && !(s < (s ^ full))) continue;
                        long cidx = split ? col++ : k; double dg = 0.0;
                        for (long b = eoff[u]; b < eoff[u+1]; b++) {
                            int i = e[2*b], j = e[2*b+1], cl = ecol[b] - 1; u32 bi = (s >> i) & 1u, bj = (s >> j) & 1u;
                            dg += Jz[cl]*(bi == bj ? 0.25 : -0.25);
                            if (bi != bj && Jxy[cl] != 0.0) {
                                u32 t = s ^ ((1u << i) | (1u << j)); double f = 0.5*Jxy[cl];
                                long ridx;
                                if (split) { if (t < (t ^ full)) ridx = idx[t]; else { ridx = idx[t ^ full]; f *= pf; } }
                                else ridx = idx[t];
                                H[ridx + cidx*dd] += f;
                            }
                        }
                        H[cidx + cidx*dd] += dg;
                    }
                    int di = (int)dd; info = 0;
                    dsyevd(&jz, &up, &di, H, &di, E + ne, work, &lw, iwork, &liw, &info);
                    if (info) {
                        #pragma omp atomic write
                        bad = info;
                    }
                    ne += dd;
                }
                double E0 = E[0]; for (long k = 1; k < ne; k++) if (E[k] < E0) E0 = E[k];
                double *o = out + ((long)u*MH + (nup - (n + 1)/2))*nT*3;
                for (int t = 0; t < nT; t++) {
                    double A = 0, s1 = 0, s2 = 0, iT = 1.0/T[t];
                    for (long k = 0; k < ne; k++) { double x = E[k] - E0, w = exp(-x*iT); A += w; s1 += w*x; s2 += w*x*x; }
                    double m1 = s1/A, m2 = s2/A;
                    o[3*t] = log(A) - E0*iT; o[3*t+1] = E0 + m1; o[3*t+2] = m2 - m1*m1;
                }
            }
        }
        free(idx); free(st); free(H); free(E); free(work); free(iwork);
    }
    return bad;
}

/* ---------------------------------------------------------------- mixed spin-1/2 and spin-1 blocks (twin-pair reduction)
   Block b: sites s0[b] .. s0[b+1]-1 with local dimension sd[] (2: spin 1/2, 3: spin 1) and on-site term D[] (D (S^z)^2);
   bonds b0[b] .. b0[b+1]-1 between local sites bij[2k], bij[2k+1]: bz S^z S^z + bxy/2 (S^+ S^- + S^- S^+); sector
   2 S^z = m2[b]; symmetry group: elements g0[b] .. g0[b+1]-1 (element 0 the identity, at most 256), each a site
   permutation gp[gpo[b] + e*n + i] = image of site i, optionally followed by the flip m -> -m (gf[e] = 1), with character gc[e] = +-1 (a
   real one-dimensional representation of an abelian group of involutions); dim[b] the number of basis states (orbit
   representatives whose stabiliser has character 1).  The symmetric states (1/sqrt N) sum_g chi(g) g|s> give a real
   symmetric matrix: H[r, s] = sum_t amp(s -> t) chi(h_t) sqrt(|Stab r| / |Stab s|), h_t t = r.
   out[(b*nT + t)*3 + 0..2]: ln A - E0/T, mean, variance of the block's Boltzmann weights, A = sum exp(-(E - E0)/T).
   Eigenvalues by fptr (LAPACK dsyevd), or by fptr2 (same arguments, e.g. dsyevd_2stage) for blocks of at least n2 states.
   Returns 0, a LAPACK info, or -1000 - b when the basis size differs from dim[b]. */
static double cpl(int d, int v) { double s = 0.5*(d - 1), m = v - s; return sqrt(s*(s + 1) - m*(m + 1)); }   /* <m+1|S^+|m> */

static inline u64 gimage(u64 c, int n, const int *dd_, const int *perm, int flip)
{
    u64 r = 0;
    for (int i = 0; i < n; i++) {
        int v = (int)((c >> (2*i)) & 3u); if (flip) v = dd_[i] - 1 - v;
        r |= (u64)v << (2*perm[i]);
    }
    return r;
}

int nlce_blocks(int nb, const long *s0, const int *sd, const double *D, const long *b0, const int *bij, const double *bz,
                const double *bxy, const int *m2, const long *g0, const long *gpo, const int *gp, const int *gf, const int *gc,
                const long *dim,
                int nT, const double *T, double *out, void *fptr, void *fptr2, long n2, int nth)
{
    dsyevd_t dsyevd = (dsyevd_t)fptr, dsyevd2 = (dsyevd_t)(fptr2 ? fptr2 : fptr);
    int bad = 0;
    if (nth < 1) nth = omp_get_max_threads();
    #pragma omp parallel num_threads(nth)
    {
        /* buffers grow with the blocks a thread meets (largest first, so mostly once) */
        long cap = 0; u64 *st = NULL; int *stab = NULL; double *H = NULL, *E = NULL, *work = NULL; int *iwork = NULL;
        char jz = 'N', up = 'L'; int lw = 0, liw = 0, info = 0;
        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < nb; b++) {
            if (dim[b] > cap) {
                free(st); free(stab); free(H); free(E); free(work); free(iwork);
                cap = dim[b]; int dm = (int)cap, l1 = -1, l2 = -1; double wq; int iwq = 1;
                st = (u64*)malloc(cap*sizeof(u64)); stab = (int*)malloc(cap*sizeof(int));
                H = (double*)malloc((size_t)cap*cap*sizeof(double)); E = (double*)malloc(cap*sizeof(double));
                dsyevd(&jz, &up, &dm, H, &dm, E, &wq, &l1, &iwq, &l2, &info);
                lw = (int)wq + 1; if (lw < 2*dm + 1) lw = 2*dm + 1; liw = iwq > 1 ? iwq : 1;
                if (cap >= n2) {
                    l1 = -1; l2 = -1; iwq = 1;
                    dsyevd2(&jz, &up, &dm, H, &dm, E, &wq, &l1, &iwq, &l2, &info);
                    if ((int)wq + 1 > lw) lw = (int)wq + 1;
                    if (iwq > liw) liw = iwq;
                }
                work = (double*)malloc((size_t)lw*sizeof(double)); iwork = (int*)malloc((size_t)liw*sizeof(int));
                if (!st || !stab || !H || !E || !work || !iwork) {
                    #pragma omp atomic write
                    bad = -2000 - b;
                    cap = 0; continue;
                }
            }
            long dmax = cap;
            int n = (int)(s0[b+1] - s0[b]); const int *dd_ = sd + s0[b]; const double *Dl = D + s0[b];
            int ng = (int)(g0[b+1] - g0[b]); const int *Pe[256]; int Fe[256], Ce[256];
            if (ng > 256) ng = 256;
            for (int e = 0; e < ng; e++) { Pe[e] = gp + gpo[b] + (long)e*n; Fe[e] = gf[g0[b] + e]; Ce[e] = gc[g0[b] + e]; }
            int v[64]; memset(v, 0, sizeof v);
            long d = 0; int msum = 0; for (int i = 0; i < n; i++) msum -= dd_[i] - 1;
            /* basis: states of the sector that are their own orbit minimum and whose stabiliser has character 1 */
            for (;;) {
                if (msum == m2[b]) {
                    u64 c = 0; for (int i = n - 1; i >= 0; i--) c = (c << 2) | (u64)v[i];
                    int own = 1, ns = 0, triv = 1;
                    for (int e = 0; e < ng && own; e++) {
                        u64 im = gimage(c, n, dd_, Pe[e], Fe[e]);
                        if (im < c) own = 0;
                        else if (im == c) { ns++; if (Ce[e] < 0) triv = 0; }
                    }
                    if (own && triv) { if (d < dmax) { st[d] = c; stab[d] = ns; } d++; }
                }
                int i = 0;
                while (i < n && v[i] == dd_[i] - 1) { msum -= 2*v[i]; v[i] = 0; i++; }
                if (i == n) break;
                v[i]++; msum += 2;
            }
            if (d != dim[b]) {
                #pragma omp atomic write
                bad = -1000 - b;
                continue;
            }
            for (long k = 0; k < d*d; k++) H[k] = 0.0;
            for (long k = 0; k < d; k++) {
                u64 s = st[k]; int w[64]; for (int i = 0; i < n; i++) w[i] = (int)((s >> (2*i)) & 3u);
                double dg = 0.0;
                for (int i = 0; i < n; i++) { double m = w[i] - 0.5*(dd_[i] - 1); dg += Dl[i]*m*m; }
                for (long e = b0[b]; e < b0[b+1]; e++) {
                    int i = bij[2*e], j = bij[2*e+1];
                    dg += bz[e]*(w[i] - 0.5*(dd_[i] - 1))*(w[j] - 0.5*(dd_[j] - 1));
                }
                H[k + k*d] += dg;
                for (long e = b0[b]; e < b0[b+1]; e++) {
                    if (bxy[e] == 0.0) continue;
                    int i = bij[2*e], j = bij[2*e+1];
                    for (int dir = 0; dir < 2; dir++) {
                        int a = dir ? j : i, c = dir ? i : j;               /* raise a, lower c */
                        if (w[a] >= dd_[a] - 1 || w[c] <= 0) continue;
                        double amp = 0.5*bxy[e]*cpl(dd_[a], w[a])*cpl(dd_[c], w[c] - 1);
                        u64 t = s + ((u64)1 << (2*a)) - ((u64)1 << (2*c));
                        u64 r = t; int ch = 1;
                        for (int g = 1; g < ng; g++) { u64 im = gimage(t, n, dd_, Pe[g], Fe[g]); if (im < r) { r = im; ch = Ce[g]; } }
                        long lo = 0, hi = d - 1;
                        while (lo < hi) { long mid = (lo + hi) >> 1; if (st[mid] < r) lo = mid + 1; else hi = mid; }
                        if (st[lo] != r) continue;                          /* the orbit of t carries no state of this character */
                        H[lo + k*d] += amp*ch*sqrt((double)stab[lo]/(double)stab[k]);
                    }
                }
            }
            int di = (int)d; info = 0;
            if (di > 0) (di >= n2 ? dsyevd2 : dsyevd)(&jz, &up, &di, H, &di, E, work, &lw, iwork, &liw, &info);
            if (info) {
                #pragma omp atomic write
                bad = info;
            }
            double E0 = E[0]; for (long k = 1; k < d; k++) if (E[k] < E0) E0 = E[k];
            double *o = out + (long)b*nT*3;
            for (int t = 0; t < nT; t++) {
                double A = 0, s1 = 0, s2 = 0, iT = 1.0/T[t];
                for (long k = 0; k < d; k++) { double x = E[k] - E0, wgt = exp(-x*iT); A += wgt; s1 += wgt*x; s2 += wgt*x*x; }
                double m1 = s1/A, mm = s2/A;
                o[3*t] = log(A) - E0*iT; o[3*t+1] = E0 + m1; o[3*t+2] = mm - m1*m1;
            }
        }
        free(st); free(stab); free(H); free(E); free(work); free(iwork);
    }
    return bad;
}

/* properties of every graph: out[((u*5 + q)*nT + t)*nh + j] = P_q(u; T_t, h_j), P = ln Z, <H - h M>, Var(H - h M), <M>,
   Var(M), from the sector moments (as nlce_accumulate, without the sum) */
void nlce_props(int K, const int *nv, int MH, int nT, const double *T, int nh, const double *h, const double *mom, double *out)
{
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < K; u++) {
        int n = nv[u], nM = n/2 + 1; double M0 = (n & 1) ? 0.5 : 0.0;
        const double *mo = mom + (long)u*MH*nT*3;
        double Ms[2*MAXV+2], la[2*MAXV+2], mu[2*MAXV+2], va[2*MAXV+2], x[2*MAXV+2];
        for (int t = 0; t < nT; t++) {
            int ns = 0;
            for (int i = 0; i < nM; i++) {
                double M = M0 + i; const double *q = mo + ((long)i*nT + t)*3;
                Ms[ns] = M; la[ns] = q[0]; mu[ns] = q[1]; va[ns] = q[2]; ns++;
                if (M > 0) { Ms[ns] = -M; la[ns] = q[0]; mu[ns] = q[1]; va[ns] = q[2]; ns++; }
            }
            for (int j = 0; j < nh; j++) {
                double xm = -INFINITY;
                for (int k = 0; k < ns; k++) { x[k] = la[k] + h[j]*Ms[k]/T[t]; if (x[k] > xm) xm = x[k]; }
                double Z = 0; for (int k = 0; k < ns; k++) { x[k] = exp(x[k] - xm); Z += x[k]; }
                double lnZ = xm + log(Z), eh = 0, m1 = 0;
                for (int k = 0; k < ns; k++) { x[k] /= Z; eh += x[k]*(mu[k] - h[j]*Ms[k]); m1 += x[k]*Ms[k]; }
                double vh = 0, vm = 0;
                for (int k = 0; k < ns; k++) { double de = mu[k] - h[j]*Ms[k] - eh, dm = Ms[k] - m1; vh += x[k]*(va[k] + de*de); vm += x[k]*dm*dm; }
                double P[5] = {lnZ, eh, vh, m1, vm};
                for (int q = 0; q < 5; q++) out[(((long)u*5 + q)*nT + t)*nh + j] = P[q];
            }
        }
    }
}

/* partial sums: out[((n-1)*5 + q)*nT*nh + t*nh + j] = sum_u coef[u*nmax + n-1] P_q(u; T_t, h_j),
   P = ln Z, <H - h M>, Var(H - h M), <M>, Var(M) */
void nlce_accumulate(int K, const int *nv, const int *ord, int omin, int MH, int nT, const double *T, int nh, const double *h,
                     const double *mom, int nmax, const double *coef, double *out)
{
    int nth = omp_get_max_threads(), nc = nmax - omin + 1; long S = (long)nc*5*nT*nh;
    double *acc = (double*)calloc((size_t)nth*S, sizeof(double));
    #pragma omp parallel
    {
        double *my = acc + (long)omp_get_thread_num()*S;
        #pragma omp for schedule(static)
        for (int u = 0; u < K; u++) {
            int n = nv[u], nM = n/2 + 1; double M0 = (n & 1) ? 0.5 : 0.0;
            const double *mo = mom + (long)u*MH*nT*3;
            double Ms[2*MAXV+2], la[2*MAXV+2], mu[2*MAXV+2], va[2*MAXV+2], x[2*MAXV+2];
            for (int t = 0; t < nT; t++) {
                int ns = 0;
                for (int i = 0; i < nM; i++) {
                    double M = M0 + i; const double *q = mo + ((long)i*nT + t)*3;
                    Ms[ns] = M; la[ns] = q[0]; mu[ns] = q[1]; va[ns] = q[2]; ns++;
                    if (M > 0) { Ms[ns] = -M; la[ns] = q[0]; mu[ns] = q[1]; va[ns] = q[2]; ns++; }
                }
                for (int j = 0; j < nh; j++) {
                    double xm = -INFINITY;
                    for (int k = 0; k < ns; k++) { x[k] = la[k] + h[j]*Ms[k]/T[t]; if (x[k] > xm) xm = x[k]; }
                    double Z = 0; for (int k = 0; k < ns; k++) { x[k] = exp(x[k] - xm); Z += x[k]; }
                    double lnZ = xm + log(Z), eh = 0, m1 = 0;
                    for (int k = 0; k < ns; k++) { x[k] /= Z; eh += x[k]*(mu[k] - h[j]*Ms[k]); m1 += x[k]*Ms[k]; }
                    double vh = 0, vm = 0;
                    for (int k = 0; k < ns; k++) { double de = mu[k] - h[j]*Ms[k] - eh, dm = Ms[k] - m1; vh += x[k]*(va[k] + de*de); vm += x[k]*dm*dm; }
                    double P[5] = {lnZ, eh, vh, m1, vm};
                    for (int nn = ord[u]; nn <= nmax; nn++) {
                        double c = coef[(long)u*nc + nn - omin];
                        if (c == 0.0) continue;
                        for (int q = 0; q < 5; q++) my[(((long)(nn - omin)*5 + q)*nT + t)*nh + j] += c*P[q];
                    }
                }
            }
        }
    }
    for (long i = 0; i < S; i++) { double s = 0; for (int r = 0; r < nth; r++) s += acc[(long)r*S + i]; out[i] = s; }
    free(acc);
}
'''

_LIB = None
_P = ctypes.POINTER


def _lib():
    global _LIB
    if _LIB is None:
        import edc
        lib, _, _ = edc.compile_source(_C_SRC, 'nlce')
        I, L, D, U8, U64, V = ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_uint8, ctypes.c_uint64, ctypes.c_void_p
        lib.nlce_enumerate.argtypes = [I, _P(L), I]; lib.nlce_enumerate.restype = I
        lib.nlce_classify.argtypes = [I, _P(L)]; lib.nlce_classify.restype = L
        lib.nlce_classes.argtypes = [_P(I), _P(ctypes.c_longlong), _P(U8), _P(I)]; lib.nlce_classes.restype = None
        lib.nlce_bonds.argtypes = [V, V]; lib.nlce_bonds.restype = L
        lib.nlce_subsets.argtypes = []; lib.nlce_subsets.restype = L
        lib.nlce_subsets_get.argtypes = [_P(I), _P(I), _P(I)]; lib.nlce_subsets_get.restype = None
        lib.nlce_canon.argtypes = [I, I, _P(I), _P(I), I, _P(U64)]; lib.nlce_canon.restype = I
        lib.nlce_moments.argtypes = [I, _P(I), _P(L), _P(I), _P(I), _P(D), _P(D), I, _P(D), I, _P(D), V, I]; lib.nlce_moments.restype = I
        lib.nlce_accumulate.argtypes = [I, _P(I), _P(I), I, I, I, _P(D), I, _P(D), _P(D), I, _P(D), _P(D)]; lib.nlce_accumulate.restype = None
        lib.nlce_props.argtypes = [I, _P(I), I, I, _P(D), I, _P(D), _P(D), _P(D)]; lib.nlce_props.restype = None
        lib.nlce_blocks.argtypes = [I, _P(L), _P(I), _P(D), _P(L), _P(I), _P(D), _P(D), _P(I), _P(L), _P(L), _P(I), _P(I), _P(I), _P(L), I, _P(D), _P(D), V, V, L, I]
        lib.nlce_blocks.restype = I
        lib.nlce_free.argtypes = []; lib.nlce_free.restype = None
        _LIB = lib
    return _LIB


def _ptr(a, t):
    return a.ctypes.data_as(_P(t))


def _dsyevd():
    import scipy.linalg.cython_lapack as cl
    cap = cl.__pyx_capi__['dsyevd']; api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p; api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p; api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))


_DSYEVD2 = []


def _dsyevd2():
    """Address of LAPACK dsyevd_2stage (eigenvalues only) in the OpenBLAS that SciPy ships, or None."""
    if not _DSYEVD2:
        import glob, scipy
        base = os.path.dirname(os.path.dirname(scipy.__file__)); addr = None
        for p in sorted(glob.glob(os.path.join(base, 'scipy.libs', '*openblas*')) + glob.glob(os.path.join(base, 'scipy', '.dylibs', '*openblas*'))):
            try:
                L = ctypes.CDLL(p)
            except OSError:
                continue
            for sym in ('scipy_dsyevd_2stage_', 'dsyevd_2stage_'):
                if hasattr(L, sym):
                    addr = ctypes.cast(getattr(L, sym), ctypes.c_void_p).value; break
            if addr:
                break
        _DSYEVD2.append(addr)
    return _DSYEVD2[0]


def canon_code(n, edges, colors=None, ncol=None):
    """Canonical code of a graph on n vertices (edges as pairs, optional colours 1..3): equal codes <=> isomorphic
    graphs (with colours).  Returns a tuple (n, sixteen 64-bit words)."""
    e = np.ascontiguousarray(np.array(edges, np.int32).reshape(-1, 2))
    c = np.ascontiguousarray(np.ones(len(e), np.int32) if colors is None else np.array(colors, np.int32))
    ncol = ncol or (int(c.max()) if len(c) else 1)
    out = np.zeros(16, np.uint64)                                  # KW words
    assert _lib().nlce_canon(n, len(e), _ptr(e, ctypes.c_int), _ptr(c, ctypes.c_int), ncol, _ptr(out, ctypes.c_uint64)) == 0
    return (n,) + tuple(int(v) for v in out)


# ------------------------------------------------------------------ expansion data (graphs, integer coefficients)
KINDS_NLCE = ('site', 'triangle')


def _cache_path(nmax, kind='site'):
    import edc
    key = hashlib.sha1(_C_SRC.encode()).hexdigest()[:12]
    return os.path.join(edc.CACHE, 'nlce', f'tri_{kind}_n{nmax}_{key}.npz')


def expansion(nmax, cache=True, log=print, kind='site'):
    """Graphs of the expansion through order nmax: dict with 'order' (sites, or up-triangles), 'nsites', 'L' (summed
    lattice constants per site), 'eoff', 'edges' (bonds of a representative), 'coef' (K x orders: a_n(g), P/N through
    order n = sum_g a_n(g) P(g)), 'omin' (first order: 1 for sites, 0 = the single site for triangles), 'geometric' and
    'topological' counts per order.  Cached on disk (EDC_CACHE/nlce/) unless cache=False.
    kind='triangle': clusters of up-triangles connected through shared sites, identified up to translation and the six
    operations that keep up-triangles up; the Hamiltonian of a cluster holds the bonds of its triangles only (every bond
    of the lattice belongs to one up-triangle); order 0 is a single site, and every cluster subtracts its sites
    (Rigol, Bryant and Singh 2007)."""
    assert kind in KINDS_NLCE
    path = _cache_path(nmax, kind)
    if cache and os.path.exists(path):
        z = np.load(path)
        log(f'{kind} expansion through order {nmax} from {path}')
        return {k: z[k] for k in z.files}
    lib = _lib(); t0 = time.perf_counter(); kc = KINDS_NLCE.index(kind)
    cnt = np.zeros(17, np.int64); assert lib.nlce_enumerate(nmax, _ptr(cnt, ctypes.c_long), kc) == 0, 'order too large'
    t1 = time.perf_counter()
    tcnt = np.zeros(17, np.int64); K = lib.nlce_classify(nmax, _ptr(tcnt, ctypes.c_long))
    t2 = time.perf_counter()
    order = np.zeros(K, np.int32); L = np.zeros(K, np.int64); pts = np.zeros((K, 16), np.uint8); ns = np.zeros(K, np.int32)
    lib.nlce_classes(_ptr(order, ctypes.c_int), _ptr(L, ctypes.c_longlong), _ptr(pts, ctypes.c_uint8), _ptr(ns, ctypes.c_int))
    ne = lib.nlce_bonds(None, None); eoff = np.zeros(K + 1, np.int64); edges = np.zeros(2*ne, np.int32)
    lib.nlce_bonds(eoff.ctypes.data, edges.ctypes.data)
    npair = lib.nlce_subsets(); tt = np.zeros(npair, np.int32); ss = np.zeros(npair, np.int32); mm = np.zeros(npair, np.int32)
    lib.nlce_subsets_get(_ptr(tt, ctypes.c_int), _ptr(ss, ctypes.c_int), _ptr(mm, ctypes.c_int))
    lib.nlce_free()
    t3 = time.perf_counter()
    assert (ss >= 0).all(), 'a subcluster was not found among the enumerated clusters'
    omin = 1
    geo, topo = cnt[1:nmax+1], tcnt[1:nmax+1]
    if kind == 'triangle':                         # class 0: the single site; every cluster contains nsites of it
        omin = 0
        order = np.concatenate([[0], order]).astype(np.int32); L = np.concatenate([[1], L]); ns = np.concatenate([[1], ns]).astype(np.int32)
        pts = np.concatenate([np.zeros((1, 16), np.uint8), pts]); eoff = np.concatenate([[0], eoff])
        tt = np.concatenate([tt + 1, np.arange(1, K + 1)]).astype(np.int32); ss = np.concatenate([ss + 1, np.zeros(K, np.int32)]).astype(np.int32)
        mm = np.concatenate([mm, ns[1:]]).astype(np.int32); K += 1
        geo, topo = np.concatenate([[1], geo]), np.concatenate([[1], topo])
    coef = coefficients(order, L, tt, ss, mm, nmax, omin)
    t4 = time.perf_counter()
    log(f'{kind} expansion through order {nmax}: geometric clusters {geo.tolist()}, graphs {topo.tolist()}; '
        f'enumeration {t1-t0:.1f} s, graphs {t2-t1:.1f} s, subgraphs {t3-t2:.1f} s ({npair:,d} pairs), coefficients {t4-t3:.1f} s')
    X = dict(order=order, nsites=ns, L=L, pts=pts, eoff=eoff, edges=edges, coef=coef, geometric=geo, topological=topo,
             sub_t=tt, sub_s=ss, sub_m=mm, omin=np.array(omin))
    if cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f'{path}.{os.getpid()}.npz'; np.savez(tmp, **X); os.replace(tmp, path)
    return X


def coefficients(order, L, tt, ss, mm, nmax, omin=1):
    """a_n(g) for n = omin..nmax by back-substitution over the orders: c_s = L_s - sum_{t > s} m(s, t) c_t, starting
    from c_t = L_t for the graphs of order <= n (exact integers; checked against an overflow bound).  Column n - omin."""
    import scipy.sparse as sp
    K = len(order)
    M = sp.csr_matrix((mm.astype(np.int64), (ss.astype(np.int64), tt.astype(np.int64))), shape=(K, K), dtype=np.int64)
    Mf = M.astype(np.float64)
    coef = np.zeros((K, nmax - omin + 1), np.int64)
    sel = [np.flatnonzero(order == k) for k in range(nmax + 1)]
    for n in range(omin, nmax + 1):
        c = np.zeros(K, np.int64); cf = np.zeros(K)
        for k in range(n, omin - 1, -1):
            s = sel[k]
            c[s] = L[s] - M[s] @ c; cf[s] = L[s] - Mf[s] @ cf
        big = float(np.abs(cf).max())
        assert big < 2.0**52 and np.allclose(c, cf, rtol=1e-9, atol=0.5), f'coefficients too large for exact arithmetic (order {n}: {big:.3e})'
        coef[:, n - omin] = c
    return coef


# ------------------------------------------------------------------ thermodynamics
def _threads_for(nv):
    """OpenMP threads for the spectra of graphs with nv sites: every thread holds the dense matrix of the largest sector."""
    import edc
    d = math.comb(nv, (nv + 1)//2)
    per = 8.0*d*d + 8.0*80*d + 4.0*(1 << nv) + 64e6
    cores = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1))
    return max(1, min(cores, int(0.6*edc.host_memory()/per)))


def graph_moments(X, T, alpha, Jz=1.0, kind='site', reduce=True, log=print, symmetry=True, sym_min=500):
    """Boltzmann moments of every graph and S^z sector >= 0: array (K, MH, nT, 3) with ln Z_M, <E>_M, Var(E)_M
    (kind='triangle' with reduce=True: through the twin-pair reduction; otherwise every graph whole, in C)."""
    from threadpoolctl import threadpool_limits
    T = np.ascontiguousarray(np.asarray(T, np.float64))
    order = np.ascontiguousarray(X['order'].astype(np.int32)); K = len(order)
    nv = np.ascontiguousarray((X['nsites'] if 'nsites' in X else X['order']).astype(np.int32))
    eoff = np.ascontiguousarray(X['eoff'].astype(np.int64)); edges = np.ascontiguousarray(X['edges'].astype(np.int32))
    Jzv = np.array([Jz], np.float64); Jxy = np.array([Jz*alpha], np.float64)
    MH = int(nv.max())//2 + 1; nT = len(T)
    mom = np.zeros(K*MH*nT*3); lib = _lib()
    if kind == 'triangle' and reduce:
        return _twin_moments(X, T, alpha, Jz, MH, log, symmetry=symmetry, sym_min=sym_min)
    with threadpool_limits(limits=1, user_api='blas'):
        for n in sorted(set(nv.tolist()), reverse=True):        # by graph size: the thread count follows the memory
            us = np.flatnonzero(nv == n).astype(np.int64)
            sub_nv = np.ascontiguousarray(nv[us]); offs = [0]; sub_e = []
            for u in us:
                sub_e.append(edges[2*eoff[u]:2*eoff[u+1]]); offs.append(offs[-1] + eoff[u+1] - eoff[u])
            sub_eoff = np.ascontiguousarray(np.array(offs, np.int64)); sub_e = np.ascontiguousarray(np.concatenate(sub_e).astype(np.int32)) if offs[-1] else np.zeros(2, np.int32)
            sub_col = np.ones(max(1, offs[-1]), np.int32); sub_mom = np.zeros(len(us)*MH*nT*3)
            info = lib.nlce_moments(len(us), _ptr(sub_nv, ctypes.c_int), _ptr(sub_eoff, ctypes.c_long), _ptr(sub_e, ctypes.c_int),
                                    _ptr(sub_col, ctypes.c_int), _ptr(Jzv, ctypes.c_double), _ptr(Jxy, ctypes.c_double), nT,
                                    _ptr(T, ctypes.c_double), MH, _ptr(sub_mom, ctypes.c_double), _dsyevd(), _threads_for(n))
            assert info == 0, f'LAPACK dsyevd info {info}'
            mom.reshape(K, -1)[us] = sub_mom.reshape(len(us), -1)
    return mom.reshape(K, MH, nT, 3)


def run(nmax, alpha, T, h, log=print, cache=True, Jz=1.0, kind='site', reduce=True, symmetry=True):
    """Partial sums through orders omin..nmax of C, S, m, chi per site on the grid T x h (arrays (orders, nT, nh)), and
    the geometric cluster counts per order (dict n -> count).  kind: 'site' (orders 1..nmax, clusters of nmax sites)
    or 'triangle' (orders 0..nmax, clusters of nmax up-triangles, up to 2 nmax + 1 sites)."""
    from threadpoolctl import threadpool_limits
    T = np.ascontiguousarray(np.asarray(T, np.float64)); h = np.ascontiguousarray(np.asarray(h, np.float64))
    X = expansion(nmax, cache=cache, log=log, kind=kind)
    omin = int(X['omin']) if 'omin' in X else 1
    order = np.ascontiguousarray(X['order'].astype(np.int32)); K = len(order)
    nv = np.ascontiguousarray((X['nsites'] if 'nsites' in X else X['order']).astype(np.int32))
    eoff = np.ascontiguousarray(X['eoff'].astype(np.int64)); edges = np.ascontiguousarray(X['edges'].astype(np.int32))
    ecol = np.ones(eoff[K], np.int32); Jzv = np.array([Jz], np.float64); Jxy = np.array([Jz*alpha], np.float64)
    MH = int(nv.max())//2 + 1; nT, nh = len(T), len(h)
    t0 = time.perf_counter()
    mom = np.ascontiguousarray(graph_moments(X, T, alpha, Jz, kind, reduce, log, symmetry)).ravel()
    lib = _lib()
    t1 = time.perf_counter()
    nc = nmax - omin + 1
    coef = np.ascontiguousarray(X['coef'][:, :nc].astype(np.float64))
    acc = np.zeros((nc, 5, nT, nh))
    lib.nlce_accumulate(K, _ptr(nv, ctypes.c_int), _ptr(order, ctypes.c_int), omin, MH, nT, _ptr(T, ctypes.c_double), nh,
                        _ptr(h, ctypes.c_double), _ptr(mom, ctypes.c_double), nmax, _ptr(coef, ctypes.c_double), _ptr(acc, ctypes.c_double))
    t2 = time.perf_counter()
    log(f'spectra of {K:,d} graphs {t1-t0:.1f} s, sums {t2-t1:.1f} s')
    lnZ, eh, varh, m1, varm = [acc[:, i] for i in range(5)]
    Tg = T[None, :, None]
    out = dict(C=varh/Tg**2, S=lnZ + eh/Tg, m=2*m1, chi=varm/Tg)
    return out, {omin + n: int(c) for n, c in enumerate(X['geometric'][:nc])}


# ------------------------------------------------------------------ twin-pair reduction (up-triangle expansion)
def _graph_triangles(X, u):
    """The triangles of graph u as site triples (its bonds come in threes, one triangle after the other)."""
    e = np.asarray(X['edges'][2*X['eoff'][u]:2*X['eoff'][u+1]]).reshape(-1, 2)
    return [tuple(sorted(set(e[3*k:3*k+3].ravel().tolist()))) for k in range(len(e)//3)]


def twin_problems(X, u, alpha, Jz=1.0):
    """Sub-problems of graph u (up-triangle expansion) after the twin-pair reduction: [(dims, bonds, D, const)].
    The two corners of a triangle that belong to no other triangle (a twin pair) enter only through S_i + S_j: the
    antisymmetric (singlet) state decouples with energy J_z(-1/4 - alpha/2); the symmetric states form a spin 1 with
    J_z[D (S^z)^2 + E_t], D = (1 - alpha)/2, E_t = -1/4 + alpha/2, coupled to the third corner by one XXZ bond.  Every
    choice of singlet or spin 1 for each pair is one sub-problem; their spectra together are the graph's spectrum.
    dims: 2 (spin 1/2) or 3 (spin 1) per site; bonds: pairs of local sites (all with J_z, J_xy = alpha J_z); D: on-site
    (S^z)^2 coefficient; const: energy added to every level."""
    n = int(X['nsites'][u]); tris = _graph_triangles(X, u)
    cnt = {}
    for t in tris:
        for x in t:
            cnt[x] = cnt.get(x, 0) + 1
    pairs = []
    for t in tris:
        free = [x for x in t if cnt[x] == 1]
        if len(free) >= 2:
            pairs.append((free[-2], free[-1]))
    paired = {x: k for k, pr in enumerate(pairs) for x in pr}
    bonds = [tuple(int(v) for v in b) for b in np.asarray(X['edges'][2*X['eoff'][u]:2*X['eoff'][u+1]]).reshape(-1, 2)]
    Es, Et, Dt = Jz*(-0.25 - alpha/2), Jz*(-0.25 + alpha/2), Jz*(1 - alpha)/2
    out = []
    for mask in range(1 << len(pairs)):
        sing = [(mask >> k) & 1 for k in range(len(pairs))]
        idx, dims, D = {}, [], []
        for x in range(n):
            if x not in paired:
                idx[x] = len(dims); dims.append(2); D.append(0.0)
        pidx = {}
        for k in range(len(pairs)):
            if not sing[k]:
                pidx[k] = len(dims); dims.append(3); D.append(Dt)
        nb, seen = [], set()
        for (i, j) in bonds:
            ki, kj = paired.get(i), paired.get(j)
            if ki is not None and ki == kj:
                continue                                       # the pair's own bond: in Es / Et and D
            if ki is not None or kj is not None:
                k, other = (ki, j) if ki is not None else (kj, i)
                if sing[k] or (k, other) in seen:
                    continue                                   # singlet: decoupled; S_A.(S_i + S_j) = one bond to the spin 1
                seen.add((k, other)); nb.append((idx[other], pidx[k]))
            else:
                nb.append((idx[i], idx[j]))
        out.append((dims, nb, D, sum(sing)*Es + (len(pairs) - sum(sing))*Et))
    return out


def _sector_dims(dims):
    """{2 S^z: number of states} for local dimensions dims (2 or 3)."""
    cur = {0: 1}
    for d in dims:
        nxt = {}
        for m, c in cur.items():
            for v in range(d):
                k = m + 2*v - (d - 1); nxt[k] = nxt.get(k, 0) + c
        cur = nxt
    return cur


def _automorphisms(dims, bonds, cap=4096):
    """Site permutations that keep the local dimensions and the bond set (up to cap of them), by refinement and
    backtracking."""
    n = len(dims); adj = [set() for _ in range(n)]
    for i, j in bonds:
        adj[i].add(j); adj[j].add(i)
    col = [dims[i]*1000 + len(adj[i]) for i in range(n)]
    for _ in range(n):
        sig = [(col[i], tuple(sorted(col[j] for j in adj[i]))) for i in range(n)]
        m = {k: c for c, k in enumerate(sorted(set(sig)))}; new = [m[x] for x in sig]
        if len(set(new)) == len(set(col)):
            col = new; break
        col = new
    cls = {}
    for i in range(n):
        cls.setdefault(col[i], []).append(i)
    order = sorted(range(n), key=lambda i: (len(cls[col[i]]), i))
    out, mp, used = [], [-1]*n, [False]*n
    def bt(k):
        if len(out) >= cap:
            return
        if k == n:
            out.append(tuple(mp)); return
        v = order[k]
        for w in cls[col[v]]:
            if used[w]:
                continue
            if all((u in adj[v]) == (mp[u] in adj[w]) for u in order[:k]):
                mp[v] = w; used[w] = True; bt(k + 1); used[w] = False; mp[v] = -1
    bt(0)
    return out


def _z2_generators(dims, bonds, rmax=7):
    """Commuting involutions among the automorphisms, chosen greedily (largest support first): generators of a group
    Z2^r with real characters."""
    n = len(dims); ident = tuple(range(n))
    inv = [g for g in _automorphisms(dims, bonds) if g != ident and all(g[g[i]] == i for i in range(n))]
    inv.sort(key=lambda g: -sum(g[i] != i for i in range(n)))
    comp = lambda a, b: tuple(a[b[i]] for i in range(n))
    gens, group = [], {ident}
    for g in inv:
        if len(gens) >= rmax:
            break
        if g in group or any(comp(g, h) != comp(h, g) for h in gens):
            continue
        gens.append(g); group |= {comp(g, x) for x in group}
    return gens


def _fixed_count(dims, perm, flip, m2):
    """Number of states with 2 S^z = m2 left unchanged by the permutation perm (then the flip if flip)."""
    n = len(dims); seen = [False]*n; poly = {0: 1}
    for i in range(n):
        if seen[i]:
            continue
        L, j = 0, i
        while not seen[j]:
            seen[j] = True; j = perm[j]; L += 1
        d = dims[i]
        if flip:
            f = {0: d} if L % 2 == 0 else ({0: 1} if d == 3 else {})
        else:
            f = {L*(2*v - (d - 1)): 1 for v in range(d)}
        nxt = {}
        for a, ca in poly.items():
            for b_, cb in f.items():
                nxt[a + b_] = nxt.get(a + b_, 0) + ca*cb
        poly = nxt
    return poly.get(m2, 0)


def _symmetry_blocks(dims, bonds, use_group=True):
    """[(2 S^z, elements [(perm, flip)], characters, basis size)] over the sectors 2 S^z >= 0 and the real characters of
    Z2^r (automorphism involutions) x the flip at S^z = 0."""
    n = len(dims); ident = tuple(range(n))
    gens = _z2_generators(dims, bonds) if use_group else []
    out = []
    for m2, dfull in sorted(_sector_dims(dims).items()):
        if m2 < 0:
            continue
        g = [(p, 0) for p in gens] + ([(ident, 1)] if m2 == 0 else [])
        r = len(g); els = []
        for mask in range(1 << r):
            perm, fl = ident, 0
            for k in range(r):
                if (mask >> k) & 1:
                    perm = tuple(g[k][0][perm[i]] for i in range(n)); fl ^= g[k][1]
            els.append((perm, fl))
        fix = [_fixed_count(dims, p, f, m2) for p, f in els]
        for sg in range(1 << r):
            ch = [(-1)**bin(mask & sg).count('1') for mask in range(1 << r)]
            dim = sum(c*f for c, f in zip(ch, fix))
            assert dim % (1 << r) == 0
            dim //= (1 << r)
            if dim:
                out.append((m2, els, ch, dim))
    return out


def _solve_blocks(blocks, T, alpha, Jz, log):
    """Moments of every block (dims, bonds, D, 2 S^z, group elements, characters, basis size): array (nb, nT, 3).
    One queue, largest blocks first, one block per thread; only the largest blocks whose 64 (cores) at a time would not
    fit in memory run first in groups (as many as fit, multi-threaded LAPACK)."""
    from threadpoolctl import threadpool_limits
    import edc
    nb = len(blocks); out = np.zeros((nb, len(T), 3))
    if not nb:
        return out
    order = sorted(range(nb), key=lambda b: -blocks[b][6])
    cores = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1))
    # EDC_NLCE_2STAGE=n: LAPACK dsyevd_2stage for blocks of at least n states run one per thread (off by default: with
    # 64 blocks at once it was 2-3x slower than dsyevd for n <= 2000 on a 64-core Xeon, 2026-12-08)
    lib = _lib(); n2 = int(os.environ.get('EDC_NLCE_2STAGE', '0')); f2 = _dsyevd2() if n2 > 0 else None
    def call(sel, nth, blas):
        s0 = [0]; sd = []; D = []; b0 = [0]; bij = []; m2 = []; g0 = [0]; gpo = []; gp = []; gf = []; gc = []; dim = []
        for b in sel:
            dims, bonds, Dl, mm, els, ch, d = blocks[b]
            sd += dims; D += Dl; s0.append(len(sd)); bij += [x for e in bonds for x in e]; b0.append(len(bij)//2)
            m2.append(mm); dim.append(d); gpo.append(len(gp))
            for (perm, fl), c in zip(els, ch):
                gp += list(perm); gf.append(fl); gc.append(c)
            g0.append(len(gf))
        ne = b0[-1]
        arr = lambda a, t: np.ascontiguousarray(np.array(a if len(a) else [0], t))
        s0a, sda, Da, b0a = arr(s0, np.int64), arr(sd, np.int32), arr(D, np.float64), arr(b0, np.int64)
        bija = arr(bij, np.int32); bz = np.full(max(ne, 1), Jz); bxy = np.full(max(ne, 1), Jz*alpha)
        m2a, g0a, gpoa, gpa, gfa, gca, dima = (arr(m2, np.int32), arr(g0, np.int64), arr(gpo, np.int64), arr(gp, np.int32),
                                               arr(gf, np.int32), arr(gc, np.int32), arr(dim, np.int64))
        o = np.zeros(len(sel)*len(T)*3)
        with threadpool_limits(limits=blas, user_api='blas'):
            info = lib.nlce_blocks(len(sel), _ptr(s0a, ctypes.c_long), _ptr(sda, ctypes.c_int), _ptr(Da, ctypes.c_double),
                                   _ptr(b0a, ctypes.c_long), _ptr(bija, ctypes.c_int), _ptr(bz, ctypes.c_double),
                                   _ptr(bxy, ctypes.c_double), _ptr(m2a, ctypes.c_int), _ptr(g0a, ctypes.c_long),
                                   _ptr(gpoa, ctypes.c_long), _ptr(gpa, ctypes.c_int), _ptr(gfa, ctypes.c_int), _ptr(gca, ctypes.c_int),
                                   _ptr(dima, ctypes.c_long), len(T), _ptr(T, ctypes.c_double), _ptr(o, ctypes.c_double), _dsyevd(),
                                   f2, n2 if (blas == 1 and f2) else 1 << 62, nth)
        assert info == 0, f'nlce_blocks: {info}'
        out[list(sel)] = o.reshape(len(sel), len(T), 3)
    budget = 0.6*edc.host_memory(); mem = lambda d: 8.5*d*d + 2e7
    dd = [blocks[b][6] for b in order]
    k = 0                                                       # blocks before k run in groups
    while k < nb and sum(mem(d) for d in dd[k:k+cores]) > budget:
        k += 1
    t0 = time.perf_counter(); i = 0
    while i < k:
        g = max(1, min(cores, k - i, int(budget/mem(dd[i]))))
        call(order[i:i+g], g, max(1, cores//g)); i += g
    t1 = time.perf_counter()
    if k < nb:
        call(order[k:], cores, 1)
    t2 = time.perf_counter()
    log(f'{nb:,d} blocks (largest {dd[0]:,d}): {k} in groups {t1-t0:.1f} s, {nb-k:,d} in one queue {t2-t1:.1f} s '
        f'(two-stage solver from {n2 if f2 else "-"} states)')
    return out


def _twin_moments(X, T, alpha, Jz, MH, log, symmetry=True, sym_min=500):
    """Moments per graph and S^z sector (K, MH, nT, 3) of the up-triangle expansion through the twin-pair reduction;
    with symmetry, problems whose largest sector has at least sym_min states are split further by a Z2^r group of
    their automorphisms (real characters)."""
    K = len(X['order']); nT = len(T); blocks = []; owner = []; const = []; t0 = time.perf_counter()
    for u in range(K):
        n = int(X['nsites'][u])
        for dims, bonds, D, c in twin_problems(X, u, alpha, Jz):
            use = symmetry and max(_sector_dims(dims).values()) >= sym_min
            for m2, els, ch, d in _symmetry_blocks(dims, bonds, use):
                blocks.append((dims, bonds, D, m2, els, ch, d)); owner.append((u, (m2 - (n & 1))//2)); const.append(c)
    log(f'blocks set up in {time.perf_counter()-t0:.1f} s')
    o = _solve_blocks(blocks, T, alpha, Jz, log)
    const = np.array(const)
    lnA = o[:, :, 0] - const[:, None]/T[None, :]; mu = o[:, :, 1] + const[:, None]; var = o[:, :, 2]
    key = np.array([u*MH + i for u, i in owner]); srt = np.argsort(key, kind='stable'); key = key[srt]
    lnA, mu, var = lnA[srt], mu[srt], var[srt]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    mx = np.maximum.reduceat(lnA, starts, axis=0); grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(key)]))
    w = np.exp(lnA - mx[grp]); W = np.add.reduceat(w, starts, axis=0)
    mu_t = np.add.reduceat(w*mu, starts, axis=0)/W
    var_t = np.add.reduceat(w*(var + (mu - mu_t[grp])**2), starts, axis=0)/W
    mom = np.zeros((K*MH, nT, 3)); k = key[starts]
    mom[k, :, 0] = mx + np.log(W); mom[k, :, 1] = mu_t; mom[k, :, 2] = var_t
    return mom.reshape(K, MH, nT, 3)


def _mixed_spectrum(dims, bonds, D, const, alpha, Jz=1.0):
    """{2 S^z: eigenvalues} of a small mixed problem, dense over all states (reference for tests)."""
    import itertools
    states = list(itertools.product(*[range(d) for d in dims])); pos = {s: k for k, s in enumerate(states)}
    m = lambda d, v: v - 0.5*(d - 1)
    H = np.zeros((len(states),)*2)
    for k, s in enumerate(states):
        H[k, k] += const + sum(D[i]*m(dims[i], s[i])**2 for i in range(len(dims)))
        for (i, j) in bonds:
            H[k, k] += Jz*m(dims[i], s[i])*m(dims[j], s[j])
            for a, c in ((i, j), (j, i)):
                if s[a] < dims[a] - 1 and s[c] > 0:
                    t = list(s); t[a] += 1; t[c] -= 1
                    H[pos[tuple(t)], k] += 0.5*Jz*alpha*cpl_py(dims[a], s[a])*cpl_py(dims[c], s[c] - 1)
    out = {}
    m2s = np.array([int(round(2*sum(m(dims[i], s[i]) for i in range(len(dims))))) for s in states])
    for mm in sorted(set(m2s.tolist())):
        sel = np.flatnonzero(m2s == mm); out[mm] = np.linalg.eigvalsh(H[np.ix_(sel, sel)])
    return out


def cpl_py(d, v):
    s = 0.5*(d - 1); mm = v - s
    return math.sqrt(s*(s + 1) - mm*(mm + 1))


# ------------------------------------------------------------------ reference implementation (per geometric cluster)
def _ops():
    """The twelve point-group operations as integer 2x2 matrices on (a, b) coordinates (a1 = (1, 0), a2 = (1/2, s3/2))."""
    R = np.array([[0, -1], [1, 1]])                # rotation by 60 degrees: (a, b) -> (-b, a + b)
    F = np.array([[0, 1], [1, 0]])                 # reflection exchanging a1 and a2
    ops, M = [], np.eye(2, dtype=int)
    for _ in range(6):
        ops.append(M.copy()); ops.append(M @ F)
        M = R @ M
    return ops


OPS = _ops()


def _norm(pts):
    a = min(p[0] for p in pts); b = min(p[1] for p in pts)
    return tuple(sorted((p[0] - a, p[1] - b) for p in pts))


def canon(pts, ops=None):
    """(canonical form, number of distinct images) of a set of sites (or triangle corners) under ops (default: all twelve)."""
    imgs = set()
    P = np.array(pts)
    for O in (OPS if ops is None else ops):
        Q = P @ O.T
        imgs.add(_norm([tuple(q) for q in Q]))
    return min(imgs), len(imgs)


def clusters(nmax):
    """{n: {canonical: lattice constant}} for n = 1..nmax."""
    out = {1: {((0, 0),): 1}}
    for n in range(2, nmax + 1):
        cur = {}
        for c in out[n - 1]:
            s = set(c)
            for (a, b) in c:
                for da, db in NEIGH:
                    q = (a + da, b + db)
                    if q not in s:
                        cf, L = canon(list(s | {q}))
                        cur[cf] = L
        out[n] = cur
    return out


def bonds_of(c):
    idx = {p: i for i, p in enumerate(c)}; B = []
    for i, (a, b) in enumerate(c):
        for da, db in NEIGH[:3]:
            j = idx.get((a + da, b + db))
            if j is not None:
                B.append((i, j))
    return B


def connected_subsets(c, ops=None):
    """Canonical forms and multiplicities of the connected proper subsets (size >= 1) of cluster c (canonical under ops)."""
    n = len(c); B = bonds_of(c); adj = [0] * n
    for i, j in B:
        adj[i] |= 1 << j; adj[j] |= 1 << i
    full = (1 << n) - 1; out = {}
    for m in range(1, full):
        start = m & -m; seen = start; frontier = start
        while frontier:
            i = frontier.bit_length() - 1; frontier &= ~(1 << i)
            nb = adj[i] & m & ~seen
            seen |= nb; frontier |= nb
        if seen != m:
            continue
        pts = [c[i] for i in range(n) if (m >> i) & 1]
        cf, _ = canon(pts, ops)
        out[cf] = out.get(cf, 0) + 1
    return out


def spectra(n, B, alpha, Jz=1.0, w=None):
    """{M: eigenvalues} of H = Jz sum_bonds w_b [S^z S^z + alpha (S^x S^x + S^y S^y)] on n sites (dense, per S^z sector;
    w_b = 1 unless given)."""
    out = {}
    w = np.ones(len(B)) if w is None else np.asarray(w, float)
    for nup in range(n + 1):
        states = np.array([s for s in range(1 << n) if bin(s).count('1') == nup], dtype=np.int64)
        d = len(states); H = np.zeros((d, d))
        pos = {int(s): k for k, s in enumerate(states)}
        for (i, j), wb in zip(B, w):
            bi = (states >> i) & 1; bj = (states >> j) & 1
            H[np.arange(d), np.arange(d)] += wb * Jz * 0.25 * np.where(bi == bj, 1.0, -1.0)
            anti = np.nonzero(bi != bj)[0]
            if alpha != 0.0 and len(anti):
                flipped = states[anti] ^ ((1 << i) | (1 << j))
                cols = np.array([pos[int(f)] for f in flipped])
                H[cols, anti] += wb * Jz * alpha * 0.5
        out[nup - n / 2] = np.linalg.eigvalsh(H) if d > 1 else np.array([H[0, 0]])
    return out


def props(spec, T, h):
    """Extensive properties of one cluster on the (T, h) grid: lnZ, <H_h>, Var(H_h), <M>, Var(M) (arrays nT x nh)."""
    Ms = np.concatenate([np.full(len(v), m) for m, v in spec.items()])
    Es = np.concatenate(list(spec.values()))
    Eh = Es[:, None] - Ms[:, None] * h[None, :]                         # (levels, nh)
    E0 = Eh.min(0)
    x = -(Eh - E0)[:, None, :] / T[None, :, None]                      # (levels, nT, nh)
    w = np.exp(x); Z = w.sum(0); w /= Z
    e1 = (w * Eh[:, None, :]).sum(0); e2 = (w * Eh[:, None, :] ** 2).sum(0)
    m1 = (w * Ms[:, None, None]).sum(0); m2 = (w * Ms[:, None, None] ** 2).sum(0)
    lnZ = np.log(Z) - E0[None, :] / T[:, None]
    return np.stack([lnZ, e1, e2 - e1 ** 2, m1, m2 - m1 ** 2])


def run_reference(nmax, alpha, T, h, log=print):
    """The direct expansion: every geometric cluster diagonalised, weights by inclusion-exclusion on floating arrays."""
    t0 = time.perf_counter()
    C = clusters(nmax); log(f'clusters per order: {[len(C[n]) for n in range(1, nmax + 1)]}  ({time.perf_counter() - t0:.1f} s)')
    W = {}; partial = []; total = np.zeros((5, len(T), len(h)))
    for n in range(1, nmax + 1):
        t1 = time.perf_counter(); add = np.zeros_like(total)
        for c, L in C[n].items():
            spec = spectra(n, bonds_of(list(c)), alpha)
            w = props(spec, T, h)
            if n > 1:
                for s, mult in connected_subsets(list(c)).items():
                    w -= mult * W[s]
            W[c] = w; add += L * w
        total = total + add; partial.append(total.copy())
        log(f'order {n}: {len(C[n])} clusters, {time.perf_counter() - t1:.1f} s')
    P = np.array(partial)                                               # (orders, 5, nT, nh)
    lnZ, eh, varh, m1, varm = [P[:, i] for i in range(5)]
    Tg = T[None, :, None]
    out = dict(C=varh / Tg ** 2, S=lnZ + eh / Tg, m=2 * m1, chi=varm / Tg)
    return out, {n: len(C[n]) for n in C}


D3 = [OPS[i] for i in (0, 1, 4, 5, 8, 9)]                 # the operations that keep up-triangles up


def tri_clusters(nmax):
    """{n: {canonical corners: lattice constant per site}} of clusters of n up-triangles (connected through shared sites)."""
    out = {1: {((0, 0),): 1}}
    for n in range(2, nmax + 1):
        cur = {}
        for c in out[n - 1]:
            s = set(c)
            for (a, b) in c:
                for da, db in NEIGH:
                    q = (a + da, b + db)
                    if q not in s:
                        cf, L = canon(list(s | {q}), D3)
                        cur[cf] = L
        out[n] = cur
    return out


def tri_hamiltonian(c):
    """(number of sites, bonds) of a cluster of up-triangles given by its corners: the three bonds of every triangle."""
    sites, B = [], []
    for (a, b) in c:
        idx = []
        for v in ((a, b), (a + 1, b), (a, b + 1)):
            if v not in sites:
                sites.append(v)
            idx.append(sites.index(v))
        B += [(idx[0], idx[1]), (idx[0], idx[2]), (idx[1], idx[2])]
    return len(sites), B


def run_reference_triangle(nmax, alpha, T, h, log=print):
    """The direct up-triangle expansion (order 0: one site; every cluster subtracts its sites and its connected proper
    subsets of triangles)."""
    Ps = props(spectra(1, [], alpha), T, h); W = {}; total = Ps.copy(); partial = [total.copy()]
    C = tri_clusters(nmax)
    for n in range(1, nmax + 1):
        add = np.zeros_like(total)
        for c, L in C[n].items():
            ns, B = tri_hamiltonian(list(c))
            w = props(spectra(ns, B, alpha), T, h) - ns*Ps
            if n > 1:
                for s_, mult in connected_subsets(list(c), D3).items():
                    w -= mult*W[s_]
            W[c] = w; add += L*w
        total = total + add; partial.append(total.copy())
        log(f'triangle order {n}: {len(C[n])} clusters')
    P = np.array(partial)
    lnZ, eh, varh, m1, varm = [P[:, i] for i in range(5)]
    Tg = T[None, :, None]
    return dict(C=varh/Tg**2, S=lnZ + eh/Tg, m=2*m1, chi=varm/Tg), {0: 1, **{n: len(C[n]) for n in C}}


# ------------------------------------------------------------------ bond disorder (up-triangle expansion)
DISORDER_DRAWS = {2: 4096, 3: 4096, 4: 4096, 5: 1024, 6: 512, 7: 64, 8: 32, 9: 16}


def _tri_masks(tri):
    """Connected non-empty subsets of the triangles tri (site triples; connected through shared sites) as bitmasks,
    by size, and for each one its connected proper subsets (indices into the list)."""
    n = len(tri); share = [[bool(set(tri[a]) & set(tri[b])) for b in range(n)] for a in range(n)]
    masks = []
    for m in range(1, 1 << n):
        bits = [k for k in range(n) if (m >> k) & 1]; seen = {bits[0]}; st = [bits[0]]
        while st:
            a = st.pop()
            for b in bits:
                if b not in seen and share[a][b]:
                    seen.add(b); st.append(b)
        if len(seen) == len(bits):
            masks.append(m)
    masks.sort(key=lambda m: (bin(m).count('1'), m)); pos = {m: i for i, m in enumerate(masks)}
    subs = [[pos[s] for s in masks[:i] if s & m == s] for i, m in enumerate(masks)]
    return masks, subs


def _mask_problem(tri, edges, m):
    """(sites, local bonds, global bond indices) of the sub-cluster of triangles in bitmask m (bonds 3k..3k+2 belong to
    triangle k)."""
    sites = sorted({v for k in range(len(tri)) if (m >> k) & 1 for v in tri[k]}); loc = {v: i for i, v in enumerate(sites)}
    gid = [3*k + j for k in range(len(tri)) if (m >> k) & 1 for j in range(3)]
    return len(sites), [(loc[int(edges[g][0])], loc[int(edges[g][1])]) for g in gid], gid


def _site_props(T, h):
    return props({-0.5: np.zeros(1), 0.5: np.zeros(1)}, T, h)


def _props_batch(entries, Jz_tab, Jxy_tab, T, h):
    """Properties (len(entries), 5, nT, nh) of the problems [(nsites, local bonds, colour of each bond)] with couplings
    Jz_tab[c - 1], Jxy_tab[c - 1]."""
    from threadpoolctl import threadpool_limits
    lib = _lib(); K = len(entries); nT, nh = len(T), len(h)
    nv = np.ascontiguousarray(np.array([e[0] for e in entries], np.int32))
    eoff = np.zeros(K + 1, np.int64); eoff[1:] = np.cumsum([len(e[1]) for e in entries])
    ed = np.ascontiguousarray(np.array([x for e in entries for b in e[1] for x in b] or [0, 0], np.int32))
    col = np.ascontiguousarray(np.array([c for e in entries for c in e[2]] or [1], np.int32))
    Jz_tab = np.ascontiguousarray(Jz_tab, np.float64); Jxy_tab = np.ascontiguousarray(Jxy_tab, np.float64)
    MH = int(nv.max())//2 + 1; mom = np.zeros(K*MH*nT*3)
    with threadpool_limits(limits=1, user_api='blas'):
        info = lib.nlce_moments(K, _ptr(nv, ctypes.c_int), _ptr(eoff, ctypes.c_long), _ptr(ed, ctypes.c_int), _ptr(col, ctypes.c_int),
                                _ptr(Jz_tab, ctypes.c_double), _ptr(Jxy_tab, ctypes.c_double), nT, _ptr(T, ctypes.c_double), MH,
                                _ptr(mom, ctypes.c_double), _dsyevd(), _threads_for(int(nv.max())))
    assert info == 0, f'LAPACK dsyevd info {info}'
    out = np.zeros(K*5*nT*nh)
    lib.nlce_props(K, _ptr(nv, ctypes.c_int), MH, nT, _ptr(T, ctypes.c_double), nh, _ptr(h, ctypes.c_double),
                   _ptr(mom, ctypes.c_double), _ptr(out, ctypes.c_double))
    return out.reshape(K, 5, nT, nh)


def _quantities(W, T):
    """(..., 5, nT, nh) extensive sums -> (..., 4, nT, nh): C, S, m, chi per site."""
    Tg = T[:, None]
    return np.stack([W[..., 2, :, :]/Tg**2, W[..., 0, :, :] + W[..., 1, :, :]/Tg, 2*W[..., 3, :, :], W[..., 4, :, :]/Tg], axis=-3)


def disorder_weights(X, u, alpha, sigmas, T, h, U, Jz=1.0, max_entries=6000):
    """Weights W(g; delta) of graph u of the up-triangle expansion for base draws U (nd x nbonds, uniform in [-1, 1];
    bond b of the graph gets J_z (1 + sqrt(3) sigma U_b) [S^z S^z + alpha (S^x S^x + S^y S^y)]): array
    (len(sigmas), nd, 4, nT, nh) of C, S, m, chi.  The graph and every connected proper sub-cluster (subset of its
    triangles, and its sites) are solved with the same bond values, and W follows by inclusion-exclusion draw by draw."""
    tri = _graph_triangles(X, u); edges = np.asarray(X['edges'][2*X['eoff'][u]:2*X['eoff'][u+1]]).reshape(-1, 2)
    masks, subs = _tri_masks(tri); probs = [_mask_problem(tri, edges, m) for m in masks]
    ns = np.array([p[0] for p in probs], float); Ps = _site_props(T, h)
    nsig, nd = len(sigmas), len(U); nm = len(masks); nT, nh = len(T), len(h)
    out = np.zeros((nsig, nd, 4, nT, nh))
    step = max(1, max_entries//(nsig*nm))
    for d0 in range(0, nd, step):
        Ud = U[d0:d0+step]; nb = Ud.shape[1]
        w = 1.0 + math.sqrt(3.0)*np.asarray(sigmas, float)[:, None, None]*Ud[None, :, :]     # (nsig, nd', nbonds)
        Jz_tab = (Jz*w).ravel(); Jxy_tab = (Jz*alpha*w).ravel()
        entries = []
        for si in range(nsig):
            for di in range(len(Ud)):
                base = (si*len(Ud) + di)*nb
                for nsites, lb, gid in probs:
                    entries.append((nsites, lb, [base + g + 1 for g in gid]))
        P = _props_batch(entries, Jz_tab, Jxy_tab, T, h).reshape(nsig, len(Ud), nm, 5, nT, nh)
        W = np.empty_like(P)
        for i in range(nm):
            W[:, :, i] = P[:, :, i] - ns[i]*Ps
            for j in subs[i]:
                W[:, :, i] -= W[:, :, j]
        out[:, d0:d0+len(Ud)] = _quantities(W[:, :, -1], T)
    return out


def run_disorder(nmax, alpha, sigmas, T, h, draws=None, seed=20261208, antithetic=True, gl=12, Jz=1.0, log=print, cache=True,
                 store=None, deadline=None, chunk=16, part=None):
    """Disorder-averaged up-triangle expansion of the XXZ model with random bonds J_z (1 + delta_b), delta_b uniform in
    [-sqrt(3) sigma, sqrt(3) sigma] (mean 0, standard deviation sigma), for every sigma in sigmas with the same base draws.
    Order 0: one site; order 1 (one triangle): Gauss-Legendre with gl points per bond (exact averages); order n >= 2:
    draws[n] base draws per graph (default DISORDER_DRAWS), each with its mirror -u when antithetic.  Every draw gives
    the weight of the graph by inclusion-exclusion over its own sub-clusters with the same bond values; the weights are
    averaged over draws, and P/N through order n = sum over graphs of order <= n of L(g) <W(g)>.
    Returns dict: T, h, sigmas, 'mean' and 'se' (len(sigmas), orders 0..nmax, 4, nT, nh) for C, S, m, chi partial sums
    (se: standard error of the draw averages, graphs independent), 'draws' per order, and per-graph means.
    store: a directory that keeps, per graph, the running sums over the draws done so far (chunk draws at a time), so an
    interrupted run continues where it stopped; deadline: time.time() after which no new chunk starts (the call then
    returns None and the stored sums stay for the next call); part = (i, n) with store: work only on the graphs of orders
    >= 2 whose rank in decreasing cost (order, sites) is i modulo n, then return None (several jobs at once; a last call
    without part sums everything from the store)."""
    T = np.ascontiguousarray(np.asarray(T, np.float64)); h = np.ascontiguousarray(np.asarray(h, np.float64))
    draws = {**DISORDER_DRAWS, **(draws or {})}
    X = expansion(nmax, cache=cache, log=log, kind='triangle')
    K = len(X['order']); nsig, nT, nh = len(sigmas), len(T), len(h)
    mean = np.zeros((nsig, nmax + 1, 4, nT, nh)); var = np.zeros_like(mean)
    gmean = np.zeros((K, nsig, 4, nT, nh))
    gmean[0] = _quantities(_site_props(T, h), T)[None]
    mean[:, 0] = gmean[0]
    xg, wg = np.polynomial.legendre.leggauss(gl); wg = wg/2.0
    mine = None
    if part is not None:
        assert store, 'part needs store'
        rank = sorted((u for u in range(1, K) if X['order'][u] >= 2), key=lambda u: (-int(X['order'][u]), -int(X['nsites'][u]), u))
        mine = {u for k, u in enumerate(rank) if k % part[1] == part[0]}
    for u in range(1, K):
        n = int(X['order'][u]); t0 = time.perf_counter(); nb = 3*n
        if mine is not None and u not in mine:
            continue
        if n == 1:
            U = np.array(list(itertools.product(xg, repeat=3))); pw = np.prod(np.array(list(itertools.product(wg, repeat=3))), axis=1)
            Wd = disorder_weights(X, u, alpha, sigmas, T, h, U, Jz)
            m_ = np.einsum('d,sd...->s...', pw, Wd); v_ = np.zeros_like(m_); nd = len(U)
        else:
            nd = draws[n]
            U = np.random.default_rng([seed, n, u]).uniform(-1.0, 1.0, (nd, nb))
            f = None
            if store:
                key = hashlib.sha1(json.dumps([nmax, alpha, list(map(float, sigmas)), T.tolist(), h.tolist(), seed, antithetic, Jz,
                                               int(u), nd]).encode()).hexdigest()[:12]
                f = os.path.join(store, f'disorder_n{n}_g{u}_{key}.npz')
            S1 = np.zeros((nsig, 4, nT, nh)); S2 = np.zeros_like(S1); K0 = None; done = 0     # sums of x - K0 (K0: first sample)
            if f and os.path.exists(f):
                z = np.load(f); S1, S2, K0, done = z['S1'], z['S2'], z['K0'], int(z['done'])
            while done < nd:
                if deadline is not None and time.time() > deadline:
                    log(f'disorder NLCE: deadline reached at order {n} graph {u} ({done}/{nd} draws); sums kept in {f}')
                    return None
                Uc = U[done:done + chunk]
                Wd = disorder_weights(X, u, alpha, sigmas, T, h, Uc, Jz)
                if antithetic:
                    Wd = 0.5*(Wd + disorder_weights(X, u, alpha, sigmas, T, h, -Uc, Jz))
                if K0 is None:
                    K0 = Wd[:, 0].copy()
                dW = Wd - K0[:, None]
                S1 += dW.sum(axis=1); S2 += (dW*dW).sum(axis=1); done += len(Uc)
                if f:
                    os.makedirs(store, exist_ok=True); tmp = f'{f}.{os.getpid()}.npz'
                    np.savez(tmp, S1=S1, S2=S2, K0=K0, done=done); os.replace(tmp, f)
            m_ = K0 + S1/nd; v_ = np.maximum(S2 - S1*S1/nd, 0.0)/(nd*(nd - 1)) if nd > 1 else np.zeros_like(S1)
        if mine is not None:
            log(f'disorder NLCE order {n} graph {u}: {nd} draws done ({time.perf_counter()-t0:.1f} s)'); continue
        gmean[u] = m_; L = float(X['L'][u])
        mean[:, n] += L*m_; var[:, n] += L*L*v_
        log(f'disorder NLCE order {n} graph {u}: {nd} draws{" x 2 (antithetic)" if antithetic and n > 1 else ""}, '
            f'{time.perf_counter()-t0:.1f} s')
    if mine is not None:
        return None
    return dict(T=T, h=h, sigmas=list(sigmas), mean=np.cumsum(mean, axis=1), se=np.sqrt(np.cumsum(var, axis=1)),
                order_mean=mean, order_se=np.sqrt(var), draws={1: f'Gauss-Legendre {gl}^3', **{n: draws[n] for n in range(2, nmax + 1)}},
                graph_mean=gmean, antithetic=antithetic, seed=seed)


def wynn(S):
    """Wynn's epsilon algorithm on partial sums S[0..n-1] (axis 0, elementwise); returns eps_{2l}^{(k)} of the highest
    even column, the estimate that uses the last partial sums.  Columns with a zero difference keep the previous estimate."""
    S = np.asarray(S, float); n = len(S)
    if n < 3:
        return S[-1].copy()
    prev = np.zeros((n + 1,) + S.shape[1:]); cur = S.copy(); best = S[-1].copy(); j = 0
    while len(cur) > 1:
        d = cur[1:] - cur[:-1]
        with np.errstate(divide='ignore', invalid='ignore'):
            nxt = prev[1:len(cur)] + 1.0 / d
        prev, cur = cur, nxt; j += 1
        if j % 2 == 0:
            ok = np.isfinite(cur[-1])
            best = np.where(ok, cur[-1], best)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('nmax', type=int); ap.add_argument('alpha', type=float); ap.add_argument('--out', required=True)
    ap.add_argument('--T', default='0.05:20:80', help='LO:HI:N geometric grid; several grids joined by commas are merged '
                    '(e.g. 0.05:20:80,0.1:1:160)'); ap.add_argument('--h', default='0:9:25')
    ap.add_argument('--no-cache', action='store_true', help='do not read or write the cached expansion (EDC_CACHE/nlce/)')
    ap.add_argument('--reference', action='store_true', help='the direct per-cluster implementation (slow; for checks)')
    ap.add_argument('--kind', default='site', choices=KINDS_NLCE, help='site expansion (orders 1..NMAX) or up-triangle expansion (orders 0..NMAX triangles)')
    ap.add_argument('--disorder', default='', metavar='S1,S2,..',
                    help='up-triangle expansion with random bonds J_z (1 + sqrt(3) sigma u_b) for these sigmas (run_disorder); ALPHA on all bonds')
    ap.add_argument('--draws', default='', metavar='n:count,..', help='--disorder: base draws per graph of order n (default DISORDER_DRAWS)')
    ap.add_argument('--draw-seed', type=int, default=20261208); ap.add_argument('--no-antithetic', action='store_true')
    ap.add_argument('--store', default='', help='--disorder: directory for the running sums per graph (restartable)')
    ap.add_argument('--max-seconds', type=float, default=0.0, help='--disorder: start no new chunk of draws after this many seconds (exit 3)')
    ap.add_argument('--part', default='', metavar='i/n', help='--disorder with --store: only the graphs of part i of n (exit 4 when they are done)')
    a = ap.parse_args()
    T = np.unique(np.concatenate([np.geomspace(float(lo), float(hi), int(n)) for lo, hi, n in (g.split(':') for g in a.T.split(','))]))
    lo, hi, n = a.h.split(':'); h = np.linspace(float(lo), float(hi), int(n))
    log = lambda *x: print(*x, file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    if a.disorder:
        assert a.kind == 'triangle', '--disorder needs --kind triangle'
        sig = [float(v) for v in a.disorder.split(',')]
        dr = {int(k): int(v) for k, v in (p_.split(':') for p_ in a.draws.split(','))} if a.draws else None
        pt = tuple(int(v) for v in a.part.split('/')) if a.part else None
        dl = (time.time() + a.max_seconds) if a.max_seconds else None
        R = run_disorder(a.nmax, a.alpha, sig, T, h, draws=dr, seed=a.draw_seed, antithetic=not a.no_antithetic, log=log,
                         cache=not a.no_cache, store=a.store or None, deadline=dl, part=pt)
        if R is None:
            if pt and (dl is None or time.time() < dl):
                log(f'part {a.part}: all its graphs done'); sys.exit(4)
            log('incomplete: run again with the same arguments to continue'); sys.exit(3)
        Q = ('C', 'S', 'm', 'chi')
        out = dict(kind='triangle-disorder', nmax=a.nmax, alpha=a.alpha, sigmas=sig, T=T.tolist(), h=h.tolist(),
                   draws={str(k): v for k, v in R['draws'].items()}, draw_seed=a.draw_seed, antithetic=R['antithetic'],
                   note='per sigma: partial sums through orders 0..NMAX (mean over draws) and their standard errors; '
                        'order_mean/order_se: the contribution of each order alone',
                   per_sigma={str(s_): dict(orders={k: R['mean'][i, :, q].tolist() for q, k in enumerate(Q)},
                                            se={k: R['se'][i, :, q].tolist() for q, k in enumerate(Q)},
                                            order_mean={k: R['order_mean'][i, :, q].tolist() for q, k in enumerate(Q)},
                                            order_se={k: R['order_se'][i, :, q].tolist() for q, k in enumerate(Q)})
                              for i, s_ in enumerate(sig)},
                   seconds=round(time.perf_counter() - t0, 1))
        json.dump(out, open(a.out, 'w'))
        return
    if a.reference:
        res, counts = (run_reference if a.kind == 'site' else run_reference_triangle)(a.nmax, a.alpha, T, h, log=log); topo = None
    else:
        res, counts = run(a.nmax, a.alpha, T, h, log=log, cache=not a.no_cache, kind=a.kind)
        if not a.no_cache:
            X = expansion(a.nmax, log=lambda *x: None, kind=a.kind); om = int(X['omin'])
            topo = {om + k: int(v) for k, v in enumerate(X['topological'])}
        else:
            topo = None
    out = dict(kind=a.kind, nmax=a.nmax, alpha=a.alpha, T=T.tolist(), h=h.tolist(), counts=counts,
               orders={k: v.tolist() for k, v in res.items()},
               wynn={k: wynn(v).tolist() for k, v in res.items()})
    if topo:
        out['graphs'] = topo
    out['seconds'] = round(time.perf_counter() - t0, 1)
    json.dump(out, open(a.out, 'w'))


if __name__ == '__main__':
    main()
