import itertools, numpy as np, scipy.sparse as sp
def sector(N, bonds, n):
    states = list(itertools.combinations(range(N), n)); index = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []; diag = np.zeros(len(states))
    for a, s in enumerate(states):
        S = set(s)
        for i, j in bonds:
            di, dj = i in S, j in S
            if di == dj: diag[a] += 0.25
            else:
                diag[a] -= 0.25
                t = tuple(sorted((S - {i if di else j}) | {j if di else i}))
                rows.append(index[t]); cols.append(a); vals.append(0.5)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),)*2) + sp.diags(diag)
    return H
