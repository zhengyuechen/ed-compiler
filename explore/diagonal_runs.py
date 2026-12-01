#!/usr/bin/env python3
"""Structure of the stored connectivity in the as-built order (representatives sorted as integers).  (LOG section 61)
  block fill : entries per distinct (row // B, column // B) pair, B = 2, 4, 8
  runs       : an entry (r, c) continues a run if (r-1, c-1) is an entry with the same value code; mean run length, the share
               of entries in runs of length >= 4, >= 16, and the number of bytes per entry of a run-length format
               (8 bytes per run: 4-byte start column, 2-byte length, 2-byte value code)
Usage: diagonal_runs.py Lx Ly [kx ky irrep]   (k in units of 2 pi / L)"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, edc_lattice as el, edc_sub
Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); cl = el.Cluster((Lx, 0), (0, Ly))
if len(sys.argv) > 3:
    k = (2*math.pi*int(sys.argv[3])/Lx, 2*math.pi*int(sys.argv[4])/Ly); irrep = sys.argv[5]; flip = 0
else:
    k = (0.0, 0.0); irrep = 'A1'; flip = 1 if (cl.N//2) % 2 == 0 else -1
e = edc_sub.SubEngine(cl.j1j2(1.0), cl.N//2, cl, k, irrep, flip, device='cpu', stored=True)
st = e._st; n = e.dim; RP = np.asarray(st['RP']).astype(np.int64); c = np.asarray(st['JJ']).astype(np.int64); m = np.asarray(st['MM']).astype(np.int64)
r = np.repeat(np.arange(n, dtype=np.int64), np.diff(RP)); nnz = len(c)
out = dict(torus=f'{Lx}x{Ly}', k=[float(v) for v in k], irrep=irrep, real=bool(e.real), dim=int(n), entries=int(nnz), value_codes=int(len(st['VT'])))
out['block_fill'] = {str(B): float(nnz/len(np.unique((r//B)*((n+B)//B+1)+c//B))) for B in (2, 4, 8)}
key = ((c-r+n)*n+r)*1                                              # sort by diagonal, then row
o = np.argsort(key, kind='stable'); d, rr, mm = (c-r)[o], r[o], m[o]
cont = (d[1:] == d[:-1]) & (rr[1:] == rr[:-1]+1) & (mm[1:] == mm[:-1])
starts = np.flatnonzero(np.concatenate(([True], ~cont))); length = np.diff(np.concatenate((starts, [nnz])))
out['runs'] = dict(count=int(len(length)), mean_length=float(nnz/len(length)), share_len_ge4=float(length[length >= 4].sum()/nnz),
                   share_len_ge16=float(length[length >= 16].sum()/nnz), max_length=int(length.max()),
                   bytes_per_entry_runs=float(8*len(length)/nnz), bytes_per_entry_now=6.0)
cont2 = (d[1:] == d[:-1]) & (rr[1:] == rr[:-1]+1)                   # the same without the value-code condition
out['runs_any_value_mean_length'] = float(nnz/(1+np.count_nonzero(~cont2)))
print(json.dumps(out))
