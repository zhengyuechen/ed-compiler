import json, glob, sys, numpy as np
for N in (116, 140):
    fs = sorted(glob.glob(f'{sys.argv[1]}/p{N}_*.json')); S = [f for f in fs if '_S_B_' in f]
    if not S: print(N, 'no singlet yet'); continue
    rs = json.load(open(S[0]))['runs'][0]; ES = rs['E']; es = [x['E'] for x in rs['sweeps']]; print(f'===== {N} spins: singlet E {ES:.7f}, sweeps {len(es)}, last change {es[-1]-es[-2]:+.1e}, rows keys {list(rs.keys())[:6]}')
    rr = rs.get('rows') or []
    if rr: print('   singlet ring energies', ' '.join(f"{q['E']:.3f}" for q in rr if q['kind'] == 'ring'))
    for f in fs:
        if f in S: continue
        r = json.load(open(f))['runs'][0]; z = np.array(r['layer_sz']); n = len(z); e = [x['E'] for x in r['sweeps']]; sizes = np.array([8 if l % 2 == 0 else 4 for l in range(n)]); m = (n - 1)//2
        pk = np.argsort(z)[-3:][::-1]; half = n//2; cap = r['sweeps'][-1]
        print(f"  {f.split('/')[-1][5:-13]:12s} Sz {r['Sz']} K {r['K']}  E {r['E']:.7f}  gap {r['E']-ES:.6f}  sweeps {len(e)} last {e[-1]-e[-2]:+.1e}  left/right of the middle layer {z[:m].sum():.3f}/{z[m+1:].sum():.3f} (middle {z[m]:+.3f})  peaks {[(int(p), min(int(p), n-1-int(p)), round(float(z[p]), 3)) for p in pk]}")
        print('      ', ' '.join(f'{x:+.3f}' for x in z))
