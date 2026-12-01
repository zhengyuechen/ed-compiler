import json, numpy as np
T = json.load(open('szritz_152_K1_10.json')); n = T['names']; S = np.array(T['S']); k = len(n)
short = {'n152_K1_C_4704592_Sz1_K1_C0': 'P3 (stored lowest)', 'n152_K1_C_4704592_Sz1_K1_C0_M': "P3'", 'n152_K1_A_4704591_Sz1_K1_A0': 'N (stored)', 'n152_K1_A_4704591_Sz1_K1_A0_M': "N'",
         'p152_F_endL_4706247': 'F endL', 'p152_F_endR_4706248': 'F endR', 'p152_Fm_endL_4706249': 'Fm endL', 'p152_Fm_endR_4706250': 'Fm endR', 't152_F_4706065': 'F mid', 't152_K1C_4705887': 'C mid', 'len152_F_endL': 'start F endL'}
lab = [short[x] for x in n]; print('      ' + ' '.join(f'{l[:9]:>9s}' for l in lab))
for i in range(k): print(f'{lab[i][:18]:18s}' + ' '.join(f'{S[i, j]:+9.4f}' for j in range(k)))
old = [0, 1, 2, 3]
def w(idx, a): b = S[idx, a]; return float(b @ np.linalg.solve(S[np.ix_(idx, idx)], b))
for a in range(4, k):
    print(f'{lab[a]}: weight in the stored four (P3, P3\', N, N\') {100*w(old, a):.4f} %; largest |overlap| with {lab[int(np.argmax(np.abs(np.where(np.arange(k) == a, 0, S[a]))))]} = {np.abs(np.where(np.arange(k) == a, 0, S[a])).max():.5f}')
