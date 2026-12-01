"""Random-bond-sign null model for the particle-hole statistics on the standard 24-site torus (same pipeline as gutz2)."""
import sys, json, gutz2
out = []
for seed in [int(a) for a in sys.argv[1:]]:
    rec = gutz2.analyse('24', seed=seed, spectral=False); gutz2.show(rec); out.append(rec); json.dump(out, open('g2_null_24.json', 'w'), indent=1)
