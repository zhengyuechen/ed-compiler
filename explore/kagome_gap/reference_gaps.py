#!/usr/bin/env python3
"""Which of our kagome cylinders are the ones behind the quoted exact gaps?  Singlet-triplet gap E(S_z = 1) - E(S_z = 0)
of small YC cylinders (nearest neighbours, J = 1) from the product basis, for the end types the engine knows.
Quoted: 24 sites YC6 0.1871019564; 24 sites YC8 0.1969541356; 16 sites: lowest triplets at 0.4167492691.
Usage: reference_gaps.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_dmrg as ed
for c, Lx, tail in ((3, 3, False), (3, 2, True), (4, 2, True), (4, 2, False), (2, 3, False), (2, 2, True), (3, 2, False), (4, 3, False)):
    lat = ed.kagome_cylinder(Lx, c, tail=tail); N = lat.N
    if N > 26 and (c, Lx) != (4, 3):
        continue
    if N > 26:
        print(f'YC{2*c}, {Lx} rings{" + last layer" if tail else ""}: N = {N} (not solved here)'); continue
    b = lat.global_bonds(); e0 = ed.exact_levels(b, N, N//2); e1 = ed.exact_levels(b, N, N//2+1)
    print(f'YC{2*c}, {Lx} rings{" + last layer" if tail else ""}: N = {N}, E0 = {e0:.10f}, E(Sz=1) = {e1:.10f}, gap = {e1-e0:.10f}', flush=True)
