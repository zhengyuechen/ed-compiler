#!/usr/bin/env python3
"""Is exchanging the two ends an exact symmetry of the kagome YC cylinders with ring ends?  Tries layer l -> n-1-l with
y -> y + s or y -> -y + s (s in quarter cells) and keeps the maps under which every bond goes to a bond.  Run from the
repository root."""
import sys; sys.path.insert(0,'.')
import edc_dmrg as ed
from fractions import Fraction
for Lx,c in ((9,4),(5,4),(15,3),(11,3)):
    lat=ed.kagome_cylinder(Lx,c); n=len(lat.layers); off=lat.offset
    B={(min(a,b),max(a,b)) for a,b,J in lat.global_bonds()}
    pos={}
    for l,ys in enumerate(lat.layers):
        for i,y in enumerate(ys): pos[(l,y)]=off[l]+i
    found=[]
    for refl in (False,True):
        for k in range(4*c):
            s=Fraction(k,4); mp={}; ok=True
            for l,ys in enumerate(lat.layers):
                for i,y in enumerate(ys):
                    t=pos.get((n-1-l,((-y if refl else y)+s)%c))
                    if t is None: ok=False; break
                    mp[off[l]+i]=t
                if not ok: break
            if ok and {(min(mp[a],mp[b]),max(mp[a],mp[b])) for a,b in B}==B: found.append(('reflect y' if refl else 'shift y', str(s)))
    print(f'YC{2*c} Lx={Lx} N={lat.N}: end-exchange maps that keep every bond:',found)
