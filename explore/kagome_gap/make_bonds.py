#!/usr/bin/env python3
"""Bond list of a YC kagome cylinder of the engine as JSON for drivers that do not import it (block2 runs in its own
environment).  Sites are numbered layer by layer; "layers" gives the first site of every layer.
Usage: make_bonds.py c Lx [tail] > file.json"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_dmrg as ed
c, Lx = int(sys.argv[1]), int(sys.argv[2]); lat = ed.kagome_cylinder(Lx, c, tail='tail' in sys.argv)
print(json.dumps(dict(N=int(lat.N), c=c, Lx=Lx, name=lat.name, layers=[int(v) for v in lat.offset], bonds=[[int(i), int(j), float(J)] for i, j, J in lat.global_bonds()],
                      translation=[int(v) for v in lat.translation()])))
