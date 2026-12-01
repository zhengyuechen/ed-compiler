"""Check a full single-slab schedule with the repository's NumPy backend.

Run with EDC_TREE pointing to a copy of 5af17cc, and this directory on
PYTHONPATH next to the tree and its bench/dmrg_gpu/fakecupy directory.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

import cupy as cp
import edc_dmrg_gpu3g as grouped

if hasattr(cp.cuda, "device"):
    raise RuntimeError("Use this test with bench/dmrg_gpu/fakecupy")
grouped._LIB = False
if not hasattr(cp.cuda, "memory"):
    cp.cuda.memory = type("memory", (), dict(OutOfMemoryError=MemoryError))
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: {0}

driver = Path(__file__).resolve().with_name("accept_run.py")
with tempfile.TemporaryDirectory() as work:
    results = []
    for variant in ("1slab", "1slabsplit"):
        out = Path(work, variant + ".json")
        cp.random.seed(0)
        sys.argv = [str(driver), "2", "3", "48", "8", "0", variant, "0", str(out)]
        runpy.run_path(str(driver), run_name="__main__")
        results.append(json.loads(out.read_text()))
base, split = results
for key in ("E", "E_rayleigh_final", "true_residual_final", "products", "largest_bond"):
    assert base["summary"][key] == split["summary"][key], key
assert [(r["E"], r["products"]) for r in base["sweeps"]] == [(r["E"], r["products"]) for r in split["sweeps"]]
rows = split["slab_split"]
calls = sum(r["calls"] for r in rows)
assert calls == split["summary"]["products"] == sum(r["k"] for r in split["reslog"])
assert any(len(r["visits"]) > 1 for r in rows)
for sw in split["sweeps"]:
    group = [r for r in rows if r["sweep"] == sw["sweep"]]
    assert sum(r["calls"] for r in group) == sw["products"]
    slab = sum(r["seconds"][k] for r in group for k in ("slab_sl", "slab_sr", "slab_hr"))
    assert abs(slab - sw["gpu"]["slab"]) < 1e-6
print(f'PASS: {len(split["sweeps"])} sweeps, {len(split["reslog"])} solves, {calls} products; trajectories and final residual identical.')

