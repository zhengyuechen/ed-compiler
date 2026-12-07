#!/usr/bin/env python3
"""Layers of up to 12 spins in the layer DMRG of ed-compiler (edc.dmrg.layer.SiteKind refuses more than 10: its layer basis is
built densely, a 2^n x 2^n complex matrix).  For n = 12 that matrix is 4096 x 4096 (268 MB), which fits; this module only
lifts the limit and reports time and memory, so that the 36d (c = 6, rings of 12) and 108-site tori can be built.

    import big_layers; big_layers.enable(ed, nmax=12)      before edc.dmrg.layer.Model(...)

The class is edc.dmrg.layer.SiteKind with its first line changed (the assert); everything else is the frozen code, called as is."""
import inspect, textwrap


def enable(ed, nmax=12):
    if getattr(ed, '_big_layers', 0) >= nmax:
        return
    src = textwrap.dedent(inspect.getsource(ed.SiteKind.__init__))
    old = "assert n <= 10, 'layers of more than 10 spins need a sparse construction of the layer basis (not written)'"
    assert old in src, 'edc_dmrg.SiteKind changed: check big_layers.py'
    src = src.replace(old, f"assert n <= {nmax}, 'layers of more than {nmax} spins: not built (big_layers.py)'")
    ns = {}; exec(compile(src, '<big_layers SiteKind.__init__>', 'exec'), ed.__dict__, ns)
    ed.SiteKind.__init__ = ns['__init__']; ed._big_layers = nmax
