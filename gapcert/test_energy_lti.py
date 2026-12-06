#!/usr/bin/env python3
"""Tests for gapcert/energy_lti.py and gapcert/verify_energy_lti.py."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gapcert import energy_lti, verify_energy_lti


def test_p9_c2_cert():
    res = energy_lti.build_and_solve("p9", "C2", max_sub=5, verbose=True)
    assert res["E_float_cert"] > -0.474 and res["E_float_cert"] <= -0.4386
    with tempfile.TemporaryDirectory() as tmp:
        cpath = os.path.join(tmp, "cert_p9_C2.json")
        energy_lti.write_certificate(res, cpath, margin=5e-6)
        ok = verify_energy_lti.verify(cpath)
        assert ok, "verify_energy_lti rejected p9 C2 certificate!"
    print("[PASS] test_p9_c2_cert")


if __name__ == "__main__":
    test_p9_c2_cert()
