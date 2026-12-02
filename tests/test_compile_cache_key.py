#!/usr/bin/env python3
"""The compiled-library cache key depends on the host (compiler command, CPU model and feature flags), so a library
built with -march=native on one CPU type is not loaded on another that shares the cache directory."""
import os, sys, tempfile
import edc

hk = edc.host_key()
assert ' '.join(edc.CC) in hk and len(hk) > len(' '.join(edc.CC)), hk
src = '#include <stdint.h>\nint64_t twice(int64_t x) { return 2 * x; }\n'
with tempfile.TemporaryDirectory() as d:
    edc.CACHE = d
    lib1, _, so1 = edc.compile_source(src, 'cachekey')
    lib1b, _, so1b = edc.compile_source(src, 'cachekey')          # same host: reused
    assert so1 == so1b
    edc._HOST_KEY = hk + '|other-cpu'                             # another CPU type: another library
    lib2, _, so2 = edc.compile_source(src, 'cachekey')
    assert so2 != so1 and os.path.exists(so1) and os.path.exists(so2)
    edc._HOST_KEY = hk
    import ctypes
    f = lib2.twice; f.restype = ctypes.c_int64; f.argtypes = [ctypes.c_int64]
    assert f(21) == 42
print('test_compile_cache_key: all checks passed')
