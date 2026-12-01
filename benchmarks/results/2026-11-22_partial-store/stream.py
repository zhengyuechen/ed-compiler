import time, json, cupy as cp
def best(f, reps=6):
    b = 1e9
    for r in range(reps):
        cp.cuda.Device().synchronize(); t = time.perf_counter(); f(); cp.cuda.Device().synchronize()
        if r: b = min(b, time.perf_counter()-t)
    return b
n = 1 << 29                                   # 4.3 GB of doubles per array
x = cp.random.random(n); y = cp.empty_like(x); z = cp.random.random(n)
out = dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), gib_per_array=n*8/2**30)
t = best(lambda: cp.copyto(y, x)); out['copy_GB_per_s'] = 2*n*8/t/1e9             # read x, write y
add = cp.ElementwiseKernel('float64 a, float64 b', 'float64 c', 'c = a + 3.0 * b', 'triad')
t = best(lambda: add(x, z, y)); out['triad_GB_per_s'] = 3*n*8/t/1e9               # read x, z, write y
red = cp.ReductionKernel('float64 a', 'float64 s', 'a', 'a + b', 's = a', '0', 'rsum')
t = best(lambda: red(x)); out['read_sum_GB_per_s'] = n*8/t/1e9
m = 1 << 28
idx = cp.random.randint(0, n, m, dtype=cp.int64).astype(cp.uint32); w = cp.empty(m)
g = cp.ElementwiseKernel('raw float64 v, uint32 j', 'float64 o', 'o = v[j]', 'gather')
t = best(lambda: g(x, idx, w)); out['random_gathers_per_s'] = m/t; out['random_gather_useful_GB_per_s'] = m*(8+4+8)/t/1e9
idx2 = cp.sort(idx)
t = best(lambda: g(x, idx2, w)); out['sorted_gathers_per_s'] = m/t
print(json.dumps(out))
