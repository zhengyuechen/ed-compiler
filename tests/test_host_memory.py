#!/usr/bin/env python3
"""edc.host_memory(): the memory the automatic choices may plan with is never above the physical memory and follows a
Slurm allocation (SLURM_MEM_PER_NODE, or SLURM_MEM_PER_CPU times the CPUs on the node; both in MB)."""
import os
import edc

keys = ('SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU', 'SLURM_CPUS_ON_NODE', 'SLURM_CPUS_PER_TASK')
saved = {k: os.environ.pop(k, None) for k in keys}
try:
    phys = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    base = edc.host_memory()
    assert 0 < base <= phys, (base, phys)
    os.environ['SLURM_MEM_PER_NODE'] = '1024'
    assert edc.host_memory() == min(base, 1024 << 20)
    os.environ['SLURM_MEM_PER_NODE'] = '0'                       # 0 means "all of the node's memory" to Slurm
    assert edc.host_memory() == base
    del os.environ['SLURM_MEM_PER_NODE']
    os.environ['SLURM_MEM_PER_CPU'] = '500'; os.environ['SLURM_CPUS_ON_NODE'] = '4'
    assert edc.host_memory() == min(base, 2000 << 20)
    os.environ['SLURM_MEM_PER_NODE'] = str(10**9)                # far above the node: the physical memory wins
    assert edc.host_memory() == base
finally:
    for k in keys:
        os.environ.pop(k, None)
        if saved[k] is not None:
            os.environ[k] = saved[k]
print('test_host_memory: all checks passed')
