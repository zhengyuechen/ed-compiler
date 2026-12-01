#!/usr/bin/env python3
"""v3gr2 with ONE change (2026-11-24): the slabs S^L and S^R of a Product share one block of device memory.

A product with the effective Hamiltonian (edc_dmrg_gpu.Product.apply, edc_dmrg_gpu3g.ProductG.apply) runs in this order:
    sl_build writes S^L  ->  left matrix products read S^L (O_i += GL_i S^L_i)  ->  m2u
    sr_build writes S^R  ->  right matrix products read S^R (oU_j += S^R_j GR_j)  ->  hr_add, u2m_add
S^L is not read after the left products and S^R is written in full by sr_build before it is read (the kernel is launched
over all SR.size elements), so the two can live in the same block of max(|S^L|, |S^R|) numbers.  The moves use one slab
each from a fresh build (move_right: sr_build then S^R; move_left: sl_build then S^L; edc_dmrg_gpu3).  Kernels, matrix
products, their order and the Krylov solve are those of v3gr2; the views S^L_i, S^R_j keep their sizes and shapes, only
their addresses change.  All kernels and cuBLAS calls of a Product go to one stream in program order.

What it saves: min(|S^L|, |S^R|) per Product.  On YC8 the two slabs are 11.2 n each for the largest tensor n against 40 n
for the Krylov reserve and ~70 n at the peak of a solve: about one sixth of the peak.

    eng = DMRGGPU3g1slab(model, nup, K, seed=0)       everything else as edc_dmrg_gpu3gr.DMRGGPU3gr

Check without a GPU: bench/dmrg_gpu/check_shared_slab.py (identical sweeps, tensors and solve records against v3gr2 on the
kernel emulation; the grouped cuBLAS path needs a GPU run)."""
import cupy as cp
import edc_dmrg_grouped as e3g
import edc_dmrg_groupedlog as e3gr


class ProductG1slab(e3g.ProductG):
    def _slabs(self, nl, nr):
        buf = cp.empty(max(nl, nr))
        return buf[:nl], buf[:nr]


class DMRGGPU3g1slab(e3gr.DMRGGPU3gr):
    version = 'dmrg-shared-slab'; product_cls = ProductG1slab
