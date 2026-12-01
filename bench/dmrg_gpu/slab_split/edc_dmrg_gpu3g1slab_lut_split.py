"""The existing nine-stage observer wrapped around the opt-in LUT product."""
from edc_dmrg_gpu3g1slab_lut import ProductG1slabLUT, ProductG1slabLUTDev
from edc_dmrg_gpu3g1slab_split import SplitProduct, SplitEngine, split_rows


class SplitLUTProduct(SplitProduct, ProductG1slabLUT):
    """MRO: SplitProduct -> LUT product -> shared-slab product.

    Reuse both apply and _t observers verbatim; no copied stage arithmetic.
    """
    def __init__(self, eng, r, prof):
        super().__init__(eng, r, prof)
        self.sample['lut_bytes'] = self.lut_bytes
        self.sample['lut_utilisation'] = self.lut_utilisation


class SplitLUTEngine(SplitEngine):
    version = 'gpu-v3gr2-1slab-lut-split'
    product_cls = SplitLUTProduct


class SplitLUTDevProduct(SplitLUTProduct, ProductG1slabLUTDev):
    """Same observer and sample fields, with the device table step."""
    pass


class SplitLUTDevEngine(SplitLUTEngine):
    version = 'gpu-v3gr2-1slab-lutdev-split'
    product_cls = SplitLUTDevProduct
