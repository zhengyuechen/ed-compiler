"""Former file name of edc_dmrg_sharedslab (renamed 2026-11-28 with the versions: gpu-v3gr2-1slab -> dmrg-shared-slab).
Kept so that existing scripts and copies keep working: importing this module returns edc_dmrg_sharedslab itself."""
import sys, importlib
sys.modules[__name__] = importlib.import_module('edc_dmrg_sharedslab')
