"""Former file name of edc_dmrg_devmove (renamed 2026-11-28 with the versions: gpu-v3 -> dmrg-move, gpu-v3d -> dmrg-factor).
Kept so that existing scripts and copies keep working: importing this module returns edc_dmrg_devmove itself."""
import sys, importlib
sys.modules[__name__] = importlib.import_module('edc_dmrg_devmove')
