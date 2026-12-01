"""Former file name of edc_dmrg_devenv (renamed 2026-11-28 with the versions: gpu-v1t -> dmrg-threads, gpu-v2 -> dmrg-env).
Kept so that existing scripts and copies keep working: importing this module returns edc_dmrg_devenv itself."""
import sys, importlib
sys.modules[__name__] = importlib.import_module('edc_dmrg_devenv')
