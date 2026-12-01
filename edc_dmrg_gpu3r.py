"""Former file name of edc_dmrg_solvelog (renamed 2026-11-28 with the versions: gpu-v3r -> dmrg-solve-log).
Kept so that existing scripts and copies keep working: importing this module returns edc_dmrg_solvelog itself."""
import sys, importlib
sys.modules[__name__] = importlib.import_module('edc_dmrg_solvelog')
