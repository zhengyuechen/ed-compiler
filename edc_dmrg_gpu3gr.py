"""Former file name of edc_dmrg_groupedlog (renamed 2026-11-28 with the versions: gpu-v3gr2 -> dmrg-grouped-log).
Kept so that existing scripts and copies keep working: importing this module returns edc_dmrg_groupedlog itself."""
import sys, importlib
sys.modules[__name__] = importlib.import_module('edc_dmrg_groupedlog')
