# Shared S^L / S^R block (edc_dmrg_gpu3g1slab; engine v3g_1slab) against v3gr2 on one H100. Outside audit of device memory, 2026-11-24.
# 1. 32 spins, D = 400: products and the full schedule, shared against separate blocks, grouped cuBLAS calls.
# 2. 104 spins, K = 1 triplet A from D = 2400 to D = 3200 (the state with 139 out-of-memory fallbacks in a test run), with the
#    shared block (saved) and, in a separate process, with v3gr2 as in a test run (there A ran second in one process after B).
mkdir -p $W/out/s4slab $W/states/s4slab
# 0. The hook Product._slabs in the default path (coordinator's request): cls=gr from the folder frozen before the hook (v3gv) and from this folder, same saved state.
$S new 3 4 400 $W/out/s4slab/hook_src_$J.json sz=1 K=1 start=A seed=0 save=$W/out/s4slab
$P $D/dmrg_gpu/v3gv/explore/kagome_gap/stage4.py $D/dmrg_gpu/v3gv cont 3 4 400 $W/out/s4slab/hook_pre_$J.json $W/out/s4slab/hook_src_${J}_Sz1_K1_A0.npz fixed=3
$S cont 3 4 400 $W/out/s4slab/hook_post_$J.json $W/out/s4slab/hook_src_${J}_Sz1_K1_A0.npz fixed=3
$S cont 3 4 400 $W/out/s4slab/hook_1slab_$J.json $W/out/s4slab/hook_src_${J}_Sz1_K1_A0.npz fixed=3 cls=1slab
$P -c "import json,sys; R=[json.load(open(f))['runs'][0] for f in sys.argv[1:]]; a=R[0]; [print(n, 'max |dE| per sweep', max(abs(x['E']-y['E']) for x,y in zip(a['sweeps'],b['sweeps'])), 'max |d layer Sz|', max(abs(x-y) for x,y in zip(a['layer_sz'],b['layer_sz'])), 'k identical', [x['k'] for x in a['reslog']]==[x['k'] for x in b['reslog']], 'max residual diff / tolerance', max(abs(x['residual']-y['residual'])/x['tolerance'] for x,y in zip(a['reslog'],b['reslog']))) for n,b in (('hook check, gr after - gr before:',R[1]),('1slab - gr before:',R[2]))]" $W/out/s4slab/hook_pre_$J.json $W/out/s4slab/hook_post_$J.json $W/out/s4slab/hook_1slab_$J.json
$P $V/bench/dmrg_gpu/check_shared_slab.py 3 4 400 1 1 $W/out/s4slab/check32_$J.json
$S cont 9 4 3200 $W/out/s4slab/m104_K1A_1slab_$J.json $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz ladders=2 cls=1slab save=$W/states/s4slab
$S cont 9 4 3200 $W/out/s4slab/m104_K1A_gr_$J.json $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz ladders=2 cls=gr
