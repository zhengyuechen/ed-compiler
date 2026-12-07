"""Final production comparison: layout plus measured native/fused batch choice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.ed.autolayout as auto
import edc.ed.glayout as gl
import edc.lattice.clusters as L
from edc.ed.batch_plan import choose_batched
from edc.ed.glayout_native import native_batch
from bench.ed.glayout_batch import old_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width', type=int, default=8)
    p.add_argument('--repeats', type=int, default=11)
    p.add_argument('--output', default='research/automatic_layout/execution_results.json')
    args = p.parse_args()
    if args.width < 1 or args.repeats < 1:
        p.error('positive width and repeats required')
    cl = L.LatticeCluster('kagome', (4, 0), (0, 2))
    model = cl.heisenberg(1., .2)
    start = time.perf_counter()
    cs = auto.analyze_candidates(model, 12, cl, (0., 0.), 'X0', 1)
    planning = time.perf_counter()-start
    baseline = next(c for c in cs if c['baseline'])
    selected = min((c for c in cs if c['eligible']), key=lambda c:c['estimated_cpu_traffic_bytes'])
    out = dict(model='kagome24 (4,0),(0,2), J1=1 J2=.2, nup12 k0 X0 flip+',
               R=args.width, repeats=args.repeats, affinity=sorted(os.sched_getaffinity(0)),
               omp_threads=os.environ.get('OMP_NUM_THREADS'),
               blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
               layout_planning_seconds=planning, engine_setup_seconds={},
               layout_parts={}, batch_selection={}, results={},
               scope='two-stage choice, not global joint optimization; resident warm full-batch timings; setup, layout search, and batch pilot overhead reported separately; same symmetry subspace but different compact bases',
               implementation_sha256={name:hashlib.sha256(((Path(__file__).resolve().parents[2]/'src'/name) if (Path(__file__).resolve().parents[2]/'src'/name).exists() else (Path(__file__).resolve().parents[2]/name)).read_bytes()).hexdigest()
                                      for name in ('edc/ed/glayout.py','edc/ed/autolayout.py','edc/ed/glayout_native.py','edc/ed/batch_plan.py')})
    functions={}
    rng=np.random.default_rng(613)
    X=Y=None
    for name,c in [('default',baseline),('selected',selected)]:
        start=time.perf_counter()
        e=gl.LayoutEngine(model,12,cl,(0.,0.),'X0',1,parts=c['parts'])
        out['engine_setup_seconds'][name]=time.perf_counter()-start
        out['layout_parts'][name]=e.parts
        if X is None:
            X=rng.standard_normal((e.dim,args.width))
            Y=np.empty_like(X)
            out['dimension']=e.dim
        chosen,report=choose_batched(e,args.width,repeats=7,sample_seconds=.02,time_budget_seconds=2.)
        out['batch_selection'][name]=report
        ref=np.empty_like(X)
        old_batch(e,args.width)(X,ref)
        modes=[('loop',old_batch(e,args.width)),('native',native_batch(e,args.width)),
               ('fused',e.batched(args.width)),('chosen',chosen)]
        for mode,fn in modes:
            fn(X,Y)
            err=float(np.max(np.abs(Y-ref)))
            assert err < 1e-11
            key=name+'_'+mode
            functions[key]=fn
            out['results'][key]=dict(maximum_absolute_error=err,samples_seconds=[],
                                     required_additional_buffer_bytes=int(fn.workspace_bytes),
                                     native_metadata_bytes=getattr(fn,'metadata_bytes',None))
    batches={}
    for key,fn in functions.items():
        start=time.perf_counter(); fn(X,Y)
        sec=max(time.perf_counter()-start,1e-7)
        batches[key]=max(1,min(100,int(.06/sec)))
    order=list(functions)
    for repeat in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            start=time.perf_counter()
            for _ in range(batches[key]): functions[key](X,Y)
            out['results'][key]['samples_seconds'].append((time.perf_counter()-start)/batches[key])
    for key,row in out['results'].items():
        samples=row['samples_seconds']
        row.update(median_seconds=float(np.median(samples)),min_seconds=min(samples),
                   max_seconds=max(samples),calls_per_sample=batches[key])
    reference=out['results']['default_loop']['median_seconds']
    for row in out['results'].values(): row['speedup_vs_default_loop']=reference/row['median_seconds']
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(choices={name:r['selected_strategy'] for name,r in out['batch_selection'].items()},
                          results={name:{k:v for k,v in r.items() if k!='samples_seconds'} for name,r in out['results'].items()})),flush=True)


if __name__ == '__main__':
    main()
