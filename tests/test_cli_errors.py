#!/usr/bin/env python3
"""Model-language input checks: what the language does not define, or the chosen solve path does not use, stops the run
with its line; every example still parses; a request the path supports (levels=2) is met."""
import glob
import numpy as np
import edc.cli as cli

BASE = dict(lattice='lattice kagome a1=2,0 a2=0,2', couplings='couplings J1=1 J2=0.2', sector='sector Sz=0 k=0,0 irrep=X0', solve='solve device=cpu')


def text(**change):
    """The base model with some of its lines replaced (a line set to None is left out)."""
    return '\n'.join(v for v in dict(BASE, **change).values() if v) + '\n'


def refused(src, *parts):
    """The message of the SpecError that src raises; it has to contain every one of parts."""
    try:
        cli.parse(src)
    except cli.SpecError as err:
        assert all(p in str(err) for p in parts), (str(err), parts)
        return str(err)
    raise AssertionError('accepted: ' + src)


# the case that started this: one more character, and the second-neighbour bonds were gone without a word
refused(text(couplings='couplings J1=1 J22=0.2'), 'line 2', "'J22'", "did you mean 'J2'")
spec = cli.parse(text()); kind, cl = cli.cluster(spec)
assert len(cli.spin_model(spec, kind, cl).bonds) == 48 and len(cli.spin_model(cli.parse(text(couplings='couplings J1=1')), kind, cl).bonds) == 24

for change, parts in ((dict(couplings='couplings J1=1 j2=0.2'), ('line 2', "did you mean 'J2'")),
                      (dict(couplings='couplings J1=1 J2 = 0.2'), ('line 2', 'word in `couplings`')),
                      (dict(couplings='couplings J1=1 J2= 0.2'), ('line 2', 'not key=value')),
                      (dict(couplings='couplings J1=1 J2=0.2 J2=0.3'), ('line 2', 'given twice')),
                      (dict(couplings='couplings J1=1 J2=0.2x'), ('line 2', 'could not convert')),
                      (dict(sector='sector sz=1 k=0,0'), ('line 3', "did you mean 'Sz'")),
                      (dict(sector='sector Sz=0 al'), ('line 3', "did you mean 'all'")),
                      (dict(solve='solve engine=layuot'), ('line 4', "did you mean 'layout'")),
                      (dict(solve='solve devcie=gpu'), ('line 4', "did you mean 'device'")),
                      (dict(solve='solve device=cuda'), ('line 4', 'allowed: cpu, gpu')),
                      (dict(solve='solve level=2'), ('line 4', "did you mean 'levels'")),
                      (dict(solve='solve engine=layout\nsolve device=gpu'), ('line 5', 'second `solve`', 'line 4')),
                      (dict(lattice='lattice kagom a1=2,0 a2=0,2'), ('line 1', "did you mean 'kagome'")),
                      (dict(lattice='lattice kagome a1=2,0'), ('line 1', 'needs a1=, a2=')),
                      (dict(lattice='lattice kagome a1=2,0 a2=0,2 Lx=4'), ('line 1', 'lattice kagome')),
                      (dict(lattice=None), ('no `lattice`',)),
                      (dict(solve='solve device=cpu\nmodel hubbard t=1 u=6'), ('line 5', "did you mean 'U'")),
                      (dict(solve='solve device=cpu\nscan J2=0:1:5 tl=1e-8'), ('line 5', "did you mean 'tol'")),
                      (dict(solve='solve device=cpu\nscan J2=0:1'), ('line 5', 'scan J2=0:1')),
                      (dict(solve='solve device=cpu\nscan method=points'), ('line 5', 'needs a coupling')),
                      (dict(solve='solve device=cpu\nmeasure S q=1,1'), ('line 5', "did you mean 'Q'")),
                      (dict(solve='solve device=cpu\nmeasure S'), ('line 5', 'needs Q=')),
                      (dict(solve='solve device=cpu\nbond 2,1 j=0.1'), ('line 5', "did you mean 'J'")),
                      (dict(solve='solve device=cpu\ncoupling J3=0.1'), ('line 5', "did you mean 'couplings'"))):
    refused(text(**change), *parts)

# defined in the language, but not used by the solve path the file chooses: refused as well, with the path named
DMRG = dict(lattice='lattice cylinder Lx=4 Ly=4', couplings='couplings J1=1', sector='sector Sz=0 k=0', solve='solve method=dmrg D=64')
SQUARE = dict(lattice='lattice rect Lx=4 Ly=4', couplings='couplings J1=1', sector='sector Sz=0 k=0,0 irrep=A1')
path_cases = ((dict(solve='solve device=cpu D=512'), ('line 4', 'not used by engine=sub (the default)', 'belongs to method=dmrg')),
              (dict(solve='solve engine=k levels=2'), ('line 4', 'lowest level only')),
              (dict(solve='solve engine=k device=gpu'), ('line 4', 'CPU only')),
              (dict(solve='solve engine=lean device=cpu'), ('line 4', 'GPU only')),
              (dict(solve='solve device=cpu time_product=1'), ('line 4', 'engine=rows', 'engine=layout')),
              (dict(solve='solve device=cpu fold=table'), ('line 4', 'belongs to engine=layout')),
              (dict(solve='solve engine=layout stored=partial'), ('line 4', 'belongs to engine=sub')),
              (dict(solve='solve engine=layout polish=0'), ('line 4', 'precision=fp32')),
              (dict(solve='solve device=cpu pairs=0'), ('line 4', 'sector ... all')),
              (dict(solve='solve device=cpu refine=2'), ('line 4', 'prune=N')),
              (dict(sector='sector Sz=0 S=0'), ('line 3', 'S=0', 'not used by engine=sub')),
              (dict(sector='sector Nup=3 Ndn=3'), ('line 3', 'not used by engine=sub')),
              (dict(sector='sector Sz=0 all k=0,0'), ('line 3', 'every block is solved')),
              (dict(sector='sector Sz=all'), ('line 3', 'method=dmrg only')),
              (dict(solve='solve device=cpu steps=10\nscan J2=0:1:5'), ('line 4', 'not used in a scan')),
              (dict(solve='solve device=cpu levels=2\nscan J2=0:1:5'), ('line 4', 'lowest level only')),
              (dict(solve='solve engine=k\nscan J2=0:1:5'), ('line 5', 'engine sub or layout')),
              (dict(solve='solve device=cpu\nscan J2=0:1:5 prune=3'), ('line 5', 'sector ... all')),
              (dict(solve='solve device=cpu\nscan J2=0:1:5 method=points tol=1e-8'), ('line 5', 'solve tol=')),
              (dict(solve='solve device=cpu\nscan J2=0:1:5 screen_tol=1e-4'), ('line 5', 'screen=1')),
              (dict(solve='solve device=cpu\nmodel hubbard U=6'), ('line 2', '`couplings` is not used by model hubbard')),
              (dict(couplings=None, solve='solve device=cpu\nmodel hubbard U=6'), ('line 2', 'Sz=0', 'not used by model hubbard')),
              (dict(couplings=None, sector='sector k=0,0', solve='solve device=cpu\nmodel hubbard U=6'), ('needs `sector Nup= Ndn=`',)),
              (dict(couplings=None, sector='sector Nup=3 Ndn=3', solve='solve engine=layout\nmodel hubbard U=6'), ('line 3', 'engine=layout', 'model hubbard')),
              (dict(couplings=None, sector='sector Nup=1 Ndn=1', solve='solve device=cpu\nmodel emery tpd=1'), ('line 4', 'model emery goes with lattice cuo2')),
              (dict(lattice='lattice cuo2 a1=2,0 a2=0,2', couplings=None, sector='sector Nup=1 Ndn=1', solve='solve device=cpu\nmodel hubbard U=6'), ('line 4', 'model emery goes with lattice cuo2')),
              (dict(solve='solve method=dmrg D=64'), ('line 1', 'needs `lattice cylinder')),
              (dict(lattice='lattice cylinder Lx=4 Ly=4', couplings='couplings J1=1'), ('line 1', '`solve method=dmrg` only')),
              (dict(DMRG, solve='solve method=dmrg D=64 levels=2'), ('line 4', 'levels=2', 'not used by method=dmrg')),
              (dict(DMRG, solve='solve method=dmrg engine=sub'), ('line 4', 'engine=sub', 'not used by method=dmrg')),
              (dict(DMRG, solve='solve method=dmrg device=gpu'), ('line 4', 'CPU only')),
              (dict(DMRG, solve='solve method=dmrg\nmeasure S Q=1,1'), ('line 5', '`measure` is not used by method=dmrg')),
              (dict(DMRG, sector='sector Sz=0 irrep=A1'), ('line 3', 'its sector is Sz= k=')),
              (dict(DMRG, sector='sector Sz=all k=0'), ('line 3', 'every momentum')),
              (dict(SQUARE, solve='solve engine=rows\nscan J2=0:1:5'), ('line 5', '`scan` is not used by engine=rows')),
              (dict(SQUARE, solve='solve engine=rows', sector='sector Sz=0 k=0,0'), ('line 3', 'its sector is S= k= px= py=')),
              (dict(SQUARE, sector='sector S=0 k=0,0 px=+1 py=+1', solve='solve engine=rows\nmeasure S Q=1,1'), ('line 5', '`measure` is not used by engine=rows')),
              (dict(SQUARE, solve='solve engine=lean\nmeasure S Q=1,1'), ('line 5', 'measure M2 Q=')))
for change, parts in path_cases:
    refused(text(**change), *parts)
for change in (dict(solve='solve device=cpu levels=1'), dict(solve='solve engine=k levels=1 device=cpu'), dict(DMRG, solve='solve method=dmrg D=64 device=cpu'),
               dict(solve='solve engine=layout precision=fp32 polish=0'), dict(sector='sector Sz=0 all', solve='solve device=cpu pairs=0'),
               dict(sector='sector Sz=0 named', solve='solve device=cpu refine=2\nscan J2=0:1:5 prune=3 screen=0')):
    cli.parse(text(**change))                                     # a request the path meets is not refused for being written out

# model hubbard twist=: two numbers (units of pi), square and rect lattices only, not a key of model emery
HUB = dict(lattice='lattice rect Lx=4 Ly=4', couplings=None, sector='sector Nup=3 Ndn=3 all', solve='solve device=cpu\nmodel hubbard U=6 twist=0.3,0.1')
twist_cases = ((dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist=0.3'), ('line 4', 'twist=0.3', 'two numbers')),
               (dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist=0.3,x'), ('line 4', 'two numbers')),
               (dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist=0.3,0.1,0.2'), ('line 4', 'two numbers')),
               (dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist=nan,0'), ('line 4', 'two numbers')),
               (dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist='), ('line 4',)),
               (dict(HUB, lattice='lattice kagome a1=2,0 a2=0,2'), ('line 4', 'square and rect lattices only')),
               (dict(HUB, lattice='lattice cuo2 a1=2,0 a2=0,2', solve='solve device=cpu\nmodel emery twist=0.3,0.1'),
                ('line 4', "'twist'", 'not supported by the CLI', 'Python API')))
for change, parts in twist_cases:
    refused(text(**change), *parts)
cli.parse(text(**HUB)); cli.parse(text(**dict(HUB, solve='solve device=cpu\nmodel hubbard U=6 twist=0,0')))
print(f'cli twist= checks: {len(twist_cases)} refused inputs name their line; twist=0.3,0.1 and twist=0,0 parse')

files = sorted(glob.glob('**/*.edc', recursive=True))
for path in files:                                                # everything written so far is still the language
    cli.parse(open(path).read())
blocks = ['\n'.join(l[4:] for l in b.splitlines() if l.startswith('    ')) for b in cli.__doc__.split('\n\n')]
blocks = [b for b in blocks if 'lattice ' in b]
for b in blocks:                                                  # the examples of the language reference are the language too
    cli.parse(b)

# the request itself: levels=2 on a path that supports it comes back as two levels.  The second is checked through another
# split of the same space: without the spin flip the block holds both flip sectors, so its two lowest levels are the two
# lowest of (flip +1: two levels) and (flip -1: one level)
SQ = 'lattice rect Lx=4 Ly=4\ncouplings J1=1 J2=0.5\nsector Sz=0 k=0,0 irrep=A1{flip}\nsolve levels={n} device=cpu\n'
levels = lambda flip, n: [float(e) for e in np.atleast_1d(cli.run(cli.parse(SQ.format(flip=flip, n=n)))['E'])]
two, one = levels('', 2), levels('', 1)
other = sorted(levels(' flip=+1', 2)+levels(' flip=-1', 1))[:2]
assert len(two) == 2 and two[0] < two[1] and len(one) == 1 and abs(two[0]-one[0]) < 1e-9, (two, one)
assert max(abs(a-b) for a, b in zip(two, other)) < 1e-8, (two, other)
print(f'cli input checks: {26+len(path_cases)} refused inputs name their line, {len(files)} model files and {len(blocks)} examples of the reference parse, '
      f'levels=2 returns two levels ({two[0]:.10f}, {two[1]:.10f}): ok')
