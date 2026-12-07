"""Exercise optional layout selection through the existing model language."""
import json
import edc.cli as edc_cli

BASE = '''lattice kagome a1=2,0 a2=0,2
couplings J1=1 J2=0.2
sector Sz=0 k=0,0 irrep=X0 flip=+1
solve engine=layout device=cpu tol=1e-12
'''


def run():
    baseline = edc_cli.run(edc_cli.parse(BASE))
    assert 'layout_selection' not in baseline
    for policy in ('estimated', 'measured'):
        spec = edc_cli.parse(BASE)
        spec['solve'].update(layout_policy=policy, layout_candidates='2', layout_memory_mib='64')
        result = edc_cli.run(spec)
        assert result['engine'] == 'layout'
        assert abs(result['E']-baseline['E']) < 1e-10
        report = result['layout_selection']
        assert report['policy'] == policy
        assert report['reserved_vectors'] == 4
        assert report['whole_job_memory_limit'] is False
        assert 'reduced-basis/Krylov' in report['memory_budget_scope']
        assert result['seconds'] >= report['total_seconds_before_solve']
        json.dumps(result)
    spec = edc_cli.parse(BASE)
    spec['solve'].update(layout_policy='estimated')
    spec['scan'] = dict(axes=[('J2', 0.0, .2, 3)], name='J2', first=0.0,
                        last=.2, points=3, method='points', tol=1e-10,
                        start='random', audit=2, light=False, basis=0,
                        screen=False, screen_tol=1e-5, prune=0)
    scanned = edc_cli.run(spec)
    assert len(scanned['E']) == 3 and 'layout_selection' in scanned
    assert abs(scanned['E'][-1]-baseline['E']) < 1e-10
    family = edc_cli.parse(BASE)
    family['solve'].update(layout_policy='estimated', reserve='8')
    family['scan'] = dict(spec['scan'], method='family', basis=16)
    family_result = edc_cli.run(family)
    assert family_result['layout_selection']['reserved_vectors'] == 8
    assert family_result['layout_selection']['whole_job_memory_limit'] is False
    # Reject explicit policy requests on routes that formerly ignored them.
    for changes in ({'engine': 'sub'}, {'engine': 'rows'}, {'engine': 'layout3'}, {'method': 'dmrg'}):
        wrong = edc_cli.parse(BASE)
        wrong['solve'].update(layout_policy='estimated', **changes)
        try:
            edc_cli.run(wrong)
        except ValueError as exc:
            assert 'layout_policy requires' in str(exc)
        else:
            raise AssertionError(('ignored layout_policy', changes))
    wrong = edc_cli.parse(BASE)
    wrong['model'] = ('hubbard', {})
    wrong['solve'].update(layout_policy='estimated')
    try:
        edc_cli.run(wrong)
    except ValueError as exc:
        assert 'layout_policy requires' in str(exc)
    else:
        raise AssertionError('Hubbard must reject the spin layout policy')
    spec = edc_cli.parse(BASE)
    spec['solve'].update(layout_policy='measured', device='gpu')
    try:
        edc_cli.run(spec)
    except ValueError as exc:
        assert 'CPU' in str(exc)
    else:
        raise AssertionError('GPU selection must not silently use CPU timing')
    print('test_auto_layout_cli: default, estimated, measured, scan, explicit memory scope, unsupported routes, GPU scope: passed')


if __name__ == '__main__':
    run()
