"""Numerical regression for the unfolded relaxation, light proposal and transfer."""

import numpy as np

from height_bounds import bracket
from lamp_analysis import axis_requirement, from_height, prepare
from lamp_lab import HERE, load, terms
from path_heights import free_height, interval, planes, target, trace_constraints
from verify_heights import check_contacts


def contained(inner, outer):
    for a, b in inner:
        assert any(x <= a+1.e-6 and (y is None or b is not None and b <= y+1.e-6)
                   for x, y in outer), (inner, outer)


def check_domain(cfg):
    r = bracket(cfg, 31, use_formula=False)
    assert not r['numerical_issues'], cfg
    assert r['inner'] and r['at_H'] == 'positive', cfg
    contained(r['inner'], r['outer'])
    truth = free_height(cfg, 10)
    contained(truth['intervals'], r['outer'])
    if truth['method'] == 'analytic':
        contained(r['inner'], truth['intervals'])
        np.testing.assert_allclose(r['outer'], truth['intervals'], atol=2.e-5)
    pyr, h = cfg.get('pyramid', {}), cfg['height']
    u, l = pyr.get('upper_h', 0), pyr.get('lower_h', 0)
    bounds = [(None, None)]*3 + [(h, h), (u, u), (l, l)]
    f = planes(cfg)
    for i, (z, t) in enumerate(r['direction_seeds']):
        data, why = trace_constraints(f, target(cfg), cfg['n'], z, t)
        assert not why, (cfg, z, t)
        section = interval(data, bounds, 2)
        assert section['status'] == 'positive'
        if not i % 7:
            check_contacts(dict(cfg, z=z, t=t), section['witness'])
    print(cfg['path'], r['inner'], r['outer'], len(r['direction_seeds']), 'verified directions')


def main():
    cases = load(HERE/'height_cases.json')
    for cfg in cases:
        check_domain(cfg)
    check_domain(dict(cases[1], face_distance=[1., 1.05, .99, 1., 1.08, .95], height=.9))
    assert not bracket(dict(cases[0], path='3-3'), 3)['outer']
    bad = from_height(dict(cases[1], height=1.2), guided=True)
    planned, docs = prepare(bad, 7, lambda _: None)
    assert docs[0]['domain']['at_H'] == 'outside'
    doc = list(terms(planned))[0][-1]
    assert doc['filter'][0]['symmetry'] == '' and 'direction_seeds' not in doc['scene']['light_source']
    assert doc['scene']['ray_num'] == bad['rays_per_term']
    prepared, docs = prepare(from_height(cases[2], guided=True), 15, lambda _: None)
    doc = list(terms(prepared))[0][-1]
    seeds = doc['scene']['light_source']['direction_seeds']
    assert seeds == docs[0]['domain']['direction_seeds'] and 0 < len(seeds) <= 64
    axial = from_height(dict(path='3-4-5-1', height=1.), zenith=0, tilt=.01)
    reach = axis_requirement(axial)
    assert 11.57 < reach['min_axis_shift_deg'] < 11.58 and reach['shift_in_sigma'] > 1157
    assert axis_requirement(dict(axial, path='3-4-5-2'))['min_axis_shift_deg'] == 0
    assert axis_requirement(dict(axial, symmetry='PBD')) is None
    assert axis_requirement(dict(axial, path='4-1-2')) is None
    assert axis_requirement(dict(axial, ground=dict(axial['ground'], enabled=True))) is None
    print('All enclosure, trace, fallback, transfer and geometry checks passed.')


if __name__ == '__main__':
    main()
