"""Numerical regression for the unfolded relaxation, light proposal and contours."""
import math

import numpy as np

from height_bounds import bracket
from lamp_flux import (HERE, axis_requirement, contributions, from_height, load, measure, prepare, segments,
                       solid_angles, spherical_density, terms)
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


def check_masks():
    frames = [np.array([[3., 2.]]), np.array([[4., 6.]])]
    samples = [dict(name="L1_C1", layer="direct", y=[3., 4.], inside=[3., 4.]),
               dict(name="L1_C1", layer="snow", y=[2., 6.], inside=[0., 0.])]
    terms_report = contributions(samples, frames, np.array([[True, False]]))
    assert terms_report[0]["share_inside"] == 1. and terms_report[1]["captured"] == 0.
    assert math.isclose(sum(x["share"] for x in terms_report), 1.)
    assert math.isclose(sum(x["delta_total"] for x in terms_report), 2./3.)
    assert all(x["share_inside"] is None for x in contributions(samples, frames, None))
    try:
        contributions(samples, frames, np.array([[False, True]]))
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched component mask was accepted")
    camera = dict(width=144, height=96, fov=90)
    omega = solid_angles(camera)
    expected = 4*math.atan(1.5/math.sqrt(1 + 1.5**2 + 1))
    np.testing.assert_allclose(omega.sum(), expected, rtol=1.e-13)
    yy, xx = np.indices(omega.shape)
    rng = np.random.default_rng(177)
    base = np.exp(-((xx-68)**2 + (yy-48)**2)/180.)
    frames = [base*rng.uniform(.998, 1.002, base.shape) for _ in range(4)]
    report, mask = measure(frames, omega)
    assert report['status'] == 'checked' and mask.any()
    np.testing.assert_allclose(report['checked'], [f[mask].sum()/f.sum() for f in frames[2:]])
    assert abs(report['checked'][0]-.9) < .005
    assert measure([base]*4, omega)[0]['status'] == 'duplicate_frames'
    assert measure([np.zeros_like(base)]*4, omega)[0]['status'] == 'empty'
    moved = frames[:2] + [np.roll(a, 55, axis=1) for a in frames[2:]]
    assert measure(moved, omega)[1] is None
    hole = np.ones((5, 6), dtype=bool)
    hole[2, 3] = False
    assert len(list(segments(hole))) == 8
    assert len(list(segments(hole, True))) == 4
    sky = solid_angles(dict(width=128, height=64, full_sky=True))
    np.testing.assert_allclose(sky.sum(), 4*math.pi, rtol=1.e-14)
    # A spatially uniform radiance and a source straddling the map seam.
    src = np.zeros_like(sky)
    src[4, 0] = 1.
    uniform, spot, shifted = spherical_density([sky, src, np.roll(src, 32, axis=1)], sky, 2.)
    np.testing.assert_allclose(uniform, 1., atol=1.e-12)
    np.testing.assert_allclose(spot[:, -1], spot[:, 1], atol=1.e-12)
    np.testing.assert_allclose(np.roll(spot, 32, axis=1), shifted, atol=1.e-12)


def main():
    cases = load(HERE/'height_cases.json')
    for cfg in cases:
        check_domain(cfg)
    check_domain(dict(cases[1], face_distance=[1., 1.05, .99, 1., 1.08, .95], height=.9))
    assert not bracket(dict(cases[0], path='3-3'), 3)['outer']
    bad = from_height(dict(cases[1], height=1.2))
    planned, docs = prepare(bad, 7, lambda _: None)
    assert docs[0]['domain']['at_H'] == 'outside'
    doc = list(terms(planned))[0][-1]
    assert doc['filter'][0]['symmetry'] == '' and 'direction_seeds' not in doc['scene']['light_source']
    assert doc['scene']['ray_num'] == bad['rays_per_term']
    prepared, docs = prepare(from_height(cases[2]), 15, lambda _: None)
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
    check_masks()
    print('All enclosure, trace, fallback, transfer and contour checks passed.')


if __name__ == '__main__':
    main()
