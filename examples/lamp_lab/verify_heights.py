"""Check the height solver against analytic bounds and independent face selection."""
import json
import math
from pathlib import Path

import numpy as np

from path_heights import A, analyze, basis, planes, target

HERE = Path(__file__).resolve().parent


def check_contacts(cfg, witness):
    faces = planes(cfg)
    seq = target(cfg)
    scales = np.array([1., witness['H'], witness['U'], witness['L']])
    p = np.array([witness[k] for k in ('x', 'y', 'z')])
    u = faces[seq[0]][0]
    tangent, up = basis(u)
    z, t = cfg['z'], cfg['t']
    n = cfg.get('n', 1.31)
    d = tangent*t + up*z - math.sqrt(n*n-z*z-t*t)*u
    for step, face in enumerate(seq):
        normal, b = faces[face]
        if step:
            # Compute the very next hit among all finite supporting planes.
            flights = [((v @ scales - q @ p)/(q @ d), f) for f, (q, v) in faces.items()
                       if q @ d > 1.e-10 and f != seq[step-1]]
            time, found = min(flights)
            assert found == face and time > 0
            p = p + d*time
            if step == len(seq)-1:
                assert (normal @ d)**2 > n*n - 1
            d = d - normal*(2*(d @ normal))
        assert abs(normal @ p - b @ scales) < 1.e-7
        assert all(q @ p < v @ scales + 1.e-8 for q, v in faces.values())


def check():
    examples = json.loads((HERE / 'height_cases.json').read_text(encoding='utf-8'))
    for cfg in examples:
        val = analyze(cfg)
        for key in ('H','entry_z','U','L'):
            if key in val:
                check_contacts(cfg,val[key]['witness'])
        assert len(val['Hz_section']) >= 3
        if 'pyramid' in cfg:
            for k in ('UL','HU','HL'):
                assert len(val[k+'_section']) >= 3
        print(cfg['path'], 'H', val['H']['closure'], 'entry z', val['entry_z']['closure'])
    for z,t in [(.855,.51),(.85,.515),(.86,.5)]:
        cfg = dict(examples[0],z=z,t=t)
        q = math.sqrt(1.31**2-z*z-t*t)
        expected = [2*A*z/(.5*q+2*A*t),4*A*z/q]
        np.testing.assert_allclose(analyze(cfg)['H']['closure'], expected, atol=2.e-9)
    s = analyze(examples[1])
    assert abs(s['free_H']['intervals'][0][1] - 1.0233961877089321) < 1.e-12
    assert analyze(dict(examples[1],height=1.25))['entry_z']['status'] == 'infeasible'
    assert analyze(dict(examples[1],z=.70))['status'] == 'no_exit_transmission'
    changed = dict(examples[2],pyramid=dict(examples[2]['pyramid'], lower_h=.95))
    assert analyze(changed)['entry_z']['status'] == 'infeasible'
    s = analyze(dict(examples[2],survey_grid=8))
    assert s['free_H']['method']=='sampled_inner_only'
    assert s['free_H']['intervals'][0][1] >= s['H']['closure'][1]
    print('All conditional intervals and independent contacts passed.')


if __name__ == '__main__':
    check()
