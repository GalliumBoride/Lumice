"""Compute conditional height domains for a literal optical path.

Variables are the entry position (x,y,z), the central prism height H and
the relative upper and lower truncations U,L.  The propagation direction is
fixed in the crystal frame.  All feasible contacts are linear in these six
variables.  Projection uses LP, not discretization of heights.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

A = math.sqrt(3) / 4
DEFAULT_DIST = [1.] * 6
NAMES = ('x', 'y', 'z', 'H', 'U', 'L')
OPTIONS = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}


def planes(cfg):
    """N dot p <= b0 + bH H + bU U + bL L, in unit circumdiameters."""
    dist = np.asarray(cfg.get('face_distance', DEFAULT_DIST), float)
    if dist.shape != (6,) or not np.isfinite(dist).all():
        raise ValueError('Expected six finite face distances')
    phi = np.arange(6) * math.pi / 3.
    lateral = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(6)))
    lateral[np.abs(lateral) < 1.e-14] = 0.
    inset = linprog([0., 0., -1.], A_ub=np.column_stack((lateral[:, :2], np.ones(6))),
                    b_ub=A * dist, bounds=(None, None), method='highs', options=OPTIONS)
    if not inset.success or inset.x[2] <= 0.:
        raise ValueError('The given face distances leave no cross section')
    result = {j + 3: (n, np.array([A * dist[j], 0., 0., 0.])) for j, n in enumerate(lateral)}
    pyr = cfg.get('pyramid')
    for i, sign in enumerate([1, -1]):
        cap = np.array([0., .5, 0., 0.])
        if pyr is not None:
            angle = float(pyr.get(('upper_wedge_angle', 'lower_wedge_angle')[i], 28.))
            if not .1 <= angle <= 89.9:
                raise ValueError('Use a finite wedge angle between 0.1 and 89.9 degrees')
            slope = math.tan(math.radians(angle))
            cap[2+i] = inset.x[2] / slope
            for j, v in enumerate(lateral):
                n = v.copy()
                n[2] = sign*slope
                length = np.linalg.norm(n)
                result[13+10*i+j] = n / length, np.array([A*dist[j], slope/2, 0., 0.]) / length
        result[1+i] = np.array([0., 0., float(sign)]), cap
    return result


def basis(normal):
    vec = np.array([-normal[1], normal[0], 0.])
    if np.linalg.norm(vec) == 0.:
        vec[0] = 1.
    vec /= np.linalg.norm(vec)
    return vec, np.cross(normal, vec)


def target(cfg):
    seq = cfg['path']
    return [int(i) for i in seq.split('-')] if isinstance(seq, str) else list(seq)


def trace_constraints(faces, path, index, z, t):
    """An affine scalar is constant followed by the six variable coefficients."""
    if len(path) < 2 or any(i not in faces for i in path):
        raise ValueError('Invalid literal for this crystal')
    if not np.isfinite(index) or index <= 1 or not (z*z + t*t < 1):
        raise ValueError('Require index > 1 and an inward incident ray')
    normal = faces[path[0]][0]
    tangent, up = basis(normal)
    d = t*tangent + z*up - math.sqrt(index**2-z*z-t*t)*normal
    P = np.zeros((3, 7))
    P[:, 1:4] = np.eye(3)
    offsets = {i: np.r_[v[0], 0., 0., 0., v[1:]] for i, (_, v) in faces.items()}
    eq = normal @ P - offsets[path[0]]
    rows, points = [], []
    for step, f in enumerate(path):
        N = faces[f][0]
        if step:
            cosine = N @ d
            if cosine <= 0:
                return None, 'backward_or_parallel_face_' + str(f)
            if step == len(path)-1 and cosine**2 <= index**2 - 1:
                return None, 'no_exit_transmission'
            flight = (offsets[f] - N @ P) / cosine
            rows.append(-flight)
            P = P + np.outer(d, flight)
            d -= 2*cosine*N
        points.append(P)
        for i, (v, _) in faces.items():
            if i != f:
                rows.append(v @ P - offsets[i])
    return (np.asarray(rows), eq, points), None


def solve_lp(system, bounds, objective=None):
    rows, eq, _ = system
    A_ub, b_ub = rows[:, 1:], -rows[:, 0]
    if objective is None:
        # All finite-face inequalities and flight lengths strictly positive.
        # Parameter bounds can be active, e.g. a full pyramid with no cap.
        A_ub = np.column_stack((A_ub, np.ones(len(rows))))
        eq = np.r_[eq, 0.]
        objective = [0.]*6 + [-1.]
        bounds = bounds + [(0., 1.)]
    result = linprog(objective, A_ub=A_ub, b_ub=b_ub, A_eq=[eq[1:]], b_eq=[-eq[0]],
                     bounds=bounds, method='highs', options=OPTIONS)
    if result.status not in (0, 2, 3):
        raise ArithmeticError(result.message)
    return result


def interval(system, bounds, i):
    strict = solve_lp(system, bounds)
    if not strict.success:
        return {'status': 'infeasible'}
    if strict.x[-1] <= 1.e-8:
        return {'status': 'degenerate_or_unresolved', 'max_slack': float(strict.x[-1])}
    pair = []
    for sign in (1., -1.):
        obj = np.eye(6)[i]*sign
        ans = solve_lp(system, bounds, obj)
        if ans.status == 3:
            pair.append(None)
        elif ans.success:
            pair.append(float(ans.x[i]))
        else:
            raise ArithmeticError(ans.message)
    x = strict.x[:6]
    return {'status': 'positive', 'closure': pair, 'witness': dict(zip(NAMES, x.tolist())),
            'contacts': [(P @ np.r_[1., x]).tolist() for P in system[2]]}


def section(system, bounds, i, j):
    """Project onto two parameters, iteratively certifying each hull edge by LP."""
    if any(bounds[d][1] is None for d in (i, j) if d >= 3):
        raise ValueError('Set a finite display range for 2D projections')
    test = solve_lp(system, bounds)
    if not test.success or test.x[-1] <= 1.e-8:
        return []
    def support(v):
        obj = np.zeros(6)
        obj[[i, j]] = -v
        ans = solve_lp(system, bounds, obj)
        if not ans.success:
            raise ArithmeticError(ans.message)
        return ans.x[[i, j]]
    angles = np.arange(8) * math.pi / 4
    pts = np.unique([support(np.array([math.cos(a), math.sin(a)])) for a in angles], axis=0)
    for _ in range(80):
        if len(pts) < 3 or np.linalg.matrix_rank(pts[1:] - pts[0], tol=1.e-9) < 2:
            return []
        hull = ConvexHull(pts)
        more = []
        for line in hull.equations:
            v = line[:2]
            p = support(v)
            if v @ p + line[2] > 2.e-8:
                more.append(p)
        if not more:
            return pts[hull.vertices].tolist()
        pts = np.unique(np.vstack((pts, more)), axis=0)
    raise ArithmeticError('Unresolved projection, check the shape scales')


def free_height(cfg, samples=0):
    """Exact special cases or a lower bound on the union, never a negative certificate from sampling."""
    path, n = target(cfg), float(cfg.get('n', 1.31))
    regular = 'pyramid' not in cfg and np.array_equal(cfg.get('face_distance', DEFAULT_DIST), DEFAULT_DIST)
    if n <= 1 or not np.isfinite(n):
        raise ValueError('Require a finite index greater than one')
    k = math.sqrt(n*n - 1.)
    if regular and len(path) == 3 and 3 <= path[0] <= 8 and sorted(path[1:]) == [1, 2]:
        return dict(method='analytic', intervals=[[0., 2*A/k]] if k < 1 else [])
    if (regular and n == 1.31 and len(path) == 5 and sorted((path[1], path[4])) == [1, 2]
            and all(3 <= path[j] <= 8 for j in (0, 2, 3)) and (path[2]-path[0]) % 6 in (2, 4)
            and (path[3]-path[2]) % 6 == 3):
        low = 2*A*k/(.5*k+2*A*math.sqrt(1-k*k))
        high = 4*A*math.sqrt(1-k*k/3)/k
        return dict(method='analytic', intervals=[[low, high]])
    if samples < 1:
        return None
    pyr = cfg.get('pyramid', {})
    u, l = float(pyr.get('upper_h', 0)), float(pyr.get('lower_h', 0))
    bounds = [(None, None)]*3 + [(0., None), (u, u), (l, l)]
    faces = planes(cfg)
    candidates = [(float(cfg['z']), float(cfg['t']))]
    # Sample the projected disk, including additional samples near grazing.
    for j in range(samples):
        z = math.sin(math.pi*((j+.5)/samples-.5))
        for i in range(samples):
            t = math.sqrt(1-z*z)*math.sin(math.pi*((i+.5)/samples-.5))
            candidates.append((z, t))
    valid = []
    for z, t in candidates:
        system, err = trace_constraints(faces, path, n, z, t)
        if err:
            continue
        match = interval(system, bounds, 3)
        if match.get('status') == 'positive':
            a, b = match['closure']
            valid.append((a, math.inf if b is None else b, z, t))
    union = []
    for a,b,z,t in sorted(valid):
        if not union or union[-1][1] <= a:
            union.append([a,b])
        else:
            union[-1][1] = max(union[-1][1], b)
    return dict(method='sampled_inner_only', directions=len(candidates), positive=len(valid),
                intervals=[[a, b if math.isfinite(b) else None] for a,b in union],
                witnesses=[dict(z=z, t=t, closure=[a, b if math.isfinite(b) else None]) for a,b,z,t in valid])


def analyze(cfg):
    z, t = float(cfg['z']), float(cfg['t'])
    seq, n = target(cfg), float(cfg.get('n', 1.31))
    faces = planes(cfg)
    data, reason = trace_constraints(faces, seq, n, z, t)
    output = dict(input=cfg)
    free = free_height(cfg, int(cfg.get("survey_grid", 0)))
    if free is not None:
        output["free_H"] = free
    if reason:
        output['status'] = reason
        return output
    pyr = cfg.get('pyramid')
    u, l = (float(pyr.get('upper_h', 0.)), float(pyr.get('lower_h', 0.))) if pyr is not None else (0., 0.)
    H = float(cfg['height'])
    if not (0 <= u <= 1 and 0 <= l <= 1 and np.isfinite(H) and H >= 0):
        raise ValueError('Require H >= 0, U and L between 0 and 1')
    fixed = [(None, None)]*3 + [(H, H), (u, u), (l, l)]
    bounds = fixed.copy()
    bounds[3] = (0., None)
    output['H'] = interval(data, bounds, 3)
    output['entry_z'] = interval(data, fixed, 2)
    limit = float(cfg.get('plot_H_max', 5.))
    if not (np.isfinite(limit) and limit > 0):
        raise ValueError('Expected a positive plot_H_max')
    output['section_H_max'] = limit
    bounds[3] = (0., limit)
    output['Hz_section'] = section(data, bounds, 3, 2)
    if pyr is not None:
        for j in (4, 5):
            bounds = fixed.copy()
            bounds[j] = (0., 1.)
            output[NAMES[j]] = interval(data, bounds, j)
        for i, j in ((4, 5), (3, 4), (3, 5)):
            bounds = fixed.copy()
            bounds[i] = (0., limit if i == 3 else 1.)
            bounds[j] = (0., 1.)
            output[NAMES[i]+NAMES[j]+'_section'] = section(data, bounds, i, j)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--survey', type=int, default=0, help='Additional directions per axis for an inner estimate of free H')
    args = parser.parse_args()
    cases = json.loads(args.scene.read_text(encoding='utf-8-sig'))
    if args.survey > 0:
        for cfg in cases if isinstance(cases, list) else [cases]:
            cfg['survey_grid'] = args.survey
    result = [analyze(c) for c in cases] if isinstance(cases, list) else analyze(cases)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(encoded+'\n', encoding='utf-8')
    else:
        print(encoded)


if __name__ == '__main__':
    main()
