"""Bracket the union of H for a literal over the entire incident air disk.

Use projected slopes after unfolding all reflections. A box LP relaxes
one common slope to one slope per leg inside the same convex polygon.
Project in s = 1/(1+H), including the face at infinity. Inner intervals
always come from a common physical direction with strict face interiors.
This is numerical enclosure with HiGHS tolerances, not interval arithmetic.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from path_heights import OPTIONS, basis, free_height, interval, planes, solve_lp, target, trace_constraints


def merge(ranges):
    result = []
    for lo, hi in sorted(ranges):
        if not result or lo >= result[-1][1]:
            result.append([lo, hi])
        else:
            result[-1][1] = max(result[-1][1], hi)
    return result


def export(ranges):
    return [[float(a), None if math.isinf(b) else float(b)] for a, b in ranges]


def complement(outer, inner):
    # Endpoints in either list may have zero transmission.
    for a, b in outer:
        for x, y in inner:
            if x > a:
                yield a, min(x, b)
            a = max(a, y)
            if a >= b:
                break
        if a < b:
            yield a, b


def clip(poly, cut):
    """Clip slope polygon to c0 + c1*x + c2*y >= 0."""
    if not len(poly):
        return poly
    d = poly @ cut[1:] + cut[0] + 2e-11
    if d.min() >= 0:
        return poly
    if d.max() < 0:
        return np.empty((0, 2))
    out = []
    for i, p in enumerate(poly):
        if (d[i] >= 0) != (d[i-1] >= 0):
            out.append(p + (poly[i-1] - p) * (d[i] / (d[i] - d[i-1])))
        if d[i] >= 0:
            out.append(p)
    return np.array(out)


class Envelope:
    def __init__(self, cfg):
        self.faces, self.seq = planes(cfg), target(cfg)
        self.n = float(cfg.get('n', 1.31))
        self.h = float(cfg['height'])
        if len(self.seq) < 2 or any(f not in self.faces for f in self.seq):
            raise ValueError('Unknown face label or path too short')
        if not math.isfinite(self.n) or self.n <= 1:
            raise ValueError('Expected finite n > 1')
        pyr = cfg.get('pyramid', {})
        u = float(pyr.get('upper_h', 0.))
        l = float(pyr.get('lower_h', 0.))
        if not (0 <= u <= 1 and 0 <= l <= 1 and 0 <= self.h < math.inf):
            raise ValueError('Require H >= 0 and 0 <= U,L <= 1')
        self.fixed = [(None, None)]*3 + [(0., None), (u, u), (l, l)]
        m = len(self.seq)
        eye = np.eye(3*m + 1)
        s = eye[-1]
        points = eye[:-1].reshape(m, 3, -1)
        self.bounds = [(None, None)]*(3*m) + [(0., 1.)]
        self.eq, self.rhs, self.ineq, self.limit = [], [], [], []
        for hit, point in zip(self.seq, points):
            for f, (normal, (b, ch, cu, cl)) in self.faces.items():
                # N.P <= ch + (b + cu*U + cl*L - ch)*s.
                row = normal @ point - (b + cu*u + cl*l - ch)*s
                if hit == f:
                    self.eq.append(row)
                    self.rhs.append(ch)
                else:
                    self.ineq.append(row)
                    self.limit.append(ch)
        entry = self.faces[self.seq[0]][0]
        frame = np.column_stack((-entry, *basis(entry)))
        self.legs, self.forward = [], []
        for j, f in enumerate(self.seq[1:]):
            normal = self.faces[f][0]
            self.legs.append(frame.T @ (points[j+1] - points[j]))
            self.forward.append(normal @ frame)
            frame = (np.eye(3) - 2*np.outer(normal, normal)) @ frame
        self.legs = np.array(self.legs)
        self.radius = 1 / math.sqrt(self.n**2 - 1)
        self.exit = math.sqrt(self.n**2 - 1) / self.n
        # Supporting half-planes of the air disk and the exit cone.
        angles = np.arange(24)*math.pi/12
        unit = np.column_stack((np.cos(angles), np.sin(angles)))
        cuts = list(self.forward) + [np.r_[self.radius, v] for v in unit]
        cuts += [self.exit_cut(t*self.radius*v) for v in unit for t in (.5, 1.)]
        cuts += [self.exit_cut([0., 0.])]
        poly = self.radius*np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        for cut in cuts:
            poly = clip(poly, cut)
        self.poly = poly
        self.hits, self.seen = [], set()
        self.failures = 0
        self.calls = 0

    def exit_cut(self, xy):
        p = np.r_[1., xy]
        return self.forward[-1] - self.exit*p/np.linalg.norm(p)

    def test(self, z, t):
        z, t = float(z), float(t)
        if (z, t) in self.seen or not z*z+t*t < 1:
            return
        self.seen.add((z, t))
        data, why = trace_constraints(self.faces, self.seq, self.n, z, t)
        if why:
            return
        try:
            ans = interval(data, self.fixed, 3)
            if ans['status'] != 'positive':
                return
            a, b = ans['closure']
            b = math.inf if b is None else b
            if a >= b:
                return
            # At the requested H, verify positive clearance again. Near
            # transparency or contact boundaries never use float-rounded seeds.
            margin = 0.
            if a < self.h < b:
                fixed = self.fixed.copy()
                fixed[3] = (self.h, self.h)
                res = solve_lp(data, fixed)
                if res.success:
                    margin = max(0., float(res.x[-1]))
            self.hits.append((max(0., a), b, z, t, margin))
        except ArithmeticError:
            self.failures += 1

    def try_slope(self, xy):
        q = self.n/math.sqrt(1.+xy@xy)
        self.test(q*xy[1], q*xy[0])

    def relax(self, polygon, parent=(0., 1.)):
        self.calls += 1
        if not len(polygon):
            return None
        center = polygon.mean(axis=0)
        # Retangent at the center and boundary to tighten boxes on the rim.
        for v in [center, *polygon[::max(1, len(polygon)//6)]]:
            polygon = clip(polygon, np.r_[self.radius*np.linalg.norm(v), -v])
            polygon = clip(polygon, self.exit_cut(v))
        if not len(polygon):
            return None
        center = polygon.mean(axis=0)
        self.try_slope(center)
        # Each CCW edge a -> b requires cross(b-a, XY-a*ell) >= 0.
        edge = np.roll(polygon, -1, axis=0)-polygon
        lengths = np.linalg.norm(edge, axis=1)
        ok = lengths > 1.e-11
        dx, dy = (edge[ok]/lengths[ok, None]).T
        x, y = polygon[ok].T
        cone = np.column_stack((dy*x-dx*y + 2e-10, -dy, dx))
        cone = np.vstack(([1., 0., 0.], cone))
        mat = (-cone @ self.legs).reshape(-1, len(self.bounds))
        A = np.vstack((self.ineq, mat))
        b = np.r_[self.limit, np.zeros(len(mat))]
        objective = np.zeros(len(self.bounds))
        objective[-1] = 1.
        low, high = parent
        for sign in (1., -1.):
            ans = linprog(sign*objective, A_ub=A, b_ub=b, A_eq=self.eq, b_eq=self.rhs,
                          bounds=self.bounds, method='highs', options=OPTIONS)
            if ans.status == 2:
                return None
            if not ans.success:
                self.failures += 1
                continue
            if sign > 0:
                low = max(low, float(ans.x[-1])-2e-8)
            else:
                high = min(high, float(ans.x[-1])+2e-8)
            # The ratio of sums interpolates leg slopes with positive weights.
            d = self.legs.sum(axis=0) @ ans.x
            if d[0] > 1.e-9:
                xy = d[1:]/d[0]
                self.try_slope(xy*.998 + center*.002)
        if low > high or high <= 0.:
            self.failures += 1
            low, high = parent
        return polygon, (low, high)

    def seeds(self):
        eligible = [row for row in self.hits if row[-1] > 1.e-8]
        eligible.sort(key=lambda x: -x[-1])
        out = []
        for _, _, z, t, _ in eligible:
            z, t = float(np.float32(z)), float(np.float32(t))
            if z*z + t*t >= 1 or any((z-a)**2+(t-b)**2 < 1.e-10 for a, b in out):
                continue
            data, why = trace_constraints(self.faces, self.seq, self.n, z, t)
            if why:
                continue
            fixed = self.fixed.copy()
            fixed[3] = (self.h, self.h)
            try:
                ans = solve_lp(data, fixed)
            except ArithmeticError:
                self.failures += 1
                continue
            if ans.success and ans.x[-1] > 1.e-8:
                out.append([z, t])
            if len(out) == 64:
                break
        return out


def bracket(cfg, budget=63, use_formula=True):
    """Return finite-budget inner intervals, outer intervals and open questions."""
    if budget < 1:
        raise ValueError('Provide a positive box budget')
    env = Envelope(cfg)
    if 'z' in cfg and 't' in cfg:
        env.test(cfg['z'], cfg['t'])
    known = free_height(cfg) if use_formula else None
    root = env.relax(env.poly)
    leaves = [root] if root is not None else []
    s_target = 1/(1+env.h)
    while env.calls + 2 <= budget and leaves:
        covered = merge((1/(1+b), 1/(1+a)) for a, b, *_ in env.hits)
        def priority(leaf):
            poly, (lo, hi) = leaf
            diameter = np.ptp(poly, axis=0).max()
            gaps = sum(b-a for a, b in complement([(lo, hi)], covered))
            # Also explore the requested slice for proposal construction.
            slice_bonus = .03 if lo < s_target < hi and env.calls < min(31, budget) else 0.
            return (gaps + slice_bonus) * math.sqrt(diameter)
        i = max(range(len(leaves)), key=lambda j: priority(leaves[j]))
        if priority(leaves[i]) < 1.e-8:
            break
        polygon, parent = leaves.pop(i)
        axis = int(np.argmax(np.ptp(polygon, axis=0)))
        cut = np.eye(3)[axis+1]
        cut[0] = -(polygon[:, axis].min() + polygon[:, axis].max())*.5
        for side in (-cut, cut):
            child = env.relax(clip(polygon, side), parent)
            if child is not None:
                leaves.append(child)
    inner = merge((a, b) for a, b, *_ in env.hits)
    outer = merge((max(0., 1/hi-1), 1/lo-1 if lo > 0 else math.inf) for _, (lo, hi) in leaves)
    # Fail open if the numerical envelope ever disagrees with a verified interval.
    if any(b-a > 1e-7 for a, b in complement(inner, outer)):
        env.failures += 1
        outer = [[0., math.inf]]
    by_box = export(outer)
    if known:
        inner = outer = known['intervals']
    seeds = env.seeds()
    status = ('positive' if seeds else 'unresolved' if any(a <= env.h <= b for a, b in outer)
              else 'outside')
    return dict(method='analytic' if known else 'unfolded_lp', boxes=env.calls,
                directions=len(env.seen), positive=len(env.hits), inner=export(inner),
                outer=export(outer), unresolved=export(complement(outer, inner)),
                box_outer=by_box, numerical_issues=env.failures, at_H=status,
                direction_seeds=seeds, reference_n=env.n, height=env.h,
                witnesses=[dict(z=z, t=t, closure=export([(a, b)])[0], clearance_at_H=r)
                           for a, b, z, t, r in env.hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--boxes', type=int, default=63)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cases = json.loads(args.scene.read_text(encoding='utf-8-sig'))
    cases = cases if isinstance(cases, list) else [cases]
    docs = []
    for cfg in cases:
        result = bracket(cfg, args.boxes)
        print(cfg['path'], 'inner', result['inner'], 'outer', result['outer'],
              result['at_H'], 'seeds', len(result['direction_seeds']), 'issues', result['numerical_issues'])
        docs.append(dict(input=cfg, domain=result))
    if args.output:
        args.output.write_text(json.dumps(docs, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
