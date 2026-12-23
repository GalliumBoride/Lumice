"""Transfer a literal path to a lamp scene and optionally guide the entry proposal."""
import copy
from functools import lru_cache
import json
import math

from lamp_lab import HERE, load


def from_height(cfg, zenith=90., tilt=1., rays=1048576, template=None, guided=False):
    """A single literal. Air-side z,t are local seeds, not the lamp position."""
    from path_heights import target

    scene = copy.deepcopy(template or load(HERE/'path31582.json'))
    if len(scene['populations']) != 1:
        raise ValueError('Transfer a height case to a single crystal population')
    path = target(cfg)
    accelerated = guided and 2 <= len(path) <= 7
    scene.update(path='-'.join(map(str, path)), symmetry='', max_hits=max(len(path), scene['max_hits']),
                 rays_per_term=rays, integrate_entry=accelerated, guide_direction=accelerated,
                 reference_n=float(cfg.get('n', 1.31)))
    pop = scene['populations'][0]
    pop.update(zenith=zenith, tilt=tilt, height=float(cfg['height']))
    for key in ('pyramid', 'face_distance', 'direction_seeds'):
        pop.pop(key, None)
        if key in cfg and key != 'direction_seeds':
            pop[key] = copy.deepcopy(cfg[key])
    return scene


@lru_cache(maxsize=12)
def _solve_geometry(encoded, boxes):
    from height_bounds import bracket

    return bracket(json.loads(encoded), boxes)


def prepare(scene, boxes, notify):
    """Analyze each shape independently. Never drop rays on a negative result."""
    scene = copy.deepcopy(scene)
    domains = []
    # A single height domain cannot supply entrance coordinates for a union.
    if '|' in scene['path'] or not scene.get('guide_direction') or not scene['path'].strip() or not boxes:
        return scene, domains
    for i, pop in enumerate(scene['populations'], 1):
        notify(f'晶群 {i}   ·   求全方向高度范围')
        cfg = {k: pop[k] for k in ('height', 'face_distance', 'pyramid') if k in pop}
        cfg.update(path=scene['path'], n=scene.get('reference_n', 1.31))
        if 'incident_hint' in pop:
            cfg['z'], cfg['t'] = pop['incident_hint']
        domain = copy.deepcopy(_solve_geometry(json.dumps(cfg, sort_keys=True, allow_nan=False), boxes))
        domains.append(dict(input=cfg, domain=domain))
        pop.pop('direction_seeds', None)
        if domain['direction_seeds']:
            pop['direction_seeds'] = domain['direction_seeds']
    return scene, domains


def axis_requirement(scene):
    """Necessary axial reach for side-only prism prefixes with a cap exit.

    Both external legs have the same signed axial component. The direction
    from any emitting point to the observer is their positive combination.
    The emitting sphere subtends an angular radius asin(radius/distance).
    The azimuth is free. This yields an infimum, never a sampling cutoff.
    """
    if ('|' in scene['path'] or scene.get('symmetry', '') or scene['ground']['enabled'] or
            len(scene['lamps']) != 1 or len(scene['populations']) != 1):
        return None
    group, lamp = scene['populations'][0], scene['lamps'][0]
    seq = [int(f) for f in scene['path'].split('-')] if scene['path'].strip() else []
    if (group.get('pyramid') or len(seq) < 2 or seq[-1] not in (1, 2)
            or any(f not in range(3, 9) for f in seq[:-1])):
        return None
    d = math.hypot(lamp['x'], lamp['y'], lamp['z'])
    if not 0 <= lamp['radius'] < d:
        return None
    alpha = math.degrees(math.asin(lamp['z']/d))
    radius = math.degrees(math.asin(lamp['radius']/d))
    center = 90 + (alpha if seq[-1] == 1 else -alpha)
    offset = max(0., abs(group['zenith'] - center) - 90 - radius)
    return dict(min_axis_shift_deg=offset, source_radius_deg=radius, exit_face=seq[-1],
                shift_in_sigma=offset/group['tilt'] if group['tilt'] > 0 else None,
                zenith_strict_bounds_deg=[center-90-radius, center+90+radius])
