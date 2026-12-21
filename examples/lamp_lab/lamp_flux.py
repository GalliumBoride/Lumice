"""Independent frame-space photometric checks for the finite-distance renderer.

One complete XYZ simulation ranks directions, a second chooses the 90% cut,
two untouched runs check the fixed mask. The measured quantity is linear CIE Y
in the selected camera, after the lamp, medium and population weights.
"""
import argparse
import copy
from functools import lru_cache
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from scipy.ndimage import gaussian_filter

from height_bounds import bracket
from lamp_lab import HERE, find_engine, load, preview, render, save, terms, trace
from path_heights import target


def from_height(cfg, zenith=90., tilt=1., rays=1048576, template=None):
    """A single literal. Air-side z,t are local seeds, not the lamp position."""
    scene = copy.deepcopy(template or load(HERE/'guided31582.json'))
    if len(scene['populations']) != 1:
        raise ValueError('Transfer a height case to a single crystal population')
    path = target(cfg)
    accelerated = 2 <= len(path) <= 7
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
    return bracket(json.loads(encoded), boxes)


def prepare(scene, boxes, notify):
    """Analyze each shape independently. Never drop rays on a negative result."""
    scene = copy.deepcopy(scene)
    domains = []
    if not scene['path'].strip() or len(target(scene)) < 2 or boxes <= 0:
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
        if scene.get('guide_direction') and domain['direction_seeds']:
            pop['direction_seeds'] = domain['direction_seeds']
    return scene, domains


def axis_requirement(scene):
    """Necessary axial reach for side-only prism prefixes with a cap exit.

    Both external legs have the same signed axial component. The direction
    from any emitting point to the observer is their positive combination.
    The emitting sphere subtends an angular radius asin(radius/distance).
    The azimuth is free. This yields an infimum, never a sampling cutoff.
    """
    if (scene.get('symmetry', 'PBD') or scene['ground']['enabled'] or
            len(scene['lamps']) != 1 or len(scene['populations']) != 1):
        return None
    group, lamp = scene['populations'][0], scene['lamps'][0]
    seq = target(scene) if scene['path'].strip() else []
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


def solid_angles(camera):
    """Exact integral of dA/(1+x^2+y^2)^(3/2) between pixel edges."""
    w, h = camera['width'], camera['height']
    if camera.get('full_sky'):
        if w != 2*h or h < 2:
            raise ValueError('Full sky requires a 2:1 image')
        rows = -np.diff(np.cos(np.linspace(0., math.pi, h+1))) * (2*math.pi/w)
        return np.broadcast_to(rows[:, None], (h, w))
    focal = min(w, h)*.5/math.tan(math.radians(camera['fov'])*.5)
    x = (np.arange(w+1)-w*.5)/focal
    y = ((np.arange(h+1)-h*.5)/focal)[:, None]
    corner = np.arctan2(x*y, np.sqrt(1+x*x+y*y))
    return np.diff(np.diff(corner, axis=1), axis=0)


def spherical_density(images, omega, smoothing):
    """Zonal kernel on S^2, applied by a circular convolution per latitude pair.

    The point at the centre of each bin represents its mass for ranking only.
    Convolve the steradians with the same kernel to normalize near the poles.
    """
    h, w = omega.shape
    if w != 2*h:
        raise ValueError('Full sky requires a 2:1 image')
    angle = math.pi/h
    width = angle * smoothing
    theta = (np.arange(h)+.5)*angle
    lon = np.cos(np.arange(w)*angle)
    c, s = np.cos(theta), np.sin(theta)
    fft = np.fft.rfft(np.asarray(images), axis=-1)
    out = np.empty((len(images), h, w))
    radius = min(h, math.ceil(5*smoothing))
    for j in range(h):
        ix = slice(max(0, j-radius), min(h, j+radius+1))
        cosine = c[j]*c[ix, None] + s[j]*s[ix, None]*lon
        kernel = np.exp((cosine-1.)/(width*width))
        norm = kernel.sum(axis=1) @ omega[ix, 0]
        modes = np.fft.rfft(kernel, axis=-1)
        coeff = np.sum(fft[:, ix] * modes, axis=1)
        out[:, j] = np.maximum(0., np.fft.irfft(coeff, n=w, axis=-1))/norm
    return out


def calibrated_region(ranking, calibration, omega, smoothing, full_sky):
    """Only the ranking run is blurred. Measure power on the unfiltered bins."""
    if full_sky:
        density = spherical_density([ranking], omega, smoothing)[0]
    else:
        area = gaussian_filter(omega, smoothing, mode='constant')
        density = gaussian_filter(ranking, smoothing, mode='constant')/area
    perm = np.argsort(-density.ravel(), kind='stable')
    cut = np.searchsorted(np.cumsum(calibration.ravel()[perm]), .9*calibration.sum())
    threshold = density.ravel()[perm[min(len(perm)-1, cut)]]
    return density >= threshold, float(threshold)


def contributions(samples, totals, mask):
    """Pool only the two check runs. All components share the same fixed region."""
    total = sum(float(frame.sum()) for frame in totals)
    inside = sum(float(frame[mask].sum()) for frame in totals) if mask is not None else 0.
    for i, frame in enumerate(totals):
        if not math.isclose(math.fsum(row['y'][i] for row in samples), float(frame.sum()), rel_tol=1.e-10):
            raise ValueError('Contribution totals do not match the validation frames')
        if mask is not None and not math.isclose(math.fsum(row['inside'][i] for row in samples),
                                                float(frame[mask].sum()), rel_tol=1.e-10):
            raise ValueError('Contributions do not sum to the calibrated region')
    output = []
    for row in samples:
        y = sum(row['y'])
        part = sum(row['inside'])
        # Signed contribution to the change of total Y from check A to B.
        delta = 2*(row['y'][1]-row['y'][0])/total if total else None
        output.append(dict(name=row['name'], layer=row['layer'], check_y=row['y'], delta_total=delta,
                           share=y/total if total else None, check_inside=row['inside'] if inside else None,
                           captured=part/y if inside and y else None, share_inside=part/inside if inside else None))
    return output


def measure(images, omega, smoothing=4.0, full_sky=False):
    """Use the full calibrated level set, including tied cells and holes."""
    if len(images) != 4 or not np.all(omega > 0) or not 0 < smoothing < math.inf:
        raise ValueError('Require four runs, positive pixel areas and a positive smoothing scale')
    y = [np.asarray(img, dtype=np.float64) for img in images]
    if any(a.shape != omega.shape or np.any(a < 0) or not np.isfinite(a).all() for a in y):
        raise ValueError('Invalid linear luminance frame')
    mass = [float(a.sum()) for a in y]
    scope = '4pi observer linear CIE Y' if full_sky else 'in-frame linear CIE Y'
    info = dict(target=.9, scope=scope, full_sky=full_sky, y_sum=mass, smoothing_px=smoothing,
                solid_angle_sr=float(omega.sum()), status='empty', checked=[])
    if min(mass) <= 0:
        return info, None
    if any(np.array_equal(a, b) for i, a in enumerate(y) for b in y[:i]):
        info['status'] = 'duplicate_frames'
        return info, None
    mask, threshold = calibrated_region(y[0], y[1], omega, smoothing, full_sky)
    replica, replica_threshold = calibrated_region(y[2], y[3], omega, smoothing, full_sky)
    overlap = float(omega[mask & replica].sum()/omega[mask | replica].sum())
    coverage = [float(img[mask].sum()/total) for img, total in zip(y, mass)]
    cv = float(np.std(mass, ddof=1)/np.mean(mass))
    info.update(status='unstable', threshold=threshold, training=coverage[0], calibrated=coverage[1],
                solid_angle_iou=overlap, replica_calibrated=float(y[3][replica].sum()/mass[3]),
                checked=coverage[2:], y_sum_cv=cv, mask_pixels=int(mask.sum()), mask_sr=float(omega[mask].sum()),
                touches_crop=not full_sky and bool(np.any(mask[[0,-1]]) or np.any(mask[:, [0,-1]])))
    # Reporting rule, not a confidence interval. No retuning on the check data.
    if min(threshold, replica_threshold) <= 0 or mask.sum() < 4 or cv > .15:
        return info, None
    if max(coverage[1], info['replica_calibrated']) > .91 or overlap < .85:
        return info, None
    if any(abs(x-.90) > .02 for x in coverage[2:]) or abs(coverage[2]-coverage[3]) > .02:
        return info, None
    info['status'] = 'checked'
    return info, mask


def segments(mask, full_sky=False):
    """Grid boundaries, including separate islands and internal holes."""
    for transpose, a in enumerate([mask, mask.T]):
        mode = ('wrap' if transpose else 'edge') if full_sky else 'constant'
        boundaries = np.diff(np.pad(a, ((1, 1), (0, 0)), mode=mode), axis=0)
        for j, row in enumerate(boundaries):
            switches = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for start, end in switches.reshape(-1, 2):
                yield (j, int(start), j, int(end)) if transpose else (int(start), j, int(end), j)


def overlay(dest, mask, image, full_sky=False):
    if mask is not None:
        np.save(dest/'mask.npy', mask)
        draw = ImageDraw.Draw(image)
        h, w = mask.shape
        lines = []
        for x1, y1, x2, y2 in segments(mask, full_sky):
            lines.append(f'M{x1} {y1}L{x2} {y2}')
            draw.line((min(w-1, x1), min(h-1, y1), min(w-1, x2), min(h-1, y2)), fill='#57f0cc')
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'
               f'<path fill="none" stroke="#57f0cc" stroke-width="1" d="{" ".join(lines)}"/></svg>')
        (dest/'boundary.svg').write_text(svg, encoding='utf-8')
    image.save(dest/'flux.png')


def check_scene(scene, engine, output, backend='auto', notify=print, boxes=31, smoothing=4.):
    if not 0 < smoothing < math.inf:
        raise ValueError('A finite positive smoothing scale is required')
    scene, domains = prepare(scene, boxes, notify)
    seed = int(scene.get('seed', 9137)) or 9137
    seeds = [1 + (seed - 1 + 104729*i) % 2147483646 for i in range(4)]
    scene['seed'] = seeds[0]
    notify('1/4   建立亮度分布')
    dest = render(scene, engine, output, backend, notify)
    save(dest/'domains.json', domains)
    training = np.load(dest/'total.npy', allow_pickle=False)
    totals = [training[..., 1]]
    results = load(dest/'results.json')
    full = scene['camera'].get('full_sky', False)
    omega = solid_angles(scene['camera'])
    samples = []
    for i, label in enumerate(('标定范围', '独立复查 A', '独立复查 B'), 1):
        notify(f'{i+1}/4   {label}')
        y = np.zeros(totals[0].shape, dtype=np.float64)
        for term, (name, layer, gain, doc) in enumerate(terms(scene)):
            device = backend
            if backend == 'auto':
                stats = results['terms'][term]['stats']
                device = next((k for k in ('cpu', 'cuda', 'metal') if 'backend='+k in stats), backend)
            # Retain the summed raw Y frame and reproducible seeds, without
            # storing a second full directory tree for every lamp and bounce.
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                frame, stats = trace(engine, doc, Path(tmp)/'trace', device, seeds[i])
                weighted = gain * frame[..., 1].astype(np.float64)
                y += weighted
                if i >= 2:
                    if i == 2:
                        samples.append(dict(name=name, layer=layer, y=[], inside=[]))
                    samples[term]['y'].append(float(weighted.sum()))
                    samples[term]['inside'].append(float(weighted[pilot].sum()))
        totals.append(y)
        np.save(dest/f'Y-{i}.npy', y)
        if i == 1:
            pilot, _ = calibrated_region(totals[0], y, omega, smoothing, full)
    report, mask = measure(totals, omega, smoothing, full)
    report['contributions'] = contributions(samples, totals[2:], mask)
    report.update(seeds=seeds, rays_per_term=scene['rays_per_term'], terms=len(results['terms']),
                  path=scene['path'], symmetry=scene.get('symmetry', 'PBD'),
                  seed_counts=[len(p.get('direction_seeds', [])) for p in scene['populations']])
    requirement = axis_requirement(scene)
    if requirement:
        report['axis_requirement'] = requirement
    save(dest/'flux.json', report)
    overlay(dest, mask, preview(training, results['common_preview_scale']), full)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, nargs='?', default=HERE/'guided31582.json')
    parser.add_argument('--case', type=int, help='Zero-based index in a height case list')
    parser.add_argument('--full-sky', action='store_true', help='4pi camera with width equal to twice the height')
    parser.add_argument('--tilt', type=float)
    parser.add_argument('--zenith', type=float)
    parser.add_argument('--rays', type=int)
    parser.add_argument('--boxes', type=int, default=31)
    parser.add_argument('--smoothing', type=float, default=4.)
    parser.add_argument('--backend', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--output', type=Path, default=HERE/'results')
    args = parser.parse_args()
    scene = load(args.scene)
    if args.case is not None:
        scene = scene[args.case]
    if 'populations' not in scene:
        scene = from_height(scene.get('input', scene))
    for k in ('tilt', 'zenith'):
        if getattr(args, k) is not None:
            for p in scene['populations']:
                p[k] = getattr(args, k)
    if args.full_sky:
        scene['camera'].update(full_sky=True, width=2*scene['camera']['height'])
    if args.rays is not None:
        scene['rays_per_term'] = args.rays
    out = check_scene(scene, (args.engine or find_engine()).resolve(), args.output, args.backend,
                      boxes=args.boxes, smoothing=args.smoothing)
    print(out)
    print(load(out/'flux.json'))


if __name__ == '__main__':
    main()
