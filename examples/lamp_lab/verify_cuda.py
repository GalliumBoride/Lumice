"""Compare the same deterministic shapes and angular distributions on CPU and CUDA.

Samples and wavelength draws are independent across backends. Compare integrated
Y and first directional moments. Timing includes CLI startup and file I/O.
"""
import argparse
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np

from lamp_analysis import from_height, prepare
from lamp_lab import HERE, find_engine, load, save, terms, trace


def summarize(y):
    h, w = y.shape
    lat = np.pi*(.5-(np.arange(h)+.5)/h)[:, None]
    lon = 2*np.pi*((np.arange(w)+.5)/w-.5)
    total = float(y.sum())
    if not total > 0:
        raise AssertionError('No light in a positive reference case')
    modes = [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
    return total, [float(np.sum(y*m)/total) for m in modes]


def compare(scene, engine, runs, folder):
    scene, _ = prepare(scene, 31, lambda _: None)
    doc = list(terms(scene))[0][-1]
    rows = []
    for j in range(runs):
        for backend in (('cpu','cuda') if j % 2 else ('cuda','cpu')):
            seed = 91021 + 107033*j + (30001 if backend == 'cuda' else 0)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                dest = Path(tmp)/'trace'
                start = time.perf_counter()
                xyz, stats = trace(engine, doc, dest, backend, seed)
                elapsed = time.perf_counter()-start
                log = (dest/'run.log').read_text(encoding='utf-8')
                assert backend.upper()+' lamp paths=' in log and ' convex direction_guide=' in log, log[-1000:]
                assert 'backend='+backend in stats and 'fell_back=false' in stats
                total, moment = summarize(xyz[..., 1].astype(np.float64))
                rows.append(dict(seed=seed, backend=backend, seconds=elapsed, Y=total, moment=moment))
    summary = {}
    for backend in ('cpu','cuda'):
        group = [r for r in rows if r['backend']==backend]
        values = [r['Y'] for r in group]
        summary[backend] = dict(median_s=statistics.median(r['seconds'] for r in group),
                                Y=statistics.mean(values), sd=statistics.stdev(values),
                                moment=np.mean([r['moment'] for r in group], axis=0).tolist())
    a, b = summary['cpu'], summary['cuda']
    rel = abs(a['Y']-b['Y'])/a['Y']
    shift = float(np.linalg.norm(np.subtract(a['moment'], b['moment'])))
    result = dict(path=scene['path'], sigma=scene['populations'][0]['tilt'], symmetry=scene['symmetry'],
                  rays=scene['rays_per_term'], relative_Y_error=rel, moment_difference=shift,
                  wall_time_ratio=a['median_s']/b['median_s'], backends=summary, samples=rows)
    print(scene['path'], 'sigma', result['sigma'], 'Y delta', f'{rel:.3%}', 'moment', f'{shift:.5f}',
          'CPU/CUDA', f"{result['wall_time_ratio']:.2f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'cuda-checks')
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--rays', type=int, default=262144)
    parser.add_argument('--runs', type=int, default=4)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error('Use at least two independent runs')
    args.output.mkdir(parents=True, exist_ok=True)
    engine = (args.engine or find_engine()).resolve()
    cases = load(HERE/'height_cases.json')
    tests = [(cases[2], .01, ''), (cases[2], 12., ''), (cases[3], 12., ''), (cases[4], 12., ''),
             (cases[2], 3., 'PBD'), (dict(cases[5], face_distance=cases[2]['face_distance']), 12., '')]
    data = []
    for cfg, tilt, sym in tests:
        scene = from_height(cfg, tilt=tilt, rays=args.rays, guided=True)
        scene['camera'].update(full_sky=True, width=384, height=192)
        scene['symmetry'] = sym
        data.append(compare(scene, engine, args.runs, args.output))
        save(args.output/'cuda.json', data)
    # Regression guards. The JSON includes per-seed measurements for review.
    assert all(r['relative_Y_error'] < .03 and r['moment_difference'] < .03 for r in data)


if __name__ == '__main__':
    main()
