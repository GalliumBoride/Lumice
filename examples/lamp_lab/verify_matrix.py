"""Render seven literals at two spreads with independent calibration/validation.

Run from the same installation as lamp_lab.py. The full matrix can take
several minutes. Output includes the input scenes and linear arrays.
"""
from argparse import ArgumentParser
import time
from pathlib import Path

from lamp_flux import HERE, check_scene, find_engine, from_height, load, save


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'matrix')
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--prism', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--pyramid', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--full-sky', action='store_true')
    args = parser.parse_args()
    engine = (args.engine or find_engine()).resolve()
    results = []
    for cfg in load(HERE/'height_cases.json'):
        for sigma in (.01, 12.):
            backend = args.pyramid if cfg.get('pyramid') else args.prism
            scene = from_height(cfg, tilt=sigma, rays=1048576)
            scene['seed'] = 83579
            scene['camera'].update(width=640 if args.full_sky else 512, height=320, full_sky=args.full_sky)
            start = time.monotonic()
            dest = check_scene(scene, engine, args.output, backend, notify=lambda msg: None)
            report = load(dest/'flux.json')
            domain = load(dest/'domains.json')[0]['domain']
            term = load(dest/'results.json')['terms'][0]
            assert 'backend='+backend in term['stats'] and 'fell_back=false' in term['stats']
            result = dict(path=scene['path'], H=cfg['height'], sigma=sigma, backend=backend,
                          folder=dest.name, status=report['status'], checks=report['checked'],
                          cv=report.get('y_sum_cv'), overlap=report.get('solid_angle_iou'),
                          crop=report.get('touches_crop'), seeds=report['seed_counts'],
                          inner=domain['inner'], outer=domain['outer'], seconds=time.monotonic()-start)
            results.append(result)
            print(result, flush=True)
            save(args.output/'matrix.json', results)
    assert all(row['status'] == 'checked' for row in results)


if __name__ == '__main__':
    main()
