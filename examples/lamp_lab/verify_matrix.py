"""Render seven guided literal paths at two spreads and record the corresponding height bounds.

Each case uses one independent scene. Figures are relative linear Y measurements
for the requested camera and do not provide confidence intervals.
"""
from argparse import ArgumentParser
import time
from pathlib import Path

from lamp_analysis import from_height
from lamp_lab import HERE, find_engine, load, render, save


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
            scene = from_height(cfg, tilt=sigma, rays=1048576, guided=True)
            scene['seed'] = 83579
            scene['camera'].update(width=640 if args.full_sky else 512, height=320, full_sky=args.full_sky)
            start = time.monotonic()
            dest = render(scene, engine, args.output, backend, notify=lambda msg: None)
            report = load(dest/'results.json')
            domain = load(dest/'domains.json')[0]['domain']
            term = report['terms'][0]
            assert 'backend='+backend in term['stats'] and 'fell_back=false' in term['stats']
            result = dict(path=scene['path'], H=cfg['height'], sigma=sigma, backend=backend,
                          folder=dest.name, Y=report['Y']['total'], full_sky=report['full_sky'],
                          seeds=len(domain['direction_seeds']),
                          inner=domain['inner'], outer=domain['outer'], seconds=time.monotonic()-start)
            results.append(result)
            print(result, flush=True)
            save(args.output/'matrix.json', results)
    assert all(row['Y'] > 0 for row in results)


if __name__ == '__main__':
    main()
