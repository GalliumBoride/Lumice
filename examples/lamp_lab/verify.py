"""Numerical checks for the example. Run with the same Python and CLI as lamp_lab.py."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lamp_lab import HERE, load, render, find_engine, terms, trace


def check(engine, backend, work):
    scene = load(HERE / "scene.json")
    scene["rays_per_term"] = 65536
    scene["camera"].update(width=128, height=80)
    scene["lamps"] = scene["lamps"][:1]
    scene["populations"] = scene["populations"][:1]
    scene["ground"]["albedo"] = 0
    pop = scene["populations"][0]
    pop.update(x_min=-101, x_max=101, y_min=-101, y_max=101)
    quiet = lambda _: None

    def run(doc):
        result = render(doc, engine, work, backend, quiet)
        files = [np.load(result / (name + ".npy")) for name in ("total", "direct", "snow")]
        assert all(np.isfinite(x).all() for x in files)
        np.testing.assert_array_equal(files[0], files[1] + files[2])
        return files

    total, direct, snow = run(scene)
    assert direct.sum() > 0 and not np.any(snow)
    pair = deepcopy(scene)
    pair["lamps"][0]["power"] = .5
    pair["lamps"] *= 2
    split, _, _ = run(pair)
    # Independent GPU launches may differ in the last few bits of atomic reduction.
    np.testing.assert_allclose(split, total, rtol=5e-5, atol=1e-11)
    excluded = deepcopy(scene)
    excluded["populations"][0].update(x_min=101, x_max=102)
    assert not np.any(run(excluded)[0])
    divided = deepcopy(scene)
    other = deepcopy(pop)
    divided["populations"][0]["y_max"] = 0
    other["y_min"] = 0
    divided["populations"].append(other)
    np.testing.assert_allclose(run(divided)[0], direct, rtol=5e-5, atol=1e-11)
    scene["ground"]["albedo"] = .8
    _, unchanged, reflected = run(scene)
    np.testing.assert_allclose(unchanged, direct, rtol=5e-5, atol=1e-11)
    assert reflected.sum() > 0
    scene["ground"]["albedo"] = .4
    _, _, half = run(scene)
    np.testing.assert_allclose(half * 2, reflected, rtol=5e-5, atol=1e-11)
    doc = list(terms(scene))[1][3]
    doc["scene"]["light_source"]["snow_reflection"]["albedo"] = 0
    zero, _ = trace(engine, doc, work / "zero", backend, scene["seed"])
    assert not np.any(zero)
    print(backend, "OK: additivity, empty box, spatial split, direct, albedo and zero bounce")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        check((args.engine or find_engine()).resolve(), args.backend, Path(folder))
