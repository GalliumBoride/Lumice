"""Lamp product-boundary smoke; numerical backend equivalence lives in parity."""

import copy
import json
import os
import platform

import numpy as np
import pytest
from PIL import Image

from test.e2e._divergent_cases import lamp_scene
from test.e2e.runner import run_lumice


def test_lamp_cli_writes_a_nonempty_image(tmp_path):
    config = tmp_path / "lamp.json"
    config.write_text(json.dumps(lamp_scene(ray_num=4096)))
    result = run_lumice(["-f", str(config), "-o", str(tmp_path), "--backend", "cpu"])
    assert result.returncode == 0, result.stdout + result.stderr
    images = list(tmp_path.glob("img_*.jpg"))
    assert len(images) == 1
    image = np.asarray(Image.open(images[0]))
    assert image.shape[:2] == (64, 128)
    assert image.max() > 0


def test_lamp_inactive_layer_and_probability_do_not_change_first_layer_output(tmp_path):
    doc = lamp_scene(ray_num=512)
    baseline = None
    for probability in (0, 0.5, 1):
        case = copy.deepcopy(doc)
        case["scene"]["scattering"][0]["prob"] = probability
        second = copy.deepcopy(case["crystal"][0])
        second["id"] = 2
        second["axis"]["azimuth"] = {"type": "uniform", "mean": 0, "std": 0}
        case["crystal"].append(second)
        case["scene"]["scattering"].append(
            {"prob": 0, "entries": [{"crystal": 2, "proportion": 100}]})
        config = tmp_path / "lamp.json"
        config.write_text(json.dumps(case))
        result = run_lumice(["-f", str(config), "-o", str(tmp_path),
                             "--backend", "cpu", "--seed", "123"])
        assert result.returncode == 0, result.stdout + result.stderr
        images = list(tmp_path.glob("img_*.jpg"))
        assert len(images) == 1
        image = images[0].read_bytes()
        images[0].unlink()  # The next comparison must use the next run, never a stale image.
        if baseline is None:
            baseline = image
        assert image == baseline
    case["scene"]["scattering"][0]["entries"][0]["crystal"] = 2
    config.write_text(json.dumps(case))
    result = run_lumice(["-f", str(config), "-o", str(tmp_path), "--backend", "cpu"])
    assert result.returncode != 0
    assert "Layer 1, Entry 1" in result.stdout + result.stderr


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    os.environ.get("LUMICE_HAS_CUDA") != "1", reason="requires an enabled CUDA host"))])
def lamp_backend(request):
    return request.param


def _compound_lamp(paths):
    doc = lamp_scene("column", ray_num=65536)
    doc["scene"]["light_source"].update(
        altitude=12, azimuth=0, distance=20, radius=.15, extinction=.001, z_min=-1.6)
    doc["crystal"][0]["shape"]["height"] = 1
    doc["crystal"][0]["axis"]["zenith"]["std"] = 12
    doc["render"][0]["view"]["elevation"] = 0
    doc["filter"] = [dict(id=i, type="raypath", raypath=path, symmetry="", action="filter_in")
                     for i, path in enumerate(paths, 1)]
    doc["filter"].append(dict(id=3, type="complex", composition=[1, 2], symmetry="", action="filter_in"))
    return doc


def _filtered_y(tmp_path, backend, doc, filter_id, expected_paths):
    dest = tmp_path / f"filter-{filter_id}"
    dest.mkdir()
    config = dest / "scene.json"
    case = copy.deepcopy(doc)
    case["scene"]["scattering"][0]["entries"][0]["filter"] = filter_id
    config.write_text(json.dumps(case))
    result = run_lumice(["render", "-f", str(config), "-o", str(dest), "--format", "npy",
                         "--raw-normalization", "normalized", "--backend", backend, "--seed", "417", "-v"])
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    assert f"backend={backend}, fell_back=false" in log, log
    if expected_paths:
        assert f"lamp paths={expected_paths} " in log, log
        if case["scene"]["light_source"].get("guide_direction"):
            assert "direction_guide=true" in log, log
    else:
        assert "lamp ordinary tracing:" in log and "lamp paths=" not in log, log
    meta = json.loads((dest / "img_01.json").read_text())
    assert meta["normalization"] == "normalized" and meta["sim_ray_num"] == case["scene"]["ray_num"]
    xyz = np.load(dest / "img_01.npy", allow_pickle=False)
    assert np.isfinite(xyz).all() and xyz[..., 1].sum() > 0
    return xyz[..., 1].astype(np.float64)


@pytest.mark.parametrize("pyramid", [False, True], ids=["shared_prefix", "guided_pyramid"])
def test_compound_lamp_disjoint_paths_add_once(tmp_path, lamp_backend, pyramid):
    doc = _compound_lamp(([13, 5, 2], [13, 25]) if pyramid else ([3, 5], [3, 5, 7]))
    if pyramid:
        doc["crystal"][0].update(type="pyramid", shape=dict(
            prism_h=.45, upper_h=.55, lower_h=.45, upper_wedge_angle=28, lower_wedge_angle=33,
            face_distance=[1, 1.1, .88, 1, 1.05, .96]))
        doc["scene"]["light_source"].update(integrate_entry=True, guide_direction=True)
    else:
        # The third OR clause overlaps the first. It must not create a second copy.
        doc["filter"][2]["composition"].append([1, 4])
        doc["filter"].append(dict(id=4, type="entry_exit", entry=3, exit=5, symmetry=""))
    a = _filtered_y(tmp_path, lamp_backend, doc, 1, 1)
    b = _filtered_y(tmp_path, lamp_backend, doc, 2, 1)
    union = _filtered_y(tmp_path, lamp_backend, doc, 3, 2)
    # Each single-path run estimates its own contribution, so add rather than average.
    assert union.sum() == pytest.approx(a.sum() + b.sum(), rel=.06, abs=0)
    if not pyramid:
        # 3-5 dominates the total but cannot light the rear hemisphere in this scene.
        # Check the weak continuation separately so a lost 3-5-7 cannot hide in the tolerance.
        rear = np.r_[:32, 96:128]
        assert a[:, rear].sum() == 0 and b[:, rear].sum() > 0
        assert union[:, rear].sum() == pytest.approx(b[:, rear].sum(), rel=.12, abs=0)

        # A candidate 3-5-7 fails the required exit face 5. The sampler may
        # propose it, but the full AND gate must reject it before accumulation.
        doc["filter"].append(dict(id=5, type="complex", composition=[1, [2, 4]],
                                  symmetry="", action="filter_in"))
        gated = _filtered_y(tmp_path, lamp_backend, doc, 5, 2)
        assert gated[:, rear].sum() == 0
        assert gated.sum() == pytest.approx(a.sum(), rel=.06, abs=0)


def test_lamp_forward_transmission_survives_in_union_and_ordinary_trace(tmp_path, lamp_backend):
    # A pair of opposite planes cancels refraction. The projected lamp is
    # smaller than one pixel and straddles both image midlines.
    doc = _compound_lamp(([3, 5], [3, 6]))
    doc["scene"].update(ray_num=262144, max_hits=2)
    doc["render"][0]["view"]["elevation"] = 12
    doc["crystal"][0]["axis"]["zenith"]["std"] = 1
    for f in doc["filter"]:
        f["symmetry"] = "P"
    # With max_hits=2 the end-face test represents the same set, but forces
    # a full incident-direction draw independent of directed path sampling.
    doc["filter"].append(dict(id=4, type="entry_exit", entry=3, exit=6, symmetry="P"))
    direct = _filtered_y(tmp_path, lamp_backend, doc, 2, 6)
    ordinary = _filtered_y(tmp_path, lamp_backend, doc, 4, 0)
    union = _filtered_y(tmp_path, lamp_backend, doc, 3, 12)
    source = np.s_[31:33, 63:65]
    assert direct[source].sum() == pytest.approx(direct.sum(), rel=1e-6, abs=0)
    assert np.count_nonzero(direct[source]) == 4
    assert ordinary.sum() == pytest.approx(direct.sum(), rel=.14, abs=0)
    assert union[source].sum() == pytest.approx(direct.sum(), rel=.10, abs=0)
    assert union.sum() > union[source].sum()


def test_compound_lamp_uses_parent_symmetry_and_deduplicates(tmp_path, lamp_backend):
    doc = _compound_lamp(([3, 5], [4, 6]))
    # The child literals have no symmetry. The parent's six rotations of each coincide.
    doc["filter"][2]["symmetry"] = "P"
    union = _filtered_y(tmp_path, lamp_backend, doc, 3, 6)
    doc["filter"][0]["symmetry"] = "P"
    reference = _filtered_y(tmp_path, lamp_backend, doc, 1, 6)
    assert union.sum() == pytest.approx(reference.sum(), rel=.05, abs=0)


@pytest.mark.parametrize("excluded", [False, True], ids=["uncovered_clause", "negated_union"])
def test_compound_lamp_incomplete_coverage_uses_ordinary_trace(tmp_path, lamp_backend, excluded):
    doc = _compound_lamp(([3, 5], [3, 7]))
    doc["scene"]["light_source"].update(integrate_entry=True, guide_direction=True)
    if excluded:
        doc["filter"][2]["action"] = "filter_out"
    else:
        doc["filter"][1] = dict(id=2, type="entry_exit", entry=1, exit=3, symmetry="")
    _filtered_y(tmp_path, lamp_backend, doc, 3, 0)


@pytest.mark.slow
def test_lamp_capi_analysis_keeps_chain_capture_with_gpu_preference(tmp_path):
    # MC discovery is a CPU session by contract, irrespective of render preference.
    # Check actual chains, not just a nonempty image from a GPU fallback render.
    from test.e2e import capi_runner as cr

    config = tmp_path / "lamp.json"
    doc = lamp_scene(ray_num=4096)
    doc["scene"]["scattering"][0]["prob"] = 1.0
    doc["scene"]["scattering"].append(copy.deepcopy(doc["scene"]["scattering"][0]))
    second = copy.deepcopy(doc["crystal"][0])
    second["id"] = 2
    second["axis"]["azimuth"] = {"type": "uniform", "mean": 0, "std": 0}
    doc["crystal"].append(second)
    doc["scene"]["scattering"][1]["entries"][0]["crystal"] = 2
    doc["filter"] = [{"id": 13, "type": "direction", "az": 0, "el": 20, "radii": 5}]
    doc["scene"]["scattering"][1]["entries"][0]["filter"] = 13
    doc["raypath_color"] = [{"color": [1, 0, 0], "match": [
        {"layer": 1, "crystal": 2, "type": "direction", "az": 0, "el": 20, "radii": 5}]}]
    config.write_text(json.dumps(doc))
    request = cr.LUMICE_RaypathAnalysisRequest()
    request.roi_mode = cr.LUMICE_RAYPATH_ROI_FULL_SKY
    request.infinite = cr.LUMICE_RAYPATH_RAY_BUDGET_SCENE_DEFAULT
    preference = cr.LUMICE_BACKEND_METAL if platform.system() == "Darwin" else cr.LUMICE_BACKEND_CUDA
    result = cr.run_raypath_analysis_capi(str(config), request, sim_seed=42, preferred_backend=preference)
    assert result.active_backend == cr.LUMICE_BACKEND_CPU
    assert result.sim_ray_num == 4096
    assert result.entries
    assert sum(entry.energy for entry in result.entries) > 0
    assert sum(entry.count for entry in result.entries) > 0
    assert all(len(entry.chain) == 1 and entry.chain[0][0] == 1 and entry.chain[0][1]
               for entry in result.entries)


@pytest.mark.slow
def test_directed_lamp_records_unreduced_members_across_cpu_sessions(tmp_path):
    from test.e2e import capi_runner as cr

    doc = lamp_scene("column", ray_num=32768)
    doc["crystal"][0]["shape"]["height"] = 1
    doc["crystal"][0]["axis"]["zenith"]["std"] = 1
    doc["scene"]["light_source"].update(
        altitude=12, azimuth=0, distance=20, radius=.15, extinction=.001, z_min=-1.6, spectrum="D65")
    doc["filter"] = [{"id": 1, "type": "raypath", "raypath": [3, 1, 5, 8, 2],
                      "symmetry": "PBD", "action": "filter_in"}]
    doc["scene"]["scattering"][0]["entries"][0]["filter"] = 1
    config = tmp_path / "column.json"
    config.write_text(json.dumps(doc))
    request = cr.LUMICE_RaypathAnalysisRequest()
    request.roi_mode = cr.LUMICE_RAYPATH_ROI_FULL_SKY
    request.infinite = cr.LUMICE_RAYPATH_RAY_BUDGET_SCENE_DEFAULT
    # Six side labels, two traversal senses, and both choices of first cap.
    expected = {(3 + i, cap, 3 + (i + step) % 6, 3 + (i + step + 3) % 6, 3 - cap)
                for i in range(6) for cap in (1, 2) for step in (-2, 2)}
    first, replay = cr.run_raypath_analysis_capi_sessions(
        str(config), request, sessions=2, sim_seed=9137, num_workers=1, chain_id_symmetry=0)
    assert first.entries == replay.entries
    assert first.sim_ray_num == replay.sim_ray_num == doc["scene"]["ray_num"]
    assert len(first.entries) == len(expected)
    assert all(len(e.chain) == 1 and e.chain[0][0] == 1 and e.energy > 0 for e in first.entries)
    assert {tuple(e.chain[0][1]) for e in first.entries} == expected
    assert first.other_count == first.truncated_chain_count == 0

    # The independent continuous D65 integral (lamp_31582_oracle.py with
    # uniform wavelengths) gives 9.83e-11. Allow MC noise at ~4k exits.
    rendered = cr.run_scene_capi_buffered(str(config), sim_seed=9137)
    assert rendered.routed_backend == "legacy" and not rendered.fell_back
    assert rendered.emitted_energy == pytest.approx(first.sim_ray_num * 87.95327, rel=1e-5)
    assert rendered.flt_buf[:, :, 1].sum() / rendered.emitted_energy == pytest.approx(
        9.83e-11, rel=.15, abs=0)

    doc["scene"]["max_hits"] = 4
    config.write_text(json.dumps(doc))
    short = cr.run_raypath_analysis_capi(str(config), request, num_workers=2, chain_id_symmetry=0)
    assert short.sim_ray_num == first.sim_ray_num
    assert not short.entries and short.other_count == 0
