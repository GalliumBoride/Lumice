"""Offline lamp scene editor and reproducible linear XYZ compositor for Lumice."""

import argparse
import copy
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
XY = ("x_min", "x_max", "y_min", "y_max")


def find_engine():
    build = HERE.parent.parent / "build"
    for folder in (build / "cmake_install/static", build / "Release/static/bin", HERE, HERE.parent):
        for name in ("Lumice.exe", "Lumice"):
            if (folder / name).is_file():
                return folder / name
    raise FileNotFoundError("Pass --engine with a path to the experimental Lumice executable.")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def parse_paths(text):
    """A blank field is unfiltered. Each side of | is a complete face sequence."""
    if not isinstance(text, str):
        raise ValueError("Use a string for the path field.")
    if not text.strip():
        return []
    paths = []
    for member in text.split("|"):
        if not re.fullmatch(r"\s*[0-9]+(?:\s*-\s*[0-9]+)*\s*", member):
            raise ValueError("Use complete face sequences separated by |, for example 3-5 | 1-3.")
        paths.append([int(v) for v in member.split("-")])
    return paths


def terms(scene):
    """One ordinary single-scattering term per source, population and transport path."""
    json.dumps(scene, allow_nan=False)
    camera = scene["camera"]
    ground = scene["ground"]
    rays = scene["rays_per_term"]
    if type(rays) is not int or not 0 < rays <= 2**31 - 1:
        raise ValueError("Rays per term must be a positive integer.")
    seed = scene.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed must be zero or a positive 32-bit integer.")
    if min(scene["medium"]["extinction"], scene["medium"]["range"]) < 0:
        raise ValueError("Range and extinction must be nonnegative.")
    if any(type(camera[key]) is not int or camera[key] <= 0 for key in ("height", "width")):
        raise ValueError("Require positive integer image dimensions.")
    if camera.get("full_sky"):
        if camera["width"] != 2 * camera["height"] or camera["height"] < 2:
            raise ValueError("Full sky uses a 2:1 rectangular resolution")
    elif not 0 < camera["fov"] < 180:
        raise ValueError("Invalid rectilinear camera.")
    if not scene["lamps"] or not scene["populations"]:
        raise ValueError("A scene needs a lamp and a crystal population.")
    if ground["enabled"] and not (0 <= ground["albedo"] <= 1 and ground["z"] < 0
                                  and ground["x_min"] < ground["x_max"] and ground["y_min"] < ground["y_max"]):
        raise ValueError("Ground must be below the eye with ordered XY bounds and albedo in [0,1].")
    paths = parse_paths(scene["path"])
    labels = set(range(1, 9)) | set(range(13, 19)) | set(range(23, 29))
    if any(not set(faces) <= labels or len(faces) > scene["max_hits"] for faces in paths):
        raise ValueError("Check the face labels and maximum hit count.")
    guide = scene.get("guide_direction", False)
    integrate = scene.get("integrate_entry", guide)
    if type(guide) is not bool or type(integrate) is not bool:
        raise ValueError("Use JSON booleans for the sampling options.")
    if integrate and (not paths or any(not 2 <= len(faces) <= 7 for faces in paths)):
        raise ValueError("Entry integration needs 2 to 7 faces in each path.")
    if guide and not integrate:
        raise ValueError("Enable entry integration to use direction guidance.")
    entry = {"crystal": 1, "proportion": 100}
    filters = []
    if paths:
        symmetry = scene.get("symmetry", "")
        if not set(symmetry) <= set("PBD"):
            raise ValueError("Use a combination of P, B and D, or an empty string for a literal.")
        # The top-level filter owns the symmetry of every OR clause.
        for index, faces in enumerate(paths, 1):
            filters.append(dict(id=index, type="raypath", raypath=faces, action="filter_in",
                                symmetry=symmetry if len(paths) == 1 else ""))
        if len(paths) > 1:
            filters.append(dict(id=len(paths) + 1, type="complex", composition=[f["id"] for f in filters],
                                symmetry=symmetry, action="filter_in"))
        entry["filter"] = filters[-1]["id"]
    needs_pyramid = any(f > 8 for faces in paths for f in faces)
    view = dict(azimuth=camera["azimuth"], elevation=camera["elevation"], roll=0)
    lens = {"type": "rectangular", "fov": 180} if camera.get("full_sky") else {"type": "linear", "fov": camera["fov"]}
    renderer = dict(id=1, lens=lens, view=view, visible="full",
                    resolution=[camera["width"], camera["height"]], ev_mode="absolute", intensity_factor=1,
                    background=[0, 0, 0])
    for i, light in enumerate(scene["lamps"], 1):
        x, y, z = (light[k] for k in ("x", "y", "z"))
        distance = math.hypot(x, y, z)
        if not (0 <= light["radius"] < distance and light["power"] >= 0):
            raise ValueError(f"Lamp {i} requires nonnegative power and a radius smaller than its distance.")
        if ground["enabled"] and z - light["radius"] <= ground["z"]:
            raise ValueError(f"Lamp {i} intersects the ground.")
        for j, group in enumerate(scene["populations"], 1):
            if not (group["x_min"] < group["x_max"] and group["y_min"] < group["y_max"]
                    and group["z_min"] < group["z_max"] and group["density"] >= 0 and group["height"] > 0
                    and 0 <= group["zenith"] <= 180 and group["tilt"] >= 0):
                raise ValueError(f"Check bounds, density and orientation of population {j}.")
            if not group.get("pyramid") and needs_pyramid:
                raise ValueError("The selected path uses pyramid faces.")
            lo = max(group["z_min"], ground["z"]) if ground["enabled"] else group["z_min"]
            gain = light["power"] * group["density"]
            if gain == 0 or lo >= group["z_max"]:
                continue
            sun = dict(type="lamp", distance=distance, altitude=math.degrees(math.atan2(z, math.hypot(x, y))),
                       azimuth=math.degrees(math.atan2(y, x)), radius=light["radius"], spectrum=light["spectrum"],
                       range=scene["medium"]["range"], extinction=scene["medium"]["extinction"],
                       z_min=lo, z_max=group["z_max"], crystal_xy={k: group[k] for k in XY})
            if light.get("beam"):
                sun["beam"] = light["beam"]
            if integrate:
                sun["integrate_entry"] = True
                if guide:
                    sun["guide_direction"] = True
                    if len(paths) == 1 and group.get("direction_seeds"):
                        sun["direction_seeds"] = group["direction_seeds"]
            uniform = dict(type="uniform", mean=0, std=360)
            zenith = dict(type="gauss", mean=group["zenith"], std=group["tilt"]) if group["tilt"] else group["zenith"]
            axis = dict(zenith=zenith, azimuth=uniform, roll=uniform)
            pyramid = group.get("pyramid")
            shape = dict(prism_h=group["height"], **pyramid) if pyramid else dict(height=group["height"])
            if "face_distance" in group:
                shape["face_distance"] = group["face_distance"]
            crystal = dict(id=1, type="pyramid" if pyramid else "prism", shape=shape, axis=axis)
            params = dict(light_source=sun, ray_num=rays, max_hits=scene["max_hits"],
                          scattering=[dict(prob=0, entries=[entry])])
            doc = {"scene": params, "crystal": [crystal], "filter": filters, "render": [renderer]}
            label = f"L{i}_C{j}"
            yield label, "direct", gain, doc
            if ground["enabled"] and ground["albedo"] > 0:
                if group["tilt"] == 0:
                    raise ValueError("Snow reflection needs a continuous tilt distribution.")
                bounce = copy.deepcopy(doc)
                bounce["scene"]["light_source"]["snow_reflection"] = {
                    k: ground[k] for k in (*XY, "albedo", "z")}
                yield label, "snow", gain, bounce


def trace(engine, doc, dest, backend, seed):
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "scene.json", doc)
    args = [str(engine), "render", "-f", "scene.json", "-o", ".", "--format", "npy",
            "--raw-normalization", "normalized", "--backend", backend, "-v"]
    if seed:
        args += ["--seed", str(seed)]
    result = subprocess.run(args, cwd=dest, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    output = result.stdout.decode("utf-8", "replace")
    (dest / "run.log").write_text(output, encoding="utf-8")
    if result.returncode or "Stats:" not in output:
        raise RuntimeError(output[-900:] or f"Lumice exited with {result.returncode}")
    if "Lamp options: crystal_xy=true" not in output:
        raise RuntimeError("The executable did not confirm spatial lamp support. Use the bundled Lumice build.")
    light = doc["scene"]["light_source"]
    if light.get("snow_reflection") and "snow_reflection=true" not in output:
        raise RuntimeError(f"Snow reflection unavailable. See {dest / 'run.log'}")
    if light.get("integrate_entry") and not re.search(r"lamp paths=[1-9]", output):
        raise RuntimeError(f"Directed path sampling unavailable. See {dest / 'run.log'}")
    stats = output.rsplit("Stats:", 1)[1].strip().splitlines()[0]
    if backend != "auto" and (f"backend={backend}" not in stats or "fell_back=false" not in stats):
        raise RuntimeError(f"{backend} was requested but not confirmed. See {dest / 'run.log'}")
    if light.get("guide_direction") and "direction_guide=true" not in output:
        raise RuntimeError(f"Direction guide unavailable on this backend. See {dest / 'run.log'}")
    meta = load(dest / "img_01.json")
    xyz = np.load(dest / "img_01.npy", allow_pickle=False)
    width, height = doc["render"][0]["resolution"]
    if (xyz.shape != (height, width, 3) or meta["normalization"] != "normalized" or meta["sim_ray_num"] != doc["scene"]["ray_num"]
            or meta["channels"] != "XYZ" or not np.isfinite(xyz).all()):
        raise ValueError("Incomplete or invalid linear XYZ output.")
    return xyz, stats


def preview(xyz, scale):
    matrix = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.057]])
    rgb = np.maximum(0, (xyz * scale) @ matrix.T)
    rgb = rgb / (1 + rgb)
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return Image.fromarray(np.rint(rgb * 255).astype(np.uint8))


def choose_backend(scene, backend):
    """Keep Lumice routing for ordinary lamps and the built-in path sampler."""
    guide = scene.get("guide_direction", False)
    if not scene.get("integrate_entry", guide):
        return backend
    convex = any(g.get("pyramid") or g.get("face_distance", [1]*6) != [1]*6
                 or not .05 <= g["height"] <= 5 for g in scene["populations"])
    paths = parse_paths(scene["path"])
    if guide or convex or len(paths) != 1 or paths[0][0] <= 2:
        if backend == "metal":
            raise ValueError("Direction guidance and convex or multi-path integration require CPU or CUDA.")
        if backend == "auto" and sys.platform == "darwin":
            return "cpu"
    return backend


def render(scene, engine, output, backend="auto", notify=print):
    from lamp_analysis import axis_requirement, prepare

    work = list(terms(scene))
    backend = choose_backend(scene, backend)
    domains = []
    if scene.get("guide_direction"):
        boxes = scene.get("height_boxes", 31)
        if type(boxes) is not int or not 0 <= boxes <= 4095:
            raise ValueError("Use a height search budget between 0 and 4095.")
        scene, domains = prepare(scene, boxes, notify)
        work = list(terms(scene))
    output.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=output))
    save(dest / "scene.json", scene)
    if domains:
        save(dest / "domains.json", domains)
    size = (scene["camera"]["height"], scene["camera"]["width"], 3)
    layers = {k: np.zeros(size, dtype=np.float64) for k in ("direct", "snow")}
    info = []
    for index, (label, layer, gain, doc) in enumerate(work, 1):
        notify(f"{index}/{len(work)}    {label}    {layer}")
        xyz, stats = trace(engine, doc, dest / (label + "_" + layer), backend, scene.get("seed", 0))
        contribution = xyz.astype(np.float64) * gain
        layers[layer] += contribution
        info.append(dict(term=label, layer=layer, gain=gain, stats=stats, Y=float(contribution[..., 1].sum())))
    layers["total"] = layers["direct"] + layers["snow"]
    y = layers["total"][:, :, 1]
    anchor = np.percentile(y[y > 0], 99.6) if y.max() > 0 else 1
    scale = 2 / anchor
    for key, xyz in layers.items():
        np.save(dest / (key + ".npy"), xyz)
        preview(xyz, scale).save(dest / (key + ".png"))
    totals = {name: float(arr[..., 1].sum()) for name, arr in layers.items()}
    if not math.isclose(math.fsum(item["Y"] for item in info), totals["total"], rel_tol=1e-10):
        raise ValueError("Weighted lamp contributions do not match the composite.")
    for item in info:
        item["share"] = item["Y"] / totals["total"] if totals["total"] > 0 else None
    save(dest / "results.json", {"terms": info, "common_preview_scale": scale, "Y": totals,
                                 "full_sky": scene["camera"].get("full_sky", False),
                                 "axis_requirement": axis_requirement(scene)})
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=HERE / "scene.json")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--backend", choices=["cpu", "cuda", "auto", "metal"], default="auto")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    engine = (args.engine or find_engine()).resolve()
    if args.gui:
        from editor import edit
        edit(args, engine, render, load, save)
    else:
        print(render(load(args.scene), engine, args.output, args.backend))


if __name__ == "__main__":
    main()
