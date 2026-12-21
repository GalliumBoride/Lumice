"""Check literal optical, finite and polar curves independently of flux fitting."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import viewer


def inspect(cut):
    assert "error" not in cut, cut
    kinds = Counter()
    issue = 0
    peak = 0.
    for layer in cut["layers"]:
        issue += layer["unresolved"] + layer["failed"]
        expected = {"finite": (0, 1), "optical": (2, 3, 4), "caustic": (5,), "polar": (6,)}
        for arc in layer["arcs"]:
            k = arc["kind"]
            assert k in expected[layer["type"]], (k, layer["type"])
            kinds[k] += 1
            assert arc["sky"]
            for node in arc["sky"]:
                assert abs(math.hypot(*node)-1.) < 2.e-7, node
            for side, piece in viewer.pieces(arc["sky"]):
                assert piece and all(side * node[2] >= -1.e-10 for node in piece)
            peak = max(peak, arc.get("max_residual", 0.))
    return dict(kinds=dict(kinds), max_residual=peak, failed_or_unresolved=issue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()
    if args.engine:
        viewer.ENGINE = args.engine.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    cases = json.loads((viewer.HERE.parent / "lamp_lab/height_cases.json").read_text(encoding="utf-8"))
    summary = []
    found = set()
    for cfg in cases:
        values = [cfg["path"], "5", "90", "0.01", "12", str(cfg["height"]), str(cfg["n"]),
                  ",".join(map(str, cfg.get("face_distance", [1]*6))), ""]
        if "pyramid" in cfg:
            values[-1] = ",".join(str(cfg["pyramid"][k]) for k in
                                  ("upper_h", "lower_h", "upper_wedge_angle", "lower_wedge_angle"))
        center = viewer.query(values)
        assert center["slice_keys"] == ["90", "90"]
        if cfg["path"] == "13-2-16":
            assert center["boundary_sets"]["90"]["layers"][-1]["type"] == "collapsed"
        cells = {}
        for offset in (0, -1, 1):
            doc = center if not offset else viewer.query(values, offset)
            assert doc["results"] == center["results"]
            for key, cut in doc["boundary_sets"].items():
                cells[key] = inspect(cut)
                found.update(cells[key]["kinds"])
        assert set(cells) == {"90", "89.99", "90.01", "78", "102"}
        for flux in center["results"]:
            assert flux["status"] == 0 and flux["edges"] and abs(flux["check"]-.9) <= .02
        (args.output / (cfg["path"] + ".json")).write_text(json.dumps(center, allow_nan=False), encoding="utf-8")
        row = {k: v for k, v in center.items() if k not in ("results", "boundary_sets")}
        row["results"] = [dict({k: v for k, v in f.items() if k != "edges"}, segments=len(f["edges"]))
                          for f in center["results"]]
        row["cuts"] = cells
        summary.append(row)
        print(cfg["path"], [f["check"] for f in row["results"]], cells["90"], flush=True)
    assert found == set(range(6)), found
    polar = viewer.query(["3-5", "20", "0", "0.01", "12", "1", "1.31"])
    assert set(inspect(polar["boundary_sets"]["0"])["kinds"]) == {6}
    assert viewer.query(["3-5", "20", "0", "0.01", "12", "1", "1.31"], -1)["slice_keys"] == ["0.01", "12"]
    assert viewer.query(["3-5", "20", "180", "0.01", "12", "1", "1.31"], 1)["slice_keys"] == ["179.99", "168"]
    (args.output/"sun.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Polar family, both pole crossings and five geometrical slices per path checked")


if __name__ == "__main__":
    main()
