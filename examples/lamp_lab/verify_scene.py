"""Exercise the editor-to-CLI contract without starting a simulator or opening a window."""

from copy import deepcopy
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import lamp_lab as lab
from lamp_analysis import axis_requirement, prepare


class SceneTest(unittest.TestCase):
    def test_builtin_routes(self):
        for name, faces in (("scene", []), ("path31582", [3, 1, 5, 8, 2])):
            scene = lab.load(lab.HERE / (name + ".json"))
            work = list(lab.terms(scene))
            self.assertEqual(len(work), 1 if faces else 8)
            for _, _, _, doc in work:
                light = doc["scene"]["light_source"]
                self.assertFalse({"guide_direction", "integrate_entry", "direction_seeds"} & light.keys())
                entry = doc["scene"]["scattering"][0]["entries"][0]
                if faces:
                    self.assertEqual(entry["filter"], 1)
                    self.assertEqual(doc["filter"], [dict(id=1, type="raypath", raypath=faces,
                                                         symmetry="", action="filter_in")])
                else:
                    self.assertNotIn("filter", entry)
                    self.assertEqual(doc["filter"], [])
            with patch.object(lab.sys, "platform", "darwin"):
                self.assertEqual(lab.choose_backend(scene, "auto"), "auto")
        scene.pop("symmetry")
        scene.pop("integrate_entry")
        scene.pop("guide_direction")
        self.assertEqual(next(lab.terms(scene))[-1]["filter"][0]["symmetry"], "")
        scene["symmetry"] = "PBD"
        self.assertEqual(next(lab.terms(scene))[-1]["filter"][0]["symmetry"], "PBD")

    def test_guidance_is_opt_in(self):
        for name in ("guided31582", "pyramid1352"):
            scene = lab.load(lab.HERE / (name + ".json"))
            light = next(lab.terms(scene))[-1]["scene"]["light_source"]
            self.assertTrue(light["integrate_entry"] and light["guide_direction"])
            with self.assertRaises(ValueError):
                lab.choose_backend(scene, "metal")
            with patch.object(lab.sys, "platform", "darwin"):
                self.assertEqual(lab.choose_backend(scene, "auto"), "cpu")
            with self.assertRaises(ValueError):
                list(lab.terms(dict(scene, integrate_entry=False)))
        scene["guide_direction"] = False
        with self.assertRaises(ValueError):
            lab.choose_backend(scene, "metal")

    def test_multi_path_filter_and_budget(self):
        scene = lab.load(lab.HERE / "multi_path.json")
        self.assertEqual(scene["path"], "3-5 | 1-3")
        self.assertTrue(scene["integrate_entry"] and scene["guide_direction"])
        for path, symmetry in (("3-5 | 1-3", ""), ("3-5|1-3", "PBD")):
            with self.subTest(path=path):
                work = list(lab.terms(dict(scene, path=path, symmetry=symmetry)))
                self.assertEqual(len(work), 8)
                self.assertEqual(sum(layer == "snow" for _, layer, _, _ in work), 4)
                for _, _, _, doc in work:
                    self.assertEqual(doc["scene"]["ray_num"], scene["rays_per_term"])
                    self.assertEqual(doc["scene"]["scattering"][0]["entries"][0]["filter"], 3)
                    self.assertEqual(doc["filter"], [
                        dict(id=1, type="raypath", raypath=[3, 5], action="filter_in", symmetry=""),
                        dict(id=2, type="raypath", raypath=[1, 3], action="filter_in", symmetry=""),
                        dict(id=3, type="complex", composition=[1, 2], action="filter_in", symmetry=symmetry),
                    ])

    def test_multi_path_diagnostics_and_routing(self):
        scene = lab.load(lab.HERE / "guided31582.json")
        scene.update(path="3-5 | 3-4-5-1")
        scene["populations"][0]["direction_seeds"] = [[.5, .25]]
        with patch("lamp_analysis._solve_geometry") as solve:
            planned, domains = prepare(scene, 31, lambda _: None)
            solve.assert_not_called()
        self.assertEqual(domains, [])
        self.assertIsNone(axis_requirement(planned))
        light = next(lab.terms(planned))[-1]["scene"]["light_source"]
        self.assertTrue(light["guide_direction"] and light["integrate_entry"])
        self.assertNotIn("direction_seeds", light)
        scene["guide_direction"] = False
        with self.assertRaises(ValueError):
            lab.choose_backend(scene, "metal")
        with patch.object(lab.sys, "platform", "darwin"):
            self.assertEqual(lab.choose_backend(scene, "auto"), "cpu")
        scene["integrate_entry"] = False
        self.assertEqual(lab.choose_backend(scene, "metal"), "metal")
        doc = next(lab.terms(scene))[-1]
        self.assertNotIn("integrate_entry", doc["scene"]["light_source"])
        self.assertEqual(doc["filter"][-1]["composition"], [1, 2])

    def test_validate_each_alternative(self):
        scene = lab.load(lab.HERE / "multi_path.json")
        for path in ("3-5 |", " | 3-5", "3-5||1-3", "3-5|3--4", "3-5|3-9", "3-5|13-5-2", "3-5|3"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                list(lab.terms(dict(scene, path=path)))
        with self.assertRaises(ValueError):
            list(lab.terms(dict(scene, path="3-5|3-4-5-1", max_hits=3)))
        pyramid = lab.load(lab.HERE / "pyramid1352.json")
        doc = next(lab.terms(dict(pyramid, path="13-5-2|13-25|13-2-16")))[-1]
        self.assertEqual(doc["filter"][-1]["composition"], [1, 2, 3])

    def test_multi_path_sampling_fallback(self):
        doc = next(lab.terms(lab.load(lab.HERE / "multi_path.json")))[-1]
        for route, error in (("ordinary tracing", "Directed path"), ("paths=2 direction_guide=false", "Direction guide")):
            log = f"Lamp options: crystal_xy=true\nCPU lamp {route}\nStats: backend=cpu, fell_back=false\n"
            with self.subTest(route=route), TemporaryDirectory(dir=lab.HERE) as folder, patch.object(
                    lab.subprocess, "run", return_value=CompletedProcess([], 0, stdout=log.encode())):
                with self.assertRaisesRegex(RuntimeError, error):
                    lab.trace("Lumice", doc, Path(folder) / "trace", "cpu", 0)

    def test_weighted_terms_and_cli(self):
        scene = lab.load(lab.HERE / "scene.json")
        scene["camera"].update(width=6, height=3, full_sky=True)
        scene["lamps"][1]["power"] = .5
        scene["populations"][1]["density"] = 2.
        original = deepcopy(scene)

        def fake_cli(args, cwd, **kwargs):
            self.assertEqual(args, ["Lumice", "render", "-f", "scene.json", "-o", ".", "--format", "npy",
                                    "--raw-normalization", "normalized", "--backend", "cpu", "-v",
                                    "--seed", str(scene["seed"])])
            doc = lab.load(cwd / "scene.json")
            snow = "snow_reflection" in doc["scene"]["light_source"]
            self.assertEqual(doc["render"][0]["lens"], {"type": "rectangular", "fov": 180})
            lab.save(cwd / "img_01.json", dict(sim_ray_num=scene["rays_per_term"], normalization="normalized",
                                               channels="XYZ"))
            np.save(cwd / "img_01.npy", np.full((3, 6, 3), .25 if snow else 1., dtype=np.float32))
            log = (f"Lamp options: crystal_xy=true snow_reflection={str(snow).lower()} integrate_entry=false\\n"
                   "Stats: backend=cpu, fell_back=false\\n")
            return CompletedProcess(args, 0, stdout=log.encode())

        with TemporaryDirectory(dir=lab.HERE) as folder, patch.object(lab.subprocess, "run", side_effect=fake_cli):
            out = lab.render(scene, "Lumice", Path(folder), "cpu", notify=lambda _: None)
            report = lab.load(out / "results.json")
            self.assertEqual(scene, original)
            self.assertEqual(report["Y"], {"direct": 81., "snow": 20.25, "total": 101.25})
            self.assertTrue(report["full_sky"])
            self.assertAlmostEqual(sum(row["share"] for row in report["terms"]), 1.)
            self.assertEqual(sum(row["Y"] for row in report["terms"]), 101.25)
            self.assertTrue(np.array_equal(np.load(out / "total.npy"), np.full((3, 6, 3), 5.625)))

    def test_reject_backend_fallback(self):
        scene = lab.load(lab.HERE / "path31582.json")
        doc = next(lab.terms(scene))[-1]
        log = b"Lamp options: crystal_xy=true\\nStats: backend=cpu, fell_back=true\\n"
        with TemporaryDirectory(dir=lab.HERE) as folder, patch.object(lab.subprocess, "run") as cli:
            cli.return_value = CompletedProcess([], 0, stdout=log)
            with self.assertRaisesRegex(RuntimeError, "cuda was requested"):
                lab.trace("Lumice", doc, Path(folder) / "trace", "cuda", 0)
            self.assertNotIn("--seed", cli.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
