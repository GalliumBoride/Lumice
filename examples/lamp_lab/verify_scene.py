"""Exercise the editor-to-CLI contract without starting a simulator or opening a window."""

from copy import deepcopy
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import lamp_lab as lab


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
