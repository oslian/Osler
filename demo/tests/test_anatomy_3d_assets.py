"""The 3D body the figure draws: built, credited, complete, and pinned."""

import json
import re
import unittest

from oslian_demo.config import ANATOMY_ASSETS_DIR, FRONTEND_DIR, JS_DIR
from oslian_demo.monitoring.anatomy import CANONICAL_ORGANS

BODY = json.loads((ANATOMY_ASSETS_DIR / "body.json").read_text(encoding="utf-8"))
BUFFER = (ANATOMY_ASSETS_DIR / BODY["buffer"]).read_bytes()
HTML = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
LICENSE = (FRONTEND_DIR.parent / "LICENSE").read_text(encoding="utf-8")


class BodyFileTests(unittest.TestCase):
    def test_every_canonical_organ_is_drawn_or_listed_as_missing_and_nothing_else(self):
        organs = {m["id"] for m in BODY["meshes"] if m["kind"] == "organ"}
        missing = {m["id"] for m in BODY["missing"]}
        self.assertEqual(organs | missing, set(CANONICAL_ORGANS))
        self.assertEqual(organs & missing, set())
        self.assertEqual({m["id"] for m in BODY["meshes"] if m["kind"] == "context"}, {"skin"})

    def test_every_stand_in_says_what_it_is(self):
        notes = {m["id"]: m["note"] for m in BODY["meshes"]}
        for organ in ("lungs", "liver", "bone_marrow", "skeletal_muscle", "blood_vessels"):
            self.assertTrue(notes[organ], organ)
        self.assertIn("not in this model", notes["lungs"])

    def test_every_mesh_lies_inside_the_buffer_and_is_aligned(self):
        self.assertEqual(len(BUFFER), BODY["bytes"])
        for m in BODY["meshes"]:
            n, i = m["vertex_count"] * 3, m["index_count"]
            for offset, size in ((m["positions"], n * 4), (m["normals"], n * 2), (m["indices"], i * 4)):
                self.assertEqual(offset % 4, 0, m["id"])
                self.assertLessEqual(offset + size, len(BUFFER), m["id"])
            self.assertEqual(i % 3, 0, m["id"])

    def test_the_source_and_its_licence_are_recorded_and_shown(self):
        source = BODY["source"]
        self.assertEqual(source["licence"], "CC BY 4.0")
        self.assertEqual(source["commit"], "1c38bf35c254a891200d3cedecfd57abebe83d8d")
        self.assertIn("The Database Center for Life Science", source["credit"])
        self.assertIn("BodyParts3D", LICENSE)
        self.assertIn("built.credit", (JS_DIR / "stream" / "anatomy.js").read_text(encoding="utf-8"))

    def test_three_js_is_pinned_by_integrity_hash(self):
        importmap = json.loads(re.search(r'<script type="importmap"[^>]*>(.*?)</script>', HTML, re.S).group(1))
        used = [importmap["imports"]["three"],
                importmap["imports"]["three/addons/"] + "controls/OrbitControls.js"]
        for url in used:
            self.assertRegex(importmap["integrity"][url], r"^sha384-[A-Za-z0-9+/]{64}$", url)
        self.assertIn("@0.159.0/", importmap["imports"]["three"])


if __name__ == "__main__":
    unittest.main()
