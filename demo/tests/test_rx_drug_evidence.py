"""Directions in drugs_pkpd.json that were checked against published studies stay as checked.

Morphine's venodilation does not lower cardiac filling pressure consistently in left heart
failure (Timmis 1980, Vismara 1976), so preload is not one of its mechanism effects and it
is not a candidate for acute heart failure. Furosemide does lower preload, first by
venodilation and then by diuresis (Dikshit 1973).
"""

import unittest

from oslian_demo.medication import agent
from oslian_demo.medication.routes import CLINICAL, DRUGS_PKPD


def candidates(indication):
    out = agent.analyze({"indication": indication, "age": 60, "weight_kg": 70, "egfr": 80}, DRUGS_PKPD, dict(CLINICAL))
    return {c["drug"]: c for c in out["result"]["candidates"]}


def effects(drug):
    return {(e["variable"], e["max_delta"] < 0) for e in DRUGS_PKPD[drug]["state_effects"]}


class CheckedDrugDirectionsTests(unittest.TestCase):
    def test_morphine_has_no_preload_effect(self):
        self.assertNotIn("preload", {v for v, _ in effects("morphine")})

    def test_morphine_is_not_a_heart_failure_candidate_but_still_treats_pain(self):
        self.assertEqual(set(candidates("acute heart failure")), {"furosemide", "nitroglycerin"})
        self.assertIn("morphine", candidates("acute pain"))

    def test_furosemide_still_lowers_preload(self):
        self.assertIn(("preload", True), effects("furosemide"))

    def test_every_reference_names_a_citation_and_its_finding(self):
        checked = {name: d["references"] for name, d in DRUGS_PKPD.items() if "references" in d}
        self.assertEqual(set(checked), {"furosemide", "morphine"})
        for name, refs in checked.items():
            self.assertTrue(refs, name)
            for r in refs:
                self.assertEqual(set(r), {"citation", "finding"}, name)
                self.assertTrue(r["citation"].strip() and r["finding"].strip(), name)


if __name__ == "__main__":
    unittest.main()
