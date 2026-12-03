"""Each candidate shows what it does to the body: its treatment effect, other mechanism effects, and what it may change."""

import unittest

from oslian_body.organ_schema import CANONICAL_ORGAN_VARIABLES

from oslian_demo.medication import agent
from oslian_demo.medication.engine.body_effects import body_effects
from oslian_demo.medication.routes import CLINICAL, DRUGS_PKPD


def analyze(indication):
    out = agent.analyze({"indication": indication, "age": 60, "weight_kg": 70, "egfr": 80}, DRUGS_PKPD, dict(CLINICAL))
    return out, {c["drug"]: c for c in out["result"]["candidates"]}


def names(items):
    return [(e["variable"], e["arrow"], e["organ"]) for e in items]


class BodyEffectsTests(unittest.TestCase):
    def test_an_antihypertensive_lowers_pressure_and_may_raise_kidney_values(self):
        _, drugs = analyze("hypertension")
        effects = drugs["lisinopril"]["body_effects"]
        self.assertIn(("systemic_BP", "↓", "heart"), names(effects["treats"]))
        self.assertEqual(names(effects["also"]), [("angiotensin_II", "↓", "vessel")])
        self.assertEqual(names(effects["may_change"]), [("potassium", "↑", "kidneys"), ("creatinine", "↑", "kidneys")])
        self.assertTrue(all(s.startswith("label, warnings and precautions") for e in effects["may_change"]
                            for s in e["sources"]), "these two come from the label, quoted")

    def test_the_same_effect_from_label_and_estimate_is_one_item_with_both_sources(self):
        _, drugs = analyze("anaphylaxis")
        heart_rate = [e for e in drugs["epinephrine"]["body_effects"]["may_change"] if e["variable"] == "heart_rate"]
        self.assertEqual(len(heart_rate), 1)
        self.assertEqual(len(heart_rate[0]["sources"]), 2)
        self.assertIn("unreviewed", heart_rate[0]["sources"][1])

    def test_an_estimate_without_a_label_is_marked_as_an_estimate(self):
        _, drugs = analyze("acute heart failure")
        may = drugs["furosemide"]["body_effects"]["may_change"]
        self.assertEqual(names(may), [("hypovolemia", "↑", "whole body")])
        self.assertIn("unreviewed", may[0]["sources"][0])

    def test_the_graph_draws_what_each_drug_may_change(self):
        out, _ = analyze("hypertension")
        graph = out["graph"]
        effects = {n["id"]: n for n in graph["nodes"] if n["group"] == "effect"}
        self.assertEqual(set(effects), {"effect:potassium:high", "effect:creatinine:high"})
        self.assertIn("kidneys", effects["effect:potassium:high"]["label"])
        edges = [(e["from"], e["to"], e["label"]) for e in graph["edges"] if e["to"] in effects]
        self.assertIn(("drug:lisinopril", "effect:potassium:high", "may raise"), edges)

    def test_drugs_that_share_an_effect_share_one_node(self):
        out, _ = analyze("anaphylaxis")
        graph = out["graph"]
        heart_rate = "effect:cardiovascular.heart_rate:high"
        self.assertEqual([n["id"] for n in graph["nodes"]].count(heart_rate), 1)
        self.assertEqual({e["from"] for e in graph["edges"] if e["to"] == heart_rate},
                         {"drug:epinephrine", "drug:albuterol"})

    def test_each_effect_names_the_figure_organs_it_sits_in(self):
        _, drugs = analyze("hypertension")
        effects = drugs["lisinopril"]["body_effects"]
        self.assertEqual([e["organs"] for e in effects["may_change"]], [["kidneys"], ["kidneys"]])
        self.assertEqual([e["organs"] for e in effects["also"]], [["blood_vessels"]])

    def test_blood_skin_and_whole_body_are_not_drawn(self):
        _, drugs = analyze("acute heart failure")
        self.assertEqual(drugs["furosemide"]["body_effects"]["may_change"][0]["organs"], [])

    def test_every_drug_effect_maps_to_schema_organs(self):
        for name, data in DRUGS_PKPD.items():
            for group in body_effects(data, CLINICAL.get(name), []).values():
                for e in group:
                    self.assertTrue(set(e["organs"]) <= set(CANONICAL_ORGAN_VARIABLES), (name, e))


if __name__ == "__main__":
    unittest.main()
