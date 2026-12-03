"""Each candidate shows what it does to the body: the effects that treat this case, its other
NLM MED-RT effects, and what its FDA label says it may change — each with its source."""

import unittest

from oslian_body.organ_schema import CANONICAL_ORGAN_VARIABLES

from oslian_demo.medication import agent
from oslian_demo.medication.engine.body_effects import body_effects
from oslian_demo.medication.routes import DRUGS


def analyze(indication):
    out = agent.analyze({"indication": indication, "age": 60, "weight_kg": 70, "egfr": 80}, DRUGS)
    return out, {c["drug"]: c for c in out["result"]["candidates"]}


def find(items, variable, arrow):
    hits = [e for e in items if e["variable"] == variable and e["arrow"] == arrow]
    return hits[0] if hits else None


class BodyEffectsTests(unittest.TestCase):
    def test_an_antihypertensive_treats_pressure_by_its_medrt_effect(self):
        _, drugs = analyze("hypertension")
        treats = drugs["lisinopril"]["body_effects"]["treats"]
        pressure = find(treats, "systemic_BP", "↓")
        self.assertIsNotNone(pressure)
        self.assertEqual(pressure["sources"][0], "NLM MED-RT: Decreased Blood Pressure")
        self.assertEqual(pressure["organs"], ["blood_vessels"])

    def test_an_effect_both_sources_state_is_one_item_with_both(self):
        _, drugs = analyze("hypertension")
        effects = drugs["lisinopril"]["body_effects"]
        potassium = [e for g in effects.values() for e in g if e["variable"] == "potassium" and e["arrow"] == "↑"]
        self.assertEqual(len(potassium), 1)
        sources = potassium[0]["sources"]
        self.assertTrue(sources[0].startswith("NLM MED-RT: "))
        self.assertTrue(any(s.startswith("FDA label") and "hyperkal" in s.lower() for s in sources), sources)

    def test_what_only_the_label_says_is_quoted_from_it(self):
        _, drugs = analyze("hypertension")
        creatinine = find(drugs["lisinopril"]["body_effects"]["may_change"], "creatinine", "↑")
        self.assertIsNotNone(creatinine)
        self.assertEqual(creatinine["organs"], ["kidneys"])
        self.assertTrue(creatinine["sources"][0].startswith("FDA label, warnings and precautions: “"))

    def test_the_graph_draws_what_each_drug_may_change(self):
        out, drugs = analyze("hypertension")
        graph = out["graph"]
        effects = {n["id"] for n in graph["nodes"] if n["group"] == "effect"}
        expected = {f"effect:{e['state']}:{e['direction']}" for c in drugs.values()
                    for e in c["body_effects"]["may_change"]}
        self.assertEqual(effects, expected)
        self.assertIn("effect:creatinine:high", effects)
        self.assertIn("drug:lisinopril", {e["from"] for e in graph["edges"] if e["to"] == "effect:creatinine:high"})

    def test_blood_effects_are_listed_not_drawn(self):
        _, drugs = analyze("venous thromboembolism")
        clotting = find(drugs["heparin"]["body_effects"]["treats"], "coagulation_cascade", "↓")
        self.assertEqual((clotting["organ"], clotting["organs"]), ("blood", []))

    def test_every_drug_effect_maps_to_schema_organs(self):
        for name, data in DRUGS.items():
            for group in body_effects(data, []).values():
                for e in group:
                    self.assertTrue(set(e["organs"]) <= set(CANONICAL_ORGAN_VARIABLES), (name, e))


if __name__ == "__main__":
    unittest.main()
