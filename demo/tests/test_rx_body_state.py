"""The engine reads the patient's body state on the shared body structure and checks drug effects against it."""

import unittest

from oslian_body.organ_schema import organ_of

from oslian_demo.medication import agent
from oslian_demo.medication.engine.patient_profile import PatientProfile, kdigo_creatinine_stage
from oslian_demo.medication.routes import CLINICAL, DRUGS_PKPD


def analyze(**fields):
    base = {"age": 60, "weight_kg": 70, "egfr": 80, "vitals": {}, "labs": {}}
    base.update(fields)
    out = agent.analyze(base, DRUGS_PKPD, dict(CLINICAL))
    return out["result"], {c["drug"]: c for c in out["result"]["candidates"]}


def body_reasons(candidate):
    return [r for r in candidate["safety"]["reasons"] if r["type"] == "body_state"]


class KdigoTests(unittest.TestCase):
    def stage(self, *series):
        return kdigo_creatinine_stage(series)["stage"]

    def test_one_value_is_not_assessable(self):
        reading = kdigo_creatinine_stage([(0.0, 3.2)])
        self.assertFalse(reading["assessable"])
        self.assertIsNone(reading["stage"])

    def test_stages(self):
        self.assertEqual(self.stage((24.0, 1.0), (0.0, 1.2)), 0)
        self.assertEqual(self.stage((24.0, 1.0), (0.0, 1.3)), 1, "a 0.3 mg/dL rise within 48 h")
        self.assertEqual(self.stage((120.0, 1.0), (0.0, 1.5)), 1, "1.5x the lowest value in 7 days")
        self.assertEqual(self.stage((72.0, 1.0), (0.0, 1.29)), 0, "below 1.5x and no rise within 48 h")
        self.assertEqual(self.stage((100.0, 1.0), (0.0, 2.1)), 2)
        self.assertEqual(self.stage((100.0, 1.0), (0.0, 3.0)), 3)
        self.assertEqual(self.stage((30.0, 3.6), (0.0, 4.1)), 3, ">= 4.0 mg/dL with a 0.5 rise in 48 h")
        self.assertEqual(self.stage((30.0, 4.0), (0.0, 4.1)), 0, "a stable high value is not acute injury")

    def test_values_older_than_7_days_are_not_a_baseline(self):
        self.assertFalse(kdigo_creatinine_stage([(200.0, 0.8), (0.0, 2.0)])["assessable"])


class BodyStateTests(unittest.TestCase):
    def test_findings_are_named_on_the_shared_body_structure(self):
        patient = PatientProfile(vitals={"sbp": 85, "heart_rate": 48}, labs={"potassium": 5.9, "glucose": 60})
        findings = {(f["variable"], f["direction"]): f for f in patient.findings()}
        self.assertEqual(set(findings), {("map", "low"), ("heart_rate", "low"), ("potassium", "high"),
                                         ("glucose", "low")})
        for (variable, _), finding in findings.items():
            self.assertEqual(finding["organ"], organ_of(variable))
        self.assertEqual(findings[("potassium", "high")]["organ"], "kidneys")
        self.assertIn("SBP 85", findings[("map", "low")]["detail"], "the pressure finding says it was a systolic value")

    def test_aki_is_a_kidney_finding_and_asks_for_a_renal_dose_review(self):
        patient = PatientProfile(egfr=90, creatinine_series=[(24.0, 1.0), (0.0, 1.6)])
        self.assertEqual(patient.aki["stage"], 1)
        aki = [f for f in patient.findings() if f["flag"] == "acute_kidney_injury"]
        self.assertEqual((aki[0]["variable"], aki[0]["organ"]), ("creatinine", "kidneys"))
        self.assertIn("renal_dose_review", [f["flag"] for f in patient.flags()],
                      "an eGFR of 90 is not valid while creatinine is rising")

    def test_every_measured_effect_is_on_the_body_structure_and_quotes_its_label(self):
        effects = 0
        for drug, entry in CLINICAL.items():
            for effect in entry.get("measured_effects", []):
                effects += 1
                organ_of(effect["variable"])                       # KeyError for a variable outside the schema
                self.assertIn(effect["direction"], ("low", "high"))
                self.assertIn(effect["label_phrase"], entry["label_sections"][effect["label_section"]],
                              f"{drug}: the phrase must be the label's own words")
        self.assertGreater(effects, 0)


class SafetyRuleTests(unittest.TestCase):
    def test_a_drug_that_raises_potassium_is_flagged_when_potassium_is_already_high(self):
        result, drugs = analyze(indication="hypertension", labs={"potassium": 5.9})
        reasons = body_reasons(drugs["lisinopril"])
        self.assertEqual([(r["variable"], r["organ"]) for r in reasons], [("potassium", "kidneys")])
        self.assertIn("Can cause hyperkalemia", reasons[0]["message"])
        self.assertEqual(drugs["lisinopril"]["safety"]["decision"], "caution")
        self.assertIn({"organ": "kidneys", "variable": "potassium", "direction": "high",
                       "detail": "K+ 5.9 > 5.5 mEq/L"}, result["patient"]["body_state"])

    def test_no_body_state_reason_when_the_value_is_normal_or_moves_the_other_way(self):
        _, drugs = analyze(indication="hypertension", labs={"potassium": 4.5})
        self.assertEqual(body_reasons(drugs["lisinopril"]), [])
        _, drugs = analyze(indication="hypertension", labs={"potassium": 3.1})
        self.assertEqual(body_reasons(drugs["lisinopril"]), [], "lisinopril raises potassium; a low one is not pushed lower")

    def test_rising_creatinine_flags_a_drug_that_worsens_renal_function(self):
        result, drugs = analyze(indication="hypertension", creatinine_series=[[30.0, 1.0], [0.0, 1.4]])
        self.assertEqual(result["patient"]["aki"]["stage"], 1)
        self.assertEqual([r["variable"] for r in body_reasons(drugs["lisinopril"])], ["creatinine"])
        self.assertIn("renal_dose_review", result["patient"]["flags"])

    def test_the_rule_cautions_but_never_withholds_epinephrine_in_anaphylaxis(self):
        _, drugs = analyze(indication="anaphylaxis", vitals={"heart_rate": 122, "sbp": 84},
                           symptoms=["hives", "wheezing"])
        epinephrine = drugs["epinephrine"]
        self.assertEqual([r["variable"] for r in body_reasons(epinephrine)], ["heart_rate"])
        self.assertEqual(epinephrine["safety"]["decision"], "caution")


if __name__ == "__main__":
    unittest.main()
