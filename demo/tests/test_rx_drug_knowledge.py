"""Every listed drug comes from the official sources, and every claim about it can be traced back to them."""

import json
import re
import unittest

from oslian_body.organ_schema import CANONICAL_ORGAN_VARIABLES, organ_of

from oslian_demo.config import MEDICATION_DATA_DIR
from oslian_demo.medication import case_targets
from oslian_demo.medication.engine import reasoning_engine
from oslian_demo.medication.engine.fda_label import indication_text
from oslian_demo.medication.engine.medrt_vocabulary import _PE

KNOWLEDGE = json.loads((MEDICATION_DATA_DIR / "drug_knowledge.json").read_text(encoding="utf-8"))
DRUGS = KNOWLEDGE["drugs"]


class SourceTests(unittest.TestCase):
    def test_the_file_names_its_two_official_sources(self):
        sources = KNOWLEDGE["_metadata"]["sources"]
        self.assertEqual(set(sources.values()), {"https://rxnav.nlm.nih.gov/REST/rxclass",
                                                 "https://rxnav.nlm.nih.gov/REST",
                                                 "https://api.fda.gov/drug/label.json"})
        self.assertEqual(KNOWLEDGE["_metadata"]["drug_count"], len(DRUGS))

    def test_no_hand_written_drug_data_is_left(self):
        for name in ("drugs_pkpd.json", "demo_clinical_data.json"):
            self.assertFalse((MEDICATION_DATA_DIR / name).exists(), name)

    def test_every_indication_has_candidates(self):
        for key in case_targets.INDICATIONS:
            self.assertTrue(reasoning_engine.candidates(key, [], DRUGS), key)

    def test_both_sources_agree_on_every_listed_indication(self):
        for name, d in DRUGS.items():
            label = indication_text(d["label"]["label_sections"]).lower()
            for key, support in d["indications"].items():
                spec = case_targets.INDICATIONS[key]
                for m in support["medrt"]:
                    self.assertIn(m["condition"], spec["medrt_conditions"], (name, key))
                    self.assertIn(m["relation"], ("may_treat", "may_prevent"), (name, key))
                self.assertTrue(support["label_terms"], (name, key))
                for term in support["label_terms"]:
                    self.assertIn(term, spec["label_terms"])
                    self.assertRegex(label, r"\b" + re.escape(term), (name, key))

    def test_each_label_is_a_single_ingredient_prescription_label(self):
        for name, d in DRUGS.items():
            ids = d["label"]["identifiers"]
            self.assertEqual(ids["product_type"], "HUMAN PRESCRIPTION DRUG", name)
            self.assertEqual(len(ids["substance_name"]), 1, name)
            self.assertTrue(d["label"]["source"]["set_id"], name)

    def test_no_dose_is_ever_validated(self):
        for name, d in DRUGS.items():
            self.assertEqual(d["label"]["validation_status"], "extracted_unverified", name)
            for rule in d["label"]["dose_rules"]:
                self.assertTrue(rule["requires_human_validation"], name)
                self.assertEqual(set(rule["structured_extraction"].values()), {None}, name)


class EffectTests(unittest.TestCase):
    def test_every_mapped_effect_is_a_medrt_effect_of_that_drug(self):
        for name, d in DRUGS.items():
            for e in d["effects"]:
                self.assertIn(e["medrt"], d["medrt"]["has_pe"], name)

    def test_the_translation_table_only_names_effects_medrt_uses(self):
        used = {pe for d in DRUGS.values() for pe in d["medrt"]["has_pe"]}
        self.assertEqual(set(_PE) - used, set(), "a table row no listed drug has; remove it")

    def test_every_effect_organ_is_on_the_anatomy_figure(self):
        for name, d in DRUGS.items():
            for e in d["effects"]:
                self.assertTrue(set(e["organs"]) <= set(CANONICAL_ORGAN_VARIABLES), (name, e))

    def test_every_label_effect_is_on_the_body_structure_and_quotes_its_label(self):
        count = 0
        for name, d in DRUGS.items():
            sections = d["label"]["label_sections"]
            for e in d["label"]["measured_effects"]:
                count += 1
                organ_of(e["variable"])                         # KeyError outside the schema
                self.assertIn(e["direction"], ("low", "high"))
                self.assertIn(e["label_phrase"].strip("…"), sections[e["label_section"]], name)
        self.assertGreater(count, 0)


if __name__ == "__main__":
    unittest.main()
