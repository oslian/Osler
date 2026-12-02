"""The shared body structure keeps one owner per variable and every system wired to real organs."""

import unittest

from oslian_body.organ_schema import (
    CANONICAL_ORGAN_COUPLINGS,
    CANONICAL_ORGAN_VARIABLES,
    CANONICAL_SYSTEM_TO_ORGANS,
    CANONICAL_SYSTEM_VARIABLES,
    assert_disjoint_contracts,
    canonical_organ_adjacency,
    canonical_target_organ_membership,
    organ_of,
)


class OrganSchemaTests(unittest.TestCase):
    def test_every_variable_has_exactly_one_organ(self):
        assert_disjoint_contracts(CANONICAL_ORGAN_VARIABLES)
        system_variables = {v for variables in CANONICAL_SYSTEM_VARIABLES.values() for v in variables}
        organ_variables = {v for variables in CANONICAL_ORGAN_VARIABLES.values() for v in variables}
        self.assertEqual(system_variables, organ_variables)

    def test_systems_and_couplings_name_only_known_organs(self):
        organs = set(CANONICAL_ORGAN_VARIABLES)
        self.assertEqual(set(CANONICAL_SYSTEM_TO_ORGANS), set(CANONICAL_SYSTEM_VARIABLES))
        for members in CANONICAL_SYSTEM_TO_ORGANS.values():
            self.assertLessEqual(set(members), organs)
        for left, right in CANONICAL_ORGAN_COUPLINGS:
            self.assertIn(left, organs)
            self.assertIn(right, organs)

    def test_organ_of(self):
        self.assertEqual(organ_of("potassium"), "kidneys")
        self.assertEqual(organ_of("heart_rate"), "heart")
        self.assertEqual(organ_of("map"), "blood_vessels")
        with self.assertRaises(KeyError):
            organ_of("systolic_bp")

    def test_adjacency_is_symmetric(self):
        organs = tuple(CANONICAL_ORGAN_VARIABLES)
        matrix = canonical_organ_adjacency(organs)
        for i in range(len(organs)):
            for j in range(len(organs)):
                self.assertEqual(matrix[i][j], matrix[j][i])
        self.assertEqual(matrix[organs.index("heart")][organs.index("lungs")], 1.0)

    def test_membership_routes_a_target_through_its_system(self):
        organs = ("heart", "blood_vessels", "kidneys", "lungs")
        rows = canonical_target_organ_membership(("map", "o2sat"), organs)
        self.assertEqual(rows, ((1.0, 1.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0)))


if __name__ == "__main__":
    unittest.main()
