import unittest
import numpy as np

from modules.fuzzy_logic import (
    TEMP_SETS, HUMIDITY_SETS, FAN_SETS, RULES,
    trapmf, trimf, run_fuzzy_inference,
)


class MembershipFunctionTests(unittest.TestCase):
    def test_triangle_peak(self):
        self.assertAlmostEqual(float(trimf(np.array([20.0]), 10, 20, 30)[0]), 1.0)

    def test_left_shoulder(self):
        self.assertAlmostEqual(float(trapmf(np.array([0.0]), 0, 0, 10, 20)[0]), 1.0)

    def test_right_shoulder(self):
        self.assertAlmostEqual(float(trapmf(np.array([50.0]), 20, 30, 50, 50)[0]), 1.0)

    def test_rule_count(self):
        self.assertEqual(len(RULES), 9)


class InferenceTests(unittest.TestCase):
    def test_assignment_input_returns_valid_output(self):
        result = run_fuzzy_inference(32.9, 64.0)
        self.assertTrue(np.isfinite(result["crisp"]))
        self.assertGreaterEqual(result["crisp"], 0.0)
        self.assertLessEqual(result["crisp"], 3.0)
        self.assertGreater(result["area"], 0.0)
        self.assertEqual(len(result["rule_evaluations"]), 9)
        self.assertGreaterEqual(len(result["active_rules"]), 1)

    def test_high_high_activates_fast(self):
        result = run_fuzzy_inference(45.0, 90.0)
        self.assertAlmostEqual(result["temperature_membership"]["High"], 1.0)
        self.assertAlmostEqual(result["humidity_membership"]["High"], 1.0)
        self.assertTrue(any(
            r["temperature"] == "High" and r["humidity"] == "High" and r["output"] == "FS_Fast"
            for r in result["active_rules"]
        ))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            run_fuzzy_inference(55.0, 50.0)
        with self.assertRaises(ValueError):
            run_fuzzy_inference(20.0, 120.0)


if __name__ == "__main__":
    unittest.main()
