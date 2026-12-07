"""Regression tests for temporal isolation, endpoint confirmation, and grouping."""

import json
import unittest

import numpy as np
import pandas as pd

from step19_41_revalidate_data_and_features import cycle_features
from step19_42_pilot_endpoint_sensitivity import CONFIG, candidate_endpoints
from step19_43_evaluate_rul_pilot import partitions


class PilotTests(unittest.TestCase):
    def test_predictors_use_only_current_discharge_and_ignore_capacity(self):
        cycle = {
            "Time": [0, 2, 4],
            "Voltage_measured": [4.0, 3.5, 3.0],
            "Temperature_measured": [20, 20, 24],
            "Capacity": 1.2,
        }
        observed = cycle_features(cycle)
        self.assertEqual(observed, {
            "Duration_s": 4.0,
            "Time_Weighted_Measured_Voltage_V": 3.5,
            "Time_Weighted_Temperature_Rise_C": 1.0,
        })
        self.assertEqual(cycle_features({**cycle, "Capacity": 0, "Next_Discharge": cycle}), observed)
        self.assertEqual(cycle_features({k: v for k, v in cycle.items() if k != "Capacity"}), observed)
        self.assertTrue(all(np.isnan(v) for v in cycle_features({**cycle, "Time": [0, 2, 1]}).values()))

    def test_five_consecutive_qualifying_readings_include_threshold_equality(self):
        definition = json.loads(CONFIG.read_text(encoding="utf-8"))["definition"]
        values = [1.0] * 6 + [0.8, 0.7, 0.9] + [0.8] * 5
        cap = pd.Series(values, index=range(1, len(values) + 1))
        evidence = candidate_endpoints(cap, 0.8, definition)
        self.assertEqual(evidence["first_crossing"], (7, 7))
        self.assertEqual(evidence["five_consecutive_below"], (10, 14))
        cap.loc[12] = np.nan
        self.assertEqual(candidate_endpoints(cap, 0.8, definition)["five_consecutive_below"], (None, None))

    def test_splits_prevent_battery_overlap_for_both_groupings(self):
        rows = pd.DataFrame({"Battery_ID": ["A", "A", "B", "B", "C", "C"],
                             "Run": ["one", "one", "one", "one", "two", "two"]})
        for grouping in ["Battery_ID", "Run"]:
            held = []
            for _, train, test in partitions(rows, grouping):
                held.extend(test.index)
                self.assertFalse(set(train.Battery_ID) & set(test.Battery_ID))
            self.assertEqual(sorted(held), list(rows.index))
        rows.loc[1, "Run"] = "two"
        with self.assertRaises(ValueError):
            list(partitions(rows, "Run"))


if __name__ == "__main__":
    unittest.main()
