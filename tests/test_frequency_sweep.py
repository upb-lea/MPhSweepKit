import unittest
from unittest.mock import Mock, patch

from mphsweepkit.sweep import CascadedSweepModel


class FrequencySweepTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.sweep = CascadedSweepModel.__new__(CascadedSweepModel)
        self.sweep.sweep_loop_levels = ["Frequency Sweep"]
        self.sweep.sweep_loop_nodes = [self.node]
        self.sweep._update_data_from_model = Mock()

    def test_sets_values_and_refreshes_tables(self):
        with patch("mphsweepkit.sweep.set_frequency_sweep") as setter:
            self.sweep.set_frequency_sweep("Frequency Sweep", [750, 100], "kHz")
        args = setter.call_args.args
        self.assertIs(args[0], self.node)
        self.assertEqual(args[1].tolist(), [750, 100])
        self.assertEqual(args[2], "kHz")
        self.sweep._update_data_from_model.assert_called_once()

    def test_rejects_bad_values_before_changing_model(self):
        with patch("mphsweepkit.sweep.set_frequency_sweep") as setter:
            for values in ([], [float("nan")], [[100, 200]]):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    self.sweep.set_frequency_sweep("Frequency Sweep", values)
            setter.assert_not_called()
        self.sweep._update_data_from_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
