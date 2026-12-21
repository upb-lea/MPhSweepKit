import unittest
from unittest.mock import MagicMock, Mock, call

from mphsweepkit.sweep import CascadedSweepModel


class DatasetRenameTests(unittest.TestCase):
    def test_existing_label_is_preserved_when_a_new_dataset_is_created(self):
        names = ["Cascaded Sweep Solution", "Cascaded Sweep Solution (previous 1)", "new"]
        nodes = {name: Mock() for name in names}

        class DatasetGroup:
            def __truediv__(self, value):
                return nodes[value]

        model = MagicMock()
        model.datasets.return_value = names
        model.__truediv__.return_value = DatasetGroup()
        sweep = CascadedSweepModel.__new__(CascadedSweepModel)
        sweep.model = model
        sweep._rename_last_dataset("Cascaded Sweep Solution", set(names[:2]))
        nodes["Cascaded Sweep Solution"].rename.assert_called_once_with(
            "Cascaded Sweep Solution (previous 2)"
        )
        nodes["new"].rename.assert_called_once_with("Cascaded Sweep Solution")

    def test_reused_dataset_is_not_renamed(self):
        model = Mock()
        model.datasets.return_value = ["Cascaded Sweep Solution"]
        sweep = CascadedSweepModel.__new__(CascadedSweepModel)
        sweep.model = model
        sweep._rename_last_dataset("Cascaded Sweep Solution", {"Cascaded Sweep Solution"})
        self.assertEqual(model.mock_calls, [call.datasets()])


if __name__ == "__main__":
    unittest.main()
