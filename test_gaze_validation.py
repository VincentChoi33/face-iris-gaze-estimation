import tempfile
import unittest
from pathlib import Path

import torch

from gaze_validation import held_out_predictions, read_labels


class GazeValidationTests(unittest.TestCase):
    def test_groups_never_cross_folds(self):
        features = torch.arange(12).float().unsqueeze(1)
        seen = []

        def check_split(train, test):
            train_x, _ = train.dataset.tensors
            self.assertTrue(set((train_x[:, 0] // 2).tolist()).isdisjoint((test[:, 0] // 2).tolist()))
            seen.extend(test[:, 0].tolist())
            return test.clone()

        result = held_out_predictions(features, features, check_split, groups=[i // 2 for i in range(12)])
        torch.testing.assert_close(result, features)
        self.assertEqual(sorted(seen), list(range(12)))
        with self.assertRaises(ValueError):
            held_out_predictions(features, features, check_split, groups=['same'] * 12)

    def test_labels_follow_filenames(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "labels.csv"
            csv_path.write_text("filename,direction,group\nb.png,8,B\na.png,0,A\n")
            labels, groups = read_labels(["images/a.png", "images/b.png"], csv_path)
            self.assertEqual(labels.argmax(1).tolist(), [0, 8])
            self.assertEqual(groups, ["A", "B"])
            with self.assertRaises(ValueError):
                read_labels(["missing.png"], csv_path)
            csv_path.write_text("filename,direction\na.png,9\n")
            with self.assertRaises(ValueError):
                read_labels(["a.png"], csv_path)


if __name__ == "__main__":
    unittest.main()
