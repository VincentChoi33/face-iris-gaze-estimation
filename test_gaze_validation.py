import tempfile
import unittest
from pathlib import Path

import torch

from gaze_validation import held_out_predictions, read_labels


class GazeValidationTests(unittest.TestCase):
    def parse_two_rows(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text(text, encoding="utf-8")
            return read_labels(["a.png", "b.png"], path)

    def test_only_an_omitted_column_selects_image_splits(self):
        labels, groups = self.parse_two_rows("filename,direction\na.png,0\nb.png,1\n")
        self.assertIsNone(groups)

        def check_images(train, test):
            self.assertEqual((len(train.dataset), len(test)), (1, 1))
            self.assertFalse(torch.equal(train.dataset.tensors[0], test))
            return test.clone()

        predictions = held_out_predictions(labels, labels, check_images, groups=groups)
        torch.testing.assert_close(predictions, labels)
        for values in ((" ", ""), ("A", " ")):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "group"):
                self.parse_two_rows(
                    f"filename,direction,group\na.png,0,{values[0]}\nb.png,1,{values[1]}\n"
                )

    def test_header_spaces_preserve_groups(self):
        labels, groups = self.parse_two_rows(
            "\ufefffilename, direction, group \nb.png,1, B \na.png,0,A\n"
        )
        self.assertEqual(groups, ["A", "B"])
        self.assertEqual(labels.argmax(1).tolist(), [0, 1])

    def test_ambiguous_or_incomplete_csv_is_rejected(self):
        for text in (
            "filename,direction,groups\na.png,0,A\nb.png,1,B\n",
            "filename,direction,group,group\na.png,0,A,\nb.png,1,B,\n",
            "filename,direction,group\na.png,0,A\nb.png,1\n",
            "filename,direction\na.png,0,A\nb.png,1,B\n",
            "filename,direction,group\na.png,,A\nb.png,1,B\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse_two_rows(text)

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
