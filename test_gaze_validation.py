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


class SubjectIdTests(unittest.TestCase):
    """Use row indices as an independent key, never as a model feature."""

    def splits(self, groups, n, *, folds=5):
        ids = torch.arange(n).view(-1, 1).float()
        observed = []

        def record(train, test):
            train_ids = train.dataset.tensors[0][:, 0].tolist()
            test_ids = test[:, 0].tolist()
            self.assertEqual(sorted(train_ids + test_ids), list(range(n)))
            observed.append(tuple(int(i) for i in test_ids))
            return test.clone()

        output = held_out_predictions(ids, ids, record, groups=groups, folds=folds)
        torch.testing.assert_close(output, ids)
        self.assertEqual(sorted(i for fold in observed for i in fold), list(range(n)))
        return observed

    def test_tensor_and_list_have_identical_subject_folds(self):
        ids = [8, 3, 1, 7] * 3
        vector = torch.tensor(ids)
        expected = {(0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)}
        reference = self.splits(ids, 12, folds=4)
        self.assertEqual(set(reference), expected)
        for groups in (vector, vector[:, None], list(vector), vector.float(), list(map(str, ids))):
            with self.subTest(groups=groups):
                self.assertEqual(self.splits(groups, 12, folds=4), reference)

    def test_unique_count_uses_values_and_preserves_large_integers(self):
        ids = [2**54, 2**54 + 1, 2**54 + 1, 2**54, 2**54 + 1]
        self.assertEqual(set(self.splits(torch.tensor(ids), 5)), {(0, 3), (1, 2, 4)})
        self.assertEqual(set(self.splits(["A", " B ", "A ", "B"], 4)), {(0, 2), (1, 3)})

    def test_single_subject_and_invalid_ids_fail_before_fitting(self):
        data = torch.arange(4).float().view(-1, 1)

        def never_fit(*args):
            self.fail("Invalid subject IDs reached the fit callback")

        for groups in (
            torch.ones(4), torch.tensor([0, 1, 2]), torch.zeros(4, 2), torch.tensor(1),
            torch.tensor([1.0, 2.0, float("nan"), 2.0]), [1, 2, float("inf"), 2],
            ["A", "B", " ", "C"], [1, None, 2, 3], ["1", 1, "2", 2],
        ):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                held_out_predictions(data, data, never_fit, groups=groups)

        with self.assertRaisesRegex(TypeError, "sequence"):
            held_out_predictions(data, data, never_fit, groups="ABCD")

    def test_omitted_groups_still_split_by_image(self):
        self.assertEqual(set(self.splits(None, 4)), {(0,), (1,), (2,), (3,)})


if __name__ == "__main__":
    unittest.main()
