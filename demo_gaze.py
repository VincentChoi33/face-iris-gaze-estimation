"""Exercise the Part 3 split on synthetic horizontal offsets, without images."""
import argparse
import csv
import tempfile
from pathlib import Path

import torch

from gaze_validation import held_out_predictions, read_labels


def print_svg(folds):
    """Render the actual splits as a standalone, accessible SVG preview."""
    print('<svg xmlns="http://www.w3.org/2000/svg" width="816" height="336" '
          'viewBox="0 0 816 336" role="img" aria-labelledby="title description">')
    print('<title id="title">One subject held out at a time</title>')
    print('<desc id="description">Each synthetic subject supplies three rows. '
          'Each is tested once and used for training in the other folds.</desc>')
    print('<rect width="816" height="336" rx="14" fill="#f5f8f7"/>')
    print('<g font-family="Arial, sans-serif" fill="#133039">')
    print('<text x="28" y="42" font-size="24" font-weight="bold">Subject splits</text>')
    print('<text x="788" y="41" text-anchor="end" font-size="17">'
          'Synthetic offsets · 3 directions per subject</text>')
    print('<g text-anchor="middle" font-size="16">')
    for col, subject in enumerate("ABCD"):
        print(f'<text x="{224 + 162 * col}" y="81">Subject {subject}</text>')
    for row, (subject, train, count) in enumerate(sorted(folds)):
        y = 95 + row * 46
        print(f'<text x="77" y="{y + 25}">Test {subject}</text>')
        for col, group in enumerate("ABCD"):
            x = 146 + col * 162
            color, text, label = ("#dfe9e8", "#29474a", "Train") if group in train else (
                "#006c63", "#ffffff", f"Test · {count}"
            )
            print(f'<rect x="{x}" y="{y}" width="156" height="39" rx="6" fill="{color}"/>')
            print(f'<text x="{x + 78}" y="{y + 25}" fill="{text}">{label}</text>')
    print('</g>')
    total = sum(count for _, _, count in folds)
    print(f'<text x="28" y="311" font-size="17" font-weight="bold">'
          f'{total} rows held out once · 0 shared subjects per fold</text>')
    print('</g></svg>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", action="store_true", help="Write the fold diagram to stdout")
    args = parser.parse_args()
    # Four fictional subjects, each looking left (7), ahead (0) and right (3).
    rows, features = [], []
    for subject, bias in zip("ABCD", (-0.15, -0.05, 0.05, 0.15)):
        for offset, direction in [(-1, 7), (0, 0), (1, 3)]:
            rows.append((f"{subject}-{direction}.png", direction, subject))
            features.append((len(features), offset + bias))

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "labels.csv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("filename", "direction", "group"))
            writer.writerows(reversed(rows))  # Deliberately different from input order.
        labels, groups = read_labels([row[0] for row in rows], path)

    folds, tested = [], []

    def predict(train, test_x):
        train_x, train_y = train.dataset.tensors
        # Column zero is a row index for tracing splits. Exclude it from inference.
        train_ids = train_x[:, 0].long().tolist()
        test_ids = test_x[:, 0].long().tolist()
        train_groups = {rows[i][2] for i in train_ids}
        test_groups = {rows[i][2] for i in test_ids}
        if len(test_groups) != 1 or train_groups != set("ABCD") - test_groups:
            raise RuntimeError("Expected one independent subject per test fold")
        folds.append((next(iter(test_groups)), sorted(train_groups), len(test_ids)))
        tested.extend(test_ids)
        distances = (test_x[:, 1, None] - train_x[:, 1]).abs()
        return train_y[distances.argmin(dim=1)]

    scores = held_out_predictions(torch.tensor(features), labels, predict, groups=groups)
    if sorted(tested) != list(range(len(rows))):
        raise RuntimeError("Each sample must be held out exactly once")
    if scores.argmax(1).tolist() != [row[1] for row in rows]:
        raise RuntimeError("Unexpected direction or sample order in synthetic results")

    if args.svg:
        print_svg(folds)
        return

    print("Synthetic horizontal offsets | nearest neighbour | CPU")
    print("Train     Test    Held-out rows")
    for subject, train_subjects, count in sorted(folds):
        print(f"{' '.join(train_subjects):10}{subject:8}{count}")
    print(f"{len(tested)} rows checked once | 0 shared subjects per fold")
    print("This checks the evaluation code. No real gaze accuracy was measured.")


if __name__ == "__main__":
    main()
