"""Filename-aligned labels and held-out predictions for the landmark notebook."""
import csv
import math
from numbers import Integral, Real
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def read_labels(paths, csv_path="labels.csv"):
    """Return nine-way one-hot labels and optional group IDs in image order."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = [field.strip() for field in reader.fieldnames or []]
        required = {"filename", "direction"}
        if len(fields) != len(set(fields)) or set(fields) not in (required, required | {"group"}):
            raise ValueError("Use filename,direction or filename,direction,group as the CSV header")
        reader.fieldnames = fields
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of fields on CSV line {reader.line_num}")
            rows.append(row)
    table = {row["filename"]: row for row in rows}
    names = [Path(path).name for path in paths]
    if not names or len(set(names)) != len(names) or len(table) != len(rows) or set(names) != set(table):
        raise ValueError("Provide one unique CSV row for each input filename")
    labels = torch.tensor([int(table[name]["direction"]) for name in names])
    if not ((labels >= 0) & (labels < 9)).all():
        raise ValueError("Directions must be integers from 0 to 8")
    groups = None
    if "group" in fields:
        groups = [table[name]["group"].strip() for name in names]
        if not all(groups):
            raise ValueError("Specify a group for every image or omit the group column")
    return torch.nn.functional.one_hot(labels, num_classes=9).float(), groups


def _subject_ids(groups):
    """Use scalar values as keys. Iterating a tensor yields distinct tensor objects."""
    if isinstance(groups, torch.Tensor):
        if groups.ndim == 2 and groups.shape[1] == 1:
            groups = groups[:, 0]
        if groups.ndim != 1:
            raise ValueError("Provide one group ID per row, shaped [N] or [N, 1]")
        groups = groups.detach().cpu().tolist()
    if isinstance(groups, (str, bytes)):
        raise TypeError("Provide a sequence of group IDs, not a single string")

    values = []
    for value in groups:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError("Each group ID must be a scalar")
            value = value.item()
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("Group IDs cannot be blank")
        elif not isinstance(value, Real) or (not isinstance(value, Integral) and not math.isfinite(value)):
            raise ValueError("Use nonempty text or finite numeric group IDs")
        if values and isinstance(value, str) != isinstance(values[0], str):
            raise ValueError("Do not mix text and numeric group IDs")
        values.append(value)
    return values


def held_out_predictions(features, targets, fit_predict, *, groups=None, folds=5, seed=42):
    """Fit once per split, keeping every subject together and restoring input order.

    Use text or numeric IDs. A tensor must be shaped [N] or [N, 1].
    Omitting groups explicitly selects a per-image split.
    """
    n = len(features)
    groups = list(range(n)) if groups is None else _subject_ids(groups)
    if len(targets) != n or len(groups) != n:
        raise ValueError("Feature, label and group counts must match")
    unique = list(dict.fromkeys(groups))
    folds = min(folds, len(unique))
    if folds < 2:
        raise ValueError("At least two independent groups are required")
    order = torch.randperm(len(unique), generator=torch.Generator().manual_seed(seed))
    assignments = {unique[index]: i % folds for i, index in enumerate(order.tolist())}
    fold_ids = torch.tensor([assignments[group] for group in groups])
    predictions = torch.empty_like(targets)
    for fold in range(folds):
        test = fold_ids == fold
        train = DataLoader(TensorDataset(features[~test], targets[~test]), batch_size=1)
        fold_predictions = fit_predict(train, features[test])
        if fold_predictions.shape != targets[test].shape or not torch.isfinite(fold_predictions).all():
            raise ValueError("Invalid held-out predictions")
        predictions[test] = fold_predictions.detach()
    return predictions
