"""Filename-aligned labels and held-out predictions for the landmark notebook."""
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def read_labels(paths, csv_path="labels.csv"):
    """Return nine-way one-hot labels and optional group IDs in image order."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    table = {row["filename"]: row for row in rows}
    names = [Path(path).name for path in paths]
    if not names or len(set(names)) != len(names) or len(table) != len(rows) or set(names) != set(table):
        raise ValueError("Provide one unique CSV row for each input filename")
    labels = torch.tensor([int(table[name]["direction"]) for name in names])
    if not ((labels >= 0) & (labels < 9)).all():
        raise ValueError("Directions must be integers from 0 to 8")
    groups = [table[name].get("group", "").strip() for name in names]
    if any(groups) and not all(groups):
        raise ValueError("Specify a group for every image or omit all group IDs")
    return torch.nn.functional.one_hot(labels, num_classes=9).float(), groups if any(groups) else None


def held_out_predictions(features, targets, fit_predict, *, groups=None, folds=5, seed=42):
    """Fit separately for each split, preserving input order in the result."""
    n = len(features)
    if len(targets) != n or (groups is not None and len(groups) != n):
        raise ValueError("Feature, label and group counts must match")
    groups = list(range(n)) if groups is None else list(groups)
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
