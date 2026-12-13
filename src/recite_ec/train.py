"""Build a compatible local model using labelled reactions, without external services."""

import csv
import json
import tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from .features import encode, normalize, NAMES
from .model import prefix, sha256
from .morgan import featurize


def fit_svm(matrix, gold, ids, path):
    from sklearn.svm import LinearSVC

    labels = np.asarray(gold)[ids]
    if len(np.unique(labels)) < 2:
        raise ValueError("Training requires at least two distinct EC3 classes")
    clf = LinearSVC(C=10, dual=True, tol=0.005, max_iter=3000, random_state=4721)
    clf.fit(matrix[ids], labels)
    coef, bias = clf.coef_, clf.intercept_
    if len(clf.classes_) == 2:
        coef = np.vstack([-coef, coef])
        bias = np.r_[-bias, bias]
    np.savez_compressed(path, coef=coef, intercept=bias, labels=clf.classes_, train_ids=ids)
    return int(clf.n_iter_)


def fit(csv_path, destination, *, exhaustive=False):
    """Fail on malformed training rows. No implicit train/test splitting or exclusion."""
    from scipy.sparse import csr_matrix

    target = Path(destination)
    if target.exists():
        raise FileExistsError(f"Choose a new model directory: {target}")
    target.parent.mkdir(exist_ok=True, parents=True)
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    parts = [[] for _ in NAMES]
    seen = set()
    ids, gold, values, columns, indptr = [], [], [], [], [0]
    for i, row in enumerate(rows):
        if not row.get("smiles") or len((row.get("ec") or "").split(".")) < 3:
            raise ValueError(
                f"Row {i}: expected a smiles column and at least three EC levels in ec"
            )
        ec = row["ec"].strip()
        row["ec"] = ec
        reaction = normalize(row["smiles"])
        try:
            fps = encode(reaction, template=True)
            key, features = featurize(reaction)
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError(f"Could not encode training row {i}") from exc
        groups[ec].append(i)
        for block, data in zip(parts, fps):
            block.append(data)
        label = prefix(ec)
        gold.append(label)
        if (key, label) not in seen:
            ids.append(i)
            seen.add((key, label))
        for j in sorted(features):
            values.append(features[j])
            columns.append(j)
        indptr.append(len(values))
    if not rows:
        raise ValueError("Empty training CSV")
    matrix = csr_matrix((np.asarray(values, "f"), columns, indptr), shape=(len(rows), 8192))
    order = np.array([i for ec in groups for i in groups[ec]])
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        folder = Path(work) / "model"
        folder.mkdir()
        with (folder / "train.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, ["smiles", "ec", "sources"], extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        fit_svm(matrix, gold, np.array(ids), folder / "svm.npz")
        bank = {k + "_fingerprint": np.stack(x)[order] for k, x in zip(NAMES, parts)}
        np.savez_compressed(folder / "templates.npz", train_ids=order, **bank)
        checksums = {k: sha256(folder / k) for k in ("templates.npz", "train.csv", "svm.npz")}
        config = dict(
            name=target.name, format=1, exhaustive=exhaustive, templates=len(rows), sha256=checksums
        )
        (folder / "model.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        folder.rename(target)
    return target
