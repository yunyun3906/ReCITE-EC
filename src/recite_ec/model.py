"""Two-channel retrieval, equal-view template matching and bounded EC3 reranking."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .features import encode, normalize, NAMES, DIMS
from .morgan import featurize

csv.field_size_limit(32 * 1024 * 1024)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prefix(ec):
    return ".".join(ec.split(".")[:3])


def top_stable(x, k):
    """Descending top k, retaining the input order for ties at the boundary."""
    if len(x) <= k:
        return np.argsort(-x, kind="stable")
    cutoff = np.partition(x, -k)[-k]
    above = np.flatnonzero(x > cutoff)
    tied = np.flatnonzero(x == cutoff)[: k - len(above)]
    return np.r_[above[np.argsort(-x[above], kind="stable")], tied]


def bit_words(x):
    if x.shape[-1] % 8:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, -x.shape[-1] % 8)])
    return np.ascontiguousarray(x).view(np.uint64)


def popcount(x):
    return np.bitwise_count(x).sum(axis=-1, dtype=np.int32)


class Predictor:
    """Load a directory containing a template bank and a matching linear classifier."""

    def __init__(self, directory="data/models/integrated", *, verify=True, threads=1):
        root = Path(directory)
        if not (root / "model.json").is_file():
            raise FileNotFoundError(
                f"No model in {root}. Install a data pack or run recite-ec fit."
            )
        config = json.loads((root / "model.json").read_text(encoding="utf-8"))
        if config["format"] != 1:
            raise ValueError("Unsupported model format")
        if verify:
            for f in ("train.csv", "templates.npz", "svm.npz"):
                if sha256(root / f) != config["sha256"][f]:
                    raise ValueError(f"Integrity check failed for {f}")
        self.exhaustive = config["exhaustive"]
        with (root / "train.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.smiles = [x["smiles"] for x in rows]
        self.sources = [x.get("sources", "") for x in rows]
        with np.load(root / "templates.npz", allow_pickle=False) as bank:
            self.ids = bank["train_ids"]
            self.n = len(self.ids)
            if (
                self.n != config["templates"]
                or not self.n
                or self.ids.min() < 0
                or self.ids.max() >= len(rows)
            ):
                raise ValueError("Template mapping does not match training file")
            self.labels, self.codes = np.unique(
                [rows[i]["ec"] for i in self.ids], return_inverse=True
            )
            self.parents, self.parent = np.unique(
                [prefix(e) for e in self.labels], return_inverse=True
            )
            self.iso = np.char.startswith(self.labels, "5.")
            self.bits, self.counts, self.cont = [], [], []
            for j, key in enumerate(NAMES):
                value = bank[key + "_fingerprint"]
                width = (DIMS[j] + 7) // 8 if j < 5 else DIMS[j]
                if value.shape != (self.n, width):
                    raise ValueError(f"Invalid shape for {key}")
                if j < 5:
                    a = bit_words(value)
                    self.bits.append(a)
                    self.counts.append(popcount(a))
                else:
                    self.cont.append(value)
        with np.load(root / "svm.npz", allow_pickle=False) as model:
            self.coef = model["coef"]
            self.bias = model["intercept"]
            self.classes = model["labels"]
            index = {name: j for j, name in enumerate(self.classes)}
            self.lookup = np.array([index.get(c, -1) for c in self.parents])
        if self.coef.shape != (len(self.classes), 8192) or self.bias.shape != (len(self.classes),):
            raise ValueError("Incompatible SVM arrays")
        self.index = None
        if not self.exhaustive:
            import faiss

            faiss.omp_set_num_threads(max(1, threads))
            self.index = faiss.IndexFlatIP(2048)
            for start in range(0, self.n, 1024):
                x = np.unpackbits(self.bits[1][start : start + 1024].view(np.uint8), axis=1).astype(
                    "f"
                )
                self.index.add(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1))

    def _tanimoto(self, j, q, ids=None):
        bank = self.bits[j] if ids is None else self.bits[j][ids]
        counts = self.counts[j] if ids is None else self.counts[j][ids]
        words = bit_words(q)
        shared = popcount(bank & words)
        union = counts + popcount(words) - shared
        return np.divide(
            shared.astype("f"), union.astype("f"), where=union != 0, out=np.zeros(len(shared), "f")
        )

    def retrieve(self, f):
        drfp = self._tanimoto(0, f[0])
        if self.exhaustive:
            ids = np.arange(self.n)
        else:
            query = np.unpackbits(f[1]).astype("f")[None, :]
            rc = self.index.search(query, min(3000, self.n))[1][0]
            other = top_stable(drfp, 1000)
            ids = np.r_[rc, other[~np.isin(other, rc)]]
        sims = [drfp[ids]]
        for j in range(1, 5):
            sims.append(self._tanimoto(j, f[j], ids))
        for j in range(5, 8):
            dist = np.abs(self.cont[j - 5][ids] - f[j]).sum(axis=1, dtype=np.float32)
            sims.append(np.float32(1) / (np.float32(1) + dist))
        return ids, np.array(sims, dtype=np.float64)

    def margins(self, reaction):
        try:
            _, features = featurize(reaction)
        except (ValueError, RuntimeError, OverflowError):
            return None
        columns = sorted(features)
        values = np.array([features[i] for i in columns], np.float32)
        # Add in increasing feature order, as in a sorted CSR × dense product.
        margin = np.zeros(len(self.classes))
        for i, val in zip(columns, values):
            margin += self.coef[:, i] * val
        return margin + self.bias

    def predict(self, reaction, top_k=10, *, evidence=True):
        if not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")
        reaction = normalize(reaction)
        f = encode(reaction)
        ids, sim = self.retrieve(f)
        mean = sim.mean(axis=0)
        codes = self.codes[ids]
        labels, first = np.unique(codes, return_index=True)
        best = np.full(len(self.labels), -np.inf)
        np.maximum.at(best, codes, mean)
        winners = np.full(len(self.labels), len(ids))
        tied = np.flatnonzero(mean == best[codes])
        np.minimum.at(winners, codes[tied], tied)
        if self.exhaustive:
            ok = best[labels] > 0
            labels, first = labels[ok], first[ok]
        rule = np.abs(f[7]).sum() < 1 and np.abs(f[6][:2]).sum() < 0.5
        bonus = self.iso * (0.05 if rule else 0.0)
        support = best + bonus
        order = labels[np.lexsort((first, -support[labels]))]
        _, pick = np.unique(self.parent[order], return_index=True)
        distinct = order[np.sort(pick)]
        margins = self.margins(reaction)
        raw = np.zeros(len(self.parents))
        if margins is not None:
            raw = np.where(self.lookup >= 0, margins[self.lookup], -2.0)
        offset = 0.15 * np.clip(raw, -2.0, 2.0)
        scores = support[distinct] + offset[self.parent[distinct]]
        order3 = distinct[np.argsort(-scores, kind="stable")[:top_k]]
        result = []
        for rank, i in enumerate(order3, 1):
            c = self.parent[i]
            row = int(self.ids[ids[winners[i]]])
            item = dict(
                rank=rank,
                ec3=str(self.parents[c]),
                support_label=str(self.labels[i]),
                support=float(support[i]),
                adjustment=float(offset[c]),
                score=float(support[i] + offset[c]),
                reference_row=row,
            )
            if evidence:
                item.update(
                    reference_smiles=self.smiles[row],
                    sources=self.sources[row],
                    similarities=dict(zip(NAMES, sim[:, winners[i]].tolist())),
                    rule_bonus=float(bonus[i]),
                    margin=float(raw[c]) if margins is not None else None,
                )
            result.append(item)
        return result
