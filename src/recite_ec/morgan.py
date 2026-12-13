"""Molecular representation and deterministic EC3 ranking shared by fit and inference."""

from collections import Counter
from functools import lru_cache
import math
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

N_BITS = 4096
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS, includeChirality=True)


@lru_cache(maxsize=20000)
def mol_data(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid component {smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol), GEN.GetCountFingerprint(mol).GetNonzeroElements()


def side_data(side):
    keys, env = [], Counter()
    for component in side.split("."):
        key, counts = mol_data(component)
        keys.append(key)
        env.update(counts)
    return ".".join(sorted(keys)), env


def featurize(smiles):
    parts = smiles.split(">")
    if len(parts) != 3 or not parts[0] or not parts[-1]:
        raise ValueError("invalid reaction")
    left, a = side_data(parts[0])
    right, b = side_data(parts[-1])
    keys = set(a) | set(b)
    # log counts bound the influence of repeated environments in large substrates.
    diff = {k: math.log1p(abs(a[k] - b[k])) for k in keys if a[k] != b[k]}
    union = {k + N_BITS: math.log1p(a[k] + b[k]) for k in keys}
    features = {}
    for block, w in [(diff, 1.0), (union, 0.35)]:
        norm = math.sqrt(sum(x * x for x in block.values())) or 1.0
        features.update((k, w * v / norm) for k, v in block.items())
    return ">>".join(sorted((left, right))), features
