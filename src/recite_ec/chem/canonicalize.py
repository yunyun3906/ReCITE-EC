"""SMILES canonicalization and reaction parsing."""

import re
from dataclasses import dataclass

from rdkit import Chem


@dataclass
class ParsedReaction:
    """A parsed reaction with canonicalized substrates and products."""

    reaction_smiles: str
    substrates: list[str]
    products: list[str]
    substrates_mol: list[Chem.Mol]
    products_mol: list[Chem.Mol]


def _try_parse(smiles: str) -> Chem.Mol | None:
    """Attempt to parse a SMILES string, falling back to repair heuristics.

    Some SMILES in legacy datasets (e.g. ECREACT) contain bare multi-digit
    ring-closure indices that RDKit rejects because indices >= 10 require a
    ``%`` prefix.  The repair below is a best-effort heuristic (it inserts a
    single ``%`` before each 2+-digit run), so it is applied only after the
    standard and unsanitised parses have both failed.

    Strategy if the standard parser fails:
      1.  Parse without sanitisation (may accept slightly malformed input).
      2.  Try inserting ``%`` before 2+-digit runs.
      3.  If all fail, return None.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol

    # --- Repair attempt 1: unsanitised parse ---
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            Chem.SanitizeMol(mol)
            return mol
    except Exception:
        pass

    # --- Repair attempt 2: insert % before multi-digit runs ---
    # Example: "c112"  ->  "c%112"  (single % before each 2+-digit run)
    # We do *not* touch single digits to avoid destroying "N1", "C1" etc.
    fixed = re.sub(r"(\d{2,})", r"%\1", smiles)
    if fixed != smiles:
        try:
            mol = Chem.MolFromSmiles(fixed)
            if mol is not None:
                return mol
        except Exception:
            pass
        try:
            mol = Chem.MolFromSmiles(fixed, sanitize=False)
            if mol is not None:
                Chem.SanitizeMol(mol)
                return mol
        except Exception:
            pass

    return None


def canonicalize_reaction_smiles(reaction_smiles: str) -> str:
    """Canonicalize a reaction SMILES string.

    Splits at '>>', canonicalizes each component, re-joins.
    Handles dot-separated multiple substrates/products.

    Args:
        reaction_smiles: Reaction SMILES (e.g. "CCO.O=O>>CC=O.O")

    Returns:
        Canonicalized reaction SMILES string.
    """
    if ">>" not in reaction_smiles:
        raise ValueError("Reaction SMILES must contain '>>' separator")

    left, right = reaction_smiles.split(">>", 1)

    def canonicalize_component(smiles: str) -> str:
        """Canonicalize a single SMILES molecule fragment via RDKit round-trip."""
        if not smiles.strip():
            return ""
        mol = _try_parse(smiles.strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES component: {smiles}")
        return Chem.MolToSmiles(mol, canonical=True)

    canon_left = ".".join(canonicalize_component(s) for s in left.split(".") if s.strip())
    canon_right = ".".join(canonicalize_component(s) for s in right.split(".") if s.strip())

    return f"{canon_left}>>{canon_right}"


def parse_reaction_smiles(reaction_smiles: str) -> ParsedReaction:
    """Parse a canonicalized reaction SMILES into a ParsedReaction.

    Args:
        reaction_smiles: Canonicalized reaction SMILES string.

    Returns:
        ParsedReaction with substrate/product SMILES and Mol objects.
    """
    if ">>" not in reaction_smiles:
        raise ValueError("Reaction SMILES must contain '>>' separator")

    left, right = reaction_smiles.split(">>", 1)

    substrates = [s.strip() for s in left.split(".") if s.strip()]
    products = [s.strip() for s in right.split(".") if s.strip()]

    substrates_mol = [_try_parse(s) for s in substrates]
    products_mol = [_try_parse(p) for p in products]

    if any(m is None for m in substrates_mol + products_mol):
        raise ValueError("Failed to parse one or more molecules in reaction")

    return ParsedReaction(
        reaction_smiles=reaction_smiles,
        substrates=substrates,
        products=products,
        substrates_mol=substrates_mol,
        products_mol=products_mol,
    )
