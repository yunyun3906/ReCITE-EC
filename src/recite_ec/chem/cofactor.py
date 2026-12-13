"""Cofactor fragment library and matching.

Provides a curated library of cofactor entries with two-stage SMARTS:
  Stage 1 (screening):  short 2-6 atom SMARTS on both sides → candidate list
  Stage 2 (confirmation): anchored SMARTS only on candidates → verified matches

Supports substrate-side and product-side detection.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem

from .reaction_centre import ReactionCentre


@dataclass
class CofactorMatch:
    """Result of matching a cofactor fragment against a reaction."""

    cofactor_name: str
    cofactor_fragment_smarts: str
    ec_classes: list[str] = field(default_factory=list)
    inference_classes: list[str] = field(default_factory=list)
    occurrence_classes: list[str] = field(default_factory=list)
    direction_hint_classes: list[str] = field(default_factory=list)
    matched_atoms: set[int] = field(default_factory=set)
    side: str = "substrate"
    expected_side: str = ""
    tier: str = ""
    specificity: float = 0.0
    description: str = ""


_cofactor_cache: dict[str, dict] = {}


def load_cofactor_library(path: Path | None = None) -> dict:
    """Load the cofactor fragment library (with module-level caching)."""
    key = str(path.resolve()) if path is not None else "__default__"
    if key in _cofactor_cache:
        return _cofactor_cache[key]

    lib = _load_cofactor_library(path)
    _precompile_patterns(lib)
    _cofactor_cache[key] = lib
    return lib


def _precompile_patterns(lib: dict) -> None:
    """Pre-compile all SMARTS patterns in the library at load time.

    Adds _compiled_* keys to each entry, avoiding per-query
    Chem.MolFromSmarts() calls (~82 per query).
    """
    for name, entry in lib.get("smarts_patterns", {}).items():
        for key in ("smarts", "screening_smarts"):
            smi = entry.get(key, "")
            entry[f"_compiled_{key}"] = _compile_pattern(smi)
        for alt_key in ("smarts_alternatives", "screening_alternatives"):
            entry[f"_compiled_{alt_key}"] = [_compile_pattern(s) for s in entry.get(alt_key, [])]

    for name, entry in lib.get("experimental", {}).items():
        smi = entry.get("smarts", "")
        entry["_compiled_smarts"] = _compile_pattern(smi)


def clear_cofactor_cache() -> None:
    """Clear the module-level cofactor library cache."""
    _cofactor_cache.clear()


def mask_cofactors_from_smiles(reaction_smiles: str, cofactor_library: dict) -> str:
    """Conservative molecule-level masking; screening fragments cannot delete molecules.

    Confirmed inorganic species must match every heavy atom. NAD(P) species additionally
    require the complete molecular composition. Covalently attached CoA substrates
    and organic co-substrates (pyruvate, glutamate, etc.) are retained. A side must retain an organic substrate.
    """
    if ">>" not in reaction_smiles:
        return reaction_smiles
    patterns = cofactor_library.get("smarts_patterns", {})

    def identify(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False
        heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
        counts = {}
        for a in mol.GetAtoms():
            if a.GetAtomicNum() > 1:
                counts[a.GetSymbol()] = counts.get(a.GetSymbol(), 0) + 1
        # A covalent CoA-bound substrate carries chemically relevant acyl information.
        for name, entry in patterns.items():
            if "coa" in name or entry.get("ecreact_inactive"):
                continue
            pats = [entry.get("_compiled_smarts")] + entry.get("_compiled_smarts_alternatives", [])
            matches = [
                set(hit) & heavy
                for pat in pats
                if pat is not None
                for hit in mol.GetSubstructMatches(pat)
            ]
            if not matches:
                continue
            if not counts.get("C") and any(hit == heavy for hit in matches):
                return True
            if name in ("nad", "nadh") and counts in (
                {"C": 21, "N": 7, "O": 14, "P": 2},
                {"C": 21, "N": 7, "O": 17, "P": 3},
            ):
                return True
        return False

    def mask_side(side):
        parts = [s for s in side.split(".") if s.strip()]
        mols = [Chem.MolFromSmiles(s) for s in parts]
        remove = [identify(s) for s in parts]
        organic = [
            i
            for i, m in enumerate(mols)
            if m is not None and any(a.GetAtomicNum() == 6 for a in m.GetAtoms())
        ]
        if organic and not any(not remove[i] for i in organic):
            # Preserve all largest organic molecules (including tied identities).
            maximum = max(mols[i].GetNumHeavyAtoms() for i in organic)
            for i in organic:
                if mols[i].GetNumHeavyAtoms() == maximum:
                    remove[i] = False
        kept = [s for i, s in enumerate(parts) if not remove[i]]
        return ".".join(kept or parts)

    left, right = reaction_smiles.split(">>", 1)
    return mask_side(left) + ">>" + mask_side(right)


def _load_cofactor_library(path: Path | None = None) -> dict:
    """Internal: load cofactor library from disk."""
    if path is not None:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    default_path = Path(__file__).with_name("cofactor_library.json")
    if default_path.exists():
        with open(default_path, encoding="utf-8") as f:
            return json.load(f)
    return _builtin_library()


def _compile_pattern(smarts_str: str) -> Chem.Mol | None:
    """Compile a SMARTS string, returning None on failure."""
    if not smarts_str:
        return None
    return Chem.MolFromSmarts(smarts_str)


def match_cofactor(
    reaction_centre: ReactionCentre,
    cofactor_library: dict,
) -> list[CofactorMatch]:
    """Two-stage SMARTS matching on both substrate and product sides.

    Stage 1 (screening):  22 short screening SMARTS on both sides → candidates.
    Stage 2 (confirmation): anchored confirmation SMARTS only on candidates.

    This eliminates false positives from overly permissive screening patterns
    while keeping the speed advantage of short SMARTS for the first pass.

    Args:
        reaction_centre: The extracted reaction centre.
        cofactor_library: Loaded cofactor library dictionary.

    Returns:
        List of confirmed CofactorMatch objects, sorted by tier priority.
    """
    patterns = cofactor_library.get("smarts_patterns", {})
    tier_order = {"HIGH": 0, "MED": 1, "LOW": 2}

    screening_hits: set[str] = set()
    for side_name, mol in [
        ("substrate", reaction_centre.substrate_centre),
        ("product", reaction_centre.product_centre),
    ]:
        if mol is None:
            continue
        for name, entry in patterns.items():
            tier = entry.get("tier", "")
            if tier not in tier_order:
                continue
            screening_pat = entry.get("_compiled_screening_smarts") or entry.get("_compiled_smarts")
            if screening_pat is not None and mol.HasSubstructMatch(screening_pat):
                screening_hits.add(name)
            else:
                for alt_pat in entry.get("_compiled_screening_alternatives", []):
                    if alt_pat is not None and mol.HasSubstructMatch(alt_pat):
                        screening_hits.add(name)
                        break

    if not screening_hits:
        return []

    matches: list[CofactorMatch] = []
    for side_name, mol in [
        ("substrate", reaction_centre.substrate_centre),
        ("product", reaction_centre.product_centre),
    ]:
        if mol is None:
            continue
        for name in screening_hits:
            entry = patterns.get(name)
            if entry is None:
                continue
            tier = entry.get("tier", "")
            confirm_pat = entry.get("_compiled_smarts")
            confirm_str = entry.get("smarts", "")
            atom_matches = mol.GetSubstructMatches(confirm_pat) if confirm_pat else ()
            if not atom_matches:
                for i, alt_pat in enumerate(entry.get("_compiled_smarts_alternatives", [])):
                    if alt_pat is not None:
                        atom_matches = mol.GetSubstructMatches(alt_pat)
                        if atom_matches:
                            confirm_str = (
                                entry.get("smarts_alternatives", [""])[i]
                                if i < len(entry.get("smarts_alternatives", []))
                                else confirm_str
                            )
                            break
            if not atom_matches:
                continue
            for match in atom_matches:
                matches.append(
                    CofactorMatch(
                        cofactor_name=name,
                        cofactor_fragment_smarts=confirm_str,
                        ec_classes=list(entry.get("ec_classes", [])),
                        inference_classes=list(entry.get("inference_classes", [])),
                        occurrence_classes=list(entry.get("occurrence_classes", [])),
                        direction_hint_classes=list(entry.get("direction_hint_classes", [])),
                        matched_atoms=set(match),
                        side=side_name,
                        expected_side=entry.get("expected_side", ""),
                        tier=tier,
                        specificity=entry.get("specificity", 0.0),
                        description=entry.get("description", ""),
                    )
                )

    matches.sort(key=lambda m: tier_order.get(m.tier, 99))

    merged = _deduplicate_matches(matches)
    return merged


def _deduplicate_matches(matches: list[CofactorMatch]) -> list[CofactorMatch]:
    """Remove PPi matches where NTP also matched on the same side.

    PPi's SMARTS OP(=O)([O-])OP(=O)([O-])[O-] is a substructure of ATP's
    triphosphate chain. When both match, PPi is a false positive.
    """
    if not matches:
        return matches

    ntp_sides: set[str] = {m.side for m in matches if m.cofactor_name == "ntp_triphosphate"}
    if not ntp_sides:
        return matches

    return [m for m in matches if not (m.cofactor_name == "ppi" and m.side in ntp_sides)]


def match_experimental(
    reaction_centre: ReactionCentre,
    cofactor_library: dict,
) -> list[CofactorMatch]:
    """Match experimental cofactor patterns for informational display only."""
    matches: list[CofactorMatch] = []
    experimental = cofactor_library.get("experimental", {})

    for side_name, mol in [
        ("substrate", reaction_centre.substrate_centre),
        ("product", reaction_centre.product_centre),
    ]:
        if mol is None:
            continue
        for name, entry in experimental.items():
            smarts_str = entry.get("smarts", "")
            pattern = entry.get("_compiled_smarts")
            if pattern is None:
                continue
            atom_matches = mol.GetSubstructMatches(pattern)
            if not atom_matches:
                continue
            for match in atom_matches:
                matches.append(
                    CofactorMatch(
                        cofactor_name=name,
                        cofactor_fragment_smarts=smarts_str,
                        ec_classes=list(entry.get("ec_classes", [])),
                        matched_atoms=set(match),
                        side=side_name,
                        tier="EXPERIMENTAL",
                        specificity=0.0,
                        description=entry.get("description", ""),
                    )
                )
    return matches


def _builtin_library() -> dict:
    """Return a minimal built-in cofactor library as fallback."""
    return {
        "smarts_patterns": {
            "nad": {
                "smarts": "[n+]1cccc(C(=O)N)c1",
                "screening_smarts": "[n+]",
                "ec_classes": ["1.1.1.x", "1.2.1.x", "1.3.1.x", "1.4.1.x", "1.5.1.x"],
                "tier": "MED",
                "specificity": 0.54,
                "expected_side": "both",
            },
            "ntp_triphosphate": {
                "smarts": "OP(=O)([O-])OP(=O)([O-])OP",
                "screening_smarts": "OP(=O)([O-])OP",
                "ec_classes": ["2.7.x.x", "6.3.x.x", "6.2.x.x"],
                "tier": "MED",
                "specificity": 0.47,
                "expected_side": "both",
            },
            "sam": {
                "smarts": "[S+](C)(C)C",
                "screening_smarts": "[S+](C)",
                "ec_classes": ["2.1.1.x", "2.5.1.x"],
                "tier": "HIGH",
                "specificity": 0.88,
                "expected_side": "substrate",
            },
        },
    }
