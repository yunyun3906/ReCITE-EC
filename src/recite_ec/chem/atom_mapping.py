"""Atom-atom mapping (AAM) for chemical reactions."""

from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import rdChemReactions

from .canonicalize import ParsedReaction


@dataclass
class AtomMapping:
    """Result of atom-atom mapping for a reaction."""

    reaction_smiles: str
    mapped_smiles: str
    num_bonds_broken: int
    num_bonds_formed: int
    bond_changes: list[dict]
    reactants_mol: Chem.Mol | None


def map_atoms(reaction: ParsedReaction) -> AtomMapping:
    """Perform atom-atom mapping on a parsed reaction.

    Uses RDKit's ReactionFromSmarts to detect bond changes in the
    combined substrate molecule.  Formed-bond atom indices (from the
    combined product) are translated to substrate-atom-space via
    element + neighbour-count heuristics, ensuring reaction-centre
    extraction uses only valid substrate-side indices.

    Args:
        reaction: ParsedReaction with substrate and product molecules.

    Returns:
        AtomMapping with bond change counts and details.
    """
    try:
        rxn = rdChemReactions.ReactionFromSmarts(reaction.reaction_smiles, useSmiles=True)
    except Exception:
        return _empty_mapping(reaction.reaction_smiles)

    try:
        mapped_smiles = rdChemReactions.ReactionToSmiles(rxn, canonical=True)
    except Exception:
        mapped_smiles = ""

    combined = _combine_substrates(reaction.substrates_mol)
    if combined is None:
        return _empty_mapping(reaction.reaction_smiles, mapped_smiles)

    try:
        Chem.SanitizeMol(combined)
    except Exception:
        pass

    combined_prod = combine_products(reaction.products_mol)

    bond_changes = _detect_bond_changes_fixed(combined, combined_prod)

    return AtomMapping(
        reaction_smiles=reaction.reaction_smiles,
        mapped_smiles=mapped_smiles,
        num_bonds_broken=sum(1 for bc in bond_changes if bc["type"] == "broken"),
        num_bonds_formed=sum(1 for bc in bond_changes if bc["type"] == "formed"),
        bond_changes=bond_changes,
        reactants_mol=combined,
    )


def _empty_mapping(smiles: str, mapped_smiles: str = "") -> AtomMapping:
    """Return a zero-bond-change AtomMapping when AAM detection fails."""
    return AtomMapping(
        reaction_smiles=smiles,
        mapped_smiles=mapped_smiles,
        num_bonds_broken=0,
        num_bonds_formed=0,
        bond_changes=[],
        reactants_mol=None,
    )


def _combine_substrates(mols: list[Chem.Mol]) -> Chem.Mol | None:
    """Combine substrate molecules into a single Mol via fragment-on-fragment joining.

    Uses Chem.CombineMols which concatenates atoms into a single graph.
    Returns a defensive copy to prevent SanitizeMol from mutating the caller's Mol.
    Thin alias of :func:`combine_products` (identical behaviour).
    """
    return combine_products(mols)


def combine_products(mols: list[Chem.Mol]) -> Chem.Mol | None:
    """Combine product molecules into a single Mol.

    Uses Chem.CombineMols which concatenates atoms into a single graph
    for substructure matching. Returns a defensive copy.
    """
    if not mols:
        return None
    result = Chem.Mol(mols[0])
    for m in mols[1:]:
        result = Chem.CombineMols(result, m)
    return result


def _detect_bond_changes_fixed(
    combined_sub: Chem.Mol,
    combined_prod: Chem.Mol | None,
) -> list[dict]:
    """Detect broken/formed bonds with index-space correction.

    Broken bonds: indices in combined_sub space (directly correct).
    Formed bonds: detected from combined_prod, then each atom index is
    re-mapped to the combined_sub atom space by matching element type
    and neighbour count, preferring atoms near the broken-bond set.

    Args:
        combined_sub: Combined substrate molecule.
        combined_prod: Combined product molecule (may be None).

    Returns:
        List of {"type": "broken"/"formed", "atom1": int, "atom2": int}
        with all indices in combined_sub atom space.
    """
    changes: list[dict] = []

    try:
        Chem.SanitizeMol(combined_sub)
    except Exception:
        pass

    sub_bonds = _get_bond_set(combined_sub)

    if combined_prod is None:
        return changes

    combined_prod_clean = Chem.Mol(combined_prod)
    try:
        Chem.SanitizeMol(combined_prod_clean)
    except Exception:
        pass

    prod_bonds = _get_bond_set(combined_prod_clean)

    broken = sub_bonds - prod_bonds
    formed = prod_bonds - sub_bonds

    centre_atoms: set[int] = set()
    for a1, a2 in broken:
        old_order = _get_bond_order(combined_sub, a1, a2)
        changes.append(
            {"type": "broken", "atom1": a1, "atom2": a2, "old_type": old_order, "new_type": 0}
        )
        centre_atoms.add(a1)
        centre_atoms.add(a2)

    if not formed:
        return changes

    sub_elem = [atom.GetAtomicNum() for atom in combined_sub.GetAtoms()]
    sub_degree = [atom.GetDegree() for atom in combined_sub.GetAtoms()]
    n_sub = len(sub_elem)
    prod_elem = [atom.GetAtomicNum() for atom in combined_prod_clean.GetAtoms()]
    prod_degree = [atom.GetDegree() for atom in combined_prod_clean.GetAtoms()]
    n_prod = len(prod_elem)

    for p1, p2 in formed:
        prod_a1 = min(p1, p2)
        prod_a2 = max(p1, p2)
        sub_a1 = _find_matching_atom(
            prod_a1,
            prod_elem,
            prod_degree,
            n_prod,
            sub_elem,
            sub_degree,
            n_sub,
            centre_atoms,
        )
        sub_a2 = _find_matching_atom(
            prod_a2,
            prod_elem,
            prod_degree,
            n_prod,
            sub_elem,
            sub_degree,
            n_sub,
            centre_atoms,
        )
        if sub_a1 is not None and sub_a2 is not None and sub_a1 != sub_a2:
            new_order = _get_bond_order(combined_prod_clean, p1, p2)
            changes.append(
                {
                    "type": "formed",
                    "atom1": sub_a1,
                    "atom2": sub_a2,
                    "old_type": 0,
                    "new_type": new_order,
                }
            )
            centre_atoms.add(sub_a1)
            centre_atoms.add(sub_a2)

    return changes


def _find_matching_atom(
    prod_idx: int,
    prod_elem: list[int],
    prod_degree: list[int],
    n_prod: int,
    sub_elem: list[int],
    sub_degree: list[int],
    n_sub: int,
    preferred: set[int],
) -> int | None:
    """Find the substrate atom matching a product atom.

    Matches by element type + degree (neighbour count).  If multiple
    candidates exist, prefers atoms in the 'preferred' set (atoms
    already identified as being in the reaction centre).
    """
    p_elem = prod_elem[prod_idx]
    p_deg = prod_degree[prod_idx]

    candidates: list[int] = []
    preferred_candidates: list[int] = []

    for s_idx in range(n_sub):
        if sub_elem[s_idx] == p_elem and sub_degree[s_idx] == p_deg:
            candidates.append(s_idx)
            if s_idx in preferred:
                preferred_candidates.append(s_idx)

    if preferred_candidates:
        return preferred_candidates[0]
    if candidates:
        return min(candidates, key=lambda c: _distance_to_set(c, preferred))
    return None


def _distance_to_set(idx: int, target_set: set[int]) -> float:
    """Minimal absolute index-distance from an atom to a set of atoms.

    Used as a tiebreaker when multiple atoms match by element+degree.
    Prefers atoms numerically close to already-matched reaction-centre atoms.
    """
    if not target_set:
        return 0.0
    return min(abs(idx - t) for t in target_set)


def _get_bond_set(mol: Chem.Mol) -> set[tuple[int, int]]:
    """Return a set of (atom1, atom2) tuples for all bonds in the molecule."""
    bonds: set[tuple[int, int]] = set()
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtomIdx()
        a2 = bond.GetEndAtomIdx()
        bonds.add(tuple(sorted((a1, a2))))
    return bonds


def _get_bond_order(mol: Chem.Mol, a1: int, a2: int) -> float:
    """Return the bond order (1.0/2.0/1.5) between two atoms, or 0 if no bond."""
    bond = mol.GetBondBetweenAtoms(a1, a2)
    if bond is None:
        return 0.0
    return bond.GetBondTypeAsDouble()
