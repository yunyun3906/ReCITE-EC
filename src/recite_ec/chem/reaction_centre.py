"""Extract reaction centre from atom-mapped reactions.

The reaction centre is the minimal subgraph of atoms whose bonding
changes during the reaction (bonds broken/formed, bond order changes).
When bond-level mapping fails, falls back to full substrate fingerprinting.
"""

from dataclasses import dataclass

from rdkit import Chem

from .atom_mapping import AtomMapping, combine_products


@dataclass
class ReactionCentre:
    """The reaction centre of a chemical reaction."""

    substrate_centre: Chem.Mol | None
    product_centre: Chem.Mol | None
    centre_atom_indices: set[int]
    cofactor_indices: set[int]


def extract_reaction_centre(
    mapping: AtomMapping,
    products_mol: list[Chem.Mol] | None = None,
) -> ReactionCentre:
    """Extract the reaction centre from an atom-mapped reaction.

    When bond changes are detected, extracts the local neighbourhood.
    When bond change detection fails (common with Rhea SMILES containing
    explicit hydrogens), falls back to using the full reactant molecule as
    the fingerprint source. Also combines product molecules for cofactor
    matching on the product side.

    Args:
        mapping: AtomMapping with bond change information.
        products_mol: List of product RDKit Mol objects for product-side
                      cofactor detection.

    Returns:
        ReactionCentre with both substrate and product centres populated.
    """
    products = combine_products(products_mol) if products_mol else None

    centre_atoms: set[int] = set()

    for change in mapping.bond_changes:
        centre_atoms.add(change["atom1"])
        centre_atoms.add(change["atom2"])

    if mapping.reactants_mol is None:
        return ReactionCentre(
            substrate_centre=None,
            product_centre=products,
            centre_atom_indices=set(),
            cofactor_indices=set(),
        )

    if not centre_atoms:
        return ReactionCentre(
            substrate_centre=mapping.reactants_mol,
            product_centre=products,
            centre_atom_indices=set(range(mapping.reactants_mol.GetNumAtoms())),
            cofactor_indices=set(),
        )

    expanded = _expand_to_neighborhood(mapping.reactants_mol, centre_atoms, radius=1)

    return ReactionCentre(
        substrate_centre=mapping.reactants_mol,
        product_centre=products,
        centre_atom_indices=expanded,
        cofactor_indices=set(),
    )


def get_rc_smiles(rc: ReactionCentre) -> str | None:
    """Extract the reaction centre as a SMILES string.

    Uses only the atoms involved in bond changes (plus 1-bond neighbourhood)
    to produce a compact representation of the reaction centre.

    Args:
        rc: The extracted ReactionCentre.

    Returns:
        SMILES string of the reaction centre subgraph, or None if unavailable.
    """
    if rc.substrate_centre is None:
        return None
    if not rc.centre_atom_indices:
        return None
    try:
        return Chem.MolFragmentToSmiles(
            rc.substrate_centre, list(rc.centre_atom_indices), kekuleSmiles=False
        )
    except Exception:
        return None


def _expand_to_neighborhood(mol: Chem.Mol, centre_atoms: set[int], radius: int = 1) -> set[int]:
    """Expand the reaction centre by including atoms within a bond radius.

    Args:
        mol: The molecule containing the centre atoms.
        centre_atoms: Set of atom indices in the reaction centre.
        radius: Number of bonds to expand (default 1).

    Returns:
        Expanded set of atom indices.
    """
    expanded = set(centre_atoms)
    for _ in range(radius):
        new = set(expanded)
        for idx in list(expanded):
            try:
                atom = mol.GetAtomWithIdx(idx)
                for neighbor in atom.GetNeighbors():
                    new.add(neighbor.GetIdx())
            except Exception:
                continue
        expanded = new
    return expanded
