"""Query and reference descriptors in the order used by the published model."""

import numpy as np
from .chem import fingerprint as fp
from .chem.atom_mapping import map_atoms
from .chem.canonicalize import canonicalize_reaction_smiles, parse_reaction_smiles
from .chem.cofactor import load_cofactor_library, mask_cofactors_from_smiles, match_cofactor
from .chem.reaction_centre import extract_reaction_centre

NAMES = ("drfp", "rc", "sub", "fg", "ap3", "bond_type", "property", "atom")
DIMS = (2048, 2048, 2048, 170, 2048, 20, 7, 8)


def normalize(reaction):
    clean = reaction.strip()
    # A dative metal bond (->) contains a greater-than sign inside a molecule.
    if clean.count(">>") == 1:
        left, right = clean.split(">>")
        parts = [left, "", right]
    else:
        parts = clean.split(">")
    if len(parts) != 3 or any(not x.strip() for i in (0, 2) for x in parts[i].split(".")):
        raise ValueError("Expected reactants>>products with two nonempty sides.")
    return parts[0].strip() + ">>" + parts[2].strip()


def encode(reaction, *, template=False):
    canonical = canonicalize_reaction_smiles(normalize(reaction))
    parsed = parse_reaction_smiles(canonical)
    lib = load_cofactor_library()
    masked = mask_cofactors_from_smiles(canonical, lib)
    substrate = parse_reaction_smiles(masked) if masked != canonical else parsed
    mapping = map_atoms(parsed)
    rc = (
        extract_reaction_centre(mapping)
        if template
        else extract_reaction_centre(mapping, products_mol=parsed.products_mol)
    )
    exclude = {
        i for hit in match_cofactor(rc, lib) if hit.side == "substrate" for i in hit.matched_atoms
    }
    parts = (
        fp.compute_drfp(masked),
        fp.compute_reaction_centre_fingerprint(rc, exclude_atoms=exclude),
        fp.compute_substrate_fingerprint(substrate),
        fp.compute_fg_change_vector(parsed),
        fp.compute_ap3_vector(parsed),
        fp.compute_bond_type_vector(mapping),
        fp.compute_property_delta_vector(parsed),
        fp.compute_atom_delta_vector(parsed),
    )
    if any(a.shape != (n,) or not np.isfinite(a).all() for a, n in zip(parts, DIMS)):
        raise ValueError("Invalid reaction descriptors")
    return tuple(
        np.packbits(x.astype(np.uint8)) if j < 5 else x.astype(np.float32)
        for j, x in enumerate(parts)
    )
