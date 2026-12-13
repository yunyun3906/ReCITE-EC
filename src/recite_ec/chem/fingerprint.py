"""Reaction fingerprint generation.

Generates fingerprints for:
1. Reaction centre fingerprints (atoms involved in bond changes)
2. Global substrate fingerprints (for tie-breaking)
3. DRFP (Differential Reaction Fingerprint, Probst 2022)
4. Functional group change vector (FG XOR, v0.8.0)
5. Atom pair difference vector (AP3 XOR, v0.9.0)
6. Bond change count vector (bond count stats, v0.9.0-dev)
"""

import warnings
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Fragments
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator, GetAtomPairGenerator
from rdkit.Chem.rdchem import Mol
from rdkit.DataStructs import ConvertToNumpyArray

from .atom_mapping import AtomMapping
from .canonicalize import ParsedReaction
from .reaction_centre import ReactionCentre

_morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)
_ap_gen = GetAtomPairGenerator(fpSize=2048)

_fg_functions: list[tuple[str, callable]] | None = None
_drfp_stats = {
    "stereo_fallback_successes": 0,
    "shingles_dropped": 0,
}


def _ensure_ring_info(mol: Chem.Mol) -> Chem.Mol:
    """Ensure a molecule has ring information initialized.

    CombineMols may produce molecules without initialized ring info.
    """
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.GetSymmSSSR(mol)
    except Exception:
        pass
    return mol


def compute_reaction_centre_fingerprint(
    reaction_centre: ReactionCentre,
    radius: int = 2,
    n_bits: int = 2048,
    exclude_atoms: set | None = None,
) -> np.ndarray:
    """Compute a Morgan fingerprint focused on the reaction centre.

    Only atoms in or near the reaction centre contribute to the fingerprint.

    P1B (v1.0.4): exclude_atoms removes cofactor-matched atom indices from
    the reaction centre, purifying the substrate signal (BridgIT 2019).

    Args:
        reaction_centre: The extracted reaction centre.
        radius: Morgan fingerprint radius (default 2).
        n_bits: Fingerprint length in bits (default 2048).
        exclude_atoms: Atom indices to exclude. None = no exclusion.

    Returns:
        NumPy array of the fingerprint.
    """
    mol = reaction_centre.substrate_centre
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)

    mol = _ensure_ring_info(mol)

    centre_atoms = set(reaction_centre.centre_atom_indices)
    if exclude_atoms:
        centre_atoms = centre_atoms - exclude_atoms

    from_atoms = list(centre_atoms) if centre_atoms else None

    try:
        fp = _morgan_gen.GetFingerprint(mol, fromAtoms=from_atoms)
    except Exception:
        fp = _morgan_gen.GetFingerprint(mol)

    arr = np.zeros(n_bits, dtype=np.float32)
    ConvertToNumpyArray(fp, arr)
    return arr


def compute_substrate_fingerprint(
    reaction: ParsedReaction,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Compute a global Morgan fingerprint of all substrates combined.

    Used as a tie-breaker when reaction centre fingerprints are ambiguous.

    Args:
        reaction: The parsed reaction.
        radius: Morgan fingerprint radius (default 2).
        n_bits: Fingerprint length in bits (default 2048).

    Returns:
        NumPy array of the fingerprint.
    """
    combined = None
    for mol in reaction.substrates_mol:
        if combined is None:
            combined = Chem.Mol(mol)
        else:
            combined = Chem.CombineMols(combined, Chem.Mol(mol))

    if combined is None:
        return np.zeros(n_bits, dtype=np.float32)

    combined = _ensure_ring_info(combined)

    try:
        fp = _morgan_gen.GetFingerprint(combined)
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)

    arr = np.zeros(n_bits, dtype=np.float32)
    ConvertToNumpyArray(fp, arr)
    return arr


def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Compute Tanimoto (Jaccard) similarity between two binary fingerprints.

    Args:
        fp1: First fingerprint array.
        fp2: Second fingerprint array.

    Returns:
        Tanimoto similarity score (0.0 to 1.0).
    """
    intersection = np.sum(fp1 * fp2)
    union = np.sum(np.clip(fp1 + fp2, 0, 1))
    if union == 0:
        return 0.0
    return float(intersection / union)


def _is_drfp_stereo_error(exc: Exception) -> bool:
    """Return True when an exception is the known RDKit stereo canonicalization failure."""
    msg = str(exc)
    return "bad bond stereo" in msg or "Pre-condition Violation" in msg


def _snapshot_drfp_stats() -> dict[str, int]:
    """Return a shallow copy of DRFP diagnostic counters."""
    return dict(_drfp_stats)


def _mol_to_smiles_with_local_stereo_fallback(
    mol: Mol,
    rooted_at_atom: int | None = None,
    all_hs_explicit: bool = True,
) -> str:
    """Serialize a submol to SMILES, falling back only for local stereo failures.

    The preferred path preserves stereo.  If RDKit raises the known
    canonicalization error on this *specific* submol, retry after cleaning
    stereochemistry metadata, and finally after removing stereochemistry.
    """
    kwargs = {
        "canonical": True,
        "allHsExplicit": all_hs_explicit,
    }
    if rooted_at_atom is not None:
        kwargs["rootedAtAtom"] = rooted_at_atom

    try:
        return AllChem.MolToSmiles(mol, **kwargs)
    except Exception as exc:
        if not _is_drfp_stereo_error(exc):
            raise

    cleaned = Chem.Mol(mol)
    try:
        Chem.AssignStereochemistry(cleaned, cleanIt=True, force=True)
        return AllChem.MolToSmiles(cleaned, **kwargs)
    except Exception as exc:
        if not _is_drfp_stereo_error(exc):
            raise

    stripped = Chem.Mol(mol)
    Chem.RemoveStereochemistry(stripped)
    _drfp_stats["stereo_fallback_successes"] += 1
    return AllChem.MolToSmiles(stripped, isomericSmiles=False, **kwargs)


def _drfp_shingling_from_mol(
    in_mol: Mol,
    radius: int = 3,
    rings: bool = True,
    min_radius: int = 0,
    root_central_atom: bool = True,
    include_hydrogens: bool = False,
) -> list[bytes]:
    """Project-local DRFP shingling with local stereo fallback on submol serialization."""
    if include_hydrogens:
        in_mol = AllChem.AddHs(in_mol)

    shingling: list[bytes] = []

    if rings:
        for ring in AllChem.GetSymmSSSR(in_mol):
            bonds = set()
            ring = list(ring)
            for i in ring:
                for j in ring:
                    if i == j:
                        continue
                    bond = in_mol.GetBondBetweenAtoms(i, j)
                    if bond is not None:
                        bonds.add(bond.GetIdx())
            ring_submol = AllChem.PathToSubmol(in_mol, list(bonds))
            try:
                ngram = _mol_to_smiles_with_local_stereo_fallback(
                    ring_submol,
                    all_hs_explicit=True,
                ).encode("utf-8")
                shingling.append(ngram)
            except Exception as exc:
                if _is_drfp_stereo_error(exc):
                    _drfp_stats["shingles_dropped"] += 1
                    continue
                raise

    if min_radius == 0:
        for atom in in_mol.GetAtoms():
            shingling.append(atom.GetSmarts().encode("utf-8"))

    for index, _ in enumerate(in_mol.GetAtoms()):
        for radius_n in range(1, radius + 1):
            path = AllChem.FindAtomEnvironmentOfRadiusN(
                in_mol,
                radius_n,
                index,
                useHs=include_hydrogens,
            )
            atom_map: dict[int, int] = {}
            submol = AllChem.PathToSubmol(in_mol, path, atomMap=atom_map)
            if index not in atom_map:
                continue
            rooted = atom_map[index] if root_central_atom else None
            try:
                smiles = _mol_to_smiles_with_local_stereo_fallback(
                    submol,
                    rooted_at_atom=rooted,
                    all_hs_explicit=True,
                )
                if smiles:
                    shingling.append(smiles.encode("utf-8"))
            except Exception as exc:
                if _is_drfp_stereo_error(exc):
                    _drfp_stats["shingles_dropped"] += 1
                    continue
                raise

    return list(set(shingling))


def _safe_drfp_internal_encode(
    reaction_smiles: str,
    radius: int = 3,
    min_radius: int = 0,
    rings: bool = True,
) -> np.ndarray:
    """Project-local DRFP internal encode with stereo-safe shingling.

    The reaction splitting logic mirrors drfp 0.3.7, but submol->SMILES
    conversion uses local stereo cleanup/retry to avoid whole-reaction failure.
    """
    from drfp import DrfpEncoder

    sides = reaction_smiles.split(">")
    if len(sides) < 3:
        raise ValueError(f"Invalid reaction SMILES for DRFP: {reaction_smiles!r}")
    if len(sides[1]) > 0:
        sides[0] += "." + sides[1]

    left = [frag for frag in sides[0].split(".") if frag]
    right = [frag for frag in sides[2].split(".") if frag]

    sub_shingles: set[bytes] = set()
    prod_shingles: set[bytes] = set()

    for frag in left:
        mol = AllChem.MolFromSmiles(frag)
        if not mol:
            continue
        for shingle in _drfp_shingling_from_mol(
            mol,
            radius=radius,
            rings=rings,
            min_radius=min_radius,
            root_central_atom=True,
            include_hydrogens=False,
        ):
            sub_shingles.add(shingle)

    for frag in right:
        mol = AllChem.MolFromSmiles(frag)
        if not mol:
            continue
        for shingle in _drfp_shingling_from_mol(
            mol,
            radius=radius,
            rings=rings,
            min_radius=min_radius,
            root_central_atom=True,
            include_hydrogens=False,
        ):
            prod_shingles.add(shingle)

    diff = list(sub_shingles.symmetric_difference(prod_shingles))
    return DrfpEncoder.hash(diff)


def compute_drfp(
    reaction_smiles: str,
    n_bits: int = 2048,
    radius: int = 3,
) -> np.ndarray:
    """Compute DRFP (Differential Reaction Fingerprint) for a reaction.

    DRFP (Probst et al., 2022, Digital Discovery) uses symmetric difference
    of circular n-grams between substrates and products to implicitly encode
    bond changes without requiring atom mapping.

    Args:
        reaction_smiles: Canonical reaction SMILES in "A.B>>C.D" format.
        n_bits: Folded fingerprint length (default 2048).
        radius: Maximum circular substructure radius (default 3).

    Returns:
        NumPy float32 array of the binary DRFP fingerprint.
    """
    before_stats = _snapshot_drfp_stats()
    try:
        from drfp import DrfpEncoder

        hashed = _safe_drfp_internal_encode(
            reaction_smiles,
            radius=radius,
            min_radius=0,
            rings=True,
        )
        folded, _ = DrfpEncoder.fold(hashed, length=n_bits)
        return np.asarray(folded, dtype=np.float32)
    except Exception as exc:
        after_stats = _snapshot_drfp_stats()
        warnings.warn(
            "DRFP encoding failed for reaction after local stereo cleanup "
            f"(fallback_successes={after_stats['stereo_fallback_successes'] - before_stats['stereo_fallback_successes']}, "
            f"shingles_dropped={after_stats['shingles_dropped'] - before_stats['shingles_dropped']}): {exc}",
            RuntimeWarning,
        )
    return np.zeros(n_bits, dtype=np.float32)


def _get_fg_functions() -> list[tuple[str, callable]]:
    """Lazily build and cache the list of RDKit Fragments.fr_* functions.

    Returns:
        Sorted list of (name, callable) tuples for all 85 FG count functions.
    """
    global _fg_functions
    if _fg_functions is None:
        _fg_functions = sorted(
            (name, getattr(Fragments, name))
            for name in dir(Fragments)
            if name.startswith("fr_") and callable(getattr(Fragments, name))
        )
    return _fg_functions


def compute_fg_change_vector(
    reaction: ParsedReaction,
) -> np.ndarray:
    """Compute a 170-bit functional group change vector for a reaction.

    Uses RDKit Fragments module's 85 functional group count functions.
    For each FG, counts occurrences on substrate and product sides,
    then encodes net creation (bits 0-84) and net destruction (bits 85-169).

    The vector is binary, so it integrates with the existing Tanimoto
    similarity framework without needing a new metric.

    Args:
        reaction: Parsed reaction with substrates_mol and products_mol.

    Returns:
        NumPy float32 array of length 170 (85 created + 85 destroyed).
    """
    fg_funcs = _get_fg_functions()
    n_fg = len(fg_funcs)

    sub_count = np.zeros(n_fg, dtype=np.int32)
    prod_count = np.zeros(n_fg, dtype=np.int32)

    for mol in reaction.substrates_mol:
        if mol is None:
            continue
        for i, (_, fn) in enumerate(fg_funcs):
            try:
                sub_count[i] += fn(mol)
            except Exception:
                pass

    for mol in reaction.products_mol:
        if mol is None:
            continue
        for i, (_, fn) in enumerate(fg_funcs):
            try:
                prod_count[i] += fn(mol)
            except Exception:
                pass

    delta = prod_count - sub_count
    vec = np.zeros(n_fg * 2, dtype=np.float32)
    vec[0:n_fg] = (delta > 0).astype(np.float32)
    vec[n_fg:] = (delta < 0).astype(np.float32)

    return vec


def compute_ap3_vector(
    reaction: ParsedReaction,
    n_bits: int = 2048,
    use_explicit_H: bool = False,
) -> np.ndarray:
    """Compute an Atom Pair difference vector (AP3 XOR) for a reaction.

    Computes AtomPair fingerprints for all substrate and product molecules,
    combines them via bitwise OR on each side, then takes the XOR (symmetric
    difference) to encode which atom pairs changed during the reaction.

    AtomPair fingerprints encode all pairs of atoms and their topological
    distances, capturing molecular shape and skeleton changes — complementary
    to both DRFP (circular n-grams) and Morgan (circular environments).

    When use_explicit_H=True, hydrogen atoms are added before fingerprint
    generation.  Each H atom forms N atom-pairs with every other atom in the
    molecule, so a single H-transfer reaction (e.g. EC1 oxidation) creates
    ~N signal bits — detecting oxidation/reduction without needing atom mapping.
    This gives AP3 strong cross-database robustness (RHEA EC1 84.73%).

    Reference: Schneider et al. (2015), J Chem Inf Model, 55(1):39-53.
    AP3 outperforms Morgan on skeletal rearrangements.

    Args:
        reaction: Parsed reaction with substrates_mol and products_mol.
        n_bits: Fingerprint length (default 2048).
        use_explicit_H: If True, add explicit hydrogens before fingerprinting.

    Returns:
        NumPy float32 array of the AP3 XOR binary vector.
    """

    def _get_mol(mol):
        if mol is None:
            return None
        if use_explicit_H:
            try:
                mh = Chem.AddHs(mol)
                Chem.SanitizeMol(mh)
                return mh
            except Exception:
                return mol
        return mol

    n_bits = int(n_bits)
    sub_arr = np.zeros(n_bits, dtype=np.float32)
    for mol in reaction.substrates_mol:
        if mol is None:
            continue
        try:
            fp = _ap_gen.GetFingerprint(_get_mol(mol))
            tmp = np.zeros(n_bits, dtype=np.float32)
            ConvertToNumpyArray(fp, tmp)
            sub_arr = np.clip(sub_arr + tmp, 0, 1)
        except Exception:
            pass

    prod_arr = np.zeros(n_bits, dtype=np.float32)
    for mol in reaction.products_mol:
        if mol is None:
            continue
        try:
            fp = _ap_gen.GetFingerprint(_get_mol(mol))
            tmp = np.zeros(n_bits, dtype=np.float32)
            ConvertToNumpyArray(fp, tmp)
            prod_arr = np.clip(prod_arr + tmp, 0, 1)
        except Exception:
            pass

    return np.abs(sub_arr - prod_arr)


def compute_bond_type_vector(mapping: AtomMapping) -> np.ndarray:
    """Compute a 20D bond-type+halogen change vector.

    Classifies each broken and formed bond by element pair (10 classes,
    extended from 7 in v0.10.0 to include F/Cl/Br — P2C, EnzFinder 2026).

    A1 atom connectivity (28D) tested and removed (v1.1.0-dev) — sp2/sp3
    counting introduced dimension-scale mismatch and noise (P5-like trap).

    Args:
        mapping: AtomMapping result from map_atoms().

    Returns:
        NumPy float32 array of shape (20,): 10 broken + 10 formed
    """
    CLASSES = [
        "C-C",
        "C-O",
        "C-N",
        "C-S",
        "C-P",
        "O-P",
        "C-F",
        "C-Cl",
        "Br-C",
        "other",
    ]
    ATOMIC = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br"}

    n_classes = len(CLASSES)
    mol = mapping.reactants_mol
    if mol is None:
        return np.zeros(n_classes * 2, dtype=np.float32)

    broken = np.zeros(n_classes, dtype=np.float32)
    formed = np.zeros(n_classes, dtype=np.float32)

    for change in mapping.bond_changes:
        a1, a2 = change["atom1"], change["atom2"]
        try:
            e1 = ATOMIC.get(mol.GetAtomWithIdx(a1).GetAtomicNum(), "X")
            e2 = ATOMIC.get(mol.GetAtomWithIdx(a2).GetAtomicNum(), "X")
        except Exception:
            e1, e2 = "X", "X"

        pair = "-".join(sorted([e1, e2]))
        try:
            idx = CLASSES.index(pair)
        except ValueError:
            idx = n_classes - 1

        if change["type"] == "broken":
            broken[idx] += 1
        else:
            formed[idx] += 1

    return np.concatenate([broken, formed]).astype(np.float32)


def _l1_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Manhattan-distance similarity 1/(1 + ||v1 - v2||_1) for delta vectors.

    Shared implementation for the continuous delta vectors (bond count,
    property delta, atom count).  The historical names below are kept as
    aliases for backward compatibility.
    """
    diff = np.abs(v1 - v2).sum()
    return float(1.0 / (1.0 + diff))


bond_similarity = _l1_similarity
property_similarity = _l1_similarity
atom_similarity = _l1_similarity


# --- A2: Physicochemical property delta vector (7D, v0.10.0, w≈0.03) ---

PROPERTY_NAMES = [
    "MolLogP",
    "TPSA",
    "MolWt",
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "FractionCSP3",
]

_PROP_FUNCS: list[callable] | None = None


def _get_prop_funcs() -> list[callable]:
    """Lazily resolve Descriptors functions by name (avoids import overhead)."""
    global _PROP_FUNCS
    if _PROP_FUNCS is None:
        from rdkit.Chem import Descriptors

        _PROP_FUNCS = [getattr(Descriptors, name) for name in PROPERTY_NAMES]
    return _PROP_FUNCS


def compute_property_delta_vector(reaction: ParsedReaction) -> np.ndarray:
    """Compute a 7D raw-delta vector of physicochemical property changes.

    Computes [MolLogP, TPSA, MolWt/100, NumHAcceptors, NumHDonors,
    NumRotatableBonds, FractionCSP3] on the combined substrates and
    combined products, then returns the signed deltas (product - substrate).

    MW is scaled down by 100 so parameters span comparable numeric ranges.

    Args:
        reaction: Parsed reaction with substrates_mol and products_mol.

    Returns:
        NumPy float32 array of shape (7,): [ΔlogP, ΔTPSA, ΔMW/100, ...]
    """
    from .atom_mapping import combine_products as _cp
    from rdkit import Chem

    sub_mol = None
    for mol in reaction.substrates_mol:
        if sub_mol is None:
            sub_mol = Chem.Mol(mol)
        else:
            sub_mol = Chem.CombineMols(sub_mol, Chem.Mol(mol))

    prod_mol = _cp(reaction.products_mol)

    fns = _get_prop_funcs()
    vec = np.zeros(7, dtype=np.float32)

    for i, fn in enumerate(fns):
        sv = 0.0
        pv = 0.0
        if sub_mol is not None:
            try:
                sv = float(fn(sub_mol))
            except Exception:
                pass
        if prod_mol is not None:
            try:
                pv = float(fn(prod_mol))
            except Exception:
                pass
        vec[i] = pv - sv

    # MW is typically 50-500; divide by 100 so ΔMW∈[−5,+5] range
    vec[2] /= 100.0

    return vec


# --- A3: Atom count delta vector (8D, v0.10.0, w≈0.03) ---

ATOM_ELEMENTS = [6, 7, 8, 15, 16, 9, 17, 35]  # C, N, O, P, S, F, Cl, Br


def compute_atom_delta_vector(reaction: ParsedReaction, use_explicit_H: bool = False) -> np.ndarray:
    """Compute an 8D element count delta vector (optionally 9D with hydrogen).

    Counts C, N, O, P, S, F, Cl, Br on combined substrates and combined
    products, then returns the absolute deltas.

    When use_explicit_H=True, hydrogen (Z=1) is added as the 9th dimension,
    enabling H-transfer detection (critical for EC1 oxidoreductases in
    cross-database evaluation).

    A6 (v1.1.0-dev): charge state delta moved to independent fingerprint
    compute_charge_delta_vector (EC-BLAST 2014 DU matrix).

    Discrimination ratio: 6.47x (strongest single signal found).

    Args:
        reaction: Parsed reaction with substrates_mol and products_mol.
        use_explicit_H: If True, count explicit-H atoms (9D vector).

    Returns:
        NumPy float32 array of shape (8,) or (9,) if use_explicit_H.
    """
    from rdkit import Chem

    elements = ATOM_ELEMENTS[:]  # [6, 7, 8, 15, 16, 9, 17, 35]
    if use_explicit_H:
        elements = [1] + elements  # H, C, N, O, P, S, F, Cl, Br

    n_elems = len(elements)
    vec = np.zeros(n_elems, dtype=np.float32)

    for mol in reaction.substrates_mol:
        if mol is None:
            continue
        m = Chem.AddHs(mol) if use_explicit_H else mol
        for atom in m.GetAtoms():
            z = atom.GetAtomicNum()
            try:
                idx = elements.index(z)
                vec[idx] -= 1
            except ValueError:
                pass

    for mol in reaction.products_mol:
        if mol is None:
            continue
        m = Chem.AddHs(mol) if use_explicit_H else mol
        for atom in m.GetAtoms():
            z = atom.GetAtomicNum()
            try:
                idx = elements.index(z)
                vec[idx] += 1
            except ValueError:
                pass

    return vec.astype(np.float32)
