"""
check_reference_molecule_types.py

Purpose
-------
This script is the FIRST diagnostic step before generating crystalline reference
patterns from a CIF crystal structure.

It reads a reference crystal structure, identifies individual molecules, unwraps
molecules across periodic boundaries, calculates one direction vector for each
molecule, and prints the vector-angle matrix between all molecules in the CIF
unit cell.

Why this is useful
------------------
The vector-angle matrix helps users determine how many symmetry-independent or
orientation-distinct molecule types exist in the reference crystal structure.

For example:

- If all molecules have similar mutual vector angles, one reference pattern may
  be sufficient.
- If the molecules clearly split into different orientation groups, such as A/B
  molecule types, then multiple reference pattern files may be needed.

This script does NOT generate the final crystalline pattern file. It only helps
decide how many reference pattern files should be generated later.

Manual choices required
-----------------------
Before running this script, users MUST inspect the CIF structure and choose two
atom labels that define a meaningful molecular direction vector.

The direction vector should be manually defined using two atom labels from a
representative aromatic ring. 

# Recommended choice:

Choose two atoms in para positions on the same aromatic ring.

If multiple aromatic rings are available, choose the ring whose para-direction
best follows the overall molecular backbone or major molecular axis of the
molecule. The goal is for the vector to represent the global molecular orientation as
well as possible.

In simple CIF files, one rule may be enough. In more complex CIF files, different
symmetry-independent molecules may have different atom-label sets. In that case, define multiple rules in DIRECTION_LABEL_RULES.

Each rule means:
    If a molecule contains check_label,
    then use from_label -> to_label as the molecular direction vector.


Do not copy example labels blindly. They are molecule- and CIF-specific.

Usage
-----
python check_reference_molecule_types.py

Dependencies
------------
pip install numpy pandas networkx pymatgen
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path

import math
import networkx as nx
import numpy as np
import pandas as pd
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import JmolNN
from pymatgen.core import Structure


# =============================================================================
# USER SETTINGS: EDIT THIS SECTION BEFORE RUNNING
# =============================================================================

# Input CIF file downloaded from CCDC/CSD.

CIF_PATH = Path("PATH/TO/YOUR/REFERENCE_CRYSTAL.cif")

# -----------------------------------------------------------------------------
# User-defined atom labels for the molecular direction vector.
#
# IMPORTANT:
# These labels are system-specific and MUST be manually chosen for each crystal.
#
# Recommended workflow:
# 1. Open the CIF file in viewer (exp. VESTA).
# 2. Inspect the atom labels in the CIF file.
# 3. Choose two atoms that define a chemically meaningful molecular direction.
# 
# Recommended atom choice:
# Choose two atoms in para positions on the same representative aromatic ring.
# If several aromatic rings are available, choose the ring and atom pair whose
# direction best follows the overall molecular backbone or major molecular axis.
#
#
# Example only, do NOT copy blindly:
# 
# For a simple CIF with only one atom-label set:
#
# DIRECTION_LABEL_RULES = [
#     {
#         "check_label": "C1",
#         "from_label": "C9",
#         "to_label": "C6",
#     },
# ] 
#
# For a CIF with multiple atom-label sets:
#   
# DIRECTION_LABEL_RULES = [
#     {
#         "check_label": "C1A",
#         "from_label": "C9A",
#         "to_label": "C6A",
#     },
#     {
#         "check_label": "C1B",
#         "from_label": "C9B",
#         "to_label": "C6B",
#     },
#     {
#         "check_label": "C1C",
#         "from_label": "C9C",
#         "to_label": "C6C",
#     },
# ]
#
#
# -----------------------------------------------------------------------------

DIRECTION_LABEL_RULES = [
    {
        "check_label": "YOUR_CHECK_ATOM_LABEL",
        "from_label": "YOUR_DIRECTION_START_ATOM_LABEL",
        "to_label": "YOUR_DIRECTION_END_ATOM_LABEL",
    },
]



# =============================================================================
# BASIC GEOMETRY UTILITIES
# =============================================================================


def unit_vector(v: np.ndarray) -> np.ndarray:
    """Return the unit vector of v."""
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    return v / norm


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Calculate the angle between two vectors in degrees."""
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def nearest_image_frac(
    ref_frac: np.ndarray,
    target_frac: np.ndarray,
    lattice,
) -> np.ndarray:
    """
    Find the periodic image of target_frac closest to ref_frac.

    This is used to unwrap molecules that cross periodic boundaries.
    """
    best = None
    best_dist = None

    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                candidate = target_frac + np.array([i, j, k], dtype=float)
                dcart = lattice.get_cartesian_coords(candidate - ref_frac)
                dist = np.linalg.norm(dcart)

                if best is None or dist < best_dist:
                    best = candidate
                    best_dist = dist

    return best


def get_point(group: pd.DataFrame, label: str) -> np.ndarray:
    """Get Cartesian coordinates of one atom by atom label from a molecule group."""
    sub = group[group["label"].astype(str) == label]

    if len(sub) == 0:
        available = sorted(group["label"].astype(str).unique())
        raise KeyError(
            f"Atom label '{label}' was not found in mol_id={group['mol_id'].iloc[0]}."
            f"Available labels include: {available}"
        )

    if len(sub) > 1:
        raise ValueError(
            f"Atom label '{label}' appears more than once in mol_id={group['mol_id'].iloc[0]}."
        )

    return sub[["x", "y", "z"]].to_numpy(dtype=float)[0]


# =============================================================================
# STRUCTURE PROCESSING
# =============================================================================


def assign_molecule_ids(structure: Structure):
    """
    Build a local-neighbor graph and assign mol_id by connected components.

    Molecules are identified as connected components in the local bonding graph.
    """
    structure = structure.copy()

    structure_graph = StructureGraph.with_local_env_strategy(structure, JmolNN())
    graph = structure_graph.graph.to_undirected()

    components = list(nx.connected_components(graph))
    print("Identified molecules:", len(components))

    mol_id = [None] * len(structure)
    for mid, component in enumerate(components, start=1):
        for atom_index in component:
            mol_id[atom_index] = mid

    print("Atoms per mol_id:")
    print(Counter(mol_id))

    structure.add_site_property("mol_id", mol_id)
    return structure, graph, mol_id


def unwrap_structure_by_molecule(
    structure: Structure,
    graph,
    mol_id: list[int],
) -> np.ndarray:
    """
    Unwrap each molecule across periodic boundaries.

    The algorithm starts from one atom in each molecule and walks through the
    molecular graph so that bonded atoms are placed in the nearest periodic image.
    """
    n_atoms = len(structure)
    frac0 = np.array([site.frac_coords for site in structure], dtype=float)
    unwrapped_frac = np.full((n_atoms, 3), np.nan, dtype=float)

    mol_to_indices: dict[int, list[int]] = {}
    for idx, mid in enumerate(mol_id):
        mol_to_indices.setdefault(mid, []).append(idx)

    for indices in mol_to_indices.values():
        indices_set = set(indices)
        root = indices[0]
        unwrapped_frac[root] = frac0[root]

        queue = deque([root])
        visited = {root}

        while queue:
            i = queue.popleft()
            fi = unwrapped_frac[i]

            for j in graph.neighbors(i):
                if j not in indices_set:
                    continue

                if np.isnan(unwrapped_frac[j]).any():
                    fj = nearest_image_frac(fi, frac0[j], structure.lattice)
                    unwrapped_frac[j] = fj

                if j not in visited:
                    visited.add(j)
                    queue.append(j)

    unwrapped_cart = structure.lattice.get_cartesian_coords(unwrapped_frac)
    return unwrapped_cart


def structure_to_dataframe(structure: Structure, unwrapped_cart: np.ndarray) -> pd.DataFrame:
    """Convert structure sites into a DataFrame with atom labels, mol_id, and xyz."""
    rows = []

    for atom_index, site in enumerate(structure):
        rows.append(
            {
                "atom_index": atom_index,
                "label": site.label,
                "mol_id": site.properties["mol_id"],
                "x": unwrapped_cart[atom_index, 0],
                "y": unwrapped_cart[atom_index, 1],
                "z": unwrapped_cart[atom_index, 2],
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# DIAGNOSTIC: VECTOR ANGLE MATRIX
# =============================================================================


def validate_user_settings() -> None:
    """Stop early if paths or atom-label placeholders have not been edited."""
    if not CIF_PATH.exists():
        raise FileNotFoundError(
            f"CIF file was not found: {CIF_PATH}"
            "Please edit CIF_PATH in the USER SETTINGS section before running."
        )

    
    if not DIRECTION_LABEL_RULES:
        raise ValueError(
            "DIRECTION_LABEL_RULES is empty. Please define at least one rule."
        )

    for i, rule in enumerate(DIRECTION_LABEL_RULES, start=1):
        for key in ("check_label", "from_label", "to_label"):
            if key not in rule:
                raise KeyError(
                    f"Rule {i} in DIRECTION_LABEL_RULES is missing key: {key}"
                )

            value = rule[key]
            if value.startswith("YOUR_") or value.strip() == "":
                raise ValueError(
                    f"Rule {i} in DIRECTION_LABEL_RULES still contains a placeholder: "
                    f"{key} = {value}"
                    "Please inspect your CIF file and edit DIRECTION_LABEL_RULES."
                )
    

def find_direction_labels_for_molecule(group: pd.DataFrame) -> tuple[str, str]:
    
    labels = set(group["label"].astype(str).values)

    for rule in DIRECTION_LABEL_RULES:
        if rule["check_label"] in labels:
            return rule["from_label"], rule["to_label"]

    raise ValueError(
        f"No matching direction-label rule found for mol_id={group['mol_id'].iloc[0]}."
        f"Available labels include: {sorted(labels)}"
        "Please edit DIRECTION_LABEL_RULES in the USER SETTINGS section."
    )


def calculate_molecular_direction_vectors(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """Calculate one molecular direction vector for each mol_id."""
    mol_vectors = {}

    for mid, group in df.groupby("mol_id"):
        from_label, to_label = find_direction_labels_for_molecule(group)
        p_from = get_point(group, from_label)
        p_to = get_point(group, to_label)
        mol_vectors[mid] = unit_vector(p_to - p_from)

    return mol_vectors


def print_vector_angle_matrix(mol_vectors: dict[int, np.ndarray]) -> None:
    """
    Print vector-angle matrix between all molecules in the CIF unit cell.

    Interpretation:
    - Similar rows/columns suggest equivalent molecular orientations.
    - Clearly different angle patterns suggest multiple molecular types.
    - If multiple types are observed, users may need to generate multiple
      reference crystalline pattern files.
    """
    mids = sorted(mol_vectors.keys())

    print("=== vector angle matrix ===")
    print("Each value is the angle in degrees between two molecular direction vectors.")
    print("Use this matrix to decide how many reference molecule types exist.")

    for ref_mid in mids:
        row = []
        for mid in mids:
            ang = angle_deg(mol_vectors[ref_mid], mol_vectors[mid])
            row.append(f"{ang:8.2f}")
        print(f"ref {ref_mid}:", " ".join(row))


# =============================================================================
# MAIN WORKFLOW
# =============================================================================


def main() -> None:
    """Run the molecule-type diagnostic workflow."""
    validate_user_settings()

    print("Reading CIF:", CIF_PATH)
    structure = Structure.from_file(str(CIF_PATH))

    structure, graph, mol_id = assign_molecule_ids(structure)
    unwrapped_cart = unwrap_structure_by_molecule(structure, graph, mol_id)
    df = structure_to_dataframe(structure, unwrapped_cart)

    mol_vectors = calculate_molecular_direction_vectors(df)
    print_vector_angle_matrix(mol_vectors)

    print("Diagnostic finished.")
    print(
        "If the matrix shows multiple clearly different orientation groups, "
        "consider generating one reference pattern file for each group."
    )


if __name__ == "__main__":
    main()
