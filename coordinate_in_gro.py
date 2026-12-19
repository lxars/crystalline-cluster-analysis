"""Extract four atom positions per target residue from a GRO snapshot.

Edit GRO_PATH, OUTPUT_DIR, RESNAME and ATOMS below before running.
Relative paths are resolved from the directory where you run the script.
Each selected residue must represent one molecule.

Install dependencies with: python -m pip install numpy MDAnalysis
Run with: python extract_gro_coordinates.py

The four DAT files contain Cartesian coordinates in angstroms.
Rows follow the order of the selected residues in the GRO file.
"""

from pathlib import Path

import MDAnalysis as mda
import numpy as np


# User settings
GRO_PATH = Path("input.gro")
OUTPUT_DIR = Path("gro_coordinates")
RESNAME = "LIG"

# Example atom names. Replace them to match your GRO file.
ATOMS = {
    "file1.dat": "C18",  # Main vector start
    "file2.dat": "C5",   # Main vector end and plane origin in crystalline_search
    "file4.dat": "C19",  # First plane atom
    "file5.dat": "C17",  # Second plane atom
}


def main():
    if not GRO_PATH.is_file():
        raise FileNotFoundError(f"Set GRO_PATH to an existing GRO file: {GRO_PATH}")

    universe = mda.Universe(str(GRO_PATH))
    coordinates = {filename: [] for filename in ATOMS}

    for residue in universe.residues:
        if residue.resname != RESNAME:
            continue

        for filename, atom_name in ATOMS.items():
            atoms = residue.atoms[residue.atoms.names == atom_name]
            if len(atoms) != 1:
                raise ValueError(
                    f"Residue {residue.resid} ({residue.resname}): expected one "
                    f"atom named {atom_name}, found {len(atoms)}."
                )
            coordinates[filename].append(atoms.positions[0].copy())

    n_molecules = len(coordinates["file1.dat"])
    if n_molecules == 0:
        raise ValueError(f"No residues named {RESNAME} found in {GRO_PATH}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, positions in coordinates.items():
        np.savetxt(OUTPUT_DIR / filename, positions, fmt="%.6f")

    print(f"Wrote {', '.join(ATOMS)} to {OUTPUT_DIR.resolve()}")
    print(f"N molecules = {n_molecules}")


if __name__ == "__main__":
    main()
