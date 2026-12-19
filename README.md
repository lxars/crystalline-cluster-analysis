# crystalline-cluster-analysis
Python scripts for generating crystal references and detecting crystalline clusters in molecular dynamics snapshots.

## Workflow

1. **Check the crystal structure.** Run `check_reference_molecule_types.py` to determine how many distinct molecule types are present in the reference crystal.
2. **Generate the crystal references.** Choose the `crystal_data_generated` script for one or two molecule types. If the crystal contains more than two types, extend the two-type script by adding a rule for each additional type.
3. **Search for crystalline clusters.** Run the corresponding `crystalline_search` script using the generated references and the coordinate files from `coordinate_in_gro.py`. The output lists the molecule indices in each detected cluster and reports the total number of molecules across all detected clusters.
