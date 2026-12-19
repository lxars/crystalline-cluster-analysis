"""
Crystal reference generation: 2 reference example, original notebook geometry.

FIRST run check_reference_molecule_types.py and inspect your CIF.
EDIT USER SETTINGS: CIF_PATH, OUTPUT_DIR, SUPERCELL and atom-label rules.
Examples are molecule-specific; replace labels for your structure.
Each molecule is identified from the bonding graph and classified by atom labels.
No manual molecule-ID list is needed. Unknown/ambiguous label sets raise an error.

ORIGINAL CALCULATION PRESERVED:
1. Unwrap molecules along their bond graph using the original +/-1 image search.
2. Do NOT recenter individual molecules into the unit cell.
3. Build a 3x3x3 supercell in unit-cell blocks, preserving atom/molecule order.
4. Preserve the original XYZ round-trip precision (8 decimals) and atom order.
   Molecular center = arithmetic mean of ALL atoms, including hydrogen.
5. Global center = arithmetic mean of ALL supercell atoms.
6. Automatically select the molecule nearest global center (one per label type).
7. Output ALL other molecules; NO reference distance cutoff.
8. Write dx dy dz normal_angle vector_angle to two decimal places, as originally.

Direction and ordered plane-label definitions must be chosen for each CIF.
Normal = (plane_atom1-origin) cross (plane_atom2-origin).
The matching search intentionally retains its ORIGINAL direction-midpoint center;
this differs from the crystal's whole-molecule geometric center. It is preserved
here for reproducibility, not silently changed to a different method.

Output: crystal_supercell.xyz; one TXT per reference; reference_selection.csv.
The CSV records the selected supercell mol_id and reference center for comparison.
No JSON companion is required by the restored crystalline_search scripts.
Relative paths are resolved from the working directory; outputs are overwritten.
Run: pip install numpy networkx pymatgen
     python crystal_data_generated_2_references.py
"""
from pathlib import Path
from collections import deque
import csv
import numpy as np
import networkx as nx
from pymatgen.core import Structure
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import JmolNN

# ================= USER SETTINGS: EDIT BEFORE RUNNING =================

CIF_PATH = Path("PATH/TO/reference.cif")
OUTPUT_DIR = Path("crystal_reference")
SUPERCELL = (3, 3, 3)
UNDIRECTED_VEC_ANGLE = False
UNDIRECTED_NOR_ANGLE = False
# Same logic as: if "C1" in labels -> A; elif "C29" in labels -> B.
# Use an explicit B marker instead of sending every unknown molecule to B.
LABEL_RULES = [
    dict(type="A", check_label="C1", from_label="C5", to_label="N2",
         plane_labels=("C5", "C2", "N3")),
    dict(type="B", check_label="C29", from_label="C29", to_label="N10",
         plane_labels=("C29", "C26", "N11")),
]
REFERENCE_FILES = {"A": "crystal_A.txt", "B": "crystal_B.txt"}
EXPECTED_REFERENCES = 2
# =====================================================================

def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Zero direction or collinear plane labels.")
    return v / norm


def angle(u, v, undirected=False):
    theta = float(np.degrees(np.arccos(np.clip(np.dot(u,v), -1, 1))))
    return min(theta, 180-theta) if undirected else theta


def nearest_image_frac(ref_frac, target_frac, lattice):
    best = None
    best_dist = None

    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                cand = target_frac + np.array([i, j, k], dtype=float)
                dcart = lattice.get_cartesian_coords(cand - ref_frac)
                d = np.linalg.norm(dcart)

                if best is None or d < best_dist:
                    best = cand
                    best_dist = d

    return best


def unwrap_structure_by_molecule(structure, graph, mol_id):
    n = len(structure)
    frac0 = np.array([site.frac_coords for site in structure], dtype=float)

    unwrapped_frac = np.full((n, 3), np.nan, dtype=float)

    mol_to_indices = {}
    for idx, mid in enumerate(mol_id):
        mol_to_indices.setdefault(mid, []).append(idx)

    for mid, indices in mol_to_indices.items():
        indices_set = set(indices)

        root = indices[0]
        unwrapped_frac[root] = frac0[root]

        q = deque([root])
        visited = {root}

        while q:
            i = q.popleft()
            fi = unwrapped_frac[i]

            for j in graph.neighbors(i):
                if j not in indices_set:
                    continue

                if np.isnan(unwrapped_frac[j]).any():
                    fj = nearest_image_frac(fi, frac0[j], structure.lattice)
                    unwrapped_frac[j] = fj

                if j not in visited:
                    visited.add(j)
                    q.append(j)

    unwrapped_cart = structure.lattice.get_cartesian_coords(unwrapped_frac)
    return unwrapped_frac, unwrapped_cart

def point(indices, xyz, structure, label):
    hits = [i for i in indices if structure[i].label == label]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one atom labeled {label}, found {len(hits)}.")
    return xyz[hits[0]]


def main():
    if not CIF_PATH.is_file():
        raise FileNotFoundError(f"Edit CIF_PATH: {CIF_PATH}")
    if len(SUPERCELL)!=3 or any(not isinstance(x,int) or x<=0 for x in SUPERCELL):
        raise ValueError("SUPERCELL must contain three positive integers.")
    if len(LABEL_RULES)!=EXPECTED_REFERENCES or {r['type'] for r in LABEL_RULES}!=set(REFERENCE_FILES):
        raise ValueError("Define one label rule and output file for each reference type.")
    structure=Structure.from_file(str(CIF_PATH))
    if not structure.is_ordered:
        raise ValueError("Resolve CIF disorder/partial occupancy first.")
    factory=getattr(StructureGraph,'from_local_env_strategy',None)
    if factory is None:
        factory=StructureGraph.with_local_env_strategy
    graph=factory(structure,JmolNN()).graph.to_undirected()
    components=list(nx.connected_components(graph))
    mol_id=[None]*len(structure)
    for mid,component in enumerate(components,1):
        for i in component:
            mol_id[i]=mid
    _,xyz=unwrap_structure_by_molecule(structure,graph,mol_id)
    if not np.isfinite(xyz).all():
        raise ValueError("Unwrapping left non-finite coordinates.")
    molecules=[]
    print("Unit-cell molecule atom counts:",{i:len(c) for i,c in enumerate(components,1)})
    for cell in np.ndindex(*SUPERCELL):
        shift=np.array(cell) @ structure.lattice.matrix
        for mid,component in enumerate(components,1):
            indices=sorted(component)
            local_xyz=np.round(xyz+shift,8)  # Match the original XYZ write/read precision.
            coords=local_xyz[indices]
            labels={structure[i].label for i in indices}
            rules=[r for r in LABEL_RULES if r['check_label'] in labels]
            if len(rules)!=1:
                raise ValueError(f"Unit mol_id={mid}: expected one rule, found {len(rules)}; labels={sorted(labels)}")
            r=rules[0]
            start=point(indices,local_xyz,structure,r['from_label'])
            end=point(indices,local_xyz,structure,r['to_label'])
            p0,p1,p2=[point(indices,local_xyz,structure,x) for x in r['plane_labels']]
            molecules.append(dict(super_mol_id=len(molecules)+1,unit_mol_id=mid,
                type=r['type'],indices=indices,coords=coords,center=coords.mean(axis=0),
                vector=unit(end-start),normal=unit(np.cross(p1-p0,p2-p0))))
    # Same atom order and precision as the original saved XYZ read back into df.
    all_pts=np.vstack([np.round(xyz+np.array(cell) @ structure.lattice.matrix,8)
                       for cell in np.ndindex(*SUPERCELL)])
    global_center=all_pts.mean(axis=0)
    refs={}
    for kind in REFERENCE_FILES:
        candidates=[m for m in molecules if m['type']==kind]
        if not candidates:
            raise ValueError(f"No molecules of type {kind}.")
        refs[kind]=min(candidates,key=lambda m:float(np.linalg.norm(m['center']-global_center)))
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    # Original XYZ order: unit-cell block first; original site order within block.
    with (OUTPUT_DIR/'crystal_supercell.xyz').open('w') as f:
        f.write(str(len(all_pts))+'\nProperties=species:S:1:pos:R:3:mol_id:I:1:label:S:1\n')
        for block,cell in enumerate(np.ndindex(*SUPERCELL)):
            shift=np.array(cell) @ structure.lattice.matrix
            for i,site in enumerate(structure):
                x,y,z=xyz[i]+shift
                sid=block*len(components)+mol_id[i]
                f.write(f"{site.specie} {x:.8f} {y:.8f} {z:.8f} {sid} {site.label}\n")
    with (OUTPUT_DIR/'reference_selection.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['type','supercell_mol_id','unit_mol_id','center_x_A','center_y_A','center_z_A','distance_to_global_center_A'])
        for kind,ref in refs.items():
            w.writerow([kind,ref['super_mol_id'],ref['unit_mol_id'],*ref['center'],np.linalg.norm(ref['center']-global_center)])
    for kind,ref in refs.items():
        rows=[]
        for m in molecules:
            if m['super_mol_id']==ref['super_mol_id']:
                continue
            rows.append([*(m['center']-ref['center']),
                angle(ref['normal'],m['normal'],UNDIRECTED_NOR_ANGLE),
                angle(ref['vector'],m['vector'],UNDIRECTED_VEC_ANGLE)])
        assert len(rows)==len(molecules)-1
        path=OUTPUT_DIR/REFERENCE_FILES[kind]
        np.savetxt(path,rows,fmt='%8.2f')
        print(f"Reference {kind} (center) mol_id: {ref['super_mol_id']}")
        print(f"Wrote {len(rows)} rows to {path}")


if __name__=='__main__':
    main()
