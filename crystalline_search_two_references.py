"""
Crystalline search: 2 reference example, original notebook geometry.

EDIT USER SETTINGS: GRO_PATH, COORD_DIR, REFERENCE_PATHS, OUTPUT_DIR and thresholds.
Read FOUR files from coordinate_in_gro: file1.dat, file2.dat, file4.dat, file5.dat.
Coordinate and reference TXT lengths MUST be Angstrom; both are converted to nm.
GRO box lengths are nm. No JSON metadata file or file3.dat is needed.

ORIGINAL DEFINITIONS PRESERVED:
Direction = coords2 - coords1; center = (coords1 + coords2)/2.
Plane vectors = coords4 - coords2, coords5 - coords2 (origin is coords2).
For the ibuprofen mapping file1=C5, file2=C8, file4=C6, file5=C10,
these plane vectors are C8->C6 and C8->C10, exactly as the old notebook computes.
No intramolecular PBC corrections or coordinate recentering are added.
Pair displacement uses min(abs(delta), box-abs(delta)) for each Cartesian axis,
exactly as the original rectangular-box search. Use the actual GRO for this frame.

ABS_REFERENCE_DISPLACEMENT=True compares the absolute value of each
reference displacement component with the corresponding absolute simulation
component. Set False to use signed reference components.
The OUTER abs measuring the difference from a target is always retained.
Default directed angle range is 0-180 degrees; reference conventions must match.

One pass only; no second search block reusing previously accumulated edges.
Outputs retain the original ZERO-BASED molecule-list indices, NOT GRO resid.
For two references, accept a pair if A OR B matches, once only.
Counts of angle tests count reference rows visited, as in the original loops.
The original midpoint/whole-crystal-center difference is deliberately preserved.
Cartesian matching depends on coordinate-axis alignment; output clusters describe
this local criterion, not an independently established degree of crystallinity.

Run: pip install numpy networkx
     python crystalline_search_2_references.py
Outputs: groups.txt, cluster_members.csv, matched_pairs.csv, summary.json.
Relative paths are resolved from the working directory; outputs are overwritten.
"""
from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np
import networkx as nx

# ================= USER SETTINGS: EDIT BEFORE RUNNING =================
GRO_PATH = Path("PATH/TO/snapshot.gro")
COORD_DIR = Path("gro_coordinates")
REFERENCE_PATHS = {
    "A": Path("crystal_reference/crystal_A.txt"),
    "B": Path("crystal_reference/crystal_B.txt"),
}
OUTPUT_DIR = Path("search_2_references")
THRESHOLD_NM = 0.2
THRESHOLD_ANGLE_DEG = 5.0
REF_DIST_NM = 1.0
ABS_REFERENCE_DISPLACEMENT = True
UNDIRECTED_VEC_ANGLE = False
UNDIRECTED_NOR_ANGLE = False
# =====================================================================

def read_box_from_gro(path):
    lines=path.read_text().splitlines()
    values=list(map(float,lines[-1].split()))
    if len(values)!=3:
        raise ValueError("Original search supports rectangular GRO boxes with three box lengths only.")
    if min(values)<=0:
        raise ValueError("Invalid GRO box lengths.")
    return np.array(values)


def getCosineSimilarity(x,y):
    denominator=np.linalg.norm(x)*np.linalg.norm(y)
    if denominator==0:
        raise ValueError("Zero molecular direction vector.")
    return np.dot(x,y)/denominator


def main():
    box=read_box_from_gro(GRO_PATH)  # GRO box lengths are in nm.
    points=[np.loadtxt(COORD_DIR/f'file{k}.dat',ndmin=2)/10.0 for k in (1,2,4,5)]
    if any(p.ndim!=2 or p.shape[1]!=3 or p.shape!=points[0].shape or not np.isfinite(p).all() for p in points):
        raise ValueError("Four coordinate files must contain the same number of rows, with 3 finite columns in Angstrom.")
    p1,p2,p4,p5=points
    vectors=p2-p1
    vector_centers=p1+(p2-p1)/2
    # Exact original definitions: plane origin is coords2, NOT coords1.
    side_vector1=p4-p2
    side_vector2=p5-p2
    patterns={}
    for name,path in REFERENCE_PATHS.items():
        data=np.loadtxt(path,ndmin=2)
        if data.shape[1]!=5 or not len(data) or not np.isfinite(data).all():
            raise ValueError(f"Expected five finite reference columns: {path}")
        data=data.copy()
        data[:,:3]/=10.0  # Reference lengths in Angstrom -> nm.
        patterns[name]=data
    N=len(p1)
    edges=[]
    pair_rows=[]
    counts=dict(within_ref_dist=0,within_vec_angle=0,within_norm_angle=0,within_dxyz=0)
    for I in range(N-1):
        for J in range(I+1,N):
            displacement=np.abs(vector_centers[I]-vector_centers[J])
            displacement=np.minimum(displacement,box-displacement)
            distance=float(np.linalg.norm(displacement))
            if distance>REF_DIST_NM:
                continue
            counts['within_ref_dist']+=1
            vector_angle=float(np.degrees(np.arccos(np.clip(getCosineSimilarity(vectors[I],vectors[J]),-1,1))))
            n1=np.cross(side_vector1[I],side_vector2[I])
            n2=np.cross(side_vector1[J],side_vector2[J])
            denominator=np.linalg.norm(n1)*np.linalg.norm(n2)
            normal_angle=180.0 if denominator==0 else float(np.degrees(np.arccos(np.clip(np.dot(n1,n2)/denominator,-1,1))))
            if UNDIRECTED_VEC_ANGLE:
                vector_angle=min(vector_angle,180-vector_angle)
            if UNDIRECTED_NOR_ANGLE:
                normal_angle=min(normal_angle,180-normal_angle)
            matched=False
            for name,data in patterns.items():
                for dx,dy,dz,targetNormAngle,targetAngle in data:
                    target_displacement=np.array([dx,dy,dz])
                    if ABS_REFERENCE_DISPLACEMENT:
                        target_displacement=np.abs(target_displacement)
                    if abs(vector_angle-targetAngle)<=THRESHOLD_ANGLE_DEG:
                        counts['within_vec_angle']+=1
                        if abs(normal_angle-targetNormAngle)<=THRESHOLD_ANGLE_DEG:
                            counts['within_norm_angle']+=1
                            if np.all(np.abs(displacement-target_displacement)<=THRESHOLD_NM):
                                counts['within_dxyz']+=1
                                edges.append((I,J))
                                pair_rows.append([I,J,distance,normal_angle,vector_angle,name])
                                matched=True
                                break
                if matched:
                    break
    G=nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(edges)
    groups=[sorted(c) for c in nx.connected_components(G) if len(c)>1]
    # Graph order follows original molecule numbering, not descending cluster size.
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    text=[]
    for number,group in enumerate(groups,1):
        line=f"Group {number}: {group}"
        print(line);text.append(line)
    sizes=Counter(map(len,groups))
    text.append('\nGroup Size Statistics:')
    for size,number in sorted(sizes.items()):
        text.append(f"Group size {size}: {number} group(s)")
    text.append(f"Total molecules in clusters: {sum(map(len,groups))}")
    print('\n'.join(text[len(groups):]))
    (OUTPUT_DIR/'groups.txt').write_text('\n'.join(text)+'\n')
    with (OUTPUT_DIR/'cluster_members.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cluster_id','cluster_size','molecule_index'])
        for cid,group in enumerate(groups,1):
            w.writerows((cid,len(group),i) for i in group)
    with (OUTPUT_DIR/'matched_pairs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['molecule_i','molecule_j','distance_nm','normal_angle_deg','vector_angle_deg','reference']);w.writerows(pair_rows)
    summary=dict(n_molecules=N,n_clusters=len(groups),molecules_in_clusters=sum(map(len,groups)),
        largest_cluster=max(map(len,groups),default=0),**counts)
    settings=dict(gro_path=str(GRO_PATH.resolve()),coordinate_dir=str(COORD_DIR.resolve()),
        reference_paths={k:str(v.resolve()) for k,v in REFERENCE_PATHS.items()},
        threshold_nm=THRESHOLD_NM,threshold_angle_deg=THRESHOLD_ANGLE_DEG,ref_dist_nm=REF_DIST_NM,
        abs_reference_displacement=ABS_REFERENCE_DISPLACEMENT,
        undirected_vector=UNDIRECTED_VEC_ANGLE,undirected_normal=UNDIRECTED_NOR_ANGLE,
        plane_origin='coords2',intramolecular_pbc=False)
    (OUTPUT_DIR/'summary.json').write_text(json.dumps(dict(results=summary,settings=settings),indent=2))
    return groups


if __name__=='__main__':
    main()
