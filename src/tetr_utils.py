"""Read the PNAS 2020 B/D matrix and annotate TetR positions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

AA = "ACDEFGHIKLMNPQRSTVWY"  # fixed amino-acid order used for every (L, 20) matrix


def load_pnas_tetr_mutations(path, sheet_name: str = "All_Mutations_Summary"):
    """Read the PNAS TetR Dataset S1 mutation matrix.

    The spreadsheet uses one row per DMS position and one column per amino acid.
    Mutation cells marked ``D`` are allosterically dead; ``B`` mutations break
    TetR repression; ``-`` means the mutation was absent from the library; blank
    cells were not assigned either phenotype. The separate ``Phenotype`` column
    is a site-level summary and is not used as the mutation-level label.

    Returns ``(positions, variants)``. ``positions`` has one row per residue;
    ``variants`` has one row per observed D or B substitution.
    """
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None)
    if raw.shape[1] < 24 or str(raw.iat[0, 0]).strip() != "Position":
        raise ValueError(f"Unexpected layout in {path}; expected the PNAS Dataset S1 matrix.")

    amino_acids = [str(x).strip() for x in raw.iloc[1, 1:21]]
    if amino_acids != list(AA):
        raise ValueError(
            "Unexpected amino-acid column order: " + "".join(amino_acids)
        )

    position_rows = []
    variant_rows = []
    for _, row in raw.iloc[2:].iterrows():
        if pd.isna(row.iloc[0]):
            continue
        position = int(row.iloc[0])
        wild_type = None
        statuses = []
        for offset, mutant_aa in enumerate(amino_acids, start=1):
            value = row.iloc[offset]
            status = str(value).strip() if not pd.isna(value) else ""
            if status == "WT":
                wild_type = mutant_aa
            elif status in ("D", "B"):
                statuses.append((mutant_aa, status))
        if wild_type is None:
            raise ValueError(f"No WT amino acid recorded at DMS position {position}.")

        phenotype = row.iloc[21]
        phenotype = str(phenotype).strip() if not pd.isna(phenotype) else "Unclassified"
        dead_count = sum(status == "D" for _, status in statuses)
        broken_count = sum(status == "B" for _, status in statuses)
        conservation = row.iloc[22] if not pd.isna(row.iloc[22]) else np.nan
        centrality = row.iloc[23] if not pd.isna(row.iloc[23]) else np.nan
        position_rows.append({
            "position": position,
            "wt_aa": wild_type,
            "phenotype": phenotype,
            "n_dead_mutations": dead_count,
            "n_broken_mutations": broken_count,
            "conservation": conservation,
            "centrality": centrality,
        })
        for mutant_aa, status in statuses:
            variant_rows.append({
                "position": position,
                "wt_aa": wild_type,
                "mut_aa": mutant_aa,
                "label": status,
                "conservation": conservation,
                "centrality": centrality,
            })

    positions = pd.DataFrame(position_rows).sort_values("position").reset_index(drop=True)
    variants = pd.DataFrame(variant_rows).sort_values(["position", "mut_aa"]).reset_index(drop=True)
    return positions, variants

# Project helix -> region assignment (alpha1-3 DBD, alpha4 hinge, alpha5-7 LBD,
# alpha8-9 dimer interface).  Helix 10 is not discussed for TetR, so it is kept apart.
HELIX_REGION = {
    1: "DBD", 2: "DBD", 3: "DBD",
    4: "hinge_a4",
    5: "LBD", 6: "LBD", 7: "LBD",
    8: "dimer_interface", 9: "dimer_interface",
    10: "C_term_helix",
}


def parse_chain(pdb_path, chain: str = "A") -> pd.DataFrame:
    """One row per standard residue of a chain: resnum, aa, backbone_complete."""
    from Bio.Data.IUPACData import protein_letters_3to1
    from Bio.PDB import PDBParser

    model = PDBParser(QUIET=True).get_structure("s", str(pdb_path))[0]
    rows = []
    for res in model[chain]:
        if res.id[0] != " ":  # skip waters / ligands
            continue
        aa = protein_letters_3to1.get(res.get_resname().capitalize(), "X")
        complete = all(a in res for a in ("N", "CA", "C", "O"))
        rows.append((res.id[1], aa, complete))
    return pd.DataFrame(rows, columns=["resnum", "aa", "backbone_complete"])


def find_offset(dms_wt: dict, pdb_df: pd.DataFrame, search=range(-20, 21)):
    """Offset such that pdb_resnum = dms_position + offset.  Returns (offset, match_fraction)."""
    pdb_map = dict(zip(pdb_df["resnum"], pdb_df["aa"]))
    best = (0, -1.0)
    for off in search:
        hits = [pdb_map.get(p + off) == aa for p, aa in dms_wt.items() if (p + off) in pdb_map]
        if len(hits) < 0.5 * len(dms_wt):
            continue
        frac = float(np.mean(hits))
        if frac > best[1]:
            best = (off, frac)
    return best


def helix_ranges_from_pdb(pdb_path, chain: str = "A"):
    """(start, end) residue numbers of every HELIX record on `chain` (PDB v3 fixed columns)."""
    out = []
    for line in Path(pdb_path).read_text().splitlines():
        if line.startswith("HELIX") and line[19] == chain and line[31] == chain:
            out.append((int(line[21:25]), int(line[33:37])))
    return sorted(out)


def merge_helices(ranges, max_gap: int = 0):
    """Merge helix records separated by <= max_gap residues.  Default 0 = only touching/overlapping
    records (a kinked helix is often split in two adjacent records).  Keep it small: real helices in
    this fold are separated by only 1-3 turn residues and must not be merged."""
    merged = []
    for a, b in sorted(ranges):
        if merged and a - merged[-1][1] <= max_gap + 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def assign_regions(resnums, helices, helix_region: dict = HELIX_REGION) -> dict:
    """Region per residue.  Helix residues take their helix's region; loop residues
    take the region of the nearest helix in sequence (ties -> the preceding one)."""
    out = {}
    for rn in resnums:
        best, best_d = None, 10 ** 9
        for i, (a, b) in enumerate(helices, 1):
            d = 0 if a <= rn <= b else min(abs(rn - a), abs(rn - b))
            if d < best_d:
                best, best_d = i, d
        out[rn] = helix_region.get(best, "other") if best is not None else "other"
    return out


def ligand_contacts(pdb_path, cutoff: float = 5.0) -> set:
    """Residue numbers (any chain) with an atom within `cutoff` A of any ligand/ion atom.

    The paper drops ligand-contacting residues from the hotspot set because
    mutations there look 'dead' through loss of ligand affinity, not allostery."""
    from Bio.PDB import NeighborSearch, PDBParser

    model = PDBParser(QUIET=True).get_structure("s", str(pdb_path))[0]
    prot = [a for a in model.get_atoms() if a.get_parent().id[0] == " "]
    lig = [a for a in model.get_atoms() if a.get_parent().id[0] not in (" ", "W")]
    if not lig:
        return set()
    ns = NeighborSearch(prot)
    hits = set()
    for atom in lig:
        for res in ns.search(atom.coord, cutoff, level="R"):
            hits.add(res.id[1])
    return hits


