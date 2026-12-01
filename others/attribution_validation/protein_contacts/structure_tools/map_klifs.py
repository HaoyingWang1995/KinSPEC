"""Rebuild KLIFS position mappings from the selected crystal chains and accession-matched templates.

Run python others/attribution_validation/protein_contacts/structure_tools/map_klifs.py.
The KLIFS structures and interactions_match_residues records are the frozen API responses
used for the selected chains. Unresolved positions retain their reason for exclusion.
"""

from collections import defaultdict
from functools import lru_cache
import csv
import json
import re

import gemmi
import numpy as np
from common import ROOT, read

kl = ROOT / "inputs/klifs"
structures = json.loads((kl / "structures.json").read_text())


@lru_cache(maxsize=80)
def coordinates(pdb):
    path = ROOT / "inputs/mmcif" / (pdb + ".cif.gz")
    if not path.exists():
        path = kl / (pdb + ".pdb.gz")
    return gemmi.read_structure(str(path))


def atoms(res):
    selected = [a for a in res if not a.element.is_hydrogen and a.occ > 0]
    occup = defaultdict(list)
    for a in selected:
        if a.altloc not in ("\x00", " ", "?", "."):
            occup[a.altloc].append(a.occ)
    alt = min(occup, key=lambda c: (-np.mean(occup[c]), c)) if occup else ""
    return [a for a in selected if a.altloc in ("\x00", " ", ".", "?", alt)]


def aa(r):
    return gemmi.find_tabulated_residue(r.name).one_letter_code.upper()


def aaid(r):
    return str(r.seqid).strip()


def chain_res(pdb, ch):
    return [
        r
        for c in coordinates(pdb)[0]
        if c.name == ch
        for r in c
        if gemmi.find_tabulated_residue(r.name).is_amino_acid() and atoms(r)
    ]


def validpos(number, residues):
    st = str(number).strip()
    if re.fullmatch(r"-?\d+", st):
        candidates = [r for r in residues if r.seqid.num == int(st)]
    else:
        candidates = [r for r in residues if aaid(r) == st]
    return candidates


def mapped_for_entry(entry, seq, rs):
    sid = entry["structure_ID"]
    f = kl / ("res_" + str(sid) + ".json")
    mapping = json.loads(f.read_text())
    source = f"KLIFS {sid}"
    rows = []
    bypos = {a["index"]: a for a in mapping}
    for i, identity in enumerate(seq, 1):
        auth = str(bypos.get(i, {}).get("Xray_position", "_")).strip()
        pdb_aa = entry["pocket"][i - 1].upper()
        hit = (
            validpos(auth, rs)
            if auth not in ("_", "-", "", "None", "0")
            or auth == "0"
            and pdb_aa not in "_-"
            else []
        )
        status = (
            "model_gap"
            if identity in "-_"
            else "unresolved"
            if not hit
            else "ambiguous_number"
            if len(hit) != 1
            else "residue_mismatch"
            if aa(hit[0]) != identity or pdb_aa != identity
            else "mapped"
        )
        rows.append(
            dict(
                position=i,
                model_aa=identity,
                klifs_structure_aa=pdb_aa,
                auth_id=aaid(hit[0]) if len(hit) == 1 else auth,
                observed_aa=aa(hit[0]) if len(hit) == 1 else "",
                status=status,
                source=source,
            )
        )
    return rows


@lru_cache(None)
def pocket(pdb, ch, kid, seq):
    rs = chain_res(pdb, ch)
    entries = [
        e
        for e in structures
        if e["pdb"].upper() == pdb
        and e["chain"] == ch
        and e["kinase_ID"] == kid
        and e["species"] == "Human"
    ]
    if entries:
        tables = [
            mapped_for_entry(e, seq, rs)
            for e in sorted(entries, key=lambda e: e["structure_ID"])
        ]
        rows = []
        for variants in zip(*tables):
            ok = [v for v in variants if v["status"] == "mapped"]
            row = (ok or list(variants))[0].copy()
            if len({x["auth_id"] for x in ok}) > 1:
                row["status"] = "ambiguous_KLIFS_alternates"
            rows.append(row)
    else:
        # Transfer only by unambiguous local sequence context in the same curated human domain.
        refs = [
            e for e in structures if e["kinase_ID"] == kid and e["species"] == "Human"
        ]
        refs = sorted(
            refs,
            key=lambda e: (
                e.get("missing_residues", 85),
                e.get("resolution") or 99,
                e["structure_ID"],
            ),
        )
        rows = [
            dict(
                position=i,
                model_aa=a,
                klifs_structure_aa="",
                auth_id="",
                observed_aa="",
                status="no_unique_transfer",
                source="same-domain unique 9-residue sequence context",
            )
            for i, a in enumerate(seq, 1)
        ]
        target = "".join(aa(r) or "X" for r in rs)
        votes = [defaultdict(set) for _ in seq]
        for e in refs[:4]:
            tp = e["pdb"].upper()
            tr = chain_res(tp, e["chain"])
            ts = "".join(aa(r) or "X" for r in tr)
            lookup = {aaid(r): j for j, r in enumerate(tr)}
            for i, v in enumerate(mapped_for_entry(e, seq, tr)):
                if v["status"] != "mapped":
                    continue
                center = lookup[v["auth_id"]]
                first = max(0, center - 4)
                last = min(len(ts), first + 9)
                first = max(0, last - 9)
                pattern = ts[first:last]
                if (
                    len(pattern) != 9
                    or ts.count(pattern) != 1
                    or target.count(pattern) != 1
                ):
                    continue
                j = target.index(pattern) + center - first
                if aa(rs[j]) == seq[i]:
                    votes[i][aaid(rs[j])].add(f"{tp}/{e['chain']}/{e['structure_ID']}")
        for i, d in enumerate(votes):
            if len(d) == 1:
                num, templates = next(iter(d.items()))
                rows[i].update(
                    auth_id=num,
                    observed_aa=seq[i],
                    status="mapped",
                    source="unique 9-aa transfer " + ",".join(sorted(templates)),
                )
            elif len(d) > 1:
                rows[i]["status"] = "ambiguous_template_transfer"
    from collections import Counter

    counts = Counter(x["auth_id"] for x in rows if x["status"] == "mapped")
    for x in rows:
        if x["status"] == "mapped" and counts[x["auth_id"]] != 1:
            x["status"] = "ambiguous_reverse_mapping"
    return rows


def main():
    result = []
    for row in read(ROOT / "inputs/structures.csv"):
        sites = pocket(
            row["pdb_id"],
            row["protein_chain"],
            int(row["klifs_id"]),
            row["model_pocket"],
        )
        result.extend(dict(case_id=row["case_id"], **s) for s in sites)
    output = ROOT / "reproduced/klifs_mapping.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
