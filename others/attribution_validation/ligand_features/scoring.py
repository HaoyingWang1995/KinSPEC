"""Score complete feature alternatives against ranked candidate atom sets."""

import csv
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

CUTOFFS = (1, 3, 5)
NEW = {f"K{i:02}" for i in range(1, 7)}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False
    ) as out:
        writer = csv.DictWriter(out, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    Path(out.name).replace(path)


def atoms(value):
    return tuple(map(int, value.split(",")))


def truth(value):
    return str(value).lower() in {"1", "true", "yes"}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def groups(pair_id):
    return ("new6" if pair_id in NEW else "original7", "combined13")


def pair_panel(results, meta, pair, model, all_features, candidates):
    pair_id = pair["pair_id"]
    folder = results / "rankings" / model / pair_id
    data = rows(folder / "environments.csv")
    assert [int(r["rank"]) for r in data] == list(range(1, len(data) + 1))
    ranking = [atoms(r["atoms"]) for r in data]
    assert set(ranking) == candidates and len(ranking) == len(candidates)
    assert all(t == tuple(sorted(set(t))) for t in ranking)
    signed = [float(r["net"]) for r in data]
    assert all(map(math.isfinite, signed))
    assert list(range(len(data))) == sorted(
        range(len(data)), key=lambda i: (-abs(signed[i]), ranking[i])
    )
    features = [f for f in all_features if f["status"] in {"primary", "sensitivity"}]
    primary = [i for i, f in enumerate(features) if f["status"] == "primary"]
    primary_mask = sum(1 << i for i in primary)
    mapping = [
        tuple(frozenset(t) for t in json.loads(f["atom_sets"])) for f in features
    ]
    masks = {
        t: sum(
            1 << i
            for i, alternatives in enumerate(mapping)
            if any(a.issubset(t) for a in alternatives)
        )
        for t in ranking
    }
    for i, f in enumerate(features):
        eligible = sum(bool(mask & (1 << i)) for mask in masks.values())
        assert int(f["n_covering_environments"]) == eligible
        assert truth(f["coverable"]) == bool(eligible)
    selected, details, feature_rows = {}, [], []
    for k in CUTOFFS:
        top = ranking[:k]
        matched = [masks[t] for t in top]
        union = 0
        for m in matched:
            union |= m
        key = dict(model=model, pair_id=pair_id, cohort=groups(pair_id)[0], k=k)
        hits = [
            f["feature_id"]
            for i, f in enumerate(features)
            if i in primary and union & (1 << i)
        ]
        one = dict(
            **key,
            ligand=pair["ligand"],
            uniprot_id=pair["uniprot_id"],
            probability=meta["probability"],
            raw_margin=meta["raw_margin"],
            matching_environments=sum(bool(m & primary_mask) for m in matched),
            recovered=len(hits),
            mapped=len(primary),
            coverable=sum(truth(features[i]["coverable"]) for i in primary),
            positive_pairs=int(bool(hits)),
            n_pairs=1,
            selected_atom_counts=dump([len(t) for t in top]),
            matched_feature_ids=dump(hits),
        )
        sensitivity = dict(
            matching_environments=sum(bool(m) for m in matched),
            recovered=union.bit_count(),
            mapped=len(features),
            coverable=sum(truth(f["coverable"]) for f in features),
            positive_pairs=int(bool(union)),
        )
        details.append(dict(**one, K03_plus_F_sensitivity=dump(sensitivity)))
        for i, f in enumerate(features):
            h = [j for j, m in enumerate(matched, 1) if m & (1 << i)]
            feature_rows.append(
                dict(
                    **key,
                    feature_id=f["feature_id"],
                    feature_name=f["feature_name"],
                    status=f["status"],
                    coverable=truth(f["coverable"]),
                    hit=int(bool(h)),
                    hit_ranks=dump(h),
                )
            )
        selected[k] = (one, sensitivity, top, masks, primary_mask)
    env_rows = [
        dict(
            model=model,
            pair_id=pair_id,
            cohort=groups(pair_id)[0],
            rank=i + 1,
            atoms=data[i]["atoms"],
            n_atoms=len(t),
            signed_net=data[i]["net"],
            abs_net=abs(signed[i]),
            primary_feature_ids=dump(
                [features[j]["feature_id"] for j in primary if masks[t] & (1 << j)]
            ),
            K03_F_sensitivity_hit=int(bool(masks[t] & ~primary_mask)),
        )
        for i, t in enumerate(ranking)
    ]
    return selected, details, feature_rows, env_rows


def pooled(parts):
    base = Counter({0: 1})
    for part in parts:
        combined = Counter()
        for x, a in base.items():
            for y, b in part.items():
                combined[x + y] += a * b
        base = combined
    return base
