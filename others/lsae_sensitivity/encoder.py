"""Train an encoder, rank its ChEMBL coordinates and evaluate ZINC22 reconstruction.

    python others/lsae_sensitivity/encoder.py train --variant sparse_off
    python others/lsae_sensitivity/encoder.py reconstruct --variant sparse_off

Training reads dataset/chembl_morgan_matrix.csv (4,096 headerless binary columns)
or the equivalent cached tensor, supplied with --chembl. Reconstruction reads
dataset/zinc22/packed.npy (4,096 bits, NumPy big-endian bit order). To obtain the
same ZINC cohort, see molecular_representations/fingerprint_reconstruction.
Weights default to model/lsae_sensitivity/<variant>/ for the nine variants and
feature_embedding/mol/ for the published baseline. A new fit writes weights and
D95 results under reproduced/encoder/<variant>. Use --weights and --indices
to evaluate a newly fitted encoder.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from model import SAEConfig, SparseLinearAE, set_seed, spec_schedule

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8388608):
            h.update(chunk)
    return h.hexdigest()


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def complete(directory, key, files, **counts):
    """Caller first reloads and validates outputs, then atomically commits their exact bytes."""
    put(
        directory / "done.json",
        dict(key=key, counts=counts, files={f: sha(directory / f) for f in files}),
    )


def valid(directory, key):
    path = directory / "done.json"
    if not path.is_file():
        return False
    try:
        rec = json.loads(path.read_text())
        return (
            rec["key"] == key
            and bool(rec["files"])
            and all(sha(directory / f) == v for f, v in rec["files"].items())
        )
    except (ValueError, OSError, KeyError):
        return False


def save_pt(path, obj):
    tmp = path.with_name(path.name + ".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def bit_batch(packed, rows, device):
    return torch.from_numpy(np.unpackbits(packed[rows], axis=1)).to(
        device, dtype=torch.float32
    )


def model_from_disk(cfg, d):
    m = SparseLinearAE(cfg)
    m.encoder.load_state_dict(load_pt(d / "encoder.pt"))
    m.decoder.load_state_dict(load_pt(d / "decoder.pt"))
    if not all(torch.isfinite(v).all() for v in m.parameters()):
        raise ValueError("Non-finite LSAE weights")
    return m.to(cfg.device).eval()


def train(d, key, cfg, packed):
    if valid(d, key):
        return
    set_seed(42)
    gen = torch.Generator().manual_seed(42)
    # Exactly the notebook's base_seed, RandomSampler and per-epoch quick-batch draw.
    loader = DataLoader(
        range(len(packed)),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=lambda ids: ids,
    )
    m = SparseLinearAE(cfg).to(cfg.device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg.learning_rate)
    history = []
    cp = d / "epoch.pt"
    if cp.exists():
        ck = load_pt(cp)
        if ck["key"] == key:
            m.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            gen.set_state(ck["loader_rng"])
            torch.set_rng_state(ck["torch_rng"])
            if cfg.device.type == "cuda":
                torch.cuda.set_rng_state(ck["cuda_rng"])
            history = ck["history"]
        del ck
    put(
        d / "training.json",
        dict(
            **{**asdict(cfg), "device": str(cfg.device)},
            seed=42,
            n_chembl=len(packed),
            optimizer="Adam",
            bit1_alpha=3,
            config_id=d.parent.name,
        ),
    )
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        m.train()
        start = time.monotonic()
        running = 0.0
        m.specialization_weight = spec_schedule(epoch, cfg)
        for step, ids in enumerate(loader, 1):
            x = bit_batch(packed, ids, cfg.device)
            opt.zero_grad()
            recon, z = m(x)
            loss, *_ = m.total_loss(x, recon, z)
            loss.backward()
            opt.step()
            running += loss.item() * len(x)
            if step == 1 or step % 500 == 0:
                print(
                    f"{d.parent.name} epoch {epoch}/{cfg.epochs} batch {step}/{len(loader)} loss {loss.item():.7f}",
                    flush=True,
                )
        m.eval()
        with torch.no_grad():
            sample = bit_batch(packed, next(iter(loader)), cfg.device)
            rec, _ = m(sample)
            sample_rmse = float((rec - sample).square().mean().sqrt())
        history.append(
            dict(
                epoch=epoch,
                loss=running / len(packed),
                specialization_weight=m.specialization_weight,
                sample_rmse=sample_rmse,
                seconds=time.monotonic() - start,
            )
        )
        if not np.isfinite([history[-1]["loss"], sample_rmse]).all():
            raise FloatingPointError("Non-finite training loss")
        save_pt(
            cp,
            dict(
                key=key,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                loader_rng=gen.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=(
                    torch.cuda.get_rng_state() if cfg.device.type == "cuda" else None
                ),
            ),
        )
        pd.DataFrame(history).to_csv(d / "epochs.csv", index=False)
    save_pt(d / "encoder.pt", m.encoder.state_dict())
    save_pt(d / "decoder.pt", m.decoder.state_dict())
    # Regenerate the log even after a stop between checkpoint and log writes.
    pd.DataFrame(history).to_csv(d / "epochs.csv", index=False)
    model_from_disk(cfg, d)
    assert len(pd.read_csv(d / "epochs.csv")) == cfg.epochs
    complete(
        d,
        key,
        ["encoder.pt", "decoder.pt", "epochs.csv", "training.json"],
        epochs=cfg.epochs,
        n_chembl=len(packed),
    )


@torch.inference_mode()
def coverage(d, key, model, packed):
    if valid(d, key):
        return
    device = model.cfg.device
    # FP32 reduction, sequential batches of 512 and torch.sort match compute_topk_coverage.
    total_z = torch.zeros(model.cfg.latent_dim, device=device)
    total_x = torch.zeros(model.cfg.input_dim, device=device)
    for i in range(0, len(packed), 512):
        x = bit_batch(packed, slice(i, i + 512), device)
        total_z += model.encoder(x).abs().sum(0)
        total_x += (x == 1).float().sum(0)
    raw = (total_z / len(packed)) * torch.matmul(
        total_x / len(packed), model.decoder.weight.abs()
    )
    share = raw / (raw.sum() + 1e-12)
    vals, idx = torch.sort(share, descending=True)
    cum = vals.cumsum(0)
    first = int((cum >= 0.95).nonzero()[0].item()) + 1
    to_np = lambda t: t.cpu().numpy()
    rank = pd.DataFrame(
        dict(
            latent_index=to_np(idx),
            raw_contribution=to_np(raw[idx]),
            share=to_np(vals),
            cumulative_share=to_np(cum),
        )
    )
    rank.to_csv(d / "contributions.csv", index=False, float_format="%.12g")
    np.save(d / "retained_indices.npy", to_np(idx[:first]))
    norms = to_np(model.decoder.weight.norm(dim=0)).astype("float64")
    info = dict(
        n_chembl=len(packed),
        global_D95=first,
        top1_share=float(vals[0]),
        top500_share=float(cum[499]),
        top600_share=float(cum[599]),
        decoder_norm_mean=norms.mean(),
        decoder_norm_std_population=norms.std(),
        decoder_norm_cv=norms.std() / norms.mean(),
    )
    put(d / "latent.json", info)
    saved = pd.read_csv(d / "contributions.csv")
    assert len(saved) == 1024 and set(saved.latent_index) == set(range(1024))
    assert (
        len(np.load(d / "retained_indices.npy"))
        == int(np.searchsorted(to_np(cum), np.float32(0.95))) + 1
    )
    np.testing.assert_array_equal(
        np.load(d / "retained_indices.npy"), saved.latent_index[:first]
    )
    assert np.isclose(saved.share.sum(), 1) and (saved.raw_contribution >= 0).all()
    complete(
        d,
        key,
        ["contributions.csv", "retained_indices.npy", "latent.json"],
        n_chembl=len(packed),
        dims=1024,
        global_D95=first,
    )


@torch.inference_mode()
def reconstruction(d, key, model, idx, packed, cohort):
    if valid(d, key):
        return
    modes = ["full_1024", "retained_D95"]
    counts = {k: np.zeros(6, dtype=np.float64) for k in modes}
    freq = np.zeros(1025, dtype=np.int64)
    keep = torch.zeros(1024, device=model.cfg.device, dtype=torch.bool)
    keep[idx.tolist()] = True
    for i in range(0, len(packed), 512):
        x = bit_batch(packed, slice(i, i + 512), model.cfg.device)
        z = model.encoder(x)
        cs = (
            z.abs()
            .sort(dim=1, descending=True)
            .values.cumsum(dim=1, dtype=torch.float64)
        )
        width = (cs < (0.95 * cs[:, -1:])).sum(1) + (cs[:, -1] > 0)
        freq += np.bincount(width.cpu().numpy(), minlength=1025)
        true = x == 1
        for mode, latent in zip(modes, (z, z.masked_fill(~keep, 0))):
            rec = model.decoder(latent)
            err = (rec - x).square()
            pred = rec > 0.5
            counts[mode] += [
                float(err.sum(dtype=torch.float64)),
                float((err * true).sum(dtype=torch.float64)),
                x.numel(),
                int(true.sum()),
                int((true & pred).sum()),
                int(pred.sum()),
            ]
    rows = []
    for mode, (sq, b1, n, ones, tp, pos) in counts.items():
        rows.append(
            dict(
                cohort=cohort,
                representation=mode,
                n_molecules=len(packed),
                sse=sq,
                bit1_sse=b1,
                n_bits=int(n),
                n_ones=int(ones),
                tp=int(tp),
                fp=int(pos - tp),
                fn=int(ones - tp),
                rmse=np.sqrt(sq / n),
                bit1_rmse=np.sqrt(b1 / ones) if ones else np.nan,
                precision=tp / pos if pos else 0.0,
                recall=tp / ones if ones else 0.0,
            )
        )
    assert freq.sum() == len(packed)
    middle = (np.array([len(packed) - 1, len(packed)]) // 2) + 1
    put(
        d / "activation.json",
        dict(
            cohort=cohort,
            n_molecules=len(packed),
            molecule_abs_activation_dims95_mean=float(
                np.arange(1025) @ freq / len(packed)
            ),
            molecule_abs_activation_dims95_median=float(
                np.searchsorted(freq.cumsum(), middle).mean()
            ),
            zero_total_rule="zero dimensions",
        ),
    )
    pd.DataFrame(rows).to_csv(d / "reconstruction.csv", index=False)
    verify = pd.read_csv(d / "reconstruction.csv")
    assert (
        verify.representation.tolist() == modes
        and verify.n_bits.eq(4096 * len(packed)).all()
        and np.isfinite(verify[["rmse", "precision", "recall"]]).all().all()
    )
    complete(
        d,
        key,
        ["reconstruction.csv", "activation.json"],
        n_molecules=len(packed),
        representations=2,
    )


def pack_fingerprints(filename, dest, limit=None):
    """Pack the source matrix in its original row order without loading it into RAM."""
    if filename.suffix == ".pt":
        tensor = torch.load(
            filename, map_location="cpu", mmap=True, weights_only=True
        ).numpy()
        count = len(tensor) if limit is None else min(limit, len(tensor))
        chunks = (tensor[i : min(i + 2048, count)] for i in range(0, count, 2048))
    else:
        reader = pd.read_csv(
            filename, header=None, dtype="uint8", chunksize=2048, nrows=limit
        )
        chunks = (frame.to_numpy(copy=False) for frame in reader)
    # Stream the packed bytes first, as the number of rows may be unknown for a CSV.
    raw = dest.with_suffix(".bin")
    with raw.open("wb") as stream:
        for chunk in chunks:
            if chunk.shape[1] != 4096 or not ((chunk == 0) | (chunk == 1)).all():
                raise ValueError("Expected 4,096 binary ChEMBL columns per row")
            np.packbits(chunk.astype("uint8"), axis=1).tofile(stream)
    if raw.stat().st_size == 0:
        raise ValueError("Empty ChEMBL matrix")
    count = raw.stat().st_size // 512
    bits = np.memmap(raw, dtype="uint8", mode="r", shape=(count, 512))
    np.save(dest, bits)
    del bits
    raw.unlink()
    return np.load(dest, mmap_mode="r")


def load_encoder(config, path):
    if path.is_dir():
        return model_from_disk(config, path)
    model = SparseLinearAE(config)
    state = load_pt(path)
    model.load_state_dict(state)
    return model.to(config.device).eval()


def main():
    variants = json.loads((ROOT / "config/variants.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "reconstruct"])
    p.add_argument("--variant", choices=list(variants), required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--chembl",
        type=Path,
        default=REPO / "dataset/chembl_morgan_matrix.csv",
    )
    p.add_argument("--zinc", type=Path, default=REPO / "dataset/zinc22/packed.npy")
    p.add_argument(
        "--weights",
        type=Path,
        help="A directory containing encoder.pt and decoder.pt or the published baseline .pt",
    )
    p.add_argument(
        "--indices",
        type=Path,
        help="Ordered retained_indices.npy (defaults to archived D95)",
    )
    p.add_argument("--out", type=Path, default=ROOT / "reproduced/encoder")
    p.add_argument(
        "--limit", type=int, help="Use the first N rows for a small-scale run"
    )
    p.add_argument("--epochs", type=int, default=200)
    a = p.parse_args()
    if (a.limit is not None and a.limit < 1) or a.epochs < 1:
        p.error("Row limit and epochs must be positive")
    cfg = SAEConfig(
        **variants[a.variant], device=torch.device(a.device), epochs=a.epochs
    )
    root = a.out / a.variant
    root.mkdir(parents=True, exist_ok=True)
    if a.stage == "train":
        packed = pack_fingerprints(a.chembl, root / "chembl_packed.npy", a.limit)
        fit = root / "train"
        fit.mkdir(exist_ok=True)
        key = signature([str(cfg), sha(root / "chembl_packed.npy"), 42])
        train(fit, key, cfg, packed)
        cov = root / "coverage"
        cov.mkdir(exist_ok=True)
        coverage(
            cov,
            signature([key, sha(fit / "encoder.pt"), sha(fit / "decoder.pt")]),
            model_from_disk(cfg, fit),
            packed,
        )
    else:
        weights = a.weights or (
            REPO / "feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_model.pt"
            if a.variant == "baseline"
            else REPO / "model/lsae_sensitivity" / a.variant
        )
        indices = (
            a.indices or ROOT / "data/coverage" / a.variant / "retained_indices.npy"
        )
        model = load_encoder(cfg, weights)
        packed = np.load(a.zinc, mmap_mode="r")[: a.limit]
        if (
            packed.ndim != 2
            or packed.shape[1] != 512
            or packed.dtype != np.uint8
            or not len(packed)
        ):
            raise ValueError("Expected a nonempty packed binary fingerprint array")
        dest = root / "reconstruction"
        dest.mkdir(exist_ok=True)
        files = (
            [weights / "encoder.pt", weights / "decoder.pt"]
            if weights.is_dir()
            else [weights]
        )
        key = signature(
            [
                sha(a.zinc),
                len(packed),
                *[sha(w) for w in files],
                sha(indices),
                str(cfg.device),
            ]
        )
        reconstruction(
            dest,
            key,
            model,
            np.load(indices),
            packed,
            "fixed ZINC22" if a.limit is None else "ZINC22 subset",
        )


if __name__ == "__main__":
    main()
