"""Load frozen D95 screening projections or full-width reconstruction models."""
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix


PROJECTIONS = {
    "PCA": "pca_full_dataset_{width}.joblib",
    "Truncated SVD": "truncated_svd_full_dataset_{width}.joblib",
    "Gaussian RP": "rp{width}_components.npy",
}
D95 = {"PCA": 786, "Truncated SVD": 732, "Gaussian RP": 961}
FULL_RP_DECODER = "rp1024_decoder_pinv.npy"


class Encoder:
    """With retained_indices, load the D95 projection in classifier order.

    Using decode=True selects the matching decoder. Omitting retained_indices
    selects the full 1,024-dimensional model used in the ZINC22 experiment.
    """

    def __init__(self, method, repository, decode=False, device="cpu", retained_indices=None):
        self.method = method
        root = Path(repository)
        models = root / "model/molecular_representations"
        self.retained_indices = retained_indices
        self.decode = decode
        if decode and retained_indices is not None and method == "LSAE":
            raise ValueError("The LSAE decoder requires its full 1,024 latent dimensions")
        if method in PROJECTIONS:
            template = PROJECTIONS[method]
            width = 1024
            path = models / template.format(width=width)
            if retained_indices is not None:
                if len(retained_indices) != D95[method]:
                    raise ValueError(f"Expected {D95[method]} retained dimensions for {method}")
                compact = models / template.format(width=D95[method])
                if decode and not compact.is_file():
                    raise FileNotFoundError(f"Reduced-width reconstruction requires {compact}")
                if compact.is_file() or not path.is_file():
                    width = D95[method]
                    path = compact
                    # Compact rows are already in the classifier's fitted feature order.
                    self.retained_indices = None
        if method == "LSAE":
            import torch
            self.device = device
            self.torch = torch
            module = torch.nn.Module()
            module.encoder = torch.nn.Linear(4096, 1024)
            module.decoder = torch.nn.Linear(1024, 4096)
            checkpoint = root / "feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_model.pt"
            module.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            self.model = module.to(device).eval()
        elif method in ("PCA", "Truncated SVD"):
            self.model = joblib.load(path)
            if self.model.components_.shape != (width, 4096):
                raise ValueError(f"Expected a {width} × 4096 projection in {path}")
        elif method == "Gaussian RP":
            self.components = np.load(path, mmap_mode="r")
            if self.components.shape != (width, 4096):
                raise ValueError(f"Expected a {width} × 4096 projection in {path}")
            if decode:
                decoder_path = models / (FULL_RP_DECODER if width == 1024 else "rp961_reconstruction_decoder.npy")
                self.decoder = np.load(decoder_path, mmap_mode="r")
                if self.decoder.shape != (width, 4096):
                    raise ValueError(f"Expected a {width} × 4096 decoder in {decoder_path}")
        else:
            raise ValueError(f"Unknown representation {method}")

    def encode(self, bits):
        if self.method == "LSAE":
            with self.torch.inference_mode():
                x = self.torch.from_numpy(bits.astype(np.float32)).to(self.device)
                z = self.model.encoder(x).cpu().numpy()
        elif self.method == "Gaussian RP":
            z = csr_matrix(bits, dtype=np.float32) @ self.components.T
        else:
            z = self.model.transform(bits.astype(np.float32))
        return z if self.retained_indices is None else z[:, self.retained_indices]

    def reconstruct(self, bits):
        if self.retained_indices is not None or (self.method == "Gaussian RP" and not self.decode):
            raise ValueError("Use decode=True with a matching projection and reconstruction decoder")
        z = self.encode(bits)
        if self.method == "LSAE":
            with self.torch.inference_mode():
                return self.model.decoder(self.torch.from_numpy(z).to(self.device)).cpu().numpy()
        if self.method == "Gaussian RP":
            return z.astype(np.float64) @ self.decoder
        return self.model.inverse_transform(z)

