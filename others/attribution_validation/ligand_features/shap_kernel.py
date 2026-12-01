"""Per-reference interventional TreeSHAP and signed molecular bit allocation."""

import ctypes
import fcntl
import hashlib
import subprocess
import sysconfig
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
import pandas as pd
import shap
import xgboost as xgb

SHAP_HEADER = Path(shap.__file__).parent / "cext/tree_shap.h"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_kernel(build):
    source = Path(__file__).with_name("unshared_references.cpp")
    compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    key = hashlib.sha256(
        (
            digest(source)
            + digest(SHAP_HEADER)
            + compiler
            + sysconfig.get_path("include")
        ).encode()
    ).hexdigest()
    build.mkdir(exist_ok=True, parents=True)
    lib = build / (key + ".so")
    with (build / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.exists():
            tmp = lib.with_suffix(".tmp.so")
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-fopenmp",
                    "-I" + sysconfig.get_path("include"),
                    "-I" + str(SHAP_HEADER.parent),
                    str(source),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(lib)
    return lib


class Kernel:
    def __init__(self, booster, background, names, threads, build):
        self.threads = threads
        self.names = names
        self.explainer = shap.TreeExplainer(
            booster,
            data=pd.DataFrame(background[None], columns=names),
            feature_perturbation="interventional",
            model_output="raw",
        )
        ensemble = self.explainer.model
        self.arrays = [
            np.ascontiguousarray(array, dtype=dtype)
            for array, dtype in (
                (ensemble.children_left, np.int32),
                (ensemble.children_right, np.int32),
                (ensemble.children_default, np.int32),
                (ensemble.features, np.int32),
                (ensemble.thresholds, np.float64),
                (ensemble.values[:, :, 0], np.float64),
            )
        ]
        self.trees, self.width = self.arrays[0].shape
        if ensemble.num_outputs != 1 or self.trees != booster.num_boosted_rounds():
            raise ValueError(
                "Expected exactly one scalar output tree per saved boosting round"
            )
        self.depth = int(ensemble.max_depth)
        self.library = ctypes.CDLL(str(build_kernel(build)))
        self.fn = self.library.reference_shap
        self.fn.restype = None
        self.fn.argtypes = (
            [ctypes.c_int] * 6
            + [ndpointer(np.int32, flags="C_CONTIGUOUS")] * 4
            + [ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5
        )

    def calculate(self, sample, references):
        # TreeExplainer's XGBoost loader shifts split thresholds for the SHAP <= comparison.
        # Mirror the source precision used in native XGBoost inference, then widen for the C++ ABI.
        x, r = [
            np.ascontiguousarray(np.asarray(a, np.float32), np.float64)
            for a in (sample, references)
        ]
        out = np.zeros((len(r), len(x) + 1), dtype=np.float64)
        self.fn(
            self.trees,
            self.width,
            self.depth,
            len(x),
            len(r),
            self.threads,
            *self.arrays,
            x,
            r,
            out,
        )
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite reference TreeSHAP output")
        return out

    def native_check(self, sample, phi):
        native = self.explainer.shap_values(
            pd.DataFrame(sample[None], columns=self.names)
        )
        np.testing.assert_allclose(phi, native[0], rtol=1e-12, atol=1e-12)
        return float(np.max(np.abs(native[0] - phi)))


def signed_bits(target, references, mol_indices, weights, case_z, ref_z, phi):
    # Use the exact, signed, changed-input denominator; every zero is explicitly accounted for.
    n, k = phi.shape
    scores = np.zeros(len(target))
    diag = {
        name: np.zeros(n)
        for name in (
            "forward_max_error",
            "allocation_error",
            "unallocated_signed",
            "unallocated_abs",
            "allocation_abs_sum",
        )
    }
    diag["zero_denominator_count"] = np.zeros(n, dtype=np.int32)
    diag["nonzero_shap_zero_denominator_count"] = np.zeros(n, dtype=np.int32)
    failed_j, failed_i, failed_phi = [], [], []
    for j, i in enumerate(mol_indices):
        change = np.flatnonzero(target != references[i])
        delta = target[change].astype(np.float64) - references[i, change]
        terms = weights[change] * delta[:, None]
        denom = terms.sum(axis=0, dtype=np.float64)
        forward = case_z.astype(np.float64) - ref_z[i].astype(np.float64)
        np.testing.assert_allclose(
            denom,
            forward,
            rtol=2e-5,
            atol=2e-6,
            err_msg=f"reference {j}, molecular forward difference",
        )
        diag["forward_max_error"][j] = np.max(np.abs(denom - forward))
        zero = denom == 0
        unmapped = np.flatnonzero(zero & (phi[j] != 0))
        failed_j.extend([j] * len(unmapped))
        failed_i.extend(unmapped)
        failed_phi.extend(phi[j, unmapped])
        diag["zero_denominator_count"][j] = np.count_nonzero(zero)
        diag["nonzero_shap_zero_denominator_count"][j] = len(unmapped)
        diag["unallocated_signed"][j] = phi[j, zero].sum()
        diag["unallocated_abs"][j] = np.abs(phi[j, zero]).sum()
        ratios = np.divide(phi[j], denom, out=np.zeros(k), where=~zero)
        allocated = terms @ ratios
        scores[change] += allocated
        diag["allocation_abs_sum"][j] = np.abs(allocated).sum()
        err = abs(allocated.sum() + diag["unallocated_signed"][j] - phi[j].sum())
        if not np.isfinite(allocated).all() or err > 1e-8 * (
            1 + diag["allocation_abs_sum"][j]
        ):
            raise ValueError(f"reference {j}: failed bit conservation ({err})")
        diag["allocation_error"][j] = err
    diag["unallocated_reference_index"] = np.asarray(failed_j, dtype=np.int32)
    diag["unallocated_feature_index"] = np.asarray(failed_i, dtype=np.int32)
    diag["unallocated_shap"] = np.asarray(failed_phi, dtype=np.float64)
    scores /= n
    np.testing.assert_allclose(
        scores.sum() + diag["unallocated_signed"].mean(),
        phi.sum(1).mean(),
        atol=1e-8 * (1 + diag["allocation_abs_sum"].mean()),
        rtol=0,
    )
    return scores, diag


def prediction(booster, a, names, margin):
    data = xgb.DMatrix(np.asarray(a, np.float32), feature_names=names, nthread=1)
    return booster.predict(data, output_margin=margin).astype(np.float64)
