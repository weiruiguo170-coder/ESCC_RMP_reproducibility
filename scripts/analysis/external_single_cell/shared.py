from pathlib import Path
import os
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from _paths import INPUT_ROOT, OUTPUT_ROOT, data_path, resolve_data
PUBLISHED = ROOT / "external_rna/round2"
OUT = Path(os.environ.get("ESCC_R2_A_OUTPUT", OUTPUT_ROOT / "round2/external_rna"))
HIST = PUBLISHED / "baseline"
DATA = Path(os.environ.get("ESCC_R2_GSE199654_H5AD", INPUT_ROOT / "round2/GSE199654_malignant_ready.h5ad"))
SOURCE = ROOT / "scripts/analysis/revision"

def baseline(name):
    path = HIST / name
    if path.is_file():
        return path
    key = "patient_measurements.tsv" if name == "real_patient_measurements.tsv" else name.removesuffix(".gz")
    return resolve_data(key)

def calibration_input(name):
    return data_path(Path(name).name) if name.endswith(".txt") else DATA

def prepare_output():
    (OUT / "source_data").mkdir(parents=True, exist_ok=True)

COHORT = "GSE199654"
NEW_REAL_SEED = 2026120201
NEW_SIM_SEED = 2026120202
PROGRAMS = [f"C{i:02d}" for i in range(1, 8)]
THRESHOLDS = (2, 8)
ALPHA = .05


def read(path, **kwargs):
    return pd.read_csv(path, sep="\t", float_precision="round_trip", **kwargs)


def write(data, path):
    pd.DataFrame(data).to_csv(path, index=False, sep="\t", na_rep="NA", float_format="%.17g")


def cp_limits(k, n, alpha):
    k = np.asarray(k)
    return (np.where(k == 0, 0., beta.ppf(alpha / 2, k, n - k + 1)),
            np.where(k == n, 1., beta.ppf(1 - alpha / 2, k + 1, n - k)))


def pc(patient_p, u):
    patient_p = np.asarray(patient_p)
    assert patient_p.shape[-1] == 14
    count = np.isfinite(patient_p).sum(axis=-1)
    ordered = np.sort(np.nan_to_num(patient_p, nan=1.), axis=-1)
    return np.where(count >= max(7, u), np.minimum(1., (15 - u) * ordered[..., u - 1]), np.nan)


def holm(raw):
    raw = np.asarray(raw)
    assert raw.shape[-1] == 7
    valid = np.nan_to_num(raw, nan=1.)
    order = np.argsort(valid, axis=-1, kind="stable")
    ranked = np.take_along_axis(valid, order, axis=-1) * np.arange(7, 0, -1)
    adjusted = np.minimum(1., np.maximum.accumulate(ranked, axis=-1))
    return np.where(np.isfinite(raw), np.take_along_axis(adjusted, order.argsort(axis=-1), axis=-1), np.nan)


def decision(adjusted, u, draws):
    return ("NOT_EVALUABLE" if not np.isfinite(adjusted) or 7 * (15 - u) / (draws + 1) > ALPHA
            else "SUPPORTED" if adjusted <= ALPHA else "NOT_SUPPORTED")
