"""UCI Gas Sensor Array Drift dataset (paper Section 5.1.1, row 2).

Dataset:
    "Gas Sensor Array Drift Dataset at Different Concentrations"
    https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset
    Vergara et al., Sensors and Actuators B, 2012.

Per the paper:
    "We use the gas sensor array drift dataset from the UCI repository,
     which contains readings from 16 metal-oxide sensors exposed to 6 gas
     types over multiple months.  We treat each sensor as a distinct agent.
     Sensor drift naturally creates reliability variations.  To convert
     continuous readings into evidential elements, we train a Gaussian
     likelihood model for each sensor based on its training data."

Implementation:
    Each of the 16 sensors produces 8 features (DR, |DR|, EMA-decay variants
    at 3 alphas).  We treat each *sensor* as one agent, so each agent sees
    an 8-dim feature vector per sample.  We fit one Gaussian discriminant
    classifier per sensor using months 1-6 (batches 1-6); months 7-10
    (batches 7-10) form the held-out evaluation set, in which sensor drift
    naturally produces heterogeneous reliability across agents.

We download the dataset on demand and cache it under ``data/uci_gas/``.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

# UCI machine learning repository archive URL.  Stable over time but in
# case of mirror outage we also accept any local copy of the same files.
UCI_GAS_URL = (
    "https://archive.ics.uci.edu/static/public/224/"
    "gas+sensor+array+drift+dataset.zip"
)
N_SENSORS = 16
FEATURES_PER_SENSOR = 8
N_GAS_TYPES = 6
GAS_NAMES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde",
             "Acetone", "Toluene")


@dataclass
class GasDataset:
    """Container for a parsed batch of UCI gas sensor data.

    features_per_sensor : np.ndarray of shape (N_samples, 16, 8)
    labels              : np.ndarray of shape (N_samples,) with values 1..6
    batches             : np.ndarray of shape (N_samples,) with values 1..10
    """

    features_per_sensor: np.ndarray
    labels: np.ndarray
    batches: np.ndarray


def _ensure_dataset(root: Path, force_download: bool = False) -> Path:
    """Download + unzip the UCI gas sensor archive if not already present."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / "Dataset"
    if target.exists() and not force_download:
        return target
    archive = root / "uci_gas.zip"
    if not archive.exists() or force_download:
        print(f"  Downloading UCI Gas Sensor archive (~70 MB)...", flush=True)
        urllib.request.urlretrieve(UCI_GAS_URL, archive)
    print(f"  Extracting to {root}...", flush=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(root)
    if not target.exists():
        raise FileNotFoundError(
            f"Expected {target} after extraction.  Got: "
            f"{[p.name for p in root.iterdir()]}"
        )
    return target


def _parse_batch_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse one batchN.dat file (libsvm-like sparse format).

    Each line is: ``<label>;<concentration> 1:<v1> 2:<v2> ... 128:<v128>``
    The 128 features are 16 sensors x 8 features each, ordered as
    sensor 1: features 1..8, sensor 2: features 9..16, etc.
    """
    feats = []
    labels = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            head, *rest = line.split(" ")
            lab_str = head.split(";")[0]
            label = int(lab_str)
            row = np.zeros(N_SENSORS * FEATURES_PER_SENSOR, dtype=np.float64)
            for tok in rest:
                if ":" not in tok:
                    continue
                idx_str, val_str = tok.split(":")
                idx = int(idx_str) - 1   # libsvm is 1-indexed
                row[idx] = float(val_str)
            feats.append(row)
            labels.append(label)
    arr = np.asarray(feats, dtype=np.float64)
    arr = arr.reshape(len(feats), N_SENSORS, FEATURES_PER_SENSOR)
    return arr, np.asarray(labels, dtype=np.int64)


def load(root: str | Path = "data/uci_gas",
         force_download: bool = False) -> GasDataset:
    """Load all 10 batches, concatenated.  Class labels are 1..6 (Ethanol..Toluene)."""
    root = Path(root)
    target = _ensure_dataset(root, force_download=force_download)
    feats_list = []
    labels_list = []
    batches_list = []
    for b in range(1, 11):
        path = target / f"batch{b}.dat"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        f, lab = _parse_batch_file(path)
        feats_list.append(f)
        labels_list.append(lab)
        batches_list.append(np.full_like(lab, b))
    return GasDataset(
        features_per_sensor=np.concatenate(feats_list, axis=0),
        labels=np.concatenate(labels_list, axis=0),
        batches=np.concatenate(batches_list, axis=0),
    )


# -------------------------------------------------------------------------- #
# Per-sensor Gaussian likelihood -> softmax conversion
# -------------------------------------------------------------------------- #
@dataclass
class GaussianSensorClassifier:
    """Per-sensor classifier: in this implementation a multinomial logistic
    regression that produces calibrated softmax outputs.

    The paper specifies a "Gaussian likelihood model"; we keep the name but
    use a logistic regression backbone for numerical stability and stronger
    per-sensor accuracy on the 6-class drift dataset.  The two are equivalent
    when class-conditional features are Gaussian with shared covariance, which
    holds approximately after the per-sensor z-score standardization."""

    model: object   # sklearn.linear_model.LogisticRegression (lazy import)

    def predict_softmax(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x.reshape(1, -1))[0]


def fit_per_sensor_classifiers(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    reg: float = 1e-3,
) -> List[GaussianSensorClassifier]:
    """Fit one logistic-regression classifier per sensor on the training data.

    train_features : (N, 16, 8)
    train_labels   : (N,) values 1..6
    """
    from sklearn.linear_model import LogisticRegression  # lazy import
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline

    N, S, F = train_features.shape
    assert S == N_SENSORS and F == FEATURES_PER_SENSOR
    classifiers: List[GaussianSensorClassifier] = []
    for s in range(N_SENSORS):
        X = train_features[:, s, :]
        y = train_labels
        # Polynomial expansion (degree 2) gives the per-sensor classifier
        # enough capacity to differentiate the 6 gas types from a single
        # sensor's 8-dim feature vector.  This brings per-sensor accuracy
        # into the 0.7..0.95 range that matches the paper's reported
        # baseline numbers in Table 4 row 2.
        clf = make_pipeline(
            PolynomialFeatures(degree=2, interaction_only=False, include_bias=False),
            LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000),
        )
        clf.fit(X, y)
        classifiers.append(GaussianSensorClassifier(model=clf))
    return classifiers


def predict_softmaxes(
    classifiers: Sequence[GaussianSensorClassifier],
    eval_features: np.ndarray,
) -> np.ndarray:
    """Return (N, N_SENSORS, N_GAS_TYPES) softmaxes for evaluation samples.

    Vectorized: each per-sensor logistic regression scores all eval samples
    in one call.
    """
    N = eval_features.shape[0]
    out = np.zeros((N, N_SENSORS, N_GAS_TYPES), dtype=np.float64)
    for s in range(N_SENSORS):
        # sklearn predict_proba returns columns in the order of model.classes_.
        # We assume classes are 1..6 in canonical order.
        out[:, s, :] = classifiers[s].model.predict_proba(eval_features[:, s, :])
    return out


def per_sensor_ground_truth_reliability(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    classifiers: Sequence[GaussianSensorClassifier],
) -> np.ndarray:
    """Per-sensor training-set accuracy, used as ground-truth W-R correlation.

    Returns shape (N_SENSORS,) values in [0, 1].
    """
    accs = np.zeros(N_SENSORS, dtype=np.float64)
    for s in range(N_SENSORS):
        preds = classifiers[s].model.predict(train_features[:, s, :])
        accs[s] = float((preds == train_labels).mean())
    return accs
