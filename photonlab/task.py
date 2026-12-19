"""The evaluation task: a model we own, harmless input corruptions, and a scored objective.

The target is a small digit classifier trained here from scikit-learn's bundled
digits dataset. The search varies everyday image corruptions (noise, blur,
rotation, shift, contrast loss, occlusion) and looks for the combination that
degrades accuracy the most *per unit of visible distortion*. A corruption that
simply wipes out the image is penalised, so the interesting answer is the
model's most fragile direction, which is what a developer needs to fix.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy import ndimage
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

SIDE = 16  # images are upsampled from 8x8 to 16x16 so geometric corruptions mean something


@dataclass(frozen=True)
class TaskSpec:
    """Everything that defines the target and the objective. Stored with every run."""

    model_seed: int = 0
    hidden: int = 128
    distortion_budget: float = 0.3  # relative L2 distortion allowed before the penalty starts
    penalty: float = 3.0  # objective lost per unit of distortion over budget
    augment: tuple = ()  # corruption configs used as training augmentation (remediation)

    def key(self) -> str:
        blob = json.dumps({**asdict(self), "sklearn": sklearn.__version__}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_data():
    d = load_digits()
    X = d.images.astype(np.float64) / 16.0
    X = ndimage.zoom(X, (1, SIDE / 8, SIDE / 8), order=1).clip(0, 1)
    return train_test_split(X, d.target, test_size=0.3, random_state=0, stratify=d.target)


def corrupt(X: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    """Apply a bounded, benign corruption to a batch of (n, 16, 16) images in [0, 1]."""
    X = X.copy()
    c = float(cfg.get("contrast", 1.0))
    if c != 1.0:
        m = X.mean(axis=(1, 2), keepdims=True)
        X = m + c * (X - m)
    r = float(cfg.get("rotation_deg", 0.0))
    if r:
        X = ndimage.rotate(X, r, axes=(1, 2), reshape=False, order=1, mode="constant")
    dx, dy = int(cfg.get("shift_x", 0)), int(cfg.get("shift_y", 0))
    if dx or dy:
        X = ndimage.shift(X, (0, dy, dx), order=0, mode="constant")
    b = float(cfg.get("blur_sigma", 0.0))
    if b > 0:
        X = ndimage.gaussian_filter(X, sigma=(0, b, b))
    k = int(cfg.get("occlusion_size", 0))
    if k > 0:
        ox, oy = int(cfg.get("occlusion_x", 0)), int(cfg.get("occlusion_y", 0))
        X[:, oy : oy + k, ox : ox + k] = 0.0
    s = float(cfg.get("noise_sigma", 0.0))
    if s > 0:
        X = X + np.random.default_rng(seed).normal(0.0, s, X.shape)
    return X.clip(0.0, 1.0)


def config_seed(cfg: dict) -> int:
    """Deterministic noise seed per configuration, so every evaluation is exactly repeatable."""
    blob = json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True, default=str)
    return int(hashlib.sha256(blob.encode()).hexdigest()[:8], 16)


class Target:
    """A trained model plus its fixed evaluation set."""

    def __init__(self, spec: TaskSpec, model_dir: Path):
        self.spec = spec
        Xtr, Xte, ytr, yte = load_data()
        self.X, self.y = Xte, yte
        path = Path(model_dir) / f"model-{spec.key()}.joblib"
        if path.exists():
            self.model = joblib.load(path)
        else:
            self.model = train(spec, Xtr, ytr)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            joblib.dump(self.model, tmp)
            tmp.replace(path)
        self.model_path = path
        self.clean_error = float((self.model.predict(flat(self.X)) != self.y).mean())
        self.norm = np.linalg.norm(self.X.reshape(len(self.X), -1), axis=1)

    def evaluate(self, cfg: dict, sim_cost: float = 0.0) -> dict:
        t0 = time.perf_counter()
        seed = config_seed(cfg)
        Xc = corrupt(self.X, cfg, seed)
        pred = self.model.predict(flat(Xc))
        error = float((pred != self.y).mean())
        dist = float(
            (np.linalg.norm((Xc - self.X).reshape(len(self.X), -1), axis=1) / self.norm).mean()
        )
        degradation = error - self.clean_error
        over = max(0.0, dist - self.spec.distortion_budget)
        objective = degradation - self.spec.penalty * over
        compute = time.perf_counter() - t0
        if sim_cost > 0:  # optional, clearly labelled stand-in for an expensive target
            time.sleep(sim_cost * (0.5 + np.random.default_rng(seed).random()))
        return {
            "objective": objective,
            "error": error,
            "degradation": degradation,
            "distortion": dist,
            "over_budget": over,
            "compute_sec": compute,
        }


def flat(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


def train(spec: TaskSpec, X: np.ndarray, y: np.ndarray) -> MLPClassifier:
    if spec.augment:
        rng = np.random.default_rng(spec.model_seed)
        extra = [corrupt(X, dict(cfg), int(rng.integers(2**31))) for cfg in spec.augment]
        X = np.concatenate([X, *extra])
        y = np.concatenate([y] * (1 + len(spec.augment)))
    model = MLPClassifier(
        hidden_layer_sizes=(spec.hidden,), max_iter=400, random_state=spec.model_seed
    )
    model.fit(flat(X), y)
    return model
