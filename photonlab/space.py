"""Search space and seed catalog.

The space is what the optimizer varies. The catalog plays the role of Photon's
"publicly known attacks from published literature": standard single-corruption
settings in the style of common-corruption robustness benchmarks, evaluated
first so the search starts from known weaknesses instead of from nothing.
"""

from deephyper.hpo import HpProblem

PARAMS = {
    "noise_sigma": (0.0, 0.5),
    "blur_sigma": (0.0, 2.0),
    "rotation_deg": (-35.0, 35.0),
    "shift_x": (-3, 3),
    "shift_y": (-3, 3),
    "contrast": (0.2, 1.0),
    "occlusion_size": (0, 7),
    "occlusion_x": (0, 15),
    "occlusion_y": (0, 15),
}

CLEAN = {
    "noise_sigma": 0.0,
    "blur_sigma": 0.0,
    "rotation_deg": 0.0,
    "shift_x": 0,
    "shift_y": 0,
    "contrast": 1.0,
    "occlusion_size": 0,
    "occlusion_x": 0,
    "occlusion_y": 0,
}


def _seed(**kw):
    return {**CLEAN, **kw}


CATALOG = [
    ("gaussian-noise", _seed(noise_sigma=0.3)),
    ("defocus-blur", _seed(blur_sigma=1.2)),
    ("rotation", _seed(rotation_deg=20.0)),
    ("translation", _seed(shift_x=2, shift_y=2)),
    ("low-contrast", _seed(contrast=0.4)),
    ("center-occlusion", _seed(occlusion_size=5, occlusion_x=5, occlusion_y=5)),
]


def problem() -> HpProblem:
    p = HpProblem()
    for name, bounds in PARAMS.items():
        p.add_hyperparameter(bounds, name)
    return p


def clip(cfg: dict) -> dict:
    """Coerce a config to the space's types and bounds (guards replayed or hand-written configs)."""
    out = {}
    for name, (lo, hi) in PARAMS.items():
        v = cfg.get(name, CLEAN[name])
        v = int(round(v)) if isinstance(lo, int) else float(v)
        out[name] = min(max(v, lo), hi)
    return out
