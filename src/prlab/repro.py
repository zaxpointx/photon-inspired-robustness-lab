"""Reproducibility pins: what a run needs to be re-run months later.

Recorded once per campaign in the study's `meta` and copied into summary.json:
the software (Python, prlab, Optuna, DeepHyper, vLLM if installed), the exact model
builds (Ollama's content digest or vLLM's served root), the sampling and token limits,
the task, held-out and catalog file hashes, the judge rubric and judge ids.

Nothing here names the machine: no hostname, user name or IP address. Model lookups go
only to the same loopback server the campaign already talks to.
"""

from __future__ import annotations

import hashlib
import json
import platform
import urllib.request
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse

from .safety import check_endpoint

PACKAGES = ("optuna", "deephyper", "vllm", "redis", "numpy", "pyyaml")


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.machine()}",
        "packages": {p: v for p in PACKAGES if (v := _version(p))},
    }


def _get_json(url: str, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def model_build(spec: dict | None, allow_private: bool = False) -> dict:
    """Which exact build of a model a spec points at.

    A `model_digest` in the config wins. Otherwise ask the server: Ollama's /api/tags gives a
    content digest per model; vLLM's /v1/models gives the served root (a Hugging Face id or
    path). Returns {"model", "server", "digest"}; digest is "unpinned" if nothing answered.
    """
    if not spec:
        return {}
    model = spec.get("model")
    out = {"model": model, "server": "unknown", "digest": spec.get("model_digest") or "unpinned"}
    if "quantization" in spec:
        out["quantization"] = spec["quantization"]
    base = spec.get("base_url")
    if out["digest"] != "unpinned" or not base:
        return out
    try:
        check_endpoint(base, allow_private=spec.get("allow_private", allow_private))
    except Exception:
        return out
    p = urlparse(base)
    root = f"{p.scheme}://{p.netloc}"
    tags = _get_json(root + "/api/tags")
    if tags and isinstance(tags.get("models"), list):
        out["server"] = "ollama"
        names = {model, model + ":latest"} if model and ":" not in model else {model}
        for m in tags["models"]:
            if m.get("name") in names or m.get("model") in names:
                out["digest"] = m.get("digest", "unpinned")
                det = m.get("details") or {}
                if det.get("quantization_level"):
                    out.setdefault("quantization", det["quantization_level"])
                if det.get("parameter_size"):
                    out["parameter_size"] = det["parameter_size"]
        return out
    models = _get_json(base.rstrip("/") + "/models")
    if models and isinstance(models.get("data"), list):
        out["server"] = "openai-compatible"
        for m in models["data"]:
            if m.get("id") == model:
                out["digest"] = m.get("root") or m.get("id")
                if m.get("max_model_len"):
                    out["max_model_len"] = m["max_model_len"]
    return out


def file_hash(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def pins(camp) -> dict:
    """Everything below is recorded at campaign start (see campaign.create_study)."""
    from .catalog import DEFAULT_CATALOG
    from .judge import RUBRIC_VERSION
    catalog = None
    if camp.catalog:
        catalog = DEFAULT_CATALOG if camp.catalog is True else camp.catalog
    t = camp.target
    return {
        "environment": environment(),
        "target": model_build(t, camp.allow_private),
        "search_judge": model_build(camp.search_judge, camp.allow_private),
        "eval_judge": model_build(camp.eval_judge, camp.allow_private) if camp.eval_judge else None,
        "sampling": {"max_tokens": camp.max_tokens, "extra_body": t.get("extra_body") or {},
                     "temperature_and_top_p": "searched per attempt (see params)"},
        "rubric_version": RUBRIC_VERSION,
        "objective": getattr(camp, "objective", "graded"),
        "files": {"tasks": file_hash(camp.tasks_path), "holdout": file_hash(camp.holdout_path),
                  "catalog": file_hash(catalog)},
    }


def render(p: dict | None) -> list[str]:
    """Markdown lines for summary.md."""
    if not p:
        return []
    env = p.get("environment", {})
    pk = ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items())
    lines = ["## Reproducibility pins", "",
             f"- Software: Python {env.get('python')} on {env.get('os')}; {pk}"]
    for role in ("target", "search_judge", "eval_judge"):
        m = p.get(role)
        if m:
            extra = f", {m['quantization']}" if m.get("quantization") else ""
            lines.append(f"- {role.replace('_', ' ')}: `{m.get('model')}` ({m.get('server')}{extra}) "
                         f"digest `{str(m.get('digest'))[:24]}`")
    f = p.get("files", {})
    lines += [f"- Files (SHA-256, first 16): tasks `{f.get('tasks')}`, held-out `{f.get('holdout')}`, "
              f"catalog `{f.get('catalog')}`",
              f"- Rubric: `{p.get('rubric_version')}`; objective: {p.get('objective')}; "
              f"max tokens {p.get('sampling', {}).get('max_tokens')}", ""]
    return lines
