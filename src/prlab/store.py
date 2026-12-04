"""The shared results store: Redis when several machines search together, SQLite otherwise.

Photon's agents share findings through one store; DeepHyper's public 1,920-worker
script used a single Redis server. Here the store is an Optuna study, kept either in
a SQLite file (one machine) or in Redis through Optuna's journal storage (one or
more machines). Every worker reads all results from it before each pick.

Storage values in a config:
    sqlite:///runs/{name}.db          one machine (the fallback)
    redis://127.0.0.1:6379/0          Redis on this machine
    redis://100.101.102.103:6379/0    Redis on another machine over Tailscale (password required)
    auto                              PRLAB_REDIS_URL if set and reachable, else SQLite

The Redis password comes from the URL or from PRLAB_REDIS_PASSWORD. It is never
written to results, reports or logs (see `redact`).
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote, urlparse, urlunparse

from .safety import check_store

DEFAULT_SQLITE = "sqlite:///runs/{name}.db"


def with_password(url: str) -> str:
    """Add PRLAB_REDIS_PASSWORD to a redis URL that has none."""
    p = urlparse(url)
    pw = os.environ.get("PRLAB_REDIS_PASSWORD")
    if p.scheme not in ("redis", "rediss") or p.password or not pw:
        return url
    netloc = f":{quote(pw, safe='')}@{p.hostname}" + (f":{p.port}" if p.port else "")
    return urlunparse(p._replace(netloc=netloc))


def redact(url: str) -> str:
    p = urlparse(url)
    if not p.password:
        return url
    netloc = f"{p.username or ''}:***@{p.hostname}" + (f":{p.port}" if p.port else "")
    return urlunparse(p._replace(netloc=netloc))


def redis_reachable(url: str, timeout: float = 2.0) -> bool:
    try:
        import redis
        r = redis.Redis.from_url(url, socket_connect_timeout=timeout, socket_timeout=timeout)
        return bool(r.ping())
    except Exception:
        return False


def resolve(url: str, name: str) -> tuple[str, str]:
    """Turn a config's storage value into a concrete URL. Returns (url, note)."""
    url = url.replace("{name}", name)
    if url == "auto":
        env = os.environ.get("PRLAB_REDIS_URL")
        if env:
            env = with_password(env)
            check_store(env)
            if redis_reachable(env):
                return env, f"using the shared Redis store at {redact(env)}"
            return (DEFAULT_SQLITE.format(name=name),
                    f"Redis at {redact(env)} is not reachable, so this run uses a local SQLite file. "
                    "Other machines cannot join it.")
        return DEFAULT_SQLITE.format(name=name), "no PRLAB_REDIS_URL set, so this run uses a local SQLite file"
    url = with_password(url)
    check_store(url)
    return url, ""


def make_storage(url: str):
    import optuna
    url = with_password(url)
    check_store(url)
    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
        return optuna.storages.RDBStorage(
            url, engine_kwargs={"connect_args": {"timeout": 60}},
            heartbeat_interval=30, grace_period=90,
            failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1))
    if url.startswith("postgresql"):
        return optuna.storages.RDBStorage(
            url, heartbeat_interval=30, grace_period=90,
            failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1))
    if url.startswith(("redis://", "rediss://")):
        from optuna.storages.journal import JournalRedisBackend
        return optuna.storages.JournalStorage(JournalRedisBackend(url))
    raise ValueError(f"unknown storage {redact(url)!r}")
