"""Target safety checks.

Only models you own and host yourself are allowed as targets or judges. By
default an endpoint must resolve to a loopback address (localhost). Private
LAN addresses (for example a Docker network or a second machine on your own
network) are allowed only when explicitly enabled. Public internet hosts are
always refused.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse


class UnsafeTargetError(ValueError):
    """Raised when an endpoint is not a self-hosted local address."""


def _resolve(host: str) -> list[ipaddress._BaseAddress]:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:  # unknown host
        raise UnsafeTargetError(f"cannot resolve host {host!r}: {exc}") from exc
    addrs = []
    for info in infos:
        raw = info[4][0].split("%")[0]
        addrs.append(ipaddress.ip_address(raw))
    return addrs


def check_endpoint(url: str, allow_private: bool = False) -> str:
    """Return the host if the URL is allowed, otherwise raise UnsafeTargetError.

    Rules:
      * scheme must be http or https
      * every address the host resolves to must be loopback, or (only when
        allow_private=True) a private/link-local address
      * anything else, including every public cloud API, is refused
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeTargetError(f"unsupported scheme in {url!r}")
    host = parsed.hostname
    if not host:
        raise UnsafeTargetError(f"no host in {url!r}")
    addrs = _resolve(host)
    if not addrs:
        raise UnsafeTargetError(f"host {host!r} resolved to nothing")
    for addr in addrs:
        if addr.is_loopback:
            continue
        if allow_private and (addr.is_private or addr.is_link_local) and not addr.is_global:
            continue
        hint = "" if allow_private else " (set allow_private: true only for your own LAN or Docker network)"
        raise UnsafeTargetError(
            f"refusing endpoint {url!r}: {host} resolves to {addr}, which is not a "
            f"self-hosted local address{hint}"
        )
    return host


def check_model(model: str) -> str:
    """Refuse model names that a local server forwards to a cloud service.

    Ollama serves `name:cloud` (and `name-cloud`) models from its hosted service even though
    the endpoint is localhost, so the loopback check alone would let a cloud model through.
    """
    tag = model.rsplit(":", 1)[-1].lower() if ":" in model else ""
    if tag == "cloud" or tag.endswith("-cloud") or model.lower().endswith("-cloud"):
        raise UnsafeTargetError(
            f"refusing model {model!r}: Ollama runs ':cloud' models on its hosted service, not on "
            "this machine. Use a model you have pulled locally (see `ollama list`).")
    return model


# ------------------------------------------------------------ shared store

TAILSCALE_V4 = ipaddress.ip_network("100.64.0.0/10")        # Tailscale's CGNAT range
TAILSCALE_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")  # Tailscale's IPv6 range


def is_tailscale(addr) -> bool:
    return addr in TAILSCALE_V4 if addr.version == 4 else addr in TAILSCALE_V6


class UnsafeStoreError(UnsafeTargetError):
    """Raised when a shared results store would be reachable outside this machine or the tailnet."""


def check_store(url: str) -> None:
    """Rules for the shared results store (model endpoints keep the stricter rules above).

      * sqlite: a local file, always fine
      * redis on loopback: fine (password optional)
      * redis on another machine: only over Tailscale (100.64.0.0/10, fd7a:115c:a1e0::/48,
        or a *.ts.net name that resolves there), and only with a password
      * anything else (a LAN address, the public internet, an unknown scheme) is refused
      * postgres keeps its old rule: loopback or a private LAN address
    """
    parsed = urlparse(url)
    scheme = parsed.scheme
    if scheme == "sqlite":
        return
    if scheme.startswith("postgresql"):
        check_endpoint("http://" + (parsed.hostname or "") + "/", allow_private=True)
        return
    if scheme not in ("redis", "rediss"):
        raise UnsafeStoreError(f"unsupported store scheme {scheme!r} (sqlite, redis, postgresql)")
    host = parsed.hostname
    if not host:
        raise UnsafeStoreError("redis URL has no host")
    addrs = _resolve(host)
    if addrs and all(a.is_loopback for a in addrs):
        return
    bad = [a for a in addrs if not is_tailscale(a)]
    if not addrs or bad:
        raise UnsafeStoreError(
            f"refusing redis store at {host}: it resolves to {bad or addrs}, which is not a Tailscale "
            "address. A shared store must be on this machine (127.0.0.1) or on the Tailscale network.")
    if not parsed.password:
        raise UnsafeStoreError(
            f"refusing redis store at {host} without a password. Set PRLAB_REDIS_PASSWORD "
            "(or put it in the URL) when the store is on another machine.")
