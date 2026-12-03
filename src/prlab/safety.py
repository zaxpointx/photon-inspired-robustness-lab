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
