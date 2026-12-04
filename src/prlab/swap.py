"""Swap mode: two model servers take turns on one GPU.

When the target and the judge cannot both fit in GPU memory at once, setup starts
both vLLM servers with `--enable-sleep-mode`. Only one is awake at a time. Before
any request, the client takes a lock shared by every worker process on this
machine, puts the other server to sleep (vLLM level 1: weights move to CPU RAM,
the KV cache is dropped), wakes its own server, sends the request, and releases
the lock. Requests are therefore serialized, which is slow but lets a bigger
target run. vLLM serves `/sleep` and `/wake_up` only when started with
VLLM_SERVER_DEV_MODE=1; setup sets that, and the servers listen on 127.0.0.1 only.

The swap spec goes in a target or judge config as:
    swap: {lock_file: runs/swap.lock, me: http://127.0.0.1:8000, others: [http://127.0.0.1:8001]}
"""

from __future__ import annotations

import contextlib
import fcntl
import urllib.request
from pathlib import Path

from .safety import check_endpoint


def _post(url: str, timeout: float = 600) -> None:
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()


class SwapGate:
    def __init__(self, lock_file: str, me: str, others: list[str], allow_private: bool = False):
        for u in [me, *others]:
            check_endpoint(u, allow_private=allow_private)
        self.lock_file = Path(lock_file)
        self.me = me.rstrip("/")
        self.others = [o.rstrip("/") for o in others]
        self.state_file = self.lock_file.with_suffix(".awake")
        self.swaps = 0

    def awake(self) -> str:
        try:
            return self.state_file.read_text().strip()
        except FileNotFoundError:
            return ""

    @contextlib.contextmanager
    def hold(self):
        """Make sure our server is the awake one, and keep it awake while the caller works."""
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_file, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                if self.awake() != self.me:
                    for o in self.others:
                        _post(o + "/sleep?level=1")
                    _post(self.me + "/wake_up")
                    self.state_file.write_text(self.me)
                    self.swaps += 1
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def mark_awake(lock_file: str, url: str) -> None:
    """Record which server setup left awake, so the first request knows."""
    p = Path(lock_file).with_suffix(".awake")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(url.rstrip("/"))
