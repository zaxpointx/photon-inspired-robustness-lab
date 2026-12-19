"""Shared experiment state: one SQLite database per lab directory.

This is the only thing workers share. Each worker writes its own results and
reads everyone else's, which is how findings spread without a central manager.
SQLite in WAL mode handles many local processes safely. It must live on a local
disk: for several machines, the same tables move to a network database (see
README, "Going multi-machine").
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    status TEXT NOT NULL,          -- running | stopping | stopped | converged | budget | timeout
    stop_reason TEXT,
    config TEXT NOT NULL           -- full JSON record needed to reproduce the run
);
CREATE TABLE IF NOT EXISTS workers (
    run_id TEXT NOT NULL,
    worker_id INTEGER NOT NULL,
    pid INTEGER,
    host TEXT,
    kappa REAL,
    status TEXT NOT NULL,          -- starting | running | done | crashed
    heartbeat REAL,
    started REAL,
    PRIMARY KEY (run_id, worker_id)
);
CREATE TABLE IF NOT EXISTS evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    worker_id INTEGER,
    source TEXT NOT NULL,          -- catalog | optimizer | random
    label TEXT,
    params TEXT NOT NULL,
    status TEXT NOT NULL,          -- queued | running | done | failed | lost
    objective REAL,
    metrics TEXT,
    error TEXT,
    t_start REAL,
    t_end REAL,
    seen_before INTEGER,           -- results from other workers this worker had absorbed when it asked
    completed_seq INTEGER          -- global completion order, set when status becomes done/failed
);
CREATE INDEX IF NOT EXISTS evals_run ON evals(run_id, status);
CREATE INDEX IF NOT EXISTS evals_seq ON evals(run_id, completed_seq);
"""


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        """A write transaction that takes the lock up front, so read-then-write steps are atomic."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    # runs ---------------------------------------------------------------
    def create_run(self, run_id: str, config: dict):
        self.db.execute(
            "INSERT INTO runs(id, created, status, config) VALUES (?,?,?,?)",
            (run_id, time.time(), "running", json.dumps(config, sort_keys=True)),
        )

    def run(self, run_id: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id!r} in {self.path}")
        return row

    def run_config(self, run_id: str) -> dict:
        return json.loads(self.run(run_id)["config"])

    def runs(self):
        return self.db.execute("SELECT * FROM runs ORDER BY created DESC").fetchall()

    def set_run_status(self, run_id: str, status: str, reason: str | None = None, only_if_running=True):
        """Move a run to a terminal or stopping state. The first writer's reason wins."""
        cond = " AND status IN ('running','stopping')" if only_if_running else ""
        self.db.execute(
            f"UPDATE runs SET status=?, stop_reason=COALESCE(stop_reason, ?) WHERE id=?{cond}",
            (status, reason, run_id),
        )

    # workers ------------------------------------------------------------
    def register_worker(self, run_id, worker_id, kappa):
        now = time.time()
        self.db.execute(
            "INSERT OR REPLACE INTO workers VALUES (?,?,?,?,?,?,?,?)",
            (run_id, worker_id, os.getpid(), os.uname().nodename, kappa, "running", now, now),
        )

    def heartbeat(self, run_id, worker_id, status="running"):
        self.db.execute(
            "UPDATE workers SET heartbeat=?, status=? WHERE run_id=? AND worker_id=?",
            (time.time(), status, run_id, worker_id),
        )

    def workers(self, run_id):
        return self.db.execute(
            "SELECT * FROM workers WHERE run_id=? ORDER BY worker_id", (run_id,)
        ).fetchall()

    # evals --------------------------------------------------------------
    def enqueue(self, run_id, params: dict, source: str, label: str | None = None):
        self.db.execute(
            "INSERT INTO evals(run_id, source, label, params, status) VALUES (?,?,?,?, 'queued')",
            (run_id, source, label, json.dumps(params, sort_keys=True)),
        )

    def claim_queued(self, run_id, worker_id, seen_before) -> sqlite3.Row | None:
        """Atomically take one queued evaluation (catalog seeds), or None."""
        with self.tx() as db:
            row = db.execute(
                "SELECT * FROM evals WHERE run_id=? AND status='queued' ORDER BY id LIMIT 1",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE evals SET status='running', worker_id=?, t_start=?, seen_before=? WHERE id=?",
                (worker_id, time.time(), seen_before, row["id"]),
            )
            return row

    def start_eval(self, run_id, worker_id, params, source, seen_before) -> int:
        cur = self.db.execute(
            "INSERT INTO evals(run_id, worker_id, source, params, status, t_start, seen_before) "
            "VALUES (?,?,?,?, 'running', ?, ?)",
            (run_id, worker_id, source, json.dumps(params, sort_keys=True), time.time(), seen_before),
        )
        return cur.lastrowid

    def finish_eval(self, eval_id, objective=None, metrics=None, error=None):
        """Publish a result. Assigning completed_seq inside the lock gives one global order."""
        status = "failed" if error else "done"
        with self.tx() as db:
            run_id = db.execute("SELECT run_id FROM evals WHERE id=?", (eval_id,)).fetchone()[0]
            seq = db.execute(
                "SELECT COALESCE(MAX(completed_seq), 0) + 1 FROM evals WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            db.execute(
                "UPDATE evals SET status=?, objective=?, metrics=?, error=?, t_end=?, completed_seq=? "
                "WHERE id=?",
                (status, objective, json.dumps(metrics) if metrics else None, error, time.time(), seq, eval_id),
            )

    def completed_since(self, run_id, after_seq: int):
        return self.db.execute(
            "SELECT * FROM evals WHERE run_id=? AND completed_seq>? ORDER BY completed_seq",
            (run_id, after_seq),
        ).fetchall()

    def evals(self, run_id, status=None):
        q = "SELECT * FROM evals WHERE run_id=?"
        args = [run_id]
        if status:
            q += " AND status=?"
            args.append(status)
        return self.db.execute(q + " ORDER BY id", args).fetchall()

    def counts(self, run_id) -> dict:
        rows = self.db.execute(
            "SELECT status, COUNT(*) n FROM evals WHERE run_id=? GROUP BY status", (run_id,)
        ).fetchall()
        return {r["status"]: r["n"] for r in rows}

    def mark_lost(self, run_id) -> int:
        """Evaluations left running by a dead process. Called on resume."""
        cur = self.db.execute(
            "UPDATE evals SET status='lost' WHERE run_id=? AND status='running'", (run_id,)
        )
        self.db.execute(
            "UPDATE workers SET status='crashed' WHERE run_id=? AND status IN ('running','starting')",
            (run_id,),
        )
        return cur.rowcount
