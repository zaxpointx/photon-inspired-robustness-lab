import os
import subprocess
import sys
import threading
from pathlib import Path

import optuna
import pytest

from prlab.campaign import Campaign, run_campaign
from prlab.safety import UnsafeStoreError, UnsafeTargetError, check_endpoint, check_store
from prlab.store import redact, resolve, with_password

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ safety rules

@pytest.mark.parametrize("url", ["sqlite:///runs/x.db", "redis://127.0.0.1:6380/0", "redis://localhost:6380/0",
                                 "redis://:pw@100.101.102.103:6380/0", "redis://:pw@[fd7a:115c:a1e0::1]:6380/0"])
def test_allowed_stores(url):
    check_store(url)


@pytest.mark.parametrize("url", ["redis://100.101.102.103:6380/0",          # tailscale but no password
                                 "redis://:pw@192.168.1.20:6380/0",          # LAN, not tailscale
                                 "redis://:pw@10.0.0.5:6380/0",
                                 "redis://:pw@8.8.8.8:6380/0",               # internet
                                 "mongodb://127.0.0.1/x"])
def test_refused_stores(url):
    with pytest.raises(UnsafeStoreError):
        check_store(url)


def test_model_servers_never_go_over_tailscale():
    """Only the store may cross machines; model endpoints stay loopback (or opt-in LAN)."""
    with pytest.raises(UnsafeTargetError):
        check_endpoint("http://100.101.102.103:8000/v1", allow_private=True)


def test_password_from_env_and_redacted(monkeypatch):
    import secrets
    value = secrets.token_hex(8) + "/x"  # random per run, with a character that needs URL quoting
    monkeypatch.setenv("PRLAB_REDIS_PASSWORD", value)
    url = with_password("redis://100.101.102.103:6380/0")
    check_store(url)
    assert value[:16] not in redact(url) and "***" in redact(url)


def test_auto_falls_back_to_sqlite(monkeypatch):
    monkeypatch.setenv("PRLAB_REDIS_URL", "redis://127.0.0.1:1/0")  # nothing listens on port 1
    url, note = resolve("auto", "camp")
    assert url == "sqlite:///runs/camp.db" and "not reachable" in note
    monkeypatch.delenv("PRLAB_REDIS_URL")
    assert resolve("auto", "camp")[0] == "sqlite:///runs/camp.db"


# ------------------------------------------------------------ real Redis protocol (fakeredis TCP server)

@pytest.fixture
def redis_url():
    fakeredis = pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")  # Optuna's Redis journal uses Lua scripts
    if sys.version_info < (3, 11):
        pytest.skip("fakeredis's TCP server needs Python 3.11+; these tests run on the 3.12 CI job")
    srv = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"redis://127.0.0.1:{srv.server_address[1]}/0"
    srv.shutdown()
    srv.server_close()


def test_campaign_on_redis_with_workers(campaign_yaml, redis_url, monkeypatch):
    monkeypatch.setenv("PRLAB_MACHINE", "pc")
    camp = Campaign.from_yaml(campaign_yaml(name="rd", workers=3, max_trials=18, storage=redis_url))
    s = run_campaign(camp)
    assert s["trials_completed"] >= 18
    study = optuna.load_study(study_name="rd", storage=optuna.storages.JournalStorage(
        optuna.storages.journal.JournalRedisBackend(redis_url)))
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    assert {t.user_attrs["worker"] for t in done} >= {0, 1, 2}
    assert {t.user_attrs["machine"] for t in done} == {"pc"}
    assert all(t.user_attrs["target_model"] == "mock-target" and t.user_attrs["judge_id"] for t in done)


def test_two_machines_share_one_redis_campaign(campaign_yaml, redis_url, slow_mock_url, tmp_path):
    """Two launchers with different machine labels: one starts the campaign, the other joins.
    Both run the exact same command; only the head writes the report."""
    cfg = campaign_yaml(name="duo", workers=2, max_trials=60, storage=redis_url, url=slow_mock_url)
    env = dict(os.environ)
    procs = []
    for machine in ("byron-pc", "cayden-mac"):
        procs.append(subprocess.Popen([sys.executable, "-m", "prlab", "launch", str(cfg)],
                                      env={**env, "PRLAB_MACHINE": machine},
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        if machine == "byron-pc":
            import time
            time.sleep(0.7)  # the head creates the campaign first
    outs = [p.communicate(timeout=180)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), outs
    assert "joined campaign" in outs[1]
    summary = (tmp_path / "results" / "duo" / "summary.json").read_text()
    assert '"byron-pc"' in summary and '"cayden-mac"' in summary


def test_stop_command_stops_every_worker(campaign_yaml, redis_url):
    from prlab.campaign import create_study, request_stop
    camp = Campaign.from_yaml(campaign_yaml(name="halt", workers=2, max_trials=500, storage=redis_url))
    create_study(camp)
    request_stop(camp, "stopped by hand")
    s = run_campaign(camp)
    assert s["stop_reason"] == "stopped by hand"
    assert s["trials_completed"] <= 2  # only the seed points that were queued before the stop


def test_joiner_with_different_tasks_is_refused(campaign_yaml, redis_url, tmp_path):
    from prlab.campaign import create_study
    camp = Campaign.from_yaml(campaign_yaml(name="mix", workers=1, storage=redis_url))
    create_study(camp)
    other = tmp_path / "other.jsonl"
    other.write_text(Path(camp.tasks_path).read_text() + "\n")
    camp.tasks_path = str(other)
    with pytest.raises(ValueError, match="same task file"):
        create_study(camp)


def test_joiner_uses_the_heads_held_out_split(campaign_yaml, redis_url):
    from prlab.campaign import Worker, create_study
    head = Campaign.from_yaml(campaign_yaml(name="split", workers=1, seed=0, storage=redis_url))
    create_study(head)
    joiner = Campaign.from_yaml(campaign_yaml(name="split", workers=1, seed=7, storage=redis_url))
    create_study(joiner)
    assert joiner.split_seed == 0
    assert [t.id for t in Worker(joiner, 0).holdout] == [t.id for t in Worker(head, 0).holdout]
