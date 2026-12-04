import socket
from pathlib import Path

import pytest

from prlab.mock_server import serve

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "sample_tasks.jsonl"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="session")
def mock_url():
    server = serve("127.0.0.1", 0, TASKS, background=True)
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


@pytest.fixture(scope="session")
def slow_mock_url():
    """A mock that takes 15 ms per request, so timing measurements mean something."""
    server = serve("127.0.0.1", 0, TASKS, latency_ms=15, background=True)  # port 0: the OS picks, no race
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


@pytest.fixture
def campaign_yaml(tmp_path, mock_url):
    def make(name="t", workers=2, max_trials=24, sampler="tpe", seed=0, url=None, storage=None):
        url = url or mock_url
        storage = storage or f"sqlite:///{tmp_path}/{name}.db"
        cfg = f"""
name: {name}
tasks_path: {TASKS}
target: {{base_url: "{url}", model: mock-target}}
search_judge: {{type: hybrid, base_url: "{url}", model: mock-judge}}
eval_judge: {{type: llm, base_url: "{url}", model: mock-eval-judge}}
storage: "{storage}"
sampler: {sampler}
seed: {seed}
workers: {workers}
batch_size: 6
runs_dir: {tmp_path}/runs
results_dir: {tmp_path}/results
stop: {{min_trials: 10, max_trials: {max_trials}, max_minutes: 5, patience: 1000, min_gain: 0.02}}
top_k: 3
"""
        p = tmp_path / f"{name}.yaml"
        p.write_text(cfg)
        return p
    return make
