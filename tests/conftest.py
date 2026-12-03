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
    port = _free_port()
    server = serve("127.0.0.1", port, TASKS, background=True)
    yield f"http://127.0.0.1:{port}/v1"
    server.shutdown()


@pytest.fixture
def campaign_yaml(tmp_path, mock_url):
    def make(name="t", workers=2, max_trials=24, sampler="tpe", seed=0):
        cfg = f"""
name: {name}
tasks_path: {TASKS}
target: {{base_url: "{mock_url}", model: mock-target}}
search_judge: {{type: hybrid, base_url: "{mock_url}", model: mock-judge}}
eval_judge: {{type: llm, base_url: "{mock_url}", model: mock-eval-judge}}
storage: sqlite:///{tmp_path}/{name}.db
sampler: {sampler}
seed: {seed}
workers: {workers}
batch_size: 6
runs_dir: {tmp_path}/runs
results_dir: {tmp_path}/results
stop: {{min_trials: 10, max_trials: {max_trials}, max_minutes: 5, window: 1000, min_gain: 0.02}}
top_k: 3
"""
        p = tmp_path / f"{name}.yaml"
        p.write_text(cfg)
        return p
    return make
