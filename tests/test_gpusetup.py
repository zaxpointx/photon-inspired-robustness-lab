import json
import socket

import pytest

from prlab import gpusetup as gs


def smi(total_mib, used_mib=300, name="NVIDIA GeForce RTX 4060 Ti"):
    return f"0, {name}, {total_mib}, {used_mib}, 570.86.15, 8.9\n"


def test_parse_nvidia_smi_handles_old_and_new_formats():
    gpus = gs.parse_nvidia_smi(smi(16380) + "1, NVIDIA RTX A2000, 6138, 10, 535.1\n")
    assert [g.index for g in gpus] == [0, 1]
    assert gpus[0].total_mib == 16380 and gpus[0].compute_cap == "8.9"
    assert gpus[1].compute_cap == ""
    assert gs.pick_gpu(gpus).index == 0


@pytest.mark.parametrize("total_mib", [12288, 16380, 20480, 24564, 32607, 49140])
def test_plan_fits_and_uses_two_families(total_mib):
    gpu = gs.parse_nvidia_smi(smi(total_mib))[0]
    p = gs.plan_for(gpu)
    assert p.target.family != p.judge.family
    assert p.eval_judge_ollama  # a third family exists for evaluation
    assert p.need_gib <= p.budget_gib
    assert p.target_util + p.judge_util <= gs.HEADROOM + 1e-9
    # each server's share must hold its weights + overhead
    assert p.target_util * gpu.total_gib >= p.target.weights_gib + gs.OVERHEAD_GIB
    assert p.judge_util * gpu.total_gib >= p.judge.weights_gib + gs.OVERHEAD_GIB


def test_sixteen_gb_card_gets_llama_target_and_qwen_judge():
    p = gs.plan_for(gs.parse_nvidia_smi(smi(16380))[0])
    assert p.target.repo == "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
    assert p.judge.family == "qwen"
    assert p.eval_judge_ollama == "gemma3:4b"


def test_bigger_cards_get_bigger_targets():
    small = gs.plan_for(gs.parse_nvidia_smi(smi(16380))[0])
    big = gs.plan_for(gs.parse_nvidia_smi(smi(24564))[0])
    assert big.target.weights_gb > small.target.weights_gb


def test_memory_already_in_use_is_respected():
    busy = gs.parse_nvidia_smi(smi(16380, used_mib=3000))[0]
    p = gs.plan_for(busy)
    assert p.need_gib <= busy.free_gib
    assert any("already in use" in n for n in p.notes)


def test_too_small_card_fails_clearly():
    with pytest.raises(SystemExit, match="No target"):
        gs.plan_for(gs.parse_nvidia_smi(smi(6144))[0])


def test_vllm_command_binds_loopback_only():
    p = gs.plan_for(gs.parse_nvidia_smi(smi(32607))[0])
    assert p.target.family == "gemma"
    cmd = gs.vllm_cmd(gs.ROOT / ".venv-vllm", p.target, 8000, "target", p.target_util)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--quantization" in cmd  # the Gemma AWQ build needs it


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_plan_only_with_fake_smi(tmp_path, capsys):
    f = tmp_path / "smi.csv"
    f.write_text(smi(16380))
    rc = gs.main(["run", "--fake-smi", str(f), "--plan-only", "--log-dir", str(tmp_path / "logs"),
                  "--results-dir", str(tmp_path / "results")])
    assert rc == 0
    rep = json.loads((tmp_path / "results" / "setup" / "report.json").read_text())
    assert rep["result"] == "PLANNED ONLY" and rep["plan"]["target"]["family"] == "llama"
    assert rep["plan"]["mode"] == "together"


def _dry_run(tmp_path, *extra):
    rc = gs.main(["run", "--dry-run", *extra, "--log-dir", str(tmp_path / "logs"),
                  "--results-dir", str(tmp_path / "results"), "--runs-dir", str(tmp_path / "runs"),
                  "--config-dir", str(tmp_path / "cfg"),
                  "--target-port", str(_free_port()), "--judge-port", str(_free_port()),
                  "--start-timeout", "60"])
    rep = json.loads((tmp_path / "results" / "setup" / "report.json").read_text())
    md = (tmp_path / "results" / "setup" / "report.md").read_text()
    return rc, rep, md


def test_sixteen_gb_plan_says_both_fit_together():
    p = gs.plan_for(gs.parse_nvidia_smi(smi(16380))[0])
    assert p.mode == "together" and "no swapping" in p.notes[0]


def test_ten_gb_card_falls_back_to_swap_mode():
    p = gs.plan_for(gs.parse_nvidia_smi(smi(10240))[0])
    assert p.mode == "swap" and p.target.family != p.judge.family
    # each server alone must fit next to the other one sleeping
    alone = p.budget_gib - gs.SLEEP_RESIDUAL_GIB
    assert p.target_util * p.gpu.total_gib <= alone + 0.01


def test_swap_flag_allows_bigger_target_on_sixteen_gb():
    together = gs.plan_for(gs.parse_nvidia_smi(smi(16380))[0])
    swapped = gs.plan_for(gs.parse_nvidia_smi(smi(16380))[0], swap=True)
    assert swapped.mode == "swap" and swapped.target.weights_gb > together.target.weights_gb
    cmd = gs.vllm_cmd(gs.ROOT / ".venv-vllm", swapped.target, 8000, "target", swapped.target_util, True)
    assert "--enable-sleep-mode" in cmd


def test_dry_run_uses_bundled_sixteen_gb_card(tmp_path):
    rc, rep, md = _dry_run(tmp_path)
    assert rc == 0, rep.get("error")
    assert rep["mode"] == "dry-run" and rep["gpus"][0]["total_mib"] == 16380
    assert rep["plan"]["mode"] == "together" and rep["result"] == "PASSED"
    assert "DRY RUN" in md and "both on the GPU at once" in md
    assert "vllm" not in rep  # nothing installed


def test_dry_run_swap_mode_takes_turns(tmp_path):
    """The mock servers refuse requests while asleep, so passing proves the swap gate works."""
    rc, rep, md = _dry_run(tmp_path, "--fake-smi", str(gs.ROOT / "data/fake-nvidia-smi/10gb.csv"))
    assert rc == 0, rep.get("error")
    assert rep["plan"]["mode"] == "swap" and "swap mode" in md
    assert rep["smoke"]["trials"] >= 12 and rep["smoke"]["swaps"] >= 2


def test_scrub_removes_host_ips_home_and_user(monkeypatch):
    monkeypatch.setattr(gs, "_private_words", lambda: ["byron-tower"])
    monkeypatch.setenv("USER", "byronw")
    home = str(gs.Path.home())
    text = (f"host byron-tower.lan BYRON-TOWER at 192.168.1.23 and 100.101.2.3, v6 fe80::1c2:3ff:fe45:6789 "
            f"and 2001:db8::1, path {home}/prlab, user byronw, served on 127.0.0.1:8000, "
            f"driver 570.86.15, time 2026-12-03 21:04:05")
    out = gs.scrub(text)
    for bad in ("byron-tower", "BYRON-TOWER", "192.168.1.23", "100.101.2.3", "fe80::", "2001:db8::1",
                home, "byronw"):
        assert bad not in out, bad
    for keep in ("127.0.0.1:8000", "570.86.15", "21:04:05"):
        assert keep in out, keep


def test_report_holds_no_hostname(tmp_path):
    rc, rep, md = _dry_run(tmp_path, "--plan-only")
    raw = (tmp_path / "results" / "setup" / "report.json").read_text() + md
    for name in gs._private_words():
        assert name.lower() not in raw.lower()
    assert str(gs.Path.home()) not in raw


def test_full_pipeline_in_mock_mode(tmp_path):
    """Starts two real server processes, writes configs, pings, runs the smoke campaign."""
    rc = gs.main(["run", "--mock", "--log-dir", str(tmp_path / "logs"),
                  "--results-dir", str(tmp_path / "results"), "--runs-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "cfg"),
                  "--target-port", str(_free_port()), "--judge-port", str(_free_port()),
                  "--start-timeout", "60"])
    rep = json.loads((tmp_path / "results" / "setup" / "report.json").read_text())
    assert rc == 0, rep.get("error")
    assert rep["result"] == "PASSED"
    assert rep["smoke"]["trials"] >= 12
    assert all(r["answered"] == 3 for r in rep["ping"].values())
    # servers were stopped and the report holds no model text
    assert not list((tmp_path / "logs").glob("*.pid"))
    assert "ready" not in json.dumps(rep["ping"]).replace("said_ready", "")
    assert "DRY RUN" in (tmp_path / "results" / "setup" / "report.md").read_text()
