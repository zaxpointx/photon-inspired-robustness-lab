# Progress

The goal: the closest benign-only, local-only version of Photon's publicly described design, ready for Byron to run on a 16 GB NVIDIA card. Not a replica, no percentage. Six steps: (1) GPU setup script, (2) scaling-style measurements, (3) Redis store, one launcher for one or several machines, Mac joins over Tailscale, (4) licensed benign seed catalog, (5) fix-and-retest with a held-out check, (6) BYRON.md.

Status files: `docs/UNDERSTANDING.md` (how Photon works, what is public), `docs/FIDELITY.md` (one row per piece).

## Done
- Step 0: DeepHyper ADBO engine (`src/prlab/adbo.py`), UNDERSTANDING.md, FIDELITY.md, this file, `.scratch` goal updated.

## Next
- Step 1: finish `src/prlab/gpusetup.py` (16 GB plan with swap mode, full dry run, report without hostname/IPs).

## Untested (needs Byron's PC or real services)
- Everything on a real GPU: vLLM install, model downloads, real throughput, real judge quality.

## Decisions
- Commits: commit signing on this Mac needs Cayden's SSH key passphrase, which an agent can't type, and bypassing signing was refused. So each step is saved as a patch in `.scratch/step-patches/stepN.patch`, and `.scratch/step-patches/make_branches.sh` turns them into one signed commit per step on its own branch (never main). Run it once with the key loaded (`ssh-add`).
- Lab test environment on the Mac is `.venv-lab/` (Python 3.12). `.venv/` belongs to photonlab and is left alone.
