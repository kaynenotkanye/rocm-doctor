# Notes for coding agents

This file records project context that is not obvious from the code. It is written for AI coding agents and for anyone picking up the work. Read it before starting a task. The roadmap and specifications live in `ROADMAP.md`, `SPECS.md`, `PACKAGING.md`, and the `MVP-*.md` files.

## What this project is

ROCm Doctor is a Python CLI (`rocm-doctor`) that checks whether ROCm and AMD GPUs work. It runs core checks and per-target checks (`llama.cpp`, `pytorch`, and `peft`, which is in progress). An opt-in `--deep` probe runs real work on the GPU. Findings, exit codes, and the JSON report follow `SPECS.md`.

## Two machines, and why it matters

| | Development Mac | GPU droplet |
|---|---|---|
| Hardware | macOS development machine, no AMD GPU | AMD Instinct MI300X VF (gfx942) on the AMD Developer Cloud (DigitalOcean) |
| OS and Python | macOS, Python 3.14 | Ubuntu 24.04, Python 3.12 |
| Cost | Free | Billed by time. The maintainer believes it is billed even while powered off. |

- **Do everything possible on the Mac.** Use the droplet only for work that needs the GPU or ROCm: install validation, feasibility checks, and the live validation runs that each milestone's definition of done requires. Plan droplet sessions as short, scripted runs whose output can be pasted back. Don't explore on the droplet.
- **Model downloads cost droplet time.** Prefer models built in memory from a config (MVP-6 does this). When real weights are unavoidable, download them once and keep them on persistent storage or in a snapshot. Probes must run offline (`HF_HUB_OFFLINE=1`) and never download anything.
- **PyTorch is not available on the Mac.** No PyTorch build installs on the development machine's platform and Python version. Code that needs real torch, transformers, or peft can only run on the droplet. Mac tests use fake modules and canned worker results.

## Code rules

- **Stay compatible with Python 3.12.** `requires-python` is `>=3.12`, and the droplet runs 3.12. Don't use language features or standard-library APIs added in 3.13 or 3.14. The maintainer develops on 3.14 and accepts the risk, with the droplet as the real 3.12 check. Don't suggest installing 3.12 on the Mac.
- **The CLI uses only the standard library** (`PACKAGING.md`). Third-party packages such as torch, transformers, and peft are imported only inside worker scripts (`*_worker.py`). Those run as subprocesses in the user's `--python` interpreter.
- **Targets are table-driven.** `TARGET_SPECS` in `src/rocm_doctor/cli.py` defines each target's accepted options, deep-mode requirements, dispatch, and verdict label. `tests/test_cli.py` is a characterization suite for the CLI contract. When a behavior change is intentional, update those tests deliberately so the diff shows it.
- **Tests:** `just test`, or `PYTHONPATH=src python3 -m unittest discover -s tests`. They need no GPU and run on the Mac.

## Version policy

Pinned versions record what has been tested. They are not requirements.

- The install scripts install the exact versions that were tested, so the validated setup can be reproduced.
- Each milestone's validation record publishes those exact versions as "tested and verified".
- Users may run the doctor against any versions in their own environments. The doctor must not reject or warn about versions that differ from the tested ones. Reports already record the versions found, so a result can be compared with the tested set.

## Working with the maintainer

- **Let the maintainer make decisions.** They prefer to defer open design decisions, often until they can measure on the droplet. Don't settle open questions on your own. If you must pick a placeholder to keep working, mark it `PROVISIONAL` in the code, list it in the milestone's "Open decisions" table, and say so in your summary.
- **Explain plainly.** Define terms such as QLoRA, quantization backend, and characterization tests the first time they come up. Say clearly what you verified and what you are going from memory on.
- **Git: the maintainer stages and commits.** Never run `git add` or `git commit`, and never write commit messages. Leave all changes unstaged in the working tree and summarize what changed, so the maintainer can review, stage, and commit with their own messages. The maintainer also pushes, opens PRs, and merges.
- **Branches:** use one branch for related work, never `main`, and don't create several. After a merge, switch back to `main`, fast-forward it, and delete the local branch when asked.

## Milestone state (as of 2026-12-04)

- MVP-1 to MVP-4 are implemented and validated on the MI300X (version 0.4.0).
- MVP-5 (ComfyUI) is deferred.
- **MVP-6 (LoRA, `--target peft --mode lora`) is implemented and validated on the MI300X.** See "Live validation" and "Open decisions" in `MVP-6.md` for the tested package versions and provisional defaults.
- **MVP-6.5 (QLoRA, `--mode qlora --model DIR`)** is in progress. The code, tests, and droplet scripts were written on the Mac and have not run against real libraries or a GPU. The reference model is `Qwen/Qwen2.5-0.5B-Instruct`: Apache 2.0, not gated, about 1 GB. Users may pass other models through `--model`, but only this one is validated. The planned 4-bit backend is `bitsandbytes`, which needs a feasibility check on the droplet first. Fallbacks are listed in `MVP-6.5.md`.
- MVP-7 (Diffusers) is planned. Its deep probe needs a local Stable Diffusion pipeline. A tiny randomly initialized pipeline would avoid a multi-GB download. Check before choosing a real model, because some are gated or licensed under CreativeML OpenRAIL.

## Combined droplet script (MVP-6 and MVP-6.5)

The MVP-6 checkpoint used the PyTorch and PEFT installers and ran the LoRA check independently. Wait for maintainer direction before running the combined script.

The maintainer runs MVP-6 and MVP-6.5 in one session, so the droplet is provisioned and destroyed once.

1. Clone the repository on the droplet and run `scripts/droplet/mvp6-session.sh`. It installs PyTorch, PEFT, and `bitsandbytes` into `.venv-pytorch`, stages the Qwen reference model, runs ROCm Doctor (LoRA and QLoRA) and `scripts/qlora/feasibility.sh`, and saves logs plus a `.tar.gz` under `session-logs/`. See "Droplet session" in `MVP-6.5.md`.
2. Fix any API mismatches in `peft_worker.py` and the feasibility script. Neither has run against the real libraries. Re-run only the failing steps.
3. Settle the open decisions in `MVP-6.md` and `MVP-6.5.md` from the results: precision, timeouts, model size, version pins, the `bitsandbytes` build, and the model staging location.
4. If `bitsandbytes` fails the feasibility check, work through the fallbacks in "Quantization backend" in `MVP-6.5.md`.
