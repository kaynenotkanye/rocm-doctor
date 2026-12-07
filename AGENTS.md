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

Only the AMD Developer Cloud (powered by DigitalOcean) with Ubuntu 24.04 is in scope at this time. Don't target or plan for other clouds, operating systems, or GPUs unless the maintainer asks.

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

## Milestone state (as of 2026-12-05)

- MVP-1 to MVP-4 are implemented and validated on the MI300X (version 0.4.0).
- MVP-5 (ComfyUI) is planned for 1.0.0. Complete its live verification on the MI300X before the release, along with MVP-9 (vLLM).
- **MVP-6 (LoRA, `--target peft --mode lora`) is implemented and validated on the MI300X.** See "Live validation" and "Open decisions" in `MVP-6.md` for the tested package versions and provisional defaults.
- **MVP-6.5 (QLoRA, `--mode qlora --model DIR`) is implemented and validated on the MI300X.** The tested combination uses `bitsandbytes` 0.50.2 and `Qwen/Qwen2.5-0.5B-Instruct`. Users may pass other local models through `--model`. See "Live validation" and "Open decisions" in `MVP-6.5.md`.
- **MVP-7 (Diffusers, `--target diffusers`) is implemented and validated on the MI300X with Diffusers 0.43.0.** See "Live validation" and "Droplet measurements" in `MVP-7.md`, and "MVP-7 droplet session" below. Its reference model is `nota-ai/bk-sdm-v2-tiny`: ungated, CreativeML OpenRAIL-M, about 1.5 GB of fp16 safetensors. The deep probe runs one UNet pass, not a full image. The maintainer decided that image generation is unnecessary. "Settled decisions" in `MVP-7.md` lists what is decided. Every item in its "Open decisions" is unsettled. Leave them for the maintainer to decide.
- **MVP-8 (Ollama, `--target ollama`) is implemented and validated on the MI300X.** The reference model is `qwen2.5:0.5b`, staged outside the doctor. See “Live validation” in `MVP-8.md` for the tested Ollama release and offload evidence.
- **MVP-9 (vLLM)** has Mac-tested preparation and offline-install helpers. The doctor target is still planned. Start with [Mac preparation and handoff](MVP-9.md#mac-preparation-and-handoff). The Mac resolved all 254 packages after building AMD’s small ROCm metapackage for gfx942. Fixture installation passed. Stage the optional production wheelhouse on the Mac if using offline installation, then verify the staged Qwen directory with `fetch-qwen.sh --check-only --with-tokenizer DIR`. On the externally managed MI300X host, install into `.venv-vllm`, run `scripts/vllm/verify.sh`, exercise offline Qwen inference, and record versions, GPU and generation results in `MVP-9.md`. Leave its open decisions to the maintainer.

## Combined droplet script (MVP-6 and MVP-6.5)

Both milestones were validated by running their steps individually (see "Live validation" in `MVP-6.md` and `MVP-6.5.md`). `scripts/droplet/mvp6-session.sh` bundles the same steps into one run that installs PyTorch, PEFT, and `bitsandbytes`, stages the Qwen reference model, runs ROCm Doctor and `scripts/qlora/feasibility.sh`, and saves logs plus a `.tar.gz` under `session-logs/`. It has not been run end to end. It installs the latest package releases unless pins are passed. Wait for maintainer direction before running it.

If `bitsandbytes` fails the feasibility check in a future environment, work through the fallbacks in "Quantization backend" in `MVP-6.5.md`.

## MVP-7 droplet session

`scripts/droplet/mvp7-session.sh` validated MVP-7 on the MI300X on 2026-12-05. It installs PyTorch and Diffusers into `.venv-pytorch` and stages the reference model in `/models/bk-sdm-v2-tiny`. It runs ROCm Doctor's environment check, the deep probe twice, two expected failures (missing model and hidden GPU), and an MVP-6 LoRA regression check. It also runs `scripts/diffusers/measure.sh` and saves logs plus a `.tar.gz` under `session-logs/`. "Live validation" in `MVP-7.md` records the results, and "Droplet measurements" records the numbers for the open decisions.

The script doesn't prepare everything a fresh droplet needs. Install `python3.12-venv` and run `scripts/peft/install.sh` first (see the reproduce commands in `MVP-7.md`). Otherwise the PyTorch install fails, and so does the LoRA regression step, because PEFT is missing.

The five items in "Open decisions" in `MVP-7.md` are still unsettled. The maintainer decides them from the measurements. Implementing the choices is Mac work. If they change what the probe runs, a short follow-up droplet run revalidates the deep probe.
