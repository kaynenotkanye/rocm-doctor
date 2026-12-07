# Notes for coding agents

This file records project context that is not obvious from the code. It is written for AI coding agents and for anyone picking up the work. Read it before starting a task. The roadmap and specifications live in `ROADMAP.md`, `SPECS.md`, `PACKAGING.md`, and the `MVP-*.md` files.

## What this project is

ROCm Doctor is a Python CLI (`rocm-doctor`) that checks whether ROCm and AMD GPUs work. It runs core checks and per-target checks (`llama.cpp`, `pytorch`, `peft`, `diffusers`, `ollama`, `vllm`, and `comfyui`). An opt-in `--deep` probe runs real work on the GPU. Findings, exit codes, and the JSON report follow `SPECS.md`.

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

## Milestone state (as of 2026-12-07)

Each `MVP-*.md` holds its milestone's details, tested versions, and validation record.

| Milestone | Target | State |
|---|---|---|
| MVP-1 to MVP-4 | core, `llama.cpp`, `pytorch` | Validated on the MI300X |
| MVP-5 | `comfyui` | **In progress.** Implemented on the Mac. Awaiting the droplet session (see "Current handoff" below). Required for 1.0.0. |
| MVP-6 and MVP-6.5 | `peft` (`--mode lora` and `--mode qlora`) | Validated on the MI300X |
| MVP-7 | `diffusers` | Validated on the MI300X |
| MVP-8 | `ollama` | Validated on the MI300X |
| MVP-9 | `vllm` | Validated on the MI300X |

- Items in the "Open decisions" tables of `MVP-6.md`, `MVP-6.5.md`, `MVP-7.md`, and `MVP-9.md` are unsettled, including any `PROVISIONAL` defaults in the code. Leave them for the maintainer.
- MVP-5 has no decisions left for the maintainer. The remaining ones are delegated to the droplet agent (see "Current handoff" below).
- `scripts/droplet/mvp6-session.sh` has never been run end to end. Don't run it without maintainer direction.

## Handoff to an agent on the GPU droplet

Development happens on the Mac. Live validation happens on the droplet, often run by a different agent that starts with no conversation history. This section is that agent's brief. The maintainer starts it with a short message naming the branch, the milestone, and anything delegated. For MVP-5: "Read AGENTS.md. Run the MVP-5 droplet session on branch `mvp-5-comfyui`. You decide the items delegated to you in `MVP-5.md`."

### If you are the agent on the droplet

1. **Read first, briefly.** Read this file, then the milestone's `MVP-*.md`: its "Droplet session", "Verification and definition of done", and decision sections ("Open decisions", or "Decisions delegated to the droplet agent"). Don't read the rest of the codebase unless a step fails.
2. **Get the code.** Clone `https://github.com/kaynenotkanye/rocm-doctor` if it isn't already on the droplet. Check that `git status --short` is clean, then run `git fetch` and `git switch <branch>`. Report `git rev-parse HEAD` so the maintainer can match the results to a commit. Never work on `main`.
3. **Run the milestone's session script as written.** It installs what it needs, saves every step in a new directory under `session-logs/` (which git ignores), and prints a `.tar.gz` path. The clock is running, so don't explore, benchmark, or try extra variations. Download nothing beyond what the script fetches.
4. **If a step fails,** read its log and decide whether the cause is the environment (a missing package or a network error) or the code. Fix environment problems and rerun the script once. For a code or script bug, make the smallest fix that unblocks the run, rerun, and report the fix. Don't change a check to make it pass. Some steps are expected to fail. The script's comments say which.
5. **Make only the decisions that were delegated to you.** The milestone document lists them. For each one, record the choice and the evidence. For every other open row, add the measurement next to it, leave the choice to the maintainer, and keep its `PROVISIONAL` marker.
6. **Record the results** in a "Live validation" section in the milestone document, in the same form as `MVP-7.md`, `MVP-8.md`, and `MVP-9.md`: date, hardware, OS, ROCm, Python, the exact package and upstream versions tested, a pass or fail line for each step, the evidence the definition of done asks for, and the reproduce commands.
7. **Hand the changes back as one archive, not as commits.** The git rules above apply on the droplet too: no `git add`, `git commit`, or `git push`. Collect everything in `session-logs/<milestone>-handoff/`:
   - `droplet.patch` from `git diff`. It covers edits to tracked files only.
   - `status.txt` from `git status --short`
   - a copy of every untracked file you created, under its repository path
   - your report (step 9) as `report.md`

   Then archive that directory together with the session log directories with `tar -czf session-logs/<milestone>-handoff.tar.gz -C session-logs <milestone>-handoff <session directories>`. The maintainer copies this one file back and applies the patch on the Mac.
8. **Keep private data out of logs.** Session scripts omit the hostname. Don't add hostnames, IP addresses, tokens, or account details to logs, the patch, the report, or the docs.
9. **Finish with a report** to the maintainer containing:
   - the branch and commit tested, and the handoff archive path
   - a pass or fail line for each step, with the reason for any failure, and whether expected failures failed cleanly
   - each delegated decision, the choice, and why
   - any fixes you made on the droplet
   - measurements relevant to "Open decisions"
   - anything you skipped or could not verify

   Then stop. Powering off or destroying the droplet is the maintainer's call.

### If you are the agent on the Mac

Before a droplet session, make sure the milestone's session script collects everything the definition of done needs, and that the milestone document says what is delegated. Tell the maintainer which branch to push and the message to give the droplet agent. Afterwards, unpack the handoff archive, review the patch and logs against the report, and leave the changes unstaged for the maintainer. Move measurements into the milestone document if the droplet agent did not.

### Current handoff: MVP-5 (ComfyUI)

- **Branch:** `mvp-5-comfyui`. The maintainer pushes it before the session.
- **Run:** `scripts/droplet/mvp5-session.sh` from the repository. It needs root or passwordless sudo, because step `00-prepare` runs `scripts/comfyui/prepare.sh` (`apt-get install` of `python3.12-venv`, `git`, `curl`, `util-linux`, and `iproute2`). It installs ComfyUI and its own `.venv` in `~/ComfyUI-rocm-doctor`. That downloads ROCm PyTorch and ComfyUI's Python dependencies, but no models.
- **Expected failures:** `10-doctor-no-gpu` and `11-doctor-bad-path` should exit 1 with a clear finding. `15-raw-server-no-gpu` shows what ComfyUI reports without a GPU and may fail either way. Record the result. Every other step should exit 0, except that `07-doctor-comfyui-env` may exit 0 with a `comfyui.coverage` WARN.
- **Delegated to you:** every row in "Decisions delegated to the droplet agent" in `MVP-5.md`. These are the ComfyUI revision, the install method, the installation markers, the server launch flags and data directory, the timeouts, and the server's GPU evidence. That table gives the placeholder and the session steps that supply the evidence for each.
  - Keep a placeholder when the evidence supports it, and remove its `PROVISIONAL` marker in the code.
  - Otherwise make the smallest change the evidence supports, run `just test` (or `PYTHONPATH=src python3 -m unittest discover -s tests`), and rerun the session. Update the Mac test fixtures in `tests/test_comfyui.py` if the real `/system_stats` response or flags differ from them.
  - For the revision: if the newest release fails for reasons unrelated to ROCm Doctor, rerun with the previous one (`scripts/droplet/mvp5-session.sh <tag>`).
  - Record each choice with its evidence in "Live validation" and move its row into "Settled decisions", marked "Droplet agent".
- **Also record** whether the import in step 05 parsed arguments, the offline run in step 12, and whether the dependency check found `packaging` (step 07).
- **Not yours:** the settled decisions in `MVP-5.md`. If the evidence contradicts one, report it instead of changing it.
- **Definition of done:** "Live validation" must include the ComfyUI revision, the interpreter, ComfyUI's selected device, the computation result, and the devices the server reported.
- **Likely snags:** the code's assumptions about ComfyUI internals come from memory and are untested. A missing flag in step 04 falls under the delegated launch-flags decision, so fix it. If step 05 shows that importing `comfy.model_management` parses arguments, the device check fails for that reason. That isn't delegated: report it rather than reworking the probe, unless a one-line fix unblocks the run.
