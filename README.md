# AI Agent Evaluation Framework — Project 078

A local evaluation laboratory comparing a genuine Qwen tool-calling controller with a transparent scripted baseline. Both operate through the same bounded runner over a fresh synthetic SQLite workspace for every case. Fixed external assertions check delivered tool calls, literal results, operator decisions and complete task-state changes; neither controller grades itself.

The frozen suite contains 14 evaluation cases and two separate development cases. It covers retrieval, task search and status, arithmetic, multiple calls, ambiguity, approval and denial, untrusted observations, recovery, injected invalid/unauthorized/wrong tools and step exhaustion. Original controller proposals remain separate from injected replacements. This is a small synthetic benchmark, not official tau-bench or evidence of general intelligence.

## Install

Use Python 3.12 and the pinned, hash-locked dependencies:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python scripts/setup_runtime.py
mkdir -p .scratch
```

Setup explicitly downloads and verifies the pinned model. On macOS it verifies the pinned existing Ollama binary; on Linux x86_64 it verifies and extracts the pinned CPU runtime inside the project cache. Local execution requires an existing Ollama identity outside isolated GitHub-hosted CI. It does not initialize global local keys or update the macOS app. [Model provenance](docs/model.md) records artifact identities, licenses and platform limits.

## Evaluate and export

```sh
.venv/bin/python scripts/with_runtime.py -- .venv/bin/agenteval evaluate --split development --json .scratch/development.json --csv .scratch/development.csv
.venv/bin/python scripts/with_runtime.py -- .venv/bin/agenteval evaluate --split evaluation --json .scratch/evaluation.json --csv .scratch/evaluation.csv
.venv/bin/python scripts/with_runtime.py -- .venv/bin/agenteval demo
```

Each evaluation runs both controllers once per case: four development episodes or 28 evaluation episodes. Development is excluded from the evaluation score. The wrapper supplies a verified model at the owned loopback port `11478`, refuses an occupied port and stops only its owned process groups afterward. Verified caches remain. Exports retain failures, abstentions, raw model outputs, exact prompts, injected proposals, tool receipts, state snapshots and explicit metric denominators; authority-bearing values are redacted.

The controller receives only the request and validated observations. Gold assertions, operator plans and fault settings are evaluator-only. The deterministic operator approves only an exact planned proposal; every other mutation proposal is denied. The model has no approval-granting tool, shell or arbitrary file access.

The default bound is three steps and 15 seconds per episode; the budget fixture permits one step. JSON output keeps full traces; CSV offers one row per controller/case. [Cases and scoring](docs/cases.md) explains why an expected rejection can pass its case assertions while remaining a failed execution outcome.

## Verify and learn

```sh
.venv/bin/python scripts/with_runtime.py -- .venv/bin/python scripts/ci_verify.py
```

[Architecture](docs/architecture.md), [evaluation](docs/evaluation.md), [verification](docs/verification.md) and the [project report](docs/project-report.md) distinguish software checks from measured model behavior. Model evaluation results are reported from actual retained runs; passing software tests does not establish model reliability.

The [first frozen evaluation](docs/evaluation.md) passed 5/14 fixed objectives for the real model and 14/14 for the template baseline; no-fault results were 2/9 versus 9/9. The model made false creation claims after read-only calls, with zero actual task mutations or approval decisions. Full failed cases, abstentions and injected-fault attribution are retained.

All [personal learning](docs/learning-guide.md) remains pending. The reserved independent challenge—paired repeat evaluation with per-case regressions and an appropriate uncertainty summary—is unimplemented. A single comparison of two controllers and separate packaging verification do not complete that challenge.
