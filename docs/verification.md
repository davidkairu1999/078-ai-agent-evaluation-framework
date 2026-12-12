# Verification

The reproducible complete check is:

```sh
.venv/bin/python scripts/setup_runtime.py
.venv/bin/python scripts/with_runtime.py -- .venv/bin/python scripts/ci_verify.py
```

The quality harness records formatting/lint, automated tests and coverage, locked dependency consistency/audit, source and wheel builds, clean installed-wheel genuine demonstration and cleanup. Deterministic tests exercise protocol, workspace authority, fault provenance and scorer behavior; they do not substitute for actual model inference.

Full release results are pending. The final sealed `quality.json`, demonstration transcript and installed-wheel/runtime receipts will record actual observed results. Passing software/runtime gates must remain separate from model task-success scores. The frozen data SHA-256 is `a91cd02a5002bbcee68994b71ab78e1c8557fc1038e44a16abb7bf4ed95a12e4`; labels must remain unchanged after evaluation.

## Recorded authoring verification — 2026-12-12 (America/New_York)

The full quality runner passed: Ruff lint and format, pytest, dependency consistency, hash-locked dependency audit, source/wheel builds, and a clean installed-wheel demonstration.

- Tests: 265 collected, 0 failures, 0 errors, 0 skipped.
- Statements: 1275/1462 (87.21%).
- Branches: 415/528 (78.60%).
- Combined coverage: 84.92%.
- Dependency audit: 53 distributions, 0 known findings at audit time.
- Installed wheel: verified package import from isolated environment; real synthetic demo passed; temporary wheel environment removed.

Machine-readable measurements: [quality.json](quality.json). Actual captured demonstration: [demo.txt](demo.txt). This authoring evidence is distinct from Linux GitHub Actions; the batch release checkpoint records the matching published SHA and successful CI run. Dependency audit coverage does not constitute a complete native-library or container image security assessment. Personal documentation review, code walkthrough and independent practice remain pending.
