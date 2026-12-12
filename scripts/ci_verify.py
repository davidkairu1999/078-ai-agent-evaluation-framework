"""Run repository quality gates inside an explicitly owned real model runtime."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    package = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["project100"]["package"]
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    temporary = ROOT / ".scratch/build-temp"
    temporary.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {
        "TMPDIR": str(temporary),
        "PIP_CACHE_DIR": str(ROOT / ".cache/pip"),
        "PROJECT100_EVIDENCE_DIR": str(evidence),
        "PYTHONNOUSERSITE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    commands = [
        ("lint", ["-m", "ruff", "check", package, "tests", "scripts"]),
        ("format", ["-m", "ruff", "format", "--check", package, "tests", "scripts"]),
        (
            "tests",
            [
                "-m",
                "pytest",
                f"--cov={package}",
                "--cov-branch",
                "--cov-report=term-missing",
                "--cov-report=json:evidence/coverage.json",
                "--junitxml=evidence/tests.xml",
            ],
        ),
        ("dependency-consistency", ["-m", "pip", "check"]),
        (
            "audit",
            [
                "-m",
                "pip_audit",
                "-r",
                "requirements-dev.txt",
                "--require-hashes",
                "--disable-pip",
                "--format",
                "json",
                "--output",
                "evidence/tooling-audit.json",
            ],
        ),
        ("build", ["-m", "build", "--no-isolation"]),
        ("installed-wheel", ["scripts/verify_wheel.py"]),
    ]
    for name, arguments in commands:
        with (evidence / f"{name}.log").open("w") as log:
            result = subprocess.run(
                [sys.executable, *arguments],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
                check=False,
            )
        print(name, result.returncode, flush=True)
        if result.returncode:
            print((evidence / f"{name}.log").read_text()[-12000:])
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
