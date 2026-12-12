"""Verify the built package in a clean environment and run its actual synthetic demo."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    package = config["tool"]["project100"]["package"]
    name = config["project"]["name"]
    for folder in [".scratch", "evidence"]:
        path = ROOT / folder
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise RuntimeError("redirected verification directory")
        path.mkdir(exist_ok=True)
    wheels = list((ROOT / "dist").glob("*.whl"))
    assert len(wheels) == 1
    wheel = wheels[0]
    archives = list((ROOT / "dist").glob("*.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0]) as archive:
        names = archive.getnames()
        for required in [
            "README.md",
            "scripts/demo.py",
            "docs/architecture.md",
            "docs/learning-guide.md",
            "requirements-dev.txt",
        ]:
            assert any(name.endswith("/" + required) for name in names), required
        for optional in ("compose.yaml", "Dockerfile", ".dockerignore"):
            if (ROOT / optional).is_file():
                assert any(name.endswith("/" + optional) for name in names), optional
        for fixture in (ROOT / "fixtures").rglob("*"):
            if fixture.is_file():
                assert any(name.endswith("/" + str(fixture.relative_to(ROOT))) for name in names)
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    result = {
        "status": "FAIL",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "source_archive_sha256": hashlib.sha256(archives[0].read_bytes()).hexdigest(),
        "source_archive_contents_verified": True,
    }
    with tempfile.TemporaryDirectory(prefix="wheel-", dir=ROOT / ".scratch") as temporary:
        work = Path(temporary)
        target = work / "venv"
        venv.EnvBuilder(with_pip=False).create(target)
        python = target / "bin/python"

        def run(args, timeout=180):
            return subprocess.run(
                args, cwd=work, env=env, capture_output=True, text=True, timeout=timeout, check=True
            )

        run(
            [
                sys.executable,
                "-m",
                "pip",
                "--python",
                str(python),
                "install",
                "--require-hashes",
                "-r",
                str(ROOT / "requirements-runtime.txt"),
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "--python",
                str(python),
                "install",
                "--no-index",
                "--no-deps",
                str(wheel),
            ]
        )
        run([sys.executable, "-m", "pip", "--python", str(python), "check"])
        probe = run(
            [
                str(python),
                "-I",
                "-c",
                f"import {package}, importlib.metadata as m, json; "
                f'print(json.dumps({{"file": {package}.__file__, "version":m.version({name!r})}}))',
            ]
        )
        metadata = json.loads(probe.stdout)
        assert Path(metadata["file"]).is_relative_to(target)
        assert metadata["version"] == "1.0.0"
        run([str(target / "bin" / package), "--help"], timeout=15)
        demo = run([str(python), "-I", str(ROOT / "scripts/demo.py")], timeout=240)
        result["imported_from_installed_environment"] = True
        result["demo_passed"] = True
        (ROOT / "evidence/demo.txt").write_text(demo.stdout)
    result["temporary_environment_removed"] = not Path(temporary).exists()
    result["status"] = "PASS"
    (ROOT / "evidence/installed-wheel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
