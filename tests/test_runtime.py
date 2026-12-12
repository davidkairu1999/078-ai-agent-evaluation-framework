import hashlib
import importlib.util
import io
import os
import sys
import tarfile

import pytest
import zstandard

import agenteval.runtime as runtime


def test_occupied_runtime_port_never_spawns_or_stops_an_existing_server(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "port_closed", lambda: False)
    calls = []
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(runtime.os, "killpg", lambda *args: calls.append(args))
    owner = runtime.OwnedRuntime(tmp_path)
    with pytest.raises(ValueError, match="occupied"):
        owner.start()
    owner.stop()
    assert calls == []


def test_runtime_paths_refuse_symlinks_and_wrong_artifact_hash(tmp_path):
    target = tmp_path / "file"
    target.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="hash mismatch"):
        runtime.verify_file(target, "0" * 64)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symbolic links"):
        runtime.safe_path(link)


def fake_archive(tmp_path, monkeypatch, members):
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as archive:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    data = zstandard.ZstdCompressor().compress(content.getvalue())
    path = tmp_path / "synthetic.tar.zst"
    path.write_bytes(data)
    monkeypatch.setattr(runtime, "ARCHIVE_SIZE", len(data))
    monkeypatch.setattr(runtime, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    return path


def test_safe_cpu_archive_extraction_skips_accelerator_subdirectories(tmp_path, monkeypatch):
    archive = fake_archive(
        tmp_path,
        monkeypatch,
        [
            ("bin/ollama", b"synthetic bytes, never executed"),
            ("lib/ollama/libggml-cpu.so", b"synthetic library"),
            ("lib/ollama/cuda_v12/unused.so", b"not selected"),
        ],
    )
    binary = runtime.extract_cpu_runtime(archive, tmp_path / "runtime")
    assert binary.read_bytes() == b"synthetic bytes, never executed"
    assert (tmp_path / "runtime/lib/ollama/libggml-cpu.so").is_file()
    assert not (tmp_path / "runtime/lib/ollama/cuda_v12").exists()


def test_archive_path_traversal_is_rejected(tmp_path, monkeypatch):
    archive = fake_archive(tmp_path, monkeypatch, [("../escape", b"bad")])
    with pytest.raises(ValueError, match="path traversal"):
        runtime.extract_cpu_runtime(archive, tmp_path / "runtime")
    assert not (tmp_path / "escape").exists()


def load_wrapper():
    script = runtime.Path(runtime.__file__).resolve().parents[1] / "scripts/with_runtime.py"
    spec = importlib.util.spec_from_file_location("owned_runtime_wrapper_test", script)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    return wrapper


def test_owned_command_timeout_cleans_child_process_group(tmp_path):
    wrapper = load_wrapper()
    receipt = {}
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert (
        wrapper.run_owned_command(command, tmp_path, dict(os.environ), receipt, timeout=0.05) == 124
    )
    assert receipt["timed_out"] is True
    assert receipt["process_exited"] is True
    assert receipt["process_group_closed"] is True


def test_owned_command_timeout_also_cleans_grandchildren(tmp_path):
    wrapper = load_wrapper()
    receipt = {}
    source = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "time.sleep(30)"
    )
    command = [sys.executable, "-c", source]
    assert (
        wrapper.run_owned_command(command, tmp_path, dict(os.environ), receipt, timeout=0.2) == 124
    )
    assert receipt["process_exited"] is True
    assert receipt["process_group_closed"] is True


@pytest.mark.parametrize(
    "startup_failure,cleanup_failure", [(False, False), (False, True), (True, False)]
)
def test_wrapper_records_startup_failures_and_fails_on_cleanup_failure(
    monkeypatch, startup_failure, cleanup_failure
):
    wrapper = load_wrapper()
    saved = []

    class Owner:
        def __init__(self, root):
            self.receipt = {}

        def start(self):
            if startup_failure:
                raise ValueError("synthetic startup failure")
            return {}

        def stop(self):
            self.receipt["cleanup"] = {
                "owned_process_exited": True,
                "owned_listener_closed": not cleanup_failure,
                "ephemeral_keys_removed": True,
            }
            return self.receipt

        def write_receipt(self):
            saved.append(self.receipt)

    def command(*args):
        args[3]["exit_code"] = 0
        return 0

    monkeypatch.setattr(runtime, "OwnedRuntime", Owner)
    monkeypatch.setattr(wrapper.sys, "argv", ["with_runtime.py", "--", "synthetic-command"])
    monkeypatch.setattr(wrapper, "run_owned_command", command)
    assert wrapper.main() == (2 if startup_failure or cleanup_failure else 0)
    assert len(saved) == 1
    if startup_failure:
        assert saved[0]["failure"] == "ValueError"


def test_local_missing_identity_and_existing_public_key_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(runtime, "port_closed", lambda: True)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    owner = runtime.OwnedRuntime(tmp_path / "project")
    with pytest.raises(ValueError, match="refusing to initialize"):
        owner.start()
    assert not (tmp_path / ".ollama").exists()
    (tmp_path / ".ollama").mkdir()
    public = tmp_path / ".ollama/id_ed25519.pub"
    public.write_text("synthetic public-key sentinel")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    with pytest.raises(ValueError, match="existing public key"):
        owner.start()
    assert public.read_text() == "synthetic public-key sentinel"


def test_failed_ci_startup_removes_only_its_new_ephemeral_keys(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(runtime, "port_closed", lambda: True)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    monkeypatch.setattr(runtime, "setup_runtime", lambda root: {"binary": "mock-runtime"})
    signals = []
    monkeypatch.setattr(runtime.os, "killpg", lambda pid, signal: signals.append((pid, signal)))

    class FailedProcess:
        pid = 12345678

        def poll(self):
            return 2

        def wait(self, timeout):
            return 2

    def spawn(*args, **kwargs):
        directory = home / ".ollama"
        directory.mkdir()
        (directory / "id_ed25519").write_text("synthetic unit-test bytes, not a real key")
        (directory / "id_ed25519.pub").write_text("synthetic public unit-test bytes")
        return FailedProcess()

    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    owner = runtime.OwnedRuntime(project)
    with pytest.raises(ValueError, match="exited during startup"):
        owner.start()
    result = owner.stop()
    owner.write_receipt()
    assert result["ephemeral_keys_created"] is True
    assert result["cleanup"]["ephemeral_keys_removed"] is True
    assert not (home / ".ollama").exists()
    assert (project / "evidence/runtime-lifecycle.json").exists()
    assert signals and all(pid == 12345678 for pid, _ in signals)


def test_key_changed_after_creation_is_preserved_and_cleanup_reports_failure(tmp_path):
    owner = runtime.OwnedRuntime(tmp_path)
    key = tmp_path / "synthetic-key"
    key.write_text("first synthetic value")
    owner._missing_keys = [key]
    owner._process_started_ns = 0
    owner._capture_new_keys()
    key.write_text("changed synthetic value; another actor's modification")
    result = owner.stop()
    assert key.read_text().startswith("changed synthetic value")
    assert result["cleanup"]["ephemeral_keys_removed"] is False


def test_permission_denied_process_group_probe_is_not_proof_of_cleanup(monkeypatch):
    wrapper = load_wrapper()
    responses = [PermissionError("synthetic permission race"), ProcessLookupError("gone")]

    def probe(pid, signal):
        raise responses.pop(0)

    monkeypatch.setattr(wrapper.os, "killpg", probe)
    assert wrapper._group_exists(12345678) is True
    assert wrapper._group_exists(12345678) is False
