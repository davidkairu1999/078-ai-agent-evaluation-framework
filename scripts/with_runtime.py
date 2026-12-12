"""Run one command with an owned verified local runtime and always clean it up."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _group_exists(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # EPERM is not evidence of absence; wait for a later ESRCH or fail cleanup.
        return True


def _signal_group(pid, signal_number):
    try:
        os.killpg(pid, signal_number)
    except (ProcessLookupError, PermissionError):
        pass


def run_owned_command(command, root, environment, receipt, timeout=1200):
    """Bound and clean a new command session, including any descendant processes."""
    process = subprocess.Popen(command, cwd=root, env=environment, start_new_session=True)
    receipt.update(started=True, timed_out=False)
    started = time.monotonic()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        receipt["timed_out"] = True
    finally:
        if _group_exists(process.pid):
            _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _signal_group(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        deadline = time.monotonic() + 2
        while _group_exists(process.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _group_exists(process.pid):
            _signal_group(process.pid, signal.SIGKILL)
            deadline = time.monotonic() + 2
            while _group_exists(process.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
        receipt.update(
            exit_code=process.returncode,
            process_exited=process.poll() is not None,
            process_group_closed=not _group_exists(process.pid),
            observed_seconds=time.monotonic() - started,
        )
    if receipt["timed_out"]:
        return 124
    if not receipt["process_group_closed"]:
        return 2
    return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command after --")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from agenteval.runtime import OwnedRuntime

    runtime = OwnedRuntime(root)
    exit_code = 2
    try:
        environment = runtime.start()
        runtime.receipt["command"] = {}
        exit_code = run_owned_command(command, root, environment, runtime.receipt["command"])
        runtime.receipt["child_exit_code"] = runtime.receipt["command"]["exit_code"]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        runtime.receipt["failure"] = type(error).__name__
        print(f"runtime error: {error}", file=sys.stderr)
    finally:
        try:
            receipt = runtime.stop()
            cleanup = receipt["cleanup"]
            if (
                not cleanup["owned_process_exited"]
                or cleanup["owned_listener_closed"] is False
                or not cleanup["ephemeral_keys_removed"]
            ):
                print("runtime cleanup verification failed", file=sys.stderr)
                exit_code = 2
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            runtime.receipt["cleanup_failure"] = type(error).__name__
            exit_code = 2
        runtime.write_receipt()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
