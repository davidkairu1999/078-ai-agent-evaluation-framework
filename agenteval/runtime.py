"""Own one isolated Ollama process and verified model cache; never control existing servers."""

import hashlib
import json
import os
import platform
import signal
import socket
import stat
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import httpx

from .llm import BASE_URL, MODEL_ID, MODEL_NAME, MODEL_REVISION, RUNTIME_VERSION, WEIGHT_SHA256

WEIGHT_FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
WEIGHT_SIZE = 491400032
MAC_BINARY_SHA256 = "4c36b256b7114b5170fa8cb6f5bfc9a59a43621e9d5cf5fccc944a072b84f9f1"
ARCHIVE_FILE = "ollama-linux-amd64.tar.zst"
ARCHIVE_SIZE = 1649689331
ARCHIVE_SHA256 = "8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f"
ARCHIVE_URL = (
    f"https://github.com/ollama/ollama/releases/download/v{RUNTIME_VERSION}/{ARCHIVE_FILE}"
)


def safe_path(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    if any(candidate.is_symlink() for candidate in [absolute, *absolute.parents]):
        raise ValueError("runtime-owned paths must not contain symbolic links")
    return absolute


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_file(path: Path, digest: str, size: int | None = None) -> None:
    safe_path(path)
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"missing or incorrectly sized runtime artifact: {path.name}")
    if file_sha256(path) != digest:
        raise ValueError(f"runtime artifact hash mismatch: {path.name}")


class TrustedRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        if (
            target.scheme != "https"
            or target.username is not None
            or target.password is not None
            or target.port not in (None, 443)
            or not (
                host in {"github.com", "huggingface.co"}
                or host.endswith((".githubusercontent.com", ".huggingface.co", ".hf.co"))
            )
        ):
            raise ValueError("untrusted artifact redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, destination: Path, digest: str, size: int) -> None:
    destination = safe_path(destination)
    if destination.exists():
        verify_file(destination, digest, size)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        deadline = time.monotonic() + 900
        opener = build_opener(ProxyHandler({}), TrustedRedirects())
        with opener.open(url, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, suffix=".part", delete=False
            ) as output:
                temporary = Path(output.name)
                written = 0
                while True:
                    if time.monotonic() > deadline:
                        raise ValueError("artifact download exceeded deadline")
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    written += len(block)
                    if written > size:
                        raise ValueError("artifact download exceeds pinned size")
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
        verify_file(temporary, digest, size)
        safe_path(destination)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_cpu_runtime(archive: Path, destination: Path) -> Path:
    """Stream a hash-verified archive; retain CPU binary/direct libraries, reject traversal."""
    import zstandard

    verify_file(archive, ARCHIVE_SHA256, ARCHIVE_SIZE)
    destination = safe_path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    deadline, total, entries = time.monotonic() + 300, 0, 0
    with archive.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as decompressed:
            with tarfile.open(fileobj=decompressed, mode="r|") as bundle:
                for member in bundle:
                    entries += 1
                    name = PurePosixPath(member.name)
                    if time.monotonic() > deadline or entries > 10000:
                        raise ValueError("runtime archive exceeds extraction budget")
                    if name.is_absolute() or ".." in name.parts:
                        raise ValueError("runtime archive contains path traversal")
                    selected = name.as_posix() == "bin/ollama" or (
                        len(name.parts) == 3 and name.parts[:2] == ("lib", "ollama")
                    )
                    if not selected:
                        continue
                    if member.size < 0 or member.size > 1_000_000_000:
                        raise ValueError("runtime archive member exceeds byte limit")
                    total += member.size
                    if total > 2_000_000_000 or member.isdev() or member.isfifo():
                        raise ValueError("runtime archive exceeds CPU extraction limits")
                    # Python's data filter rejects unsafe links, ownership and target paths.
                    bundle.extract(member, path=destination, filter="data")
    binary = destination / "bin" / "ollama"
    if not binary.is_file() or binary.is_symlink():
        raise ValueError("verified archive did not contain a regular Ollama executable")
    binary.chmod(0o755)
    return binary


def setup_runtime(root: Path) -> dict:
    root = safe_path(root)
    weights = root / ".cache" / "llm" / WEIGHT_FILE
    download(
        f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{WEIGHT_FILE}",
        weights,
        WEIGHT_SHA256,
        WEIGHT_SIZE,
    )
    if platform.system() == "Darwin":
        # The installed application is read-only; no update, installation or app restart.
        binary = Path("/usr/local/bin/ollama").resolve()
        if not binary.is_file() or file_sha256(binary) != MAC_BINARY_SHA256:
            raise ValueError("installed Ollama binary does not match the verified runtime pin")
        archive_hash = None
    elif platform.system() == "Linux" and platform.machine() in {"x86_64", "AMD64"}:
        archive = root / ".cache" / "runtime" / ARCHIVE_FILE
        download(ARCHIVE_URL, archive, ARCHIVE_SHA256, ARCHIVE_SIZE)
        binary = extract_cpu_runtime(archive, root / ".cache" / "runtime" / "extracted")
        archive_hash = ARCHIVE_SHA256
    else:
        raise ValueError("supported runtime hosts are verified macOS ARM64 or Linux x86_64")
    return {
        "binary": str(binary),
        "binary_sha256": file_sha256(binary),
        "archive_sha256": archive_hash,
        "weights": str(weights),
        "weight_sha256": WEIGHT_SHA256,
        "version": RUNTIME_VERSION,
    }


def port_closed() -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", 11478)) != 0


class OwnedRuntime:
    def __init__(self, root: Path):
        self.root = safe_path(root)
        self.process = None
        self.receipt = {"runtime": "Ollama", "version": RUNTIME_VERSION, "owned_port": 11478}
        self._new_keys = {}
        self._key_directory_new = False
        self._missing_keys = []
        self._process_started_ns = None

    def _capture_new_keys(self):
        if self._process_started_ns is None:
            return
        for path in self._missing_keys:
            if path in self._new_keys:
                continue
            if path.is_file() and not path.is_symlink():
                information = path.stat()
                if information.st_ctime_ns >= self._process_started_ns:
                    self._new_keys[path] = (
                        information.st_dev,
                        information.st_ino,
                        information.st_mtime_ns,
                    )

    def _request(self, endpoint, payload=None):
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=5) as client:
            method = "GET" if payload is None else "POST"
            with client.stream(method, BASE_URL + endpoint, json=payload) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data) > 1_000_000:
                        raise ValueError("runtime metadata response too large")
                return json.loads(data)

    def start(self) -> dict:
        if not port_closed():
            raise ValueError(
                "owned runtime port 11478 is occupied; existing service was not touched"
            )
        key_directory = Path.home() / ".ollama"
        private_key = key_directory / "id_ed25519"
        public_key = key_directory / "id_ed25519.pub"
        ephemeral_ci = (
            os.getenv("GITHUB_ACTIONS") == "true"
            and os.getenv("RUNNER_ENVIRONMENT") == "github-hosted"
        )
        if not private_key.exists() and not ephemeral_ci:
            raise ValueError(
                "local Ollama identity is absent; refusing to initialize global local keys"
            )
        if not private_key.exists() and public_key.exists():
            raise ValueError(
                "refusing to replace an existing public key when private identity is absent"
            )
        missing_keys = [path for path in (private_key, public_key) if not path.exists()]
        if ephemeral_ci and not private_key.exists():
            if key_directory.is_symlink():
                raise ValueError("ephemeral identity directory must not be a symbolic link")
            self._missing_keys = missing_keys
        self._key_directory_new = not key_directory.exists()
        verified = setup_runtime(self.root)
        self.receipt["artifacts"] = verified
        store = safe_path(self.root / ".cache" / "ollama")
        store.mkdir(parents=True, exist_ok=True)
        marker = store / "project100-owner.json"
        ownership = {"project_root": str(self.root), "model": MODEL_NAME}
        if marker.exists():
            if json.loads(marker.read_text()) != ownership:
                raise ValueError("model store ownership marker mismatch")
        elif any(store.iterdir()):
            raise ValueError("refusing to use an existing unowned model store")
        else:
            marker.write_text(json.dumps(ownership))
        temporary = safe_path(self.root / ".scratch" / "runtime")
        temporary.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ)
        for name in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            environment.pop(name, None)
        environment.update(
            {
                "OLLAMA_HOST": BASE_URL,
                "OLLAMA_MODELS": str(store),
                "OLLAMA_NO_CLOUD": "1",
                "OLLAMA_NOHISTORY": "1",
                "OLLAMA_NOPRUNE": "1",
                "OLLAMA_NUM_PARALLEL": "1",
                "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_MAX_QUEUE": "2",
                "OLLAMA_CONTEXT_LENGTH": "2048",
                "OLLAMA_KEEP_ALIVE": "60s",
                "TMPDIR": str(temporary),
                "CUDA_VISIBLE_DEVICES": "-1",
                "ROCR_VISIBLE_DEVICES": "-1",
            }
        )
        self._process_started_ns = time.time_ns()
        self.process = subprocess.Popen(
            [verified["binary"], "serve"],
            env=environment,
            cwd=self.root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ValueError("owned runtime exited during startup")
            try:
                version = self._request("/api/version")
                if version.get("version") != RUNTIME_VERSION:
                    raise ValueError("running Ollama version differs from verified pin")
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise ValueError("owned runtime startup exceeded deadline")
        if self.process.poll() is not None:
            raise ValueError("owned process exited before readiness verification")
        self._capture_new_keys()
        self.receipt["ephemeral_keys_created"] = bool(self._new_keys)
        model_file = temporary / "Modelfile"
        model_file.write_text(
            f"FROM {json.dumps(verified['weights'])}\n"
            "PARAMETER num_ctx 2048\nPARAMETER num_predict 192\n"
            "PARAMETER temperature 0\nPARAMETER seed 78\n"
        )
        created = subprocess.run(
            [verified["binary"], "create", MODEL_NAME, "-f", str(model_file)],
            cwd=self.root,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        if created.returncode:
            raise ValueError("verified GGUF import failed")
        manifest_path = (
            store / "manifests-v2" / "ollama.com" / "library" / "project100-qwen078" / "latest"
        )
        # Ollama v0.40 manifests are links to content-addressed blobs inside this store.
        manifest_blob = manifest_path.resolve(strict=True)
        if manifest_blob.parent != (store / "blobs").resolve() or not manifest_blob.name.startswith(
            "sha256-"
        ):
            raise ValueError("imported manifest link escaped its owned content-addressed store")
        safe_path(manifest_blob)
        if manifest_blob.stat().st_size > 65536:
            raise ValueError("imported manifest exceeds size limit")
        manifest_bytes = manifest_blob.read_bytes()
        if manifest_blob.name != "sha256-" + hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError("imported manifest content address mismatch")
        manifest = json.loads(manifest_bytes)
        layers = [
            row
            for row in manifest["layers"]
            if row.get("mediaType") == "application/vnd.ollama.image.model"
        ]
        if len(layers) != 1 or layers[0].get("digest") != f"sha256:{WEIGHT_SHA256}":
            raise ValueError("imported model layer does not match verified GGUF")
        verify_file(store / "blobs" / f"sha256-{WEIGHT_SHA256}", WEIGHT_SHA256, WEIGHT_SIZE)
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        tags = self._request("/api/tags")
        models = [row for row in tags.get("models", []) if row.get("name") == MODEL_NAME]
        if (
            len(models) != 1
            or models[0].get("digest", "").removeprefix("sha256:") != manifest_digest
        ):
            raise ValueError("runtime model inventory differs from imported manifest")
        details = self._request("/api/show", {"model": MODEL_NAME})
        if details.get("details", {}).get("quantization_level") != "Q4_K_M":
            raise ValueError("imported model quantization mismatch")
        self.receipt.update(
            ready=True,
            imported_manifest_sha256=manifest_digest,
            quantization="Q4_K_M",
            model=MODEL_NAME,
            tokenizer="Qwen2 embedded GGUF, covered by verified weight hash",
            configuration={
                "context": 2048,
                "parallel": 1,
                "cloud": False,
                "raw_prompts_logged": False,
            },
        )
        environment.update(
            {
                "PROJECT100_OLLAMA_URL": BASE_URL,
                "PROJECT100_OLLAMA_MODEL": MODEL_NAME,
                "PROJECT100_OLLAMA_DIGEST": manifest_digest,
            }
        )
        return environment

    def stop(self) -> dict:
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
            # An owned child runner may outlive the parent briefly; stop only this session.
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 3
        while self.process is not None and not port_closed() and time.monotonic() < deadline:
            time.sleep(0.05)
        # Also account for keys created during a failed startup, before readiness.
        self._capture_new_keys()
        self.receipt["ephemeral_keys_created"] = bool(self._new_keys)
        removed = []
        for path, original in self._new_keys.items():
            if path.exists() and not path.is_symlink():
                current = path.stat()
                if (
                    stat.S_ISREG(current.st_mode)
                    and (current.st_dev, current.st_ino, current.st_mtime_ns) == original
                ):
                    path.unlink()
                    removed.append(path)
        if self._key_directory_new and self._new_keys:
            directory = next(iter(self._new_keys)).parent
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        self.receipt["cleanup"] = {
            "owned_process_exited": self.process is None or self.process.poll() is not None,
            "owned_listener_closed": port_closed() if self.process is not None else None,
            "ephemeral_keys_removed": len(removed) == len(self._new_keys),
            "existing_local_keys_changed": False,
        }
        return self.receipt

    def write_receipt(self) -> None:
        destination = safe_path(self.root / "evidence" / "runtime-lifecycle.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.receipt, indent=2) + "\n")
