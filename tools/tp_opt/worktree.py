"""Git worktree sandbox isolation and file-locked physical GPU leases for ``tp-opt``."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any


class FileGpuLease:
    """Advisory ``flock``-backed exclusive lease over a physical GPU index.

    Guarantees two concurrent optimization workers never contaminate each
    other's benchmark timings on the same GPU.  Releases automatically on
    context exit or process crash (OS closes the locked descriptor).
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        lease_dir: str | Path = "/tmp/tp_opt_gpu_leases",
        timeout_seconds: float = 30.0,
        owner: str = "tp-opt",
    ) -> None:
        self.device_index = int(device_index)
        self.lease_dir = Path(lease_dir)
        self.timeout_seconds = float(timeout_seconds)
        self.owner = str(owner)
        self.lease_path = self.lease_dir / f"gpu_{self.device_index}.lock"
        self._fd: int | None = None
        self.metadata: dict[str, Any] = {}

    def acquire(self) -> dict[str, Any]:
        self.lease_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lease_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise TimeoutError(
                        f"timed out waiting {self.timeout_seconds}s for GPU {self.device_index} lease"
                    )
                time.sleep(0.05)
        self._fd = fd
        self.metadata = {
            "device_index": self.device_index,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "owner": self.owner,
            "acquired_at": time.time(),
            "lease_path": str(self.lease_path),
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(self.metadata, sort_keys=True) + "\n").encode("utf-8"))
        return dict(self.metadata)

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> FileGpuLease:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


class GitWorktreeSandbox:
    """Ephemeral detached ``git worktree`` for isolated candidate experimentation.

    Ensures speculative kernel edits never dirty the primary checkout; clean
    removal runs automatically on exit.
    """

    def __init__(
        self,
        repo_root: str | Path,
        worktree_path: str | Path,
        *,
        ref: str = "HEAD",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.worktree_path = Path(worktree_path).resolve()
        self.ref = ref
        self._created = False

    def create(self) -> Path:
        self.worktree_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(self.repo_root),
                "worktree",
                "add",
                "--detach",
                str(self.worktree_path),
                self.ref,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")
        self._created = True
        return self.worktree_path

    def remove(self) -> None:
        if not self._created:
            return
        subprocess.run(
            [
                "git",
                "-C",
                str(self.repo_root),
                "worktree",
                "remove",
                "--force",
                str(self.worktree_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self._created = False

    def __enter__(self) -> Path:
        return self.create()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.remove()
        return False


__all__ = [
    "FileGpuLease",
    "GitWorktreeSandbox",
]
