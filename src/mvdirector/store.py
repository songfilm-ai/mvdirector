# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Persistence seams: where project state and finished assets live.

The pipeline always works on a local *workspace* folder, because ffmpeg, OpenCV and ComfyUI
uploads need real files. Two small interfaces decide what happens around that folder:

- `StateStore` owns the two JSON documents (analysis, manifest) and the single-writer lock.
  `LocalStateStore` uses local files and a PID lock; custom implementations can provide alternative
  persistence and locking.
- `AssetStorage` synchronizes the workspace with external storage. `LocalAssetStorage` is a no-op
  because the local workspace already is the storage.

`Project.save_manifest` calls `AssetStorage.push` before the state is written, so a stored
manifest never points at an asset that was not published. `Project` also stamps
`manifest.updated_at`, so a `StateStore` only has to persist what it is given.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from mvdirector.config import CONFIG_FILENAME
from mvdirector.errors import ConfigError, ProjectLocked
from mvdirector.models import Analysis, Manifest, utc_now

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_LOCK_TTL_SECONDS = 7200.0
_LOCK_HEARTBEAT_TTL_SECONDS = 300.0
_LOCK_HEARTBEAT_INTERVAL_SECONDS = 60.0


def _parse_iso_timestamp(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


@runtime_checkable
class StateStore(Protocol):
    """Analysis and manifest persistence plus the single-writer lock."""

    def load_analysis(self) -> Analysis:
        """Return the stored analysis, or raise `ConfigError` if there is none."""

    def save_analysis(self, analysis: Analysis) -> None:
        """Persist ``analysis`` to the store."""

    def load_manifest(self) -> Manifest:
        """Return the stored manifest, or raise `ConfigError` if there is none."""

    def save_manifest(self, manifest: Manifest) -> None:
        """Persist ``manifest`` to the store."""

    def has_manifest(self) -> bool:
        """Return True if a manifest has been saved."""

    @property
    def project_id(self) -> str:
        """Stable identity that namespaces ComfyUI uploads, or "" to derive one from the config.

        It must survive across workers and workspace copies. A store whose workspace is
        recreated for every job should return its own id (a database key), otherwise each job
        re-uploads its inputs into a new, never-cleaned subfolder.
        """

    @property
    def is_locked(self) -> bool:
        """True while another writer holds the lock."""

    def lock(self) -> AbstractContextManager[None]:
        """Context manager granting exclusive write access, or raising `ProjectLocked`.

        Implementations shared between workers must expire or reclaim a lock whose holder died
        (a lease with a heartbeat or TTL). Otherwise one crashed worker blocks the project
        forever. The local store does this by probing the holder's PID.
        """


@runtime_checkable
class AssetStorage(Protocol):
    """Moves the local workspace to and from durable storage."""

    def pull(self) -> None:
        """Make inputs and earlier assets available in the workspace before a run."""

    def push(self) -> None:
        """Publish new or changed workspace files. Must be safe to call repeatedly."""


class LocalAssetStorage:
    """The workspace is the storage, so there is nothing to move."""

    def pull(self) -> None:
        return None

    def push(self) -> None:
        return None


class LocalStateStore:
    """Files in the project folder, guarded by a PID lock that only sees this machine."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def analysis_path(self) -> Path:
        return self.root / "analysis.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def lock_path(self) -> Path:
        return self.root / ".run.lock"

    def load_analysis(self) -> Analysis:
        return _load_model(self.analysis_path, Analysis, "Run `mvd analyze` first.")

    def save_analysis(self, analysis: Analysis) -> None:
        atomic_write(self.analysis_path, analysis.model_dump_json(indent=2))

    def load_manifest(self) -> Manifest:
        return _load_model(self.manifest_path, Manifest, "Run `mvd plan` first.")

    def save_manifest(self, manifest: Manifest) -> None:
        atomic_write(self.manifest_path, manifest.model_dump_json(indent=2))

    def has_manifest(self) -> bool:
        return self.manifest_path.exists()

    @property
    def project_id(self) -> str:
        """A random id persisted in `.mvd_id`, so copying the folder keeps the identity."""
        id_file = self.root / ".mvd_id"
        with suppress(OSError, UnicodeDecodeError):
            # Read-only or transient filesystem errors, or a corrupted (non-UTF-8) id file, fall
            # back to deriving an id from config; undecodable bytes used to crash every command.
            if id_file.is_file():
                return id_file.read_text(encoding="utf-8").strip()
            if (self.root / CONFIG_FILENAME).is_file():
                token = uuid.uuid4().hex[:16]
                atomic_write(id_file, token + "\n")
                return token
        return ""

    @property
    def is_locked(self) -> bool:
        self._clear_stale_lock()
        return self.lock_path.exists()

    @property
    def _reclaim_path(self) -> Path:
        return self.root / ".run.lock.reclaim"

    @property
    def _heartbeat_path(self) -> Path:
        return self.root / ".run.lock.heartbeat"

    @staticmethod
    def _is_stale_lock_info(
        info: object,
        *,
        ttl_seconds: float = _LOCK_TTL_SECONDS,
        heartbeat_ttl_seconds: float = _LOCK_HEARTBEAT_TTL_SECONDS,
        now: float | None = None,
    ) -> bool:
        if not isinstance(info, dict):
            return False
        pid = info.get("pid")
        host = info.get("host")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return False
        # Probe PID liveness when the lock was written on this machine. A live non-init PID on
        # the same host is never stolen on wall-clock heartbeat expiry (e.g. after laptop sleep);
        # PID 1 in containers and remote-host locks use the heartbeat/started TTL below.
        if host is None or host == socket.gethostname():
            if not _pid_is_alive(pid):
                return True
            if pid > 1:
                return False
        current_time = time.time() if now is None else now
        heartbeat_ts = _parse_iso_timestamp(info.get("heartbeat"))
        if heartbeat_ts is not None:
            return (current_time - heartbeat_ts) > heartbeat_ttl_seconds
        started_ts = _parse_iso_timestamp(info.get("started"))
        return bool(started_ts is not None and (current_time - started_ts) > ttl_seconds)

    def _read_lock_info_with_heartbeat(self) -> dict[str, Any] | None:
        info = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            return None
        token = info.get("token")
        if isinstance(token, str) and token:
            with suppress(OSError, ValueError, RecursionError):
                hb = json.loads(self._heartbeat_path.read_text(encoding="utf-8"))
                if (
                    isinstance(hb, dict)
                    and hb.get("token") == token
                    and isinstance(hb.get("heartbeat"), str)
                ):
                    return {**info, "heartbeat": hb["heartbeat"]}
        return info

    def _unlink_matching_heartbeat(self, expected_token: object) -> None:
        if not isinstance(expected_token, str) or not expected_token:
            return
        with suppress(OSError, ValueError, RecursionError):
            hb = json.loads(self._heartbeat_path.read_text(encoding="utf-8"))
            if isinstance(hb, dict) and hb.get("token") == expected_token:
                self._heartbeat_path.unlink(missing_ok=True)

    def _clear_stale_lock(self) -> bool:
        """Remove a lock file left behind by a dead process or expired lease without races."""
        try:
            st_before = self.lock_path.stat()
            info = self._read_lock_info_with_heartbeat()
        except (OSError, ValueError, RecursionError):
            return False
        if not self._is_stale_lock_info(info):
            return False

        # Serialize concurrent stale-lock reclaimers so a second reclaimer cannot unlink a live
        # lock newly created by the winner.
        reclaim_fd: int | None = None
        try:
            reclaim_fd = os.open(self._reclaim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            with suppress(OSError):
                # Reclaim marker may have been removed concurrently by the winning reclaimer.
                if time.time() - self._reclaim_path.stat().st_mtime > 30.0:
                    self._reclaim_path.unlink(missing_ok=True)
            return False
        except OSError:
            return False
        try:
            os.close(reclaim_fd)
            reclaim_fd = None
            try:
                st_now = self.lock_path.stat()
                if (st_now.st_dev, st_now.st_ino) != (st_before.st_dev, st_before.st_ino):
                    return False
                now_info = self._read_lock_info_with_heartbeat()
            except (OSError, ValueError, RecursionError):
                return False
            if not self._is_stale_lock_info(now_info):
                return False
            if isinstance(now_info, dict):
                self._unlink_matching_heartbeat(now_info.get("token"))
            self.lock_path.unlink(missing_ok=True)
            return True
        finally:
            if reclaim_fd is not None:
                os.close(reclaim_fd)
            self._reclaim_path.unlink(missing_ok=True)

    def _acquire_lock_file(self, payload: str) -> tuple[int, int] | None:
        """Create ``.run.lock`` atomically with ``payload`` already written (no 0-byte window)."""
        self.root.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(dir=self.root, prefix=".run.lock.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            tmp_stat = tmp_path.stat()
            try:
                os.link(tmp_path, self.lock_path)
                return (tmp_stat.st_dev, tmp_stat.st_ino)
            except OSError as exc:
                if exc.errno == errno.EEXIST:
                    raise FileExistsError from exc
                if exc.errno not in (errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
        finally:
            tmp_path.unlink(missing_ok=True)

        # Fallback for filesystems that disallow hard links.
        fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            st = self.lock_path.stat()
            return (st.st_dev, st.st_ino)
        except BaseException:
            self.lock_path.unlink(missing_ok=True)
            raise

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Guard long-running writers so two processes never overwrite the manifest."""
        token = uuid.uuid4().hex[:12]
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started": utc_now(),
                "token": token,
            }
        )
        owner_id: tuple[int, int] | None = None
        for attempt in range(2):
            try:
                owner_id = self._acquire_lock_file(payload)
                break
            except FileExistsError as exc:
                if attempt == 0 and self._clear_stale_lock():
                    continue
                raise ProjectLocked(
                    f"Another run holds {self.lock_path}. If no run is active, delete the file."
                ) from exc

        def _write_heartbeat() -> None:
            if owner_id is not None:
                st = self.lock_path.stat()
                if (st.st_dev, st.st_ino) != owner_id:
                    return
            atomic_write(
                self._heartbeat_path,
                json.dumps({"token": token, "heartbeat": utc_now()}),
            )

        with suppress(OSError):
            _write_heartbeat()

        stop_heartbeat = threading.Event()

        def _heartbeat_loop() -> None:
            while not stop_heartbeat.wait(timeout=_LOCK_HEARTBEAT_INTERVAL_SECONDS):
                with suppress(OSError):
                    _write_heartbeat()

        hb_thread = threading.Thread(
            target=_heartbeat_loop,
            name=f"mvd-lock-hb-{token[:6]}",
            daemon=True,
        )
        hb_thread.start()
        try:
            yield
        finally:
            stop_heartbeat.set()
            hb_thread.join(timeout=1.0)
            with suppress(OSError):
                # Best-effort lock release; unlink matching heartbeat while still holding .run.lock
                # so a newly arriving lock owner's heartbeat file cannot be unlinked by mistake.
                if owner_id is None:
                    self._unlink_matching_heartbeat(token)
                    self.lock_path.unlink(missing_ok=True)
                else:
                    st = self.lock_path.stat()
                    if (st.st_dev, st.st_ino) == owner_id:
                        self._unlink_matching_heartbeat(token)
                        self.lock_path.unlink(missing_ok=True)


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _load_model(path: Path, model: type[_ModelT], hint: str) -> _ModelT:
    if not path.is_file():
        raise ConfigError(f"{path.name} not found in {path.parent}. {hint}")
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path} does not match the expected schema:\n{exc}") from exc


def path_is_file(path: Path) -> bool:
    """``Path.is_file()`` that answers False for an unusable path instead of raising.

    ``is_file()`` swallows only a short list of errnos (ENOENT, ENOTDIR, EBADF, ELOOP), so a path
    the OS rejects outright still propagates ``OSError`` — most easily an over-long component,
    which raises ENAMETOOLONG. Callers testing a path that came from a user or an MCP client
    want "no such file" there, not a traceback.
    """
    try:
        return path.is_file()
    except OSError:
        return False


def atomic_write(path: Path, text: str) -> None:
    """Write via a temp file and rename so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
