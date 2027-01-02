"""Detached async job queue (`--detach` / `job_status`).

Jobs snapshot frozen `version: 1` scene steps plus expanded pipeline calls into
`$NULLMESH_HOME/jobs/<job_id>/request.json`, so later `--scene` or macro edits
never race with running renders.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .registry import NullMeshError

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
LOG_TAIL_BYTES = 4096
QUEUED_STARTUP_GRACE_S = 5.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _jobs_root() -> Path:
    from .dsl import nullmesh_home

    return nullmesh_home() / "jobs"


def _status_lock(jdir: Path):
    from .dsl import _advisory_lock

    return _advisory_lock(jdir / "status.lock")


def validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise NullMeshError("job_id must be 1-64 letters, digits, _ or -")
    return job_id


def job_dir(job_id: str) -> Path:
    valid = validate_job_id(job_id)
    return _jobs_root() / valid


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tmp:
            tmp_path = tmp.name
            json.dump(payload, tmp, indent=1)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_pid(path: Path, pid: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(f"{int(pid)}\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_CHILDREN: list[subprocess.Popen] = []
_CHILDREN_LOCK = threading.Lock()


def _reap_children() -> None:
    """Reap finished detached child handles in long-lived parents (e.g. MCP server)."""
    with _CHILDREN_LOCK:
        alive: list[subprocess.Popen] = []
        for proc in _CHILDREN:
            if proc.poll() is None:
                alive.append(proc)
        _CHILDREN[:] = alive


def _read_pid_file(path: Path) -> int | str | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


def _read_log_tail(log_path: Path, max_bytes: int = LOG_TAIL_BYTES) -> str:
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    # On Linux, a zombie awaiting wait() still answers signal 0; treat 'Z' as dead.
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        stat_txt = stat_path.read_text(encoding="utf-8")
        rparen = stat_txt.rfind(")")
        if rparen != -1:
            fields = stat_txt[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        pass
    return True


def _pid_matches_job(pid: int, job_id: str | None) -> bool:
    """Defeat PID reuse on Linux when /proc/<pid>/cmdline belongs to a different nullmesh job."""
    if job_id is None or os.name == "nt":
        return True
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        raw_cmd = cmdline_path.read_bytes()
        if raw_cmd and b"nullmesh.jobs" in raw_cmd and job_id.encode("utf-8") not in raw_cmd:
            return False
    except OSError:
        pass
    return True


def submit_job(
    scene_id: str | None,
    steps: list[str],
    pipeline: str,
    assertions: list[str] | None = None,
    units: str = "m",
    expanded_pipeline: list[str] | None = None,
) -> dict:
    _reap_children()
    job_id = uuid.uuid4().hex[:16]
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=False)

    request_path = jdir / "request.json"
    status_path = jdir / "status.json"
    log_path = jdir / "worker.log"
    pid_path = jdir / "worker.pid"
    created_at = _now_iso()
    cwd = os.getcwd()

    request = {
        "version": 1,
        "job_id": job_id,
        "scene_id": scene_id,
        "units": units,
        "steps": list(steps),
        "pipeline": pipeline,
        "expanded_pipeline": list(expanded_pipeline) if expanded_pipeline is not None else None,
        "assertions": list(assertions) if assertions is not None else None,
        "created_at": created_at,
        "cwd": cwd,
    }
    _atomic_write_json(request_path, request)

    status = {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "progress": {"frame": 0, "total": 0, "pct": 0.0},
        "pid": None,
        "created_at": created_at,
        "started_at": None,
        "finished_at": None,
        "result": None,
        "error": None,
        "log_path": str(log_path),
        "status_path": str(status_path),
    }
    _atomic_write_json(status_path, status)

    env = os.environ.copy()
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
        "cwd": cwd,
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    try:
        with log_path.open("ab") as log_fh:
            proc = subprocess.Popen(
                [sys.executable, "-m", "nullmesh.jobs", "--run", job_id],
                stdout=log_fh,
                stderr=log_fh,
                **popen_kwargs,
            )
    except OSError as e:
        status["status"] = "failed"
        status["finished_at"] = _now_iso()
        status["error"] = f"failed to spawn worker: {e}"
        try:
            _atomic_write_json(status_path, status)
        except OSError:
            pass
        raise NullMeshError(f"failed to start detached job '{job_id}': {e}") from None

    with _CHILDREN_LOCK:
        _CHILDREN.append(proc)
    # Write worker PID to a separate file so parent never clobbers a fast child's status.json.
    _atomic_write_pid(pid_path, proc.pid)

    return {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "log_path": str(log_path),
        "status_path": str(status_path),
    }


def _mark_job_failed(
    status_path: Path,
    log_path: Path,
    data: dict,
    message: str,
    pid_path: Path | None = None,
    job_id: str | None = None,
) -> dict:
    with _status_lock(status_path.parent):
        # Re-read status.json under lock to prevent TOCTOU clobbering a finished/active worker.
        try:
            fresh = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(fresh, dict):
                if fresh.get("status") not in ("queued", "running"):
                    return fresh
                fresh_pid = fresh.get("pid")
                if fresh_pid is None and pid_path is not None:
                    fresh_pid = _read_pid_file(pid_path)
                if isinstance(fresh_pid, int) and not isinstance(fresh_pid, bool) and fresh_pid > 0:
                    if _pid_alive(fresh_pid) and _pid_matches_job(fresh_pid, job_id):
                        return fresh
                data = fresh
        except (OSError, ValueError):
            pass

        tail = _read_log_tail(log_path)
        detail = f"{message}\n{tail}" if tail else message
        data["status"] = "failed"
        data["finished_at"] = _now_iso()
        data["error"] = detail
        data["log_tail"] = tail
        _atomic_write_json(status_path, data)
        return data


def job_status(job_id: str) -> dict:
    _reap_children()
    jdir = job_dir(job_id)
    status_path = jdir / "status.json"
    log_path = jdir / "worker.log"
    pid_path = jdir / "worker.pid"
    if not status_path.is_file():
        raise NullMeshError(f"unknown job '{job_id}'")
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise NullMeshError(f"cannot read status for job '{job_id}': {e}") from None

    st = data.get("status")
    if st in ("running", "queued"):
        pid = data.get("pid")
        if pid is None and st == "queued":
            pid = _read_pid_file(pid_path)
        if pid is not None:
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                data = _mark_job_failed(
                    status_path,
                    log_path,
                    data,
                    f"worker process {pid!r} is no longer running",
                    pid_path=pid_path,
                    job_id=job_id,
                )
            elif not (_pid_alive(pid) and _pid_matches_job(pid, job_id)):
                data = _mark_job_failed(
                    status_path,
                    log_path,
                    data,
                    f"worker process {pid} is no longer running",
                    pid_path=pid_path,
                    job_id=job_id,
                )
        elif st == "running":
            data = _mark_job_failed(
                status_path,
                log_path,
                data,
                f"worker process {pid!r} is no longer running",
                pid_path=pid_path,
                job_id=job_id,
            )
        elif st == "queued":
            created_dt = _parse_iso_utc(data.get("created_at"))
            age_s = (
                (datetime.now(timezone.utc) - created_dt).total_seconds()
                if created_dt is not None
                else QUEUED_STARTUP_GRACE_S
            )
            if age_s >= QUEUED_STARTUP_GRACE_S:
                data = _mark_job_failed(
                    status_path,
                    log_path,
                    data,
                    "queued worker process has no recorded pid past startup grace period",
                    pid_path=pid_path,
                    job_id=job_id,
                )

    data.setdefault("ok", True)
    data.setdefault("log_path", str(log_path))
    data.setdefault("status_path", str(status_path))
    return data


def _run_job(job_id: str) -> int:
    from .dsl import PipelineError, Session, State

    jdir = job_dir(job_id)
    request_path = jdir / "request.json"
    status_path = jdir / "status.json"
    log_path = jdir / "worker.log"

    status = {
        "ok": True,
        "job_id": job_id,
        "status": "running",
        "progress": {"frame": 0, "total": 0, "pct": 0.0},
        "pid": os.getpid(),
        "created_at": None,
        "started_at": _now_iso(),
        "finished_at": None,
        "result": None,
        "error": None,
        "log_path": str(log_path),
        "status_path": str(status_path),
    }

    def _write_status() -> None:
        with _status_lock(jdir):
            _atomic_write_json(status_path, status)

    def progress_cb(frame: int, total: int) -> None:
        safe_total = max(1, int(total))
        pct = round(100.0 * int(frame) / safe_total, 1)
        status["progress"] = {"frame": int(frame), "total": int(total), "pct": pct}
        _write_status()

    try:
        if not request_path.is_file():
            raise NullMeshError(f"missing request.json for job '{job_id}'")
        request = json.loads(request_path.read_text(encoding="utf-8"))
        status["created_at"] = request.get("created_at")
        _write_status()

        req_cwd = request.get("cwd")
        if req_cwd and Path(req_cwd).is_dir():
            os.chdir(req_cwd)

        # Replay frozen steps strictly in-memory so concurrent `--scene` edits never race.
        session = Session(scene_id=None)
        frozen_steps = list(request.get("steps") or [])
        state = State(frozen_steps)
        if not frozen_steps and request.get("units") in ("mm", "cm", "m"):
            state.units = request["units"]
        state.progress_cb = progress_cb
        session.state = state

        expanded = request.get("expanded_pipeline")
        pipeline = " | ".join(expanded) if expanded else request["pipeline"]
        result = session.eval(pipeline, assertions=request.get("assertions"))

        status["finished_at"] = _now_iso()
        status["result"] = result
        if result.get("ok"):
            status["status"] = "done"
            status["error"] = None
            _write_status()
            return 0
        status["status"] = "failed"
        status["error"] = result.get("error") or "job failed"
        _write_status()
        return 1
    except (PipelineError, NullMeshError, Exception) as e:
        traceback.print_exc()
        status["finished_at"] = _now_iso()
        status["status"] = "failed"
        status["error"] = str(e)
        _write_status()
        return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nullmesh.jobs", description="NullMesh detached job worker")
    parser.add_argument("--run", dest="job_id", required=True, help="job id to execute")
    args = parser.parse_args(argv)
    return _run_job(args.job_id)


if __name__ == "__main__":
    sys.exit(main())
