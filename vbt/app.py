"""FastAPI backend for Lift Telemetry Studio.

Handlers are plain ``def`` so blocking analysis work runs in the threadpool.
Sibling modules are imported lazily to keep start-up fast.

Sibling call contracts relied on here:
  ingest(sensor_path, log_path, **options) -> session id, session path, or dict with an id
  pipeline.run(sid), pipeline.load_session(sid), pipeline.logged_sets(sid)
  import_workouts_file(path, default_unit=...) -> workouts
  save_imported_workouts(workouts), export_workouts(workouts, fmt) -> str | bytes | dict
  calibrate_from_window(sid, t_start, t_end, name, reps, muscles=...)
"""

import argparse
import dataclasses
import json
import logging
import math
import os
import re
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
TIMELINE_POINTS = 2000
TRACE_POINTS = 400
SID_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
EXPORT_TYPES = {"csv": "text/csv", "json": "application/json", "xml": "application/xml"}

app = FastAPI(title="Lift Telemetry Studio")
_write_lock = threading.Lock()

try:
    from vbt.mcp_server import mount_mcp_http

    mount_mcp_http(app)
except Exception:
    log.warning("MCP endpoint /mcp is unavailable", exc_info=True)


# --------------------------------------------------------------------------
# Serialization and errors
# --------------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """Convert numpy, dataclass and path values to strict JSON (NaN/inf -> null)."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, BaseModel):
        return _clean(value.model_dump())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _clean(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _json(value: Any, **kwargs: Any) -> JSONResponse:
    return JSONResponse(_clean(value), **kwargs)


@app.exception_handler(ValueError)
def _bad_value(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse({"detail": str(exc) or "Invalid value"}, status_code=400)


@app.exception_handler(FileNotFoundError)
def _missing_file(_: Request, exc: FileNotFoundError) -> JSONResponse:
    log.info("Missing file: %s", exc)
    return JSONResponse({"detail": "Required file not found"}, status_code=404)


# --------------------------------------------------------------------------
# Session storage helpers
# --------------------------------------------------------------------------


def _check_sid(sid: str) -> str:
    if not SID_RE.fullmatch(sid):
        raise HTTPException(400, "Invalid session id")
    return sid


def _session_dir(sid: str) -> Path:
    from vbt.pipeline import SESSIONS

    path = Path(SESSIONS) / _check_sid(sid)
    if not path.is_dir():
        raise HTTPException(404, f"Session '{sid}' not found")
    return path


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, ValueError):
        log.warning("Unreadable JSON file: %s", path, exc_info=True)
        return default


def _read_dict(path: Path) -> dict[str, Any]:
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def _read_sets(path: Path) -> dict[str, Any]:
    """Read sets.json, accepting either a bare list or a {source, sets} object."""
    data = _read_json(path / "sets.json")
    if isinstance(data, list):
        return {"sets": data}
    return data if isinstance(data, dict) else {}


def _atomic_write(path: Path, content: bytes) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _dict_items(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _scan_sessions() -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Return (listing entry, analyzed sets) for each session, newest first."""
    from vbt.pipeline import SESSIONS

    root = Path(SESSIONS)
    if not root.is_dir():
        return []
    found = []
    for path in root.iterdir():
        if not path.is_dir() or not SID_RE.fullmatch(path.name):
            continue
        meta = _read_dict(path / "meta.json")
        analysis = _read_dict(path / "analysis.json")
        windows = _read_sets(path)
        sets = _dict_items(analysis.get("sets"))
        entry = {
            "id": path.name,
            "meta": meta or analysis.get("meta") or {},
            "summary": analysis.get("summary") or {},
            "source": windows.get("source") or analysis.get("source"),
            "n_sets": len(sets) or len(_dict_items(windows.get("sets"))),
            "analyzed": bool(analysis),
        }
        found.append((entry, sets))

    def sort_key(item: tuple[dict[str, Any], Any]) -> tuple[str, str]:
        meta = item[0]["meta"]
        when = meta.get("date") or meta.get("start") or "" if isinstance(meta, dict) else ""
        return str(when), item[0]["id"]

    return sorted(found, key=sort_key, reverse=True)


def _number(row: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = row.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return 0.0


# --------------------------------------------------------------------------
# Timeline helpers
# --------------------------------------------------------------------------


def _columns(obj: Any, depth: int = 0) -> dict[str, np.ndarray]:
    """Find equal-length numeric columns in a frame, mapping, tuple or object."""
    if obj is None or depth > 3 or isinstance(obj, (str, bytes, int, float, Path)):
        return {}
    if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
        items = {str(c): obj[c] for c in obj.columns}
    elif isinstance(obj, Mapping):
        items = {str(k): v for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 16:
            return {}
        return max((_columns(v, depth + 1) for v in obj), key=len, default={})
    elif hasattr(obj, "__dict__"):
        items = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    else:
        return {}

    found: dict[str, np.ndarray] = {}
    for name, value in items.items():
        if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__len__"):
            continue
        try:
            array = np.asarray(value)
        except (TypeError, ValueError):
            continue
        if array.dtype.kind not in "fiu" or len(array) < 2:
            continue
        if array.ndim == 1:
            found[name] = array
        elif array.ndim == 2 and array.shape[1] <= 4:
            for i in range(array.shape[1]):
                found[f"{name}_{'xyzw'[i]}"] = array[:, i]
    if found:
        lengths = [len(a) for a in found.values()]
        common = max(set(lengths), key=lambda n: (lengths.count(n), n))
        return {k: a for k, a in found.items() if len(a) == common}
    return max((_columns(v, depth + 1) for v in items.values()), key=len, default={})


def _downsample(columns: dict[str, np.ndarray], limit: int) -> dict[str, list[Any]]:
    if not columns:
        return {}
    size = len(next(iter(columns.values())))
    step = max(1, math.ceil(size / limit))
    return {name: array[::step].tolist() for name, array in columns.items()}


def _thin_trace(trace: Any) -> Any:
    if isinstance(trace, list):
        return trace[:: max(1, math.ceil(len(trace) / TRACE_POINTS))]
    return _downsample(_columns(trace), TRACE_POINTS) or trace


def _timeline(sid: str, analysis: dict[str, Any]) -> Any:
    stored = analysis.get("timeline")
    if isinstance(stored, list) and stored:
        return stored[:: max(1, math.ceil(len(stored) / TIMELINE_POINTS))]
    columns = _columns(stored)
    if not columns:
        try:
            from vbt.pipeline import load_session

            columns = _columns(load_session(sid))
        except Exception:
            log.warning("Timeline unavailable for session %s", sid, exc_info=True)
    return _downsample(columns, TIMELINE_POINTS) or None


def _traces(analysis: dict[str, Any]) -> dict[str, Any]:
    stored = analysis.get("traces")
    if isinstance(stored, dict):
        pairs = list(stored.items())
    elif isinstance(stored, list):
        pairs = list(enumerate(stored))
    else:
        pairs = [(i, s.get("trace")) for i, s in enumerate(_dict_items(analysis.get("sets")))]
    return {str(key): _thin_trace(trace) for key, trace in pairs if trace}


# --------------------------------------------------------------------------
# Upload helpers
# --------------------------------------------------------------------------


@contextmanager
def _uploads(*files: UploadFile) -> Iterator[list[Path]]:
    """Save uploads in a temporary directory, retaining their safe base names."""
    with tempfile.TemporaryDirectory(prefix="vbt-") as root:
        paths = []
        for index, upload in enumerate(files):
            base = (upload.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
            name = re.sub(r"[^\w.\- ]", "_", base)[-120:].lstrip(".") or "upload"
            folder = Path(root) / str(index)
            folder.mkdir()
            target = folder / name
            written = 0
            with target.open("wb") as handle:
                while chunk := upload.file.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"{name} exceeds the upload limit")
                    handle.write(chunk)
            if not written:
                raise HTTPException(400, f"{name} is empty")
            paths.append(target)
        yield paths


def _result_sid(result: Any, fallback: str | None) -> str:
    if isinstance(result, Mapping):
        result = result.get("session_id") or result.get("sid") or result.get("id")
    elif isinstance(result, tuple) and result:
        result = result[0]
    if isinstance(result, Path):
        result = result.name
    sid = result if isinstance(result, str) and result else fallback
    if not sid:
        raise HTTPException(500, "Ingest did not return a session id")
    return _check_sid(Path(sid).name)


def _workout_summary(workouts: Any) -> Any:
    if isinstance(workouts, Mapping):
        if workouts.get("summary"):
            return workouts["summary"]
        workouts = workouts.get("workouts", workouts.get("sets", []))
    return {"count": len(workouts) if hasattr(workouts, "__len__") else None}


# --------------------------------------------------------------------------
# Request bodies
# --------------------------------------------------------------------------


class SetsBody(BaseModel):
    sets: list[dict[str, Any]]


class CalibrateBody(BaseModel):
    t_start: float = Field(allow_inf_nan=False)
    t_end: float = Field(allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    reps: int = Field(ge=1, le=200)
    muscles: list[str] | dict[str, float] | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "CalibrateBody":
        if self.t_end <= self.t_start:
            raise ValueError("t_end must be greater than t_start")
        return self


class OverrideBody(BaseModel):
    muscle: str = Field(min_length=1)
    readiness_pct: float = Field(ge=0, le=100)
    note: str | None = None


class WorkoutBody(BaseModel):
    split: str | None = None
    equipment: str | list[str] | None = None
    n_exercises: int | None = Field(default=None, ge=1, le=30)


# --------------------------------------------------------------------------
# Pages and reports
# --------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    page = STATIC / "index.html"
    if not page.is_file():
        raise HTTPException(404, "Frontend not found")
    return FileResponse(page)


@app.get("/reports/{filename}")
def report(filename: str) -> FileResponse:
    from vbt.pipeline import REPORTS

    if filename != Path(filename).name or filename.startswith(".") or re.search(r"[\\:\x00]", filename):
        raise HTTPException(400, "Invalid report filename")
    root = Path(REPORTS).resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "Report not found")
    return FileResponse(path)


# --------------------------------------------------------------------------
# Overview and sessions
# --------------------------------------------------------------------------


@app.get("/api/overview")
def overview() -> JSONResponse:
    from vbt.planner import personal_records
    from vbt.recovery import body_map_svg, compute_recovery, muscle_balance_radar

    scanned = _scan_sessions()
    sessions = [entry for entry, _ in scanned]
    sets = [row for _, rows in scanned for row in rows]
    volume = sum(
        _number(s, "weight_kg", "load_kg") * _number(s, "reps", "n_reps", "rep_count") for s in sets
    )
    recovery = compute_recovery()
    return _json(
        {
            "kpis": {
                "sessions": len(sessions),
                "reviewed_sessions": sum(s["source"] == "reviewed" for s in sessions),
                "sets": len(sets),
                "reps": int(sum(_number(s, "reps", "n_reps", "rep_count") for s in sets)),
                "volume_kg": round(volume, 1),
            },
            "recovery": recovery,
            "body_map_svg": body_map_svg(recovery),
            "radar": muscle_balance_radar(days=30, metric="sets"),
            "prs": personal_records(),
            "sessions": sessions,
        }
    )


@app.get("/api/sessions")
def list_sessions() -> JSONResponse:
    return _json({"sessions": [entry for entry, _ in _scan_sessions()]})


@app.post("/api/sessions/ingest", status_code=201)
def ingest_session(
    sensor: Annotated[UploadFile, File()],
    log_file: Annotated[UploadFile, File(alias="log")],
    headphone: Annotated[UploadFile | None, File()] = None,
    superset: Annotated[str | None, Form()] = None,
    placement: Annotated[str | None, Form()] = None,
    units: Annotated[str | None, Form()] = None,
    session_id: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    from vbt.ingest import ingest
    from vbt.pipeline import run

    if session_id:
        _check_sid(session_id)
    options = {
        key: value
        for key, value in {
            "superset": superset,
            "placement": placement,
            "units": units,
            "session_id": session_id,
        }.items()
        if value
    }
    uploads = (sensor, log_file, headphone) if headphone is not None else (sensor, log_file)
    with _uploads(*uploads) as saved, _write_lock:
        sensor_path, log_path = saved[0], saved[1]
        if headphone is not None:
            options["headphone_src"] = saved[2]
        sid = _result_sid(ingest(sensor_path, log_path, **options), session_id)
        result = run(sid)
    return _json({"session_id": sid, "result": result}, status_code=201)


@app.get("/api/sessions/{sid}")
def get_session(sid: str) -> JSONResponse:
    path = _session_dir(sid)
    analysis = _read_dict(path / "analysis.json")
    windows = _read_sets(path)
    try:
        from vbt.pipeline import logged_sets

        logged = logged_sets(sid)
    except Exception:
        log.warning("Logged sets unavailable for session %s", sid, exc_info=True)
        logged = []
    sets = [{k: v for k, v in s.items() if k != "trace"} for s in _dict_items(analysis.get("sets"))]
    return _json(
        {
            "id": sid,
            "meta": _read_dict(path / "meta.json") or analysis.get("meta") or {},
            "summary": analysis.get("summary") or {},
            "source": windows.get("source"),
            "sets": sets,
            "windows": windows.get("sets") or [],
            "timeline": _timeline(sid, analysis),
            "traces": _traces(analysis),
            "logged_sets": logged,
        }
    )


@app.put("/api/sessions/{sid}/sets")
def update_sets(sid: str, body: SetsBody) -> JSONResponse:
    from vbt.pipeline import run

    path = _session_dir(sid)
    for number, row in enumerate(body.sets, 1):
        start, end = row.get("t_start"), row.get("t_end")
        if start is None and end is None:
            continue
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in (start, end)
        ):
            raise HTTPException(422, f"Set {number}: t_start and t_end must be finite numbers")
        if end <= start:
            raise HTTPException(422, f"Set {number}: t_end must be greater than t_start")

    target = path / "sets.json"
    with _write_lock:
        previous = target.read_bytes() if target.exists() else None
        payload = {**_read_sets(path), "source": "reviewed", "sets": body.sets}
        _atomic_write(target, json.dumps(_clean(payload), indent=2).encode("utf-8"))
        try:
            result = run(sid)
        except Exception:
            if previous is None:
                target.unlink(missing_ok=True)
            else:
                _atomic_write(target, previous)
            raise
    return _json({"session_id": sid, "source": "reviewed", "result": result})


@app.post("/api/sessions/{sid}/calibrate")
def calibrate(sid: str, body: CalibrateBody) -> JSONResponse:
    from vbt.calibrate import calibrate_from_window

    _session_dir(sid)
    options = {"muscles": body.muscles} if body.muscles else {}
    with _write_lock:
        result = calibrate_from_window(
            sid, body.t_start, body.t_end, body.name, body.reps, **options
        )
    return _json(result)


@app.get("/api/sessions/{sid}/shadow")
def shadow(sid: str) -> JSONResponse:
    data = _read_json(_session_dir(sid) / "shadow.json")
    if data is None:
        raise HTTPException(404, "No shadow analysis for this session")
    return _json(data)


# --------------------------------------------------------------------------
# Recovery and planning
# --------------------------------------------------------------------------


@app.get("/api/recovery")
def recovery_status() -> JSONResponse:
    from vbt.recovery import body_map_svg, compute_recovery

    recovery = compute_recovery()
    return _json({"recovery": recovery, "body_map_svg": body_map_svg(recovery)})


@app.post("/api/recovery/override")
def recovery_override(body: OverrideBody) -> JSONResponse:
    from vbt.recovery import compute_recovery, set_override

    options = {"note": body.note} if body.note else {}
    with _write_lock:
        result = set_override(body.muscle, body.readiness_pct, **options)
    return _json({"override": result, "recovery": compute_recovery()})


@app.get("/api/radar")
def radar(days: Annotated[int, Query(ge=1, le=3650)] = 30, metric: str = "sets") -> JSONResponse:
    from vbt.recovery import muscle_balance_radar

    return _json(muscle_balance_radar(days=days, metric=metric))


@app.get("/api/progression/{exercise:path}")
def progression(exercise: str) -> JSONResponse:
    from vbt.planner import progressive_overload

    try:
        result = progressive_overload(exercise)
    except LookupError as exc:
        raise HTTPException(404, f"No progression data for '{exercise}'") from exc
    if result is None:
        raise HTTPException(404, f"No progression data for '{exercise}'")
    return _json(result)


@app.get("/api/prs")
def prs() -> JSONResponse:
    from vbt.planner import personal_records

    return _json(personal_records())


@app.post("/api/workout/generate")
def workout(body: WorkoutBody) -> JSONResponse:
    from vbt.planner import generate_workout

    return _json(generate_workout(**body.model_dump(exclude_none=True)))


@app.get("/api/plates")
def plates(
    target_kg: Annotated[float, Query(gt=0, le=2000, allow_inf_nan=False)],
    bar_kg: Annotated[float, Query(ge=0, le=100, allow_inf_nan=False)] = 20,
    unit: Literal["kg", "lb"] = "kg",
) -> JSONResponse:
    from vbt.planner import plate_calculator

    return _json(plate_calculator(target_kg, bar_kg=bar_kg, unit=unit))


@app.get("/api/catalog")
def catalog(
    q: str = "",
    muscle: str | None = None,
    equipment: str | None = None,
    limit: Annotated[int, Query(ge=1, le=2000)] = 100,
) -> JSONResponse:
    from vbt.catalog import load_catalog, resolve_exercise, search_exercises

    results = search_exercises(q, muscle=muscle or None, equipment=equipment or None, limit=limit)
    resolved = None
    if q.strip():
        try:
            resolved = resolve_exercise(q)
        except (LookupError, ValueError):
            log.debug("No exact catalog match for %r", q)
    return _json({"total": len(load_catalog()), "resolved": resolved, "exercises": results})


# --------------------------------------------------------------------------
# Portability
# --------------------------------------------------------------------------


@app.post("/api/portability/import")
def import_history(
    file: Annotated[UploadFile, File()],
    default_unit: Annotated[Literal["kg", "lb"], Form()] = "kg",
) -> JSONResponse:
    from vbt.portability import import_workouts_file, save_imported_workouts

    with _uploads(file) as (path,):
        workouts = import_workouts_file(path, default_unit=default_unit)
        with _write_lock:
            saved = save_imported_workouts(workouts)
    return _json({"summary": _workout_summary(workouts), "saved": saved})


@app.post("/api/portability/convert")
def convert_history(
    file: Annotated[UploadFile, File()],
    fmt: Annotated[str, Form()] = "strong-csv",
    default_unit: Annotated[Literal["kg", "lb"], Form()] = "kg",
) -> JSONResponse:
    from vbt.portability import export_workouts, import_workouts_file

    with _uploads(file) as (path,):
        workouts = import_workouts_file(path, default_unit=default_unit)
        exported = export_workouts(workouts, fmt)
        stem = path.stem

    details = exported if isinstance(exported, Mapping) and "content" in exported else {}
    content = details["content"] if details else exported
    if isinstance(content, (Mapping, list)):
        content = json.dumps(_clean(content), indent=2)
    extension = next((ext for ext in EXPORT_TYPES if ext in fmt.lower()), "txt")
    safe_fmt = re.sub(r"[^A-Za-z0-9_-]", "_", fmt)
    return _json(
        {
            "format": fmt,
            "summary": details.get("summary") or _workout_summary(workouts),
            "content": content,
            "filename": details.get("filename") or f"{stem}-{safe_fmt}.{extension}",
            "mime_type": details.get("mime_type") or EXPORT_TYPES.get(extension, "text/plain"),
        }
    )


# --------------------------------------------------------------------------
# Learning, calibration and watch sync
# --------------------------------------------------------------------------


@app.get("/api/learning")
def learning() -> JSONResponse:
    from vbt.learning import collect

    return _json(collect())


@app.get("/api/calibrated")
def calibrated() -> JSONResponse:
    from vbt.calibrate import load_calibrated

    return _json(load_calibrated())


@app.delete("/api/calibrated/{name:path}")
def delete_calibrated(name: str) -> JSONResponse:
    from vbt.calibrate import remove_calibrated

    try:
        with _write_lock:
            removed = remove_calibrated(name)
    except LookupError as exc:
        raise HTTPException(404, f"Calibrated exercise '{name}' not found") from exc
    if removed is False:
        raise HTTPException(404, f"Calibrated exercise '{name}' not found")
    return _json({"removed": name})


@app.get("/api/watch/profile-bundle")
def profile_bundle() -> JSONResponse:
    from vbt.watch_sync import export_profile_bundle

    return _json(
        export_profile_bundle(),
        headers={"Content-Disposition": 'attachment; filename="profile_bundle.json"'},
    )


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="python -m vbt.app", description="Lift Telemetry Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
