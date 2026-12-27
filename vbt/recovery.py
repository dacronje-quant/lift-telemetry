"""Workout history loading, muscle recovery, training balance and body map."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from vbt.catalog import CANONICAL_MUSCLES, RADAR_AXES, resolve_exercise
from vbt.io import is_excluded

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
DEFAULT_HISTORY = ROOT / "data/history/imported_workouts.json"
DEFAULT_OVERRIDES = ROOT / "data/recovery_overrides.json"

HALF_LIVES_H: dict[str, float] = {
    **dict.fromkeys(("quads", "hamstrings", "glutes", "lower_back"), 54.0),
    **dict.fromkeys(("chest", "lats", "upper_back"), 44.0),
    **dict.fromkeys(
        ("front_delts", "side_delts", "rear_delts", "biceps", "triceps", "adductors"), 34.0
    ),
    **dict.fromkeys(("calves", "forearms", "core"), 24.0),
}

PRIMARY_WEIGHT = 1.0
SECONDARY_WEIGHT = 0.45
FATIGUE_SCALE = 10.0  # fatigue units at which readiness drops to 1/e
READY_PCT = 75.0
FATIGUED_PCT = 50.0
OVERRIDE_HOURS = 24.0
LB_TO_KG = 0.45359237

_TIME_KEYS = (
    "started_at", "start_time", "timestamp", "recorded_at", "datetime", "date", "created_at",
)
_NAME_KEYS = ("exercise", "exercise_name", "exercise_title", "label", "name", "title")
_VELOCITY_KEYS = (
    "mean_velocity", "mean_concentric_velocity", "mean_velocity_mps", "mean_velocity_ms",
    "mcv", "mcv_mps", "mean_vel", "velocity",
)
_BEST_VELOCITY_KEYS = (
    "best_velocity", "best_mean_velocity", "best_velocity_mps", "best_mcv", *_VELOCITY_KEYS,
)


# --------------------------------------------------------------------------- parsing

def _read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _pick_num(boxes: Iterable[dict], keys: Iterable[str]) -> float | None:
    keys = tuple(keys)
    for box in boxes:
        for key in keys:
            value = _num(box.get(key))
            if value is not None:
                return value
    return None


def _pick_name(boxes: Iterable[dict]) -> str:
    for box in boxes:
        for key in _NAME_KEYS:
            value = box.get(key)
            if isinstance(value, dict):
                value = value.get("name") or value.get("id")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def parse_time(value: Any) -> datetime | None:
    """Parse ISO text, epoch seconds/milliseconds or datetimes; naive means local time."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        if isinstance(value, datetime):
            return value.astimezone()
        if isinstance(value, date):
            return datetime(value.year, value.month, value.day).astimezone()
        if isinstance(value, (int, float)):
            seconds = value / 1000 if value > 1e11 else value
            return datetime.fromtimestamp(seconds, timezone.utc).astimezone()
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text).astimezone()
        except ValueError:
            pass
        for fmt in ("%d %b %Y, %H:%M", "%b %d, %Y, %I:%M %p", "%Y/%m/%d %H:%M", "%Y/%m/%d"):
            try:
                return datetime.strptime(text, fmt).astimezone()
            except ValueError:
                continue
    except (OverflowError, OSError, ValueError):
        pass
    return None


def _pick_time(boxes: Iterable[dict]) -> datetime | None:
    for box in boxes:
        for key in _TIME_KEYS:
            parsed = parse_time(box.get(key))
            if parsed is not None:
                return parsed
    return None


def _time_from_dirname(name: str) -> datetime | None:
    match = re.search(
        r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?:[T_-]?(\d{2})[-_:]?(\d{2})[-_:]?(\d{2})?)?", name
    )
    if not match:
        return None
    try:
        return datetime(*(int(part or 0) for part in match.groups())).astimezone()
    except ValueError:
        return None


def _parse_set(boxes: list[dict]) -> dict[str, Any]:
    """Normalize a set, searching the most specific mapping first."""
    kg = _pick_num(boxes, ("weight_kg", "load_kg", "kg", "weight", "load"))
    if kg is None:
        pounds = _pick_num(boxes, ("weight_lb", "weight_lbs", "load_lb", "load_lbs"))
        kg = pounds * LB_TO_KG if pounds is not None else None

    rep_list = next((b["reps"] for b in boxes if isinstance(b.get("reps"), list)), None)
    reps = _pick_num(boxes, ("n_reps", "rep_count", "num_reps", "logged_reps", "sensor_reps", "reps"))
    if reps is None and rep_list is not None:
        reps = float(len(rep_list))

    velocities = [
        v for rep in rep_list or [] if isinstance(rep, dict)
        if (v := _pick_num([rep], _VELOCITY_KEYS)) is not None
    ]
    velocity = max(velocities) if velocities else _pick_num(boxes, _BEST_VELOCITY_KEYS)

    failures = [b["failure"] for b in boxes if isinstance(b.get("failure"), dict)]
    failure = _pick_num(failures, ("score",))
    if failure is None:
        failure = _pick_num(boxes, ("failure_score",))
    e1rm_boxes = [b["e1rm"] for b in boxes if isinstance(b.get("e1rm"), dict)]
    e1rm = _pick_num(boxes, ("e1rm_kg", "vbt_e1rm", "vbt_e1rm_kg", "e1rm"))
    if e1rm is None:
        e1rm = _pick_num(e1rm_boxes, ("e1rm_kg", "kg", "value"))

    kinds = {
        re.sub(r"[^a-z]", "", str(b.get(k) or "").lower())
        for b in boxes for k in ("set_type", "type", "kind")
    }
    warmup = bool(kinds & {"warmup", "w"}) or any(
        b.get(k) is True for b in boxes for k in ("is_warmup", "warmup")
    )
    return {
        "weight_kg": max(0.0, kg or 0.0),
        "reps": max(0, int(reps or 0)),
        "reps_known": reps is not None,
        "rpe": _pick_num(boxes, ("rpe",)),
        "warmup": warmup,
        "failure_score": failure,
        "effective_reps": _pick_num([*boxes, *failures], ("effective_reps",)),
        "best_velocity": velocity,
        "vbt_e1rm": e1rm,
    }


def _session_excluded(session_dir: Path, analysis: dict) -> bool:
    if analysis.get("excluded") is True:
        return True
    for argument in (session_dir, analysis):
        try:
            return bool(is_excluded(argument))
        except (TypeError, AttributeError):
            continue
    return False


def _load_session(path: Path) -> dict[str, Any] | None:
    analysis = _read_json(path)
    if not isinstance(analysis, dict) or _session_excluded(path.parent, analysis):
        return None
    boxes = [analysis]
    boxes += [
        analysis[k] for k in ("meta", "metadata", "session", "set", "summary")
        if isinstance(analysis.get(k), dict)
    ]
    sidecar = _read_json(path.parent / "meta.json")
    if isinstance(sidecar, dict):
        boxes.append(sidecar)

    when = _pick_time(boxes) or _time_from_dirname(path.parent.name)
    if when is None:
        when = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).astimezone()

    raw_sets = analysis.get("sets")
    if isinstance(raw_sets, list) and any(isinstance(s, dict) for s in raw_sets):
        groups = [[s, *boxes] for s in raw_sets if isinstance(s, dict)]
    else:
        groups = [boxes]
    exercises: dict[str, list[dict]] = {}
    for group in groups:
        parsed = _parse_set(group)
        name = _pick_name(group)
        if name and not (parsed["reps_known"] and parsed["reps"] == 0):
            exercises.setdefault(name, []).append(parsed)
    if not exercises:
        return None
    return {
        "date": when.isoformat(),
        "title": path.parent.name,
        "source": "sensor",
        "exercises": [{"name": n, "sets": s} for n, s in exercises.items()],
    }


def _load_imported(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    when = _pick_time([raw])
    if when is None:
        return None
    exercises = []
    for item in raw.get("exercises") or []:
        if not isinstance(item, dict):
            continue
        name = _pick_name([item])
        sets = [_parse_set([s]) for s in item.get("sets") or [] if isinstance(s, dict)]
        if name and sets:
            exercises.append({"name": name, "sets": sets})
    return {
        "date": when.isoformat(),
        "title": str(raw.get("title") or raw.get("name") or "Workout"),
        "source": "imported",
        "exercises": exercises,
    }


def load_all_workouts(
    sessions_root: str | Path = SESSIONS, history_path: str | Path = DEFAULT_HISTORY
) -> list[dict[str, Any]]:
    """Load sensor sessions and imported workouts, oldest first, without duplicates."""
    found = [_load_session(p) for p in sorted(Path(sessions_root).glob("*/analysis.json"))]
    history = _read_json(history_path)
    if isinstance(history, dict):
        history = history.get("workouts")
    if isinstance(history, list):
        found += [_load_imported(w) for w in history]
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for workout in found:
        if workout is not None:
            unique.setdefault((workout["date"], workout["title"].lower()), workout)
    return sorted(unique.values(), key=lambda w: datetime.fromisoformat(w["date"]))


# --------------------------------------------------------------------------- overrides

def load_overrides(overrides_path: str | Path = DEFAULT_OVERRIDES) -> dict[str, dict[str, Any]]:
    """Return valid stored overrides keyed by muscle."""
    data = _read_json(overrides_path)
    if not isinstance(data, dict):
        return {}
    return {
        m: v for m, v in data.items()
        if m in CANONICAL_MUSCLES and isinstance(v, dict)
        and _num(v.get("readiness_pct")) is not None and parse_time(v.get("set_at")) is not None
    }


def set_override(
    muscle: str,
    readiness_pct: float,
    overrides_path: str | Path = DEFAULT_OVERRIDES,
    note: str = "",
) -> dict[str, Any]:
    """Persist a manual readiness value and return the stored record."""
    key = str(muscle).strip().lower().replace(" ", "_")
    if key not in CANONICAL_MUSCLES:
        raise ValueError(f"Unknown muscle: {muscle!r}")
    value = _num(readiness_pct)
    if value is None:
        raise ValueError("readiness_pct must be a finite number")
    record = {
        "readiness_pct": float(np.clip(value, 0, 100)),
        "set_at": datetime.now(timezone.utc).isoformat(),
        "note": str(note),
    }
    path = Path(overrides_path)
    overrides = load_overrides(path)
    overrides[key] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return {"muscle": key, **record}


# --------------------------------------------------------------------------- recovery

def set_stimulus(item: dict[str, Any]) -> float:
    """Relative fatigue caused by one set."""
    if item["warmup"]:
        return 0.30
    if item["failure_score"] is not None:
        return 0.55 + 0.85 * float(np.clip(item["failure_score"] / 100, 0, 1))
    if item["rpe"] is not None:
        return 0.55 + 0.85 * float(np.clip((item["rpe"] - 5) / 5, 0, 1))
    return 1.0


def set_effective_reps(item: dict[str, Any]) -> float:
    """Measured effective reps, or an estimate from proximity to failure."""
    if item["warmup"]:
        return 0.0
    if item["effective_reps"] is not None:
        return max(0.0, item["effective_reps"])
    cap = min(item["reps"], 5)
    if item["failure_score"] is not None:
        return cap * float(np.clip(item["failure_score"] / 100, 0, 1))
    if item["rpe"] is not None:
        return float(np.clip(item["rpe"] - 5, 0, cap))
    return float(min(cap, 3))


def _muscle_weights(entry: dict[str, Any]) -> dict[str, float]:
    weights = {m: SECONDARY_WEIGHT for m in entry["secondary_muscles"] if m in HALF_LIVES_H}
    weights.update({m: PRIMARY_WEIGHT for m in entry["primary_muscles"] if m in HALF_LIVES_H})
    return weights


def _iter_exercises(
    workouts: list[dict[str, Any]],
) -> Iterator[tuple[datetime, dict[str, Any], list[dict[str, Any]]]]:
    for workout in workouts:
        when = datetime.fromisoformat(workout["date"])
        for exercise in workout["exercises"]:
            yield when, resolve_exercise(exercise["name"]), exercise["sets"]


def _status(readiness: float) -> str:
    if readiness >= READY_PCT:
        return "ready"
    return "fatigued" if readiness < FATIGUED_PCT else "recovering"


def compute_recovery(
    sessions_root: str | Path = SESSIONS,
    history_path: str | Path = DEFAULT_HISTORY,
    overrides_path: str | Path = DEFAULT_OVERRIDES,
    as_of: datetime | str | None = None,
) -> dict[str, Any]:
    """Estimate readiness per muscle; weekly totals weight secondary work at 0.45."""
    now = parse_time(as_of) if as_of is not None else datetime.now(timezone.utc).astimezone()
    if now is None:
        raise ValueError(f"Invalid as_of: {as_of!r}")
    workouts = [
        w for w in load_all_workouts(sessions_root, history_path)
        if datetime.fromisoformat(w["date"]) <= now
    ]
    totals = {
        m: {"fatigue": 0.0, "sets": 0.0, "effective": 0.0, "volume": 0.0, "last": None}
        for m in CANONICAL_MUSCLES
    }
    for when, entry, sets in _iter_exercises(workouts):
        hours = (now - when).total_seconds() / 3600
        stimulus = sum(map(set_stimulus, sets))
        working = [s for s in sets if not s["warmup"]]
        effective = sum(map(set_effective_reps, working))
        volume = sum(s["weight_kg"] * s["reps"] for s in working)
        for muscle, weight in _muscle_weights(entry).items():
            total = totals[muscle]
            total["fatigue"] += stimulus * weight * 0.5 ** (hours / HALF_LIVES_H[muscle])
            candidate = (when, weight, entry["name"])
            if total["last"] is None or candidate[:2] >= total["last"][:2]:
                total["last"] = candidate
            if hours <= 168:
                total["sets"] += len(working) * weight
                total["effective"] += effective * weight
                total["volume"] += volume * weight

    overrides = load_overrides(overrides_path)
    muscles: dict[str, dict[str, Any]] = {}
    for muscle, total in totals.items():
        readiness = 100 * math.exp(-total["fatigue"] / FATIGUE_SCALE)
        active = False
        if override := overrides.get(muscle):
            age = (now - parse_time(override["set_at"])).total_seconds() / 3600
            if 0 <= age < OVERRIDE_HOURS:
                active = True
                blend = 1 - age / OVERRIDE_HOURS
                manual = float(np.clip(float(override["readiness_pct"]), 0, 100))
                readiness = blend * manual + (1 - blend) * readiness
        last = total["last"]
        muscles[muscle] = {
            "readiness_pct": round(readiness, 1),
            "fatigue": round(total["fatigue"], 3),
            "hours_since": round((now - last[0]).total_seconds() / 3600, 1) if last else None,
            "last_exercise": last[2] if last else None,
            "status": _status(readiness),
            "sets_7d": round(total["sets"], 2),
            "effective_reps_7d": round(total["effective"], 1),
            "volume_7d": round(total["volume"], 1),
            "override_active": active,
        }
    return {
        "as_of": now.isoformat(),
        "overall_readiness_pct": round(
            float(np.mean([v["readiness_pct"] for v in muscles.values()])), 1
        ),
        "ready_muscles": [m for m, v in muscles.items() if v["status"] == "ready"],
        "fatigued_muscles": [m for m, v in muscles.items() if v["status"] == "fatigued"],
        "muscles": muscles,
        "n_workouts_analyzed": len(workouts),
    }


def muscle_balance_radar(
    sessions_root: str | Path = SESSIONS,
    history_path: str | Path = DEFAULT_HISTORY,
    days: int = 30,
    metric: str = "sets",
) -> dict[str, Any]:
    """Total working sets, effective reps or volume by radar axis."""
    measures = {
        "sets": lambda s: 1.0,
        "effective_reps": set_effective_reps,
        "volume": lambda s: s["weight_kg"] * s["reps"],
    }
    if metric not in measures:
        raise ValueError(f"metric must be one of {', '.join(measures)}")
    if days <= 0:
        raise ValueError("days must be positive")
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    raw = dict.fromkeys(RADAR_AXES, 0.0)
    for when, entry, sets in _iter_exercises(load_all_workouts(sessions_root, history_path)):
        if start <= when <= now and entry["radar_axis"] in raw:
            raw[entry["radar_axis"]] += sum(measures[metric](s) for s in sets if not s["warmup"])
    peak, total = max(raw.values()), sum(raw.values())
    return {
        "days": days,
        "metric": metric,
        "axes": [
            {
                "axis": axis,
                "raw": round(value, 2),
                "score_pct": round(100 * value / peak, 1) if peak else 0.0,
                "pct_of_total": round(100 * value / total, 1) if total else 0.0,
            }
            for axis, value in raw.items()
        ],
    }


# --------------------------------------------------------------------------- body map

_FRONT_X, _BACK_X = 175, 345
_Points = tuple[tuple[float, float], ...]

_BODY: _Points = (
    (7, 50), (9, 62), (28, 68), (41, 76), (45, 95), (49, 125), (54, 155), (57, 172),
    (52, 182), (47, 172), (42, 150), (36, 122), (33, 100), (29, 125), (27, 145), (31, 170),
    (32, 200), (28, 235), (27, 262), (22, 295), (21, 312), (25, 322), (10, 322), (10, 300),
    (9, 265), (7, 235), (3, 190),
)
_SIDE_DELT: _Points = ((36, 74), (43, 80), (44, 94), (40, 98), (37, 86))
_UPPER_ARM: _Points = ((34, 96), (41, 99), (44, 116), (41, 127), (36, 118))
_FOREARM: _Points = ((40, 130), (47, 126), (52, 148), (52, 166), (47, 164), (43, 148))

# Right-half outlines as (offset from midline, y); each is mirrored when drawn.
_SHAPES: dict[str, tuple[tuple[int, _Points], ...]] = {
    "chest": ((_FRONT_X, ((2, 80), (14, 76), (28, 80), (31, 92), (22, 104), (8, 105), (2, 100))),),
    "front_delts": ((_FRONT_X, ((26, 71), (34, 74), (36, 84), (32, 92), (28, 82))),),
    "side_delts": ((_FRONT_X, _SIDE_DELT), (_BACK_X, _SIDE_DELT)),
    "rear_delts": ((_BACK_X, ((28, 71), (36, 75), (37, 88), (31, 93), (27, 82))),),
    "biceps": ((_FRONT_X, _UPPER_ARM),),
    "triceps": ((_BACK_X, _UPPER_ARM),),
    "forearms": ((_FRONT_X, _FOREARM), (_BACK_X, _FOREARM)),
    "core": (
        (_FRONT_X, ((1, 108), (14, 108), (24, 112), (23, 135), (18, 155), (6, 166), (1, 164))),
    ),
    "lats": (
        (_BACK_X, ((27, 93), (31, 102), (27, 122), (18, 138), (10, 130), (8, 112), (18, 102))),
    ),
    "upper_back": ((_BACK_X, ((1, 62), (10, 66), (26, 73), (26, 90), (14, 102), (1, 112))),),
    "lower_back": ((_BACK_X, ((1, 116), (7, 118), (10, 134), (17, 142), (18, 154), (1, 158))),),
    "glutes": ((_BACK_X, ((2, 162), (16, 157), (28, 166), (29, 182), (18, 192), (3, 188))),),
    "quads": (
        (_FRONT_X, ((12, 180), (22, 170), (30, 182), (30, 208), (25, 234), (15, 238), (11, 215))),
    ),
    "hamstrings": ((_BACK_X, ((8, 196), (20, 195), (29, 190), (28, 215), (24, 238), (12, 238))),),
    "adductors": ((_FRONT_X, ((2, 174), (10, 178), (11, 195), (9, 215), (5, 205))),),
    "calves": (
        (_FRONT_X, ((12, 252), (24, 250), (25, 268), (20, 292), (13, 285))),
        (_BACK_X, ((10, 250), (24, 248), (26, 266), (20, 290), (13, 288))),
    ),
}

# muscle -> (label y, anchor offset, anchor y)
_FRONT_LABELS = {
    "front_delts": (62, 32, 79), "side_delts": (85, 41, 87), "chest": (108, 23, 92),
    "biceps": (131, 40, 113), "core": (154, 16, 135), "forearms": (177, 48, 152),
    "adductors": (200, 8, 192), "quads": (223, 24, 207),
}
_BACK_LABELS = {
    "upper_back": (62, 15, 80), "rear_delts": (85, 33, 82), "triceps": (108, 40, 112),
    "lats": (131, 24, 115), "lower_back": (154, 9, 145), "glutes": (181, 20, 176),
    "hamstrings": (216, 23, 214), "calves": (270, 21, 268),
}


def _smooth_path(points: Iterable[tuple[float, float]]) -> str:
    pts = list(points)
    mids = [
        ((x + nx) / 2, (y + ny) / 2)
        for (x, y), (nx, ny) in zip(pts, pts[1:] + pts[:1])
    ]
    start = mids[-1]
    curves = " ".join(
        f"Q{x:g} {y:g} {mx:g} {my:g}" for (x, y), (mx, my) in zip(pts, mids)
    )
    return f"M{start[0]:g} {start[1]:g} {curves}Z"


def _readiness_color(pct: float) -> str:
    stops = ((220, 53, 69), (245, 166, 35), (46, 160, 67))
    rgb = [round(float(np.interp(pct, (0, 50, 100), channel))) for channel in zip(*stops)]
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def body_map_svg(recovery: dict[str, Any], width: int = 520, height: int = 360) -> str:
    """Render a front/back readiness map, with one group per canonical muscle."""
    data = (recovery or {}).get("muscles") or {}
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{float(width):g}" '
        f'height="{float(height):g}" viewBox="0 0 520 360" role="img" '
        'aria-label="Muscle readiness map" font-family="system-ui,sans-serif">',
        '<defs><linearGradient id="readiness-ramp">'
        + "".join(
            f'<stop offset="{p}%" stop-color="{_readiness_color(p)}"/>' for p in (0, 50, 100)
        )
        + "</linearGradient></defs>",
        '<rect width="520" height="360" rx="12" fill="#11161d"/>',
    ]
    for center, title in ((_FRONT_X, "FRONT"), (_BACK_X, "BACK")):
        outline = [(center + x, y) for x, y in _BODY]
        outline += [(center - x, y) for x, y in reversed(_BODY)]
        out.append(
            f'<text x="{center}" y="15" text-anchor="middle" font-size="10" '
            f'font-weight="600" fill="#9aa7b5">{title}</text>'
            '<g fill="#29323d" stroke="#465361" stroke-width="1">'
            f'<ellipse cx="{center}" cy="37" rx="13" ry="16"/>'
            f'<path d="{_smooth_path(outline)}"/></g>'
        )
    for muscle in CANONICAL_MUSCLES:
        value = _num((data.get(muscle) or {}).get("readiness_pct"))
        pct = None if value is None else float(np.clip(value, 0, 100))
        color = "#647180" if pct is None else _readiness_color(pct)
        shown = "n/a" if pct is None else f"{pct:.0f}%"
        label = muscle.replace("_", " ").capitalize()
        paths = "".join(
            f'<path d="{_smooth_path((center + side * x, y) for x, y in points)}"/>'
            for center, points in _SHAPES[muscle] for side in (-1, 1)
        )
        front = muscle in _FRONT_LABELS
        label_y, dx, anchor_y = (_FRONT_LABELS if front else _BACK_LABELS)[muscle]
        text_x, line_x = (10, 98) if front else (424, 420)
        anchor_x = _FRONT_X - dx if front else _BACK_X + dx
        out.append(
            f'<g data-muscle="{muscle}"><title>{label}: {shown}</title>'
            f'<g fill="{color}" stroke="#11161d" stroke-width="0.8">{paths}</g>'
            f'<path d="M{line_x} {label_y - 3}L{anchor_x} {anchor_y}" fill="none" '
            'stroke="#8795a4" stroke-width="0.6" opacity="0.7"/>'
            f'<text x="{text_x}" y="{label_y}" font-size="9.5" fill="#dce3ea">{label} '
            f'<tspan font-weight="700" fill="{color}">{shown}</tspan></text></g>'
        )
    out.append(
        '<g font-size="9" fill="#9aa7b5"><text x="172" y="348" text-anchor="end">Fatigued</text>'
        '<rect x="180" y="340" width="160" height="9" rx="4.5" fill="url(#readiness-ramp)"/>'
        '<text x="348" y="348">Ready</text></g></svg>'
    )
    return "".join(out)
