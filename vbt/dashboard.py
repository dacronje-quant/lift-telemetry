"""Standalone training dashboard: reports/dashboard.html.

    python -m vbt.dashboard

One self-contained page about training, across workouts: recovery with the body map, the
6-axis balance radar, personal records, progressive-overload cards, a suggested workout and
links to every session report. Learning content stays on reports/learning.html (linked
only), and each workout report stays about that workout only (see CLAUDE.md).

The ``*_view`` functions turn what recovery / planner / catalog / calibrate return into the
small, fixed, JSON-safe shapes that both this page and the web studio (vbt.app) draw. They
accept the usual variants of a field name, so the pages do not depend on one spelling.
"""
import argparse
import json
import math
import sys
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from . import planner, recovery
from .pipeline import REPORTS, SESSIONS, _write_atomic, report_title

TEMPLATE = Path(__file__).resolve().parent / "templates/dashboard.html"
RADAR_METRICS = ("sets", "volume")
N_PROGRESSION = 8        # progressive-overload cards: the most recently trained exercises


# ------------------------------------------------------------------ JSON-safe helpers
def clean(x):
    """Plain JSON types only: numpy -> Python, NaN/inf -> None, dataclasses -> dicts."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, float):
        return float(x) if math.isfinite(x) else None
    if is_dataclass(x) and not isinstance(x, type):
        return clean(asdict(x))
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [clean(v) for v in x]
    if hasattr(x, "tolist"):
        return clean(x.tolist())
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return str(x)


def pick(d, *names, default=None):
    """First non-empty value among `names`; a nested dict yields its main scalar."""
    for n in names:
        v = d.get(n)
        if isinstance(v, dict):
            v = next((v[k] for k in ("value", "score", "kg", "weight_kg", "e1rm", "name")
                      if v.get(k) is not None and not isinstance(v[k], (dict, list))), None)
        if v is not None and v != "":
            return v
    return default


def number(x):
    """float, or None when x is not a finite number."""
    if isinstance(x, bool):
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def as_list(x):
    """A list of strings from a string, list or {name: weight} mapping."""
    if not x:
        return []
    if isinstance(x, str):
        return [p.strip() for p in x.split(",") if p.strip()]
    if isinstance(x, dict):
        return [str(k) for k in x]
    return [str(pick(v, "name", "muscle", "id", default="")) if isinstance(v, dict) else str(v) for v in x]


def rows_of(x, containers, key):
    """A list of dicts from a list or a {name: row} mapping, optionally inside a container.

    Rows from a mapping get their name under `key` and keep the mapping key as "_id".
    """
    x = clean(x)
    if isinstance(x, dict):
        x = next((x[c] for c in containers if isinstance(x.get(c), (dict, list))), x)
    if isinstance(x, dict):
        out = []
        for k, v in x.items():
            if isinstance(v, dict):
                out.append({key: k, **v, "_id": k})
            elif isinstance(v, list):
                out += [{key: k, **r, "_id": k} for r in v if isinstance(r, dict)]
            elif number(v) is not None:
                out.append({key: k, "value": v, "_id": k})
        return out
    if isinstance(x, list):
        return [r if isinstance(r, dict) else {key: str(r)} for r in x]
    return []


def read_json(path):
    """Parsed JSON file, or None when it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ views
def recovery_view(raw):
    """{"overall_pct", "muscles": [{id, label, readiness_pct, status, last, note, overridden}]}"""
    rows = []
    for r in rows_of(raw, ("muscles", "recovery", "by_muscle"), "muscle"):
        pct = number(pick(r, "readiness_pct", "recovery_pct", "recovered_pct", "readiness", "pct", "value"))
        if pct is None:
            continue
        mid = str(r.get("_id") or pick(r, "muscle", "id", "name", default="?"))
        label = str(pick(r, "label", "display_name", "name", default=mid)).replace("_", " ")
        rows.append({"id": mid, "label": label[:1].upper() + label[1:],
                     "readiness_pct": round(min(100.0, max(0.0, pct)), 1),
                     "status": pick(r, "status", "state"),
                     "last": pick(r, "last_trained", "last_session", "last_date", "last"),
                     "note": pick(r, "note", "override_note"),
                     "overridden": bool(r.get("override") or r.get("overridden") or r.get("is_override"))})
    rows.sort(key=lambda r: r["readiness_pct"])
    top = clean(raw)
    overall = number(pick(top, "overall_pct", "overall_readiness_pct", "overall")) if isinstance(top, dict) else None
    if overall is None and rows:
        overall = sum(r["readiness_pct"] for r in rows) / len(rows)
    return {"overall_pct": None if overall is None else round(overall, 1), "muscles": rows}


def radar_view(raw, metric="sets", days=30):
    """{"metric", "days", "axes": [{axis, value, score}]}; score = percent of the largest axis."""
    raw = clean(raw)
    names = raw.get("axes") if isinstance(raw, dict) else None
    if isinstance(names, list) and names and all(isinstance(a, str) for a in names):
        vals = next((raw[k] for k in ("values", "scores", metric, "data")
                     if isinstance(raw.get(k), (list, dict))), [])
        if isinstance(vals, dict):
            vals = [vals.get(a) for a in names]
        rows = [{"axis": a, "value": v} for a, v in zip(names, vals)]
    else:
        rows = [r for r in rows_of(raw, ("axes", "radar", "values", "data"), "axis")
                if r.get("_id") not in ("days", "total", "max")]
    axes = [{"axis": str(pick(r, "label", "axis", "name", default="?")).replace("_", " "),
             "value": round(number(pick(r, "value", metric, metric + "_kg", "total", "score", "pct")) or 0.0, 1)}
            for r in rows]
    top = max((a["value"] for a in axes), default=0.0)
    for a in axes:
        a["score"] = round(100 * a["value"] / top, 1) if top > 0 else 0.0
    return {"metric": metric, "days": days, "axes": axes}


def prs_view(raw):
    """[{exercise, kg, reps, e1rm, date}], newest first."""
    out = []
    for r in rows_of(raw, ("records", "prs", "personal_records", "exercises"), "exercise"):
        nested = next((v["date"] for v in r.values() if isinstance(v, dict) and v.get("date")), None)
        reps = pick(r, "reps", "best_reps", "max_reps")
        if reps is None:
            reps = next((v["reps"] for v in r.values() if isinstance(v, dict) and v.get("reps")), None)
        out.append({"exercise": str(pick(r, "exercise", "name", "label", default="?")),
                    "kg": number(pick(r, "kg", "weight_kg", "max_kg", "best_kg", "max_weight_kg", "max_weight",
                                      "heaviest", "best_weight", "best_set")),
                    "reps": reps,
                    "e1rm": number(pick(r, "e1rm", "e1rm_kg", "best_e1rm", "best_e1rm_kg", "estimated_1rm")),
                    "date": str(pick(r, "date", "achieved_on", "when", default=nested or ""))[:10] or None})
    return sorted(out, key=lambda r: (r["date"] or "", r["e1rm"] or 0), reverse=True)


def _reps_text(x):
    if isinstance(x, list):
        return "–".join(str(v) for v in x)
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return None if x is None else str(x)


def progression_view(raw, exercise):
    """{exercise, kg, reps, sets, action, reason, last_kg, last_reps} from progressive_overload()."""
    raw = clean(raw)
    if not isinstance(raw, dict):
        raw = {"message": str(raw)} if raw else {}
    nest = next((raw[k] for k in ("next", "target", "suggestion", "recommendation", "next_session", "prescription")
                 if isinstance(raw.get(k), dict)), {})
    m = {**raw, **nest}
    last = next((raw[k] for k in ("last", "last_set", "last_session", "current") if isinstance(raw.get(k), dict)), {})
    return {"exercise": str(pick(raw, "exercise", "name", default=exercise)),
            "kg": number(pick(m, "next_kg", "target_kg", "suggested_kg", "recommended_kg", "next_weight_kg",
                              "weight_kg", "kg")),
            "reps": _reps_text(pick(m, "next_reps", "target_reps", "suggested_reps", "recommended_reps", "reps")),
            "sets": _reps_text(pick(m, "next_sets", "target_sets", "sets")),
            "action": pick(m, "action", "status", "strategy", "recommendation", "suggestion"),
            "reason": pick(m, "reason", "rationale", "message", "advice", "note", "why"),
            "last_kg": number(pick(last, "kg", "weight_kg", default=pick(raw, "last_kg", "current_kg"))),
            "last_reps": _reps_text(pick(last, "reps", default=pick(raw, "last_reps", "current_reps")))}


def workout_view(raw):
    """{title, split, note, exercises: [{name, sets, reps, kg, rest_s, muscles, reason}]}"""
    raw = clean(raw)
    top = raw if isinstance(raw, dict) else {}
    rows = []
    for r in rows_of(raw, ("exercises", "workout", "items", "plan"), "name"):
        sets, first = r.get("sets"), {}
        if isinstance(sets, list):
            first = sets[0] if sets and isinstance(sets[0], dict) else {}
            sets = len(sets)
        rows.append({"name": str(pick(r, "name", "exercise", "title", default="?")),
                     "sets": _reps_text(sets if sets is not None else pick(r, "n_sets", "target_sets")),
                     "reps": _reps_text(pick(r, "reps", "target_reps", "rep_range",
                                             default=pick(first, "reps", "target_reps"))),
                     "kg": number(pick(r, "kg", "target_kg", "weight_kg", "suggested_kg",
                                       default=pick(first, "kg", "weight_kg", "target_kg"))),
                     "rest_s": number(pick(r, "rest_s", "rest_seconds", "rest")),
                     "muscles": as_list(r.get("primary") or r.get("primary_muscles") or r.get("muscles")
                                        or r.get("primary_muscle") or r.get("muscle")),
                     "reason": pick(r, "reason", "rationale", "note", "why")})
    split = pick(top, "split", "chosen_split")
    return {"title": pick(top, "title", "name", default=str(split or "Suggested workout").replace("_", " ").title()),
            "split": split, "note": pick(top, "reason", "rationale", "note", "summary"), "exercises": rows}


def plates_view(raw, target, bar, unit="kg"):
    """{target, bar, unit, per_side: [heaviest .. lightest], loaded, short_by}"""
    raw = clean(raw)
    side = raw
    if isinstance(raw, dict):
        side = next((raw[k] for k in ("per_side", "plates_per_side", "plates", "side")
                     if isinstance(raw.get(k), (dict, list))), [])
    plates = []
    items = [[k, v] for k, v in side.items()] if isinstance(side, dict) else (side or [])
    for p in items:
        n = 1
        if isinstance(p, dict):
            n = pick(p, "count", "n", "qty", "per_side", "quantity", default=1)
            p = pick(p, "kg", "lb", "weight", "plate", "plate_kg", "size", "value")
        elif isinstance(p, list) and len(p) == 2:
            p, n = p
        w, n = number(p), number(n)
        if w and n:
            plates += [w] * int(n)
    plates.sort(reverse=True)
    loaded = bar + 2 * sum(plates)
    return {"target": target, "bar": bar, "unit": unit, "per_side": plates,
            "loaded": round(loaded, 3), "short_by": round(target - loaded, 3)}


def catalog_view(e):
    """One catalog entry: {name, primary, secondary, equipment, pattern, radar_axis}."""
    e = clean(e)
    if not isinstance(e, dict):
        e = {"name": str(e)}
    return {"name": str(pick(e, "name", "title", "exercise", default="?")),
            "primary": as_list(e.get("primary") or e.get("primary_muscles") or e.get("primary_muscle")
                               or e.get("muscles") or e.get("muscle")),
            "secondary": as_list(e.get("secondary") or e.get("secondary_muscles") or e.get("synergists")),
            "equipment": as_list(e.get("equipment")),
            "pattern": pick(e, "pattern", "movement_pattern"),
            "radar_axis": pick(e, "radar_axis", "axis")}


def calibrated_view(raw):
    """[{name, reps, muscles, signal, created}] of the exercises mapped from one set."""
    out = []
    for r in rows_of(raw, ("exercises", "calibrated", "items"), "name"):
        prof = r["profile"] if isinstance(r.get("profile"), dict) else {}
        channel = pick(r, "channel", "signal", default=prof.get("channel"))
        rest = pick(r, "rest", default=prof.get("rest"))
        out.append({"id": str(r.get("_id") or pick(r, "name", "exercise", default="?")),
                    "name": str(pick(r, "name", "exercise", "label", default="?")),
                    "reps": pick(r, "reps", "logged_reps", "n_reps"),
                    "muscles": as_list(r.get("muscles") or r.get("primary")),
                    "signal": "/".join(str(x) for x in (channel, rest) if x) or None,
                    "created": pick(r, "created", "created_at", "date", "calibrated_at")})
    return out


# ------------------------------------------------------------------ sessions and streak
def session_index(root=SESSIONS):
    """One light row per session folder, newest first (reads JSON files only)."""
    out = []
    root = Path(root)
    for d in sorted(root.iterdir(), reverse=True) if root.exists() else []:
        if not d.is_dir() or not ((d / "sensor_25hz.csv.gz").exists() or (d / "analysis.json").exists()):
            continue
        an = read_json(d / "analysis.json") or {}
        meta = read_json(d / "meta.json") or {}
        log = read_json(d / "log.json") or {}
        sm = an.get("summary") or {}
        labels = list(dict.fromkeys(s.get("label") for s in an.get("sets", []) if s.get("label")))
        out.append({"sid": d.name, "date": d.name[:10],
                    "title": report_title(log.get("title") or meta.get("title") or "") or d.name,
                    "windows_source": an.get("windows_source"),
                    "excluded": bool(an.get("excluded_from_learning")),
                    "n_sets": sm.get("n_sets"), "n_seen": sm.get("n_seen"),
                    "logged_reps": sm.get("logged_reps"), "volume_kg": sm.get("volume_kg"),
                    "work_span_min": sm.get("work_span_min"), "exercises": labels,
                    "has_report": (REPORTS / f"{d.name}.html").exists()})
    return clean(out)


def _day(text):
    try:
        return date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


def week_streak(days, today=None):
    """Consecutive calendar weeks with a workout, ending this week or last week."""
    today = today or date.today()
    weeks = {d - timedelta(days=d.weekday()) for d in days}
    w = today - timedelta(days=today.weekday())
    if w not in weeks:                       # this week's first workout may still come
        w -= timedelta(days=7)
    n = 0
    while w in weeks:
        n += 1
        w -= timedelta(days=7)
    return n


def kpis(sessions, today=None):
    today = today or date.today()
    dated = [(d, s) for s in sessions if (d := _day(s["date"])) is not None]
    week = [s for d, s in dated if 0 <= (today - d).days < 7]
    last = max((d for d, _ in dated), default=None)
    return {"n_sessions": len(sessions), "streak_weeks": week_streak([d for d, _ in dated], today),
            "last_date": last.isoformat() if last else None,
            "days_since": (today - last).days if last else None,
            "sessions_7d": len(week), "sets_7d": sum(s["n_sets"] or 0 for s in week),
            "volume_7d_kg": round(sum(s["volume_kg"] or 0 for s in week)),
            "total_sets": sum(s["n_sets"] or 0 for s in sessions),
            "total_volume_kg": round(sum(s["volume_kg"] or 0 for s in sessions))}


def recovery_block(root=SESSIONS):
    """Recovery view plus the body map; a failing map leaves the muscle list usable."""
    raw = recovery.compute_recovery(sessions_root=root)
    view = recovery_view(raw)
    try:
        view["svg"] = str(recovery.body_map_svg(raw))
    except Exception as e:                   # the list below the map carries the same numbers
        view["svg"], view["svg_error"] = None, f"{type(e).__name__}: {e}"
    return view


# ------------------------------------------------------------------ the page
def collect_dashboard(root=SESSIONS):
    """Everything the page shows. A failing section is listed in "errors", not fatal."""
    errors = {}

    def section(name, fn, default):
        try:
            return fn()
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {e}"
            return default

    sessions = session_index(root)
    recent = list(dict.fromkeys(x for s in sessions for x in s["exercises"]))[:N_PROGRESSION]
    radar = {m: section(f"radar ({m})",
                        lambda m=m: radar_view(recovery.muscle_balance_radar(days=30, metric=m), m, 30), None)
             for m in RADAR_METRICS}
    cards = [section(f"progression ({x})", lambda x=x: progression_view(planner.progressive_overload(x), x), None)
             for x in recent]
    return clean({
        "generated": datetime.now().isoformat(timespec="minutes"),
        "kpis": kpis(sessions), "sessions": sessions,
        "recovery": section("recovery", lambda: recovery_block(root), {"overall_pct": None, "muscles": [], "svg": None}),
        "radar": {m: v for m, v in radar.items() if v},
        "prs": section("personal records", lambda: prs_view(planner.personal_records()), []),
        "progression": [c for c in cards if c],
        "workout": section("workout", lambda: workout_view(planner.generate_workout()), None),
        "has_learning": (REPORTS / "learning.html").exists(),
        "errors": errors})


def build(root=SESSIONS, path=None):
    """Write the dashboard page and return its path."""
    path = Path(path) if path else REPORTS / "dashboard.html"
    data = json.dumps(collect_dashboard(root), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("{{TITLE}}", "Training Dashboard").replace("/*DATA*/", data)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, page)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.dashboard", description="Build reports/dashboard.html")
    ap.add_argument("--root", default=str(SESSIONS), help="sessions folder")
    ap.add_argument("--out", help="output file (default: reports/dashboard.html)")
    a = ap.parse_args(argv)
    p = build(Path(a.root), a.out)
    print("dashboard:", p, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    sys.exit(main())
