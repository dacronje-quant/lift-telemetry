"""Export what the desktop pipeline has learned to the iPhone / Apple Watch app.

    python -m vbt.watch_sync export                      # ./profile_bundle.json
    python -m vbt.watch_sync export -o ~/Desktop/p.json

The bundle is one compact, versioned JSON file: exercise prototypes (for naming a
set on the wrist), rep-counting profiles, a compact exercise catalog and the current
recovery snapshot. It is read by `ProfileBundle` in
apple/Packages/LiftTelemetryKit/Sources/LiftTelemetryKit/Models.swift; change both
together and raise SCHEMA_VERSION when a field changes meaning.

Every section degrades on its own: without checked sessions, a catalog or recovery
data the section is empty and the rest of the bundle is still valid. Problems are
logged as warnings, never hidden. The export only reads evidence.json files; run
`python -m vbt.pipeline run --all` first if the algorithm has changed.
"""
import argparse
import inspect
import json
import logging
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import personal
from .pipeline import SESSIONS
from .workout import FEATURES, PROFILES, exercise_key

SCHEMA_VERSION = "1.0"
DEFAULT_OUT = "profile_bundle.json"
DEFAULT_REST_S = 120.0

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ helpers
def _num(x, digits=5):
    """Finite float rounded to `digits`, else None (NaN and inf are not valid JSON)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, digits) if np.isfinite(x) else None


def _vector(values, fill=0.0):
    """1-D list of finite floats; non-finite entries become `fill`."""
    out = [_num(v) for v in np.asarray(values, float).ravel()]
    return [fill if v is None else v for v in out]


def _call_supported(fn, *args, **kwargs):
    """Call fn with only the keyword arguments its signature accepts."""
    params = inspect.signature(fn).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **kwargs)


def _field(item, *names, default=None):
    """First non-None field of a dict or object under any of `names`."""
    for name in names:
        v = item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)
        if v is not None:
            return v
    return default


def _strings(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


# ------------------------------------------------------------------ sections
def _empty_prototypes():
    return {"features": list(FEATURES), "labels": [], "keys": {}, "mu": [], "sd": [], "spread": 1.0,
            "centroids": [], "shapes": {}, "shape_scale": 1.0, "dtw_templates": {}}


def _dtw_templates(raw):
    """{label: time x channel matrix}. Anything that isn't a numeric 1-D to 3-D array is
    skipped; of several templates for one label (3-D) the first is kept."""
    out = {}
    for label, tpl in (raw.items() if isinstance(raw, Mapping) else ()):
        try:
            a = np.asarray(tpl, float)
        except (TypeError, ValueError):
            log.warning("DTW template for %r is not a numeric array: skipped", label)
            continue
        if a.ndim == 3 and len(a):
            a = a[0]
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or not a.size:
            continue
        out[str(label)] = [_vector(row) for row in a]
    return out


def _prototypes(root, include_calibrated):
    out = _empty_prototypes()
    try:
        p = _call_supported(personal.Prototypes.from_root, root, include_calibrated=include_calibrated)
    except Exception as e:                      # one bad evidence file must not block the export
        log.warning("prototypes unavailable: %s", e)
        return out
    if p is None:                               # fewer than two exercises checked so far
        return out
    out.update(labels=[str(c) for c in p.labels],
               keys={str(k): str(v) for k, v in p.keys.items()},
               mu=_vector(p.mu), sd=_vector(p.sd, fill=1.0),
               spread=_num(p.spread) or 1.0,
               centroids=[_vector(c) for c in p.cent],     # same order as labels, z-scored
               shapes={str(k): _vector(v) for k, v in p.shape.items()},
               shape_scale=_num(p.shape_scale) or 1.0,
               dtw_templates=_dtw_templates(getattr(p, "dtw_templates", None)))
    return out


def _profiles(root, include_calibrated):
    try:
        learned = _call_supported(personal.profiles, root, include_calibrated=include_calibrated)
    except Exception as e:
        log.warning("personal profiles unavailable: %s", e)
        return {}
    out = {}
    for label, info in learned.items():
        prof = info.get("profile") or PROFILES.get(info.get("key"), PROFILES["auto"])
        out[str(label)] = {"channel": prof["channel"], "rest": prof["rest"], "conc": int(prof["conc"]),
                           "bouts": int(prof["bouts"]), "mvt": _num(prof.get("mvt")),
                           "count_mode": info.get("count_mode") or "all",
                           "rom_m": _num(info.get("rom_m")), "rep_s": _num(info.get("rep_s")),
                           "learned": bool(info.get("learned"))}
    return out


def _catalog():
    try:
        from .catalog import load_catalog
        raw = load_catalog()
    except Exception as e:
        log.warning("exercise catalog unavailable: %s", e)
        return []
    if isinstance(raw, Mapping):
        raw = raw.get("exercises", raw)
    if isinstance(raw, Mapping):                # {id: entry}
        entries = [(k, v) for k, v in raw.items()]
    else:
        entries = [(None, v) for v in (raw or [])]
    out = []
    for fallback_id, item in entries:
        name = _field(item, "name", "title")
        if not name:
            continue
        key = _field(item, "profile_key", "exercise_key", default=None) or exercise_key(name)
        base = PROFILES.get(key, PROFILES["auto"])
        ident = _field(item, "id", "slug", default=fallback_id)
        out.append({"id": str(ident if ident is not None else name), "name": str(name), "profile_key": str(key),
                    "primary_muscles": _strings(_field(item, "primary_muscles", "primary")),
                    "secondary_muscles": _strings(_field(item, "secondary_muscles", "secondary")),
                    "mvt": _num(_field(item, "mvt", default=base.get("mvt"))),
                    "unilateral": bool(_field(item, "unilateral", default=base["bouts"] > 1)),
                    "default_rest_s": _num(_field(item, "default_rest_s", "rest_s")) or DEFAULT_REST_S})
    return out


def _recovery(root):
    out = {"overall_readiness_pct": None, "muscles": {}}
    try:
        from .recovery import compute_recovery
        rec = _call_supported(compute_recovery, root=root)
        if not rec:
            return out
        out["overall_readiness_pct"] = _num(_field(rec, "overall_readiness_pct", "overall"), 1)
        muscles = _field(rec, "muscles", default={})
        pairs = muscles.items() if isinstance(muscles, Mapping) \
            else [(_field(m, "muscle", "name"), m) for m in muscles]
        for name, v in pairs:
            pct = _num(v, 1)
            if pct is None and not isinstance(v, (str, int, float)) and v is not None:
                pct = _num(_field(v, "readiness_pct", "readiness"), 1)
            if name and pct is not None:
                out["muscles"][str(name)] = pct
    except Exception as e:
        log.warning("recovery snapshot unavailable: %s", e)
    return out


# ------------------------------------------------------------------ public API
def export_profile_bundle(root=SESSIONS, out=None, include_calibrated=True):
    """Build the bundle for the iPhone / Watch app and return it as a dict.

    root: sessions folder holding the checked workouts.
    out: optional path; when given the bundle is also written there (atomically).
    include_calibrated: also use exercises known only from a one-set calibration,
        when vbt.personal supports them.
    """
    bundle = {"schema_version": SCHEMA_VERSION,
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "prototypes": _prototypes(root, include_calibrated),
              "profiles": _profiles(root, include_calibrated),
              "catalog_compact": _catalog(),
              "recovery": _recovery(root)}
    if out is not None:
        path = Path(out).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)
    return bundle


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.watch_sync")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write the profile bundle for the iPhone / Watch app")
    e.add_argument("-o", "--out", default=DEFAULT_OUT, help=f"output path (default: ./{DEFAULT_OUT})")
    e.add_argument("--root", default=str(SESSIONS), help="sessions folder")
    e.add_argument("--no-calibrated", action="store_true", help="leave out one-set calibrations")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    b = export_profile_bundle(a.root, a.out, include_calibrated=not a.no_calibrated)
    path = Path(a.out).expanduser()
    print(f"profile bundle: {path} ({path.stat().st_size // 1024} KB): "
          f"{len(b['prototypes']['labels'])} prototypes, {len(b['profiles'])} profiles, "
          f"{len(b['catalog_compact'])} catalog exercises, {len(b['recovery']['muscles'])} muscles")


if __name__ == "__main__":
    main()
