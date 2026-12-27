"""Exercise catalog: loading, name resolution and search."""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from vbt import workout as _workout

CANONICAL_MUSCLES: tuple[str, ...] = (
    "chest", "front_delts", "side_delts", "rear_delts",
    "biceps", "triceps", "forearms", "core",
    "lats", "upper_back", "lower_back", "glutes",
    "quads", "hamstrings", "adductors", "calves",
)
RADAR_AXES: tuple[str, ...] = ("Push", "Pull", "Legs", "Shoulders", "Arms", "Core")

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "exercises_catalog.json"
MIN_JACCARD = 0.5

MUSCLE_AXIS: dict[str, str] = {
    "chest": "Push",
    "lats": "Pull", "upper_back": "Pull", "lower_back": "Pull",
    "quads": "Legs", "hamstrings": "Legs", "glutes": "Legs",
    "adductors": "Legs", "calves": "Legs",
    "front_delts": "Shoulders", "side_delts": "Shoulders", "rear_delts": "Shoulders",
    "biceps": "Arms", "triceps": "Arms", "forearms": "Arms",
    "core": "Core",
}


def as_list(value: Any) -> list[str]:
    """Coerce a scalar, iterable or None to a list of strings."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return [str(v) for v in value]
    return [str(value)]


def norm_text(value: Any) -> str:
    """Lowercase and collapse punctuation to single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _slug(value: Any) -> str:
    return norm_text(value).replace(" ", "_")


def _normalize_entry(raw: dict[str, Any]) -> dict[str, Any]:
    entry = dict(raw)
    entry["name"] = str(raw.get("name") or raw.get("id") or "")
    entry["id"] = str(raw.get("id") or _slug(entry["name"]))
    entry["aliases"] = as_list(raw.get("aliases"))
    for key, short in (("primary_muscles", "primary"), ("secondary_muscles", "secondary")):
        entry[key] = [_slug(m) for m in as_list(raw.get(key, raw.get(short)))]
    entry.setdefault("equipment", "other")
    entry.setdefault("pattern", "other")
    axis = str(raw.get("radar_axis") or "").strip().title()
    if axis not in RADAR_AXES:
        axis = next((MUSCLE_AXIS[m] for m in entry["primary_muscles"] if m in MUSCLE_AXIS), None)
    entry["radar_axis"] = axis
    return entry


@lru_cache(maxsize=8)
def _load(path: str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("exercises", data)
        if isinstance(items, dict):
            items = [{"id": k, **v} for k, v in items.items() if isinstance(v, dict)]
    else:
        items = data
    return [_normalize_entry(e) for e in items if isinstance(e, dict)]


def load_catalog(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return catalog entries (cached per path; treat the result as read-only)."""
    return _load(str(Path(path or CATALOG_PATH).resolve()))


@lru_cache(maxsize=1)
def _index() -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    entries = load_catalog()
    for labels in (
        lambda e: [e["id"]],
        lambda e: [e["name"]],
        lambda e: e["aliases"],
    ):
        for entry in entries:
            for label in labels(entry):
                key = norm_text(label)
                if key:
                    index.setdefault(key, entry)
    return index


def _fallback(name: str) -> dict[str, Any]:
    """Build an unclassified entry with the same keys as catalog entries."""
    result: dict[str, Any] = {}
    for entry in load_catalog():
        for key, value in entry.items():
            if key not in result:
                result[key] = type(value)() if isinstance(value, (list, dict)) else None
    key_fn = getattr(_workout, "exercise_key", _slug)
    result.update(
        id=str(key_fn(name) or _slug(name) or "unknown"),
        name=name or "Unknown",
        aliases=[],
        primary_muscles=[],
        secondary_muscles=[],
        equipment="other",
        pattern="other",
        radar_axis=None,
    )
    return result


@lru_cache(maxsize=2048)
def _resolve(name: str) -> dict[str, Any]:
    canonical = str(_workout.canonical_name(name) or name) if name else ""
    candidates = [c for c in dict.fromkeys((norm_text(canonical), norm_text(name))) if c]
    index = _index()
    for candidate in candidates:
        if candidate in index:
            return index[candidate]

    best_score, best_entry = 0.0, None
    for candidate in candidates:
        wanted = set(candidate.split())
        for label, entry in index.items():
            tokens = set(label.split())
            score = len(wanted & tokens) / len(wanted | tokens)
            if score > best_score:
                best_score, best_entry = score, entry
    if best_entry is not None and best_score >= MIN_JACCARD:
        return best_entry
    return _fallback(name)


def resolve_exercise(name: str) -> dict[str, Any]:
    """Resolve a free-form exercise name to an independent catalog entry."""
    return copy.deepcopy(_resolve(str(name or "").strip()))


def search_exercises(
    query: str | None = None,
    muscle: str | None = None,
    equipment: str | None = None,
    pattern: str | None = None,
    radar_axis: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Filter the catalog; every supplied filter must match."""
    terms = norm_text(query).split()
    phrase = " ".join(terms)
    muscle_key = _slug(muscle)
    ranked: list[tuple[int, int, str, dict[str, Any]]] = []
    for entry in load_catalog():
        labels = [norm_text(x) for x in (entry["name"], entry["id"], *entry["aliases"])]
        haystack = " ".join(labels)
        if not all(term in haystack for term in terms):
            continue
        primary = muscle_key in entry["primary_muscles"]
        if muscle_key and not primary and muscle_key not in entry["secondary_muscles"]:
            continue
        if equipment and norm_text(equipment) not in map(norm_text, as_list(entry["equipment"])):
            continue
        if pattern and norm_text(pattern) not in map(norm_text, as_list(entry["pattern"])):
            continue
        if radar_axis and norm_text(radar_axis) != norm_text(entry["radar_axis"]):
            continue
        if not phrase or phrase in labels:
            text_rank = 0
        else:
            text_rank = 1 if labels[0].startswith(phrase) else 2
        ranked.append((text_rank, 0 if primary or not muscle_key else 1, entry["name"], entry))
    ranked.sort(key=lambda row: row[:3])
    return [copy.deepcopy(row[3]) for row in ranked[: max(0, int(limit))]]
