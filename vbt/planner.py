"""Progression, personal records, workout generation and plate loading."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from vbt.catalog import as_list, load_catalog, norm_text, resolve_exercise
from vbt.recovery import (
    DEFAULT_HISTORY,
    DEFAULT_OVERRIDES,
    SESSIONS,
    compute_recovery,
    load_all_workouts,
)

SPLITS: dict[str, tuple[str, ...]] = {
    "push": ("chest", "front_delts", "side_delts", "triceps"),
    "pull": ("lats", "upper_back", "rear_delts", "biceps", "forearms"),
    "legs": ("quads", "hamstrings", "glutes", "adductors", "calves"),
    "upper": (
        "chest", "lats", "upper_back", "front_delts", "side_delts", "rear_delts",
        "biceps", "triceps",
    ),
    "lower": ("quads", "hamstrings", "glutes", "lower_back", "adductors", "calves"),
    "full": ("quads", "chest", "lats", "hamstrings", "side_delts", "upper_back", "core"),
    "shoulders": ("front_delts", "side_delts", "rear_delts"),
    "arms": ("biceps", "triceps", "forearms"),
    "core": ("core", "lower_back"),
}
_SPLIT_ALIASES = {"full_body": "full", "fullbody": "full", "leg": "legs"}
_LOWER_BODY = {"quads", "hamstrings", "glutes", "lower_back"}
_PLATES = {
    "kg": (25.0, 20.0, 15.0, 10.0, 5.0, 2.5, 1.25),
    "lb": (45.0, 35.0, 25.0, 10.0, 5.0, 2.5),
}
_MAX_TARGET = 2000.0


def _epley(kg: float, reps: int) -> float:
    if kg <= 0 or reps <= 0:
        return 0.0
    return kg if reps == 1 else kg * (1 + reps / 30)


def _is_compound(entry: dict[str, Any]) -> bool:
    if isinstance(entry.get("compound"), bool):
        return entry["compound"]
    if "isolation" in norm_text(entry.get("pattern")):
        return False
    return len(entry["secondary_muscles"]) >= 2 or len(entry["primary_muscles"]) >= 2


def _increment(entry: dict[str, Any]) -> float:
    equipment = {norm_text(e) for e in as_list(entry.get("equipment"))}
    if equipment & {"dumbbell", "dumbbells"}:
        return 2.0
    if "barbell" in equipment and _LOWER_BODY & set(entry["primary_muscles"]):
        return 5.0
    return 2.5


def _round_load(kg: float, step: float = 2.5) -> float:
    return round(round(kg / step) * step, 2)


def _maximum(values: Iterable[float | None]) -> float | None:
    return max((v for v in values if v is not None), default=None)


def _group_history(workouts: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group working sets by exercise id, then calendar day."""
    grouped: dict[str, dict[str, Any]] = {}
    for workout in workouts:
        day = workout["date"][:10]
        for exercise in workout["exercises"]:
            sets = [s for s in exercise["sets"] if not s["warmup"]]
            if not sets:
                continue
            entry = resolve_exercise(exercise["name"])
            record = grouped.setdefault(entry["id"], {"entry": entry, "days": {}})
            record["days"].setdefault(day, []).extend(sets)
    return grouped


def _day_summary(day: str, sets: list[dict[str, Any]]) -> dict[str, Any]:
    top = max(sets, key=lambda s: (s["weight_kg"], s["reps"]))
    same_load = [s for s in sets if s["weight_kg"] == top["weight_kg"]]
    return {
        "date": day,
        "kg": round(top["weight_kg"], 2),
        "reps": top["reps"],
        "sets": len(sets),
        "best_velocity": _maximum(s["best_velocity"] for s in same_load),
        "failure_score": _maximum(s["failure_score"] for s in same_load),
        "rpe": _maximum(s["rpe"] for s in same_load),
        "epley_e1rm": round(max(_epley(s["weight_kg"], s["reps"]) for s in sets), 1),
        "volume_kg": round(sum(s["weight_kg"] * s["reps"] for s in sets), 1),
    }


def _effort(summary: dict[str, Any]) -> float | None:
    if summary["failure_score"] is not None:
        return float(np.clip(summary["failure_score"], 0, 100))
    if summary["rpe"] is not None:
        return float(np.clip((summary["rpe"] - 5) * 20, 0, 100))
    return None


def _overload(entry: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
    low, high = (5, 10) if _is_compound(entry) else (8, 15)
    if record is None:
        return {
            "exercise": entry["name"], "action": "hold",
            "suggested_kg": None, "suggested_reps": low,
            "last_kg": None, "last_reps": None,
            "last_best_velocity": None, "last_failure_score": None,
            "rationale": "No history yet: pick a load that leaves 2-3 reps in reserve.",
            "history": [],
        }
    history = [_day_summary(day, sets) for day, sets in sorted(record["days"].items())]
    last = history[-1]
    previous = history[-2] if len(history) > 1 else None
    kg, reps, effort = last["kg"], last["reps"], _effort(last)

    recent = [h["epley_e1rm"] for h in history[-3:]]
    declining = (
        len(recent) == 3 and recent[0] > recent[1] > recent[2] > 0
        and recent[2] < 0.95 * recent[0] and effort is not None and effort >= 85
    )
    slowdown = 0.0
    if (
        previous and kg > 0 and previous["kg"] == kg
        and previous["best_velocity"] and last["best_velocity"]
    ):
        slowdown = 1 - last["best_velocity"] / previous["best_velocity"]

    if kg > 0 and (declining or slowdown > 0.15):
        action, new_kg, new_reps = "deload", _round_load(kg * 0.9), max(low, min(reps, high))
        reason = (
            "Estimated 1RM fell across three sessions at high effort"
            if declining else f"Best velocity fell {slowdown:.0%} at the same load"
        )
        rationale = f"{reason}; reduce load about 10% to recover."
    elif effort is not None and effort >= 90:
        action, new_kg, new_reps = "hold", kg, max(1, reps)
        rationale = "The last top set was near failure; repeat it with better reserve."
    elif kg > 0 and (reps >= high or (effort is not None and effort <= 55 and reps >= low)):
        action, new_kg = "increase_load", round(kg + _increment(entry), 2)
        new_reps = low if reps >= high else reps
        rationale = (
            f"Reached the top of the {low}-{high} rep range; add load and rebuild reps."
            if reps >= high else "The last top set left ample reserve; add load."
        )
    else:
        action, new_kg, new_reps = "add_rep", kg, reps + 1
        rationale = f"Add one rep while building through the {low}-{high} range."
        if kg <= 0:
            rationale = "No external load recorded; progress by adding one rep."
    return {
        "exercise": entry["name"],
        "action": action,
        "suggested_kg": new_kg,
        "suggested_reps": new_reps,
        "last_kg": kg,
        "last_reps": reps,
        "last_best_velocity": last["best_velocity"],
        "last_failure_score": last["failure_score"],
        "rationale": rationale,
        "history": history,
    }


def progressive_overload(
    exercise_name: str,
    root: str | Path = SESSIONS,
    history_path: str | Path = DEFAULT_HISTORY,
) -> dict[str, Any]:
    """Recommend the next top set from daily exercise history."""
    entry = resolve_exercise(exercise_name)
    grouped = _group_history(load_all_workouts(root, history_path))
    return _overload(entry, grouped.get(entry["id"]))


def _weekly_streak(days: Iterable[date]) -> int:
    weeks = {day - timedelta(days=day.weekday()) for day in days}
    today = date.today()
    cursor = today - timedelta(days=today.weekday())
    if cursor not in weeks:
        cursor -= timedelta(weeks=1)
    streak = 0
    while cursor in weeks:
        streak += 1
        cursor -= timedelta(weeks=1)
    return streak


def personal_records(
    root: str | Path = SESSIONS, history_path: str | Path = DEFAULT_HISTORY
) -> dict[str, Any]:
    """Return working-set records; speed PR is the best mean velocity in m/s.

    Sensor recordings from one day count as one workout, or as part of an imported
    workout when one exists on that day.
    """
    workouts = [w for w in load_all_workouts(root, history_path) if w["exercises"]]
    imported = [w["date"][:10] for w in workouts if w["source"] == "imported"]
    sensor_days = {w["date"][:10] for w in workouts if w["source"] == "sensor"}
    total_volume = 0.0
    records: dict[str, dict[str, Any]] = {}
    for record in _group_history(workouts).values():
        sets = [s for day_sets in record["days"].values() for s in day_sets]
        volumes = [s["weight_kg"] * s["reps"] for s in sets]
        total_volume += sum(volumes)
        vbt_e1rm = _maximum(s["vbt_e1rm"] for s in sets)
        speed = _maximum(s["best_velocity"] for s in sets)
        records[record["entry"]["name"]] = {
            "heaviest_kg": round(max(s["weight_kg"] for s in sets), 2),
            "best_epley_e1rm": round(max(_epley(s["weight_kg"], s["reps"]) for s in sets), 1),
            "best_vbt_e1rm": round(vbt_e1rm, 1) if vbt_e1rm is not None else None,
            "best_speed_pr": round(speed, 3) if speed is not None else None,
            "best_set_volume": round(max(volumes), 1),
            "last_date": max(record["days"]),
        }
    return {
        "all_time_volume_kg": round(total_volume, 1),
        "total_workouts": len(imported) + len(sensor_days - set(imported)),
        "weekly_streak": _weekly_streak(
            datetime.fromisoformat(w["date"]).date() for w in workouts
        ),
        "exercises": dict(sorted(records.items())),
    }


def _select_exercises(
    targets: tuple[str, ...],
    readiness: dict[str, float],
    known: set[str],
    equipment: str | Iterable[str] | None,
    count: int,
) -> list[dict[str, Any]]:
    allowed = {norm_text(e) for e in as_list(equipment)}
    pool = [
        e for e in load_catalog()
        if e["primary_muscles"] and e["primary_muscles"][0] in targets
        and (not allowed or allowed & {norm_text(q) for q in as_list(e["equipment"])})
    ]
    chosen: list[dict[str, Any]] = []
    covered: Counter[str] = Counter()
    patterns: Counter[str] = Counter()

    def score(entry: dict[str, Any]) -> tuple[float, str]:
        primary = entry["primary_muscles"]
        value = min(readiness.get(m, 100.0) for m in primary)
        value += 25 * (entry["id"] in known) + 10 * _is_compound(entry)
        value -= 40 * float(np.mean([covered[m] for m in primary]))
        value -= 15 * patterns[norm_text(entry["pattern"])]
        return value, entry["name"]

    while pool and len(chosen) < count:
        best = max(pool, key=score)
        pool.remove(best)
        chosen.append(best)
        covered.update(best["primary_muscles"])
        patterns[norm_text(best["pattern"])] += 1
    return sorted(chosen, key=lambda e: not _is_compound(e))


def generate_workout(
    split: str = "auto",
    recovery: dict[str, Any] | None = None,
    root: str | Path = SESSIONS,
    history_path: str | Path = DEFAULT_HISTORY,
    equipment: str | Iterable[str] | None = None,
    n_exercises: int = 6,
) -> dict[str, Any]:
    """Build a workout from readiness, training history and available equipment."""
    chosen_split = norm_text(split).replace(" ", "_")
    chosen_split = _SPLIT_ALIASES.get(chosen_split, chosen_split)
    if chosen_split != "auto" and chosen_split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose auto or {', '.join(SPLITS)}")
    if n_exercises < 1:
        raise ValueError("n_exercises must be at least 1")
    if recovery is None:
        recovery = compute_recovery(root, history_path, DEFAULT_OVERRIDES)
    muscles = recovery.get("muscles") or {}
    readiness = {m: float(v.get("readiness_pct", 100)) for m, v in muscles.items()}

    def average(name: str) -> float:
        return float(np.mean([readiness.get(m, 100.0) for m in SPLITS[name]]))

    automatic = chosen_split == "auto"
    if automatic:
        chosen_split = max(
            ("push", "pull", "legs"),
            key=lambda name: (
                round(average(name), 1),
                -sum(float((muscles.get(m) or {}).get("sets_7d") or 0) for m in SPLITS[name]),
            ),
        )
    targets = SPLITS[chosen_split]
    grouped = _group_history(load_all_workouts(root, history_path))
    exercises = []
    for entry in _select_exercises(targets, readiness, set(grouped), equipment, n_exercises):
        plan = _overload(entry, grouped.get(entry["id"]))
        compound = _is_compound(entry)
        ready = min(readiness.get(m, 100.0) for m in entry["primary_muscles"])
        kg, rationale = plan["suggested_kg"], plan["rationale"]
        sets = 2 if ready < 50 else 4 if compound and ready >= 75 else 3
        if ready < 50:
            rationale += f" Readiness is {ready:.0f}%, so sets are reduced."
            if kg and plan["action"] != "deload":
                kg = _round_load(min(kg, plan["last_kg"]) * 0.9)
                rationale += " Load is also reduced about 10%."
        exercises.append({
            "name": entry["name"],
            "sets": sets,
            "suggested_kg": kg,
            "suggested_reps": plan["suggested_reps"],
            "rest_s": 150 if compound else 75,
            "rationale": rationale,
            "primary_muscles": list(entry["primary_muscles"]),
        })
    mean_ready = average(chosen_split)
    rationale = f"{chosen_split.capitalize()} muscles average {mean_ready:.0f}% readiness"
    rationale += ", the best choice among push, pull and legs." if automatic else "."
    if mean_ready < 50:
        rationale += " Recovery is low; consider resting instead."
    if len(exercises) < n_exercises:
        rationale += f" Only {len(exercises)} catalog exercises matched the filters."
    return {
        "split": chosen_split,
        "target_muscles": list(targets),
        "rationale": rationale,
        "exercises": exercises,
    }


def plate_calculator(
    target_kg: float,
    bar_kg: float = 20.0,
    unit: str = "kg",
    available_plates: Iterable[float] | Mapping[float, int] | None = None,
) -> dict[str, Any]:
    """Find the closest symmetric plate stack, preferring lighter then fewer plates.

    All weights, including the ``*_kg`` fields, are expressed in ``unit``. With pounds,
    the default 20 bar is treated as a standard 45 lb bar. An iterable of plates means
    unlimited supply; a mapping gives the total number owned of each plate.
    """
    unit = str(unit).strip().lower()
    unit = {"lbs": "lb", "kgs": "kg"}.get(unit, unit)
    if unit not in _PLATES:
        raise ValueError("unit must be 'kg' or 'lb'")
    target, bar = float(target_kg), float(bar_kg)
    if unit == "lb" and bar == 20.0:
        bar = 45.0
    if not (0 <= target <= _MAX_TARGET and 0 <= bar <= _MAX_TARGET):
        raise ValueError(f"target and bar must be between 0 and {_MAX_TARGET:g}")

    if isinstance(available_plates, Mapping):
        stock = {float(p): int(n) // 2 for p, n in available_plates.items()}
    else:
        plates = _PLATES[unit] if available_plates is None else available_plates
        stock = {float(p): None for p in plates}
    if any(not math.isfinite(p) or p < 0.1 for p in stock):
        raise ValueError("plates must be finite and weigh at least 0.1")

    # Integer thousandths keep sums exact; map each per-side sum to its shortest stack.
    need = max(0.0, (target - bar) / 2) * 1000
    limit = need + max(stock, default=0.0) * 1000
    stacks: dict[int, tuple[float, ...]] = {0: ()}
    for plate in sorted(stock, reverse=True):
        weight, available = round(plate * 1000), stock[plate]
        updated = dict(stacks)
        for base, stack in stacks.items():
            most = int((limit - base) // weight)
            if available is not None:
                most = min(most, available)
            for count in range(1, most + 1):
                total = base + count * weight
                if total not in updated or len(stack) + count < len(updated[total]):
                    updated[total] = stack + (plate,) * count
        stacks = updated
    side = min(stacks, key=lambda s: (abs(s - need), s, len(stacks[s])))
    per_side = list(stacks[side])
    achievable = round(bar + 2 * side / 1000, 3)
    counts = Counter(per_side)
    stack_text = " + ".join(
        f"{n}×{p:g}" if n > 1 else f"{p:g}" for p, n in sorted(counts.items(), reverse=True)
    )
    return {
        "target_kg": target,
        "achievable_kg": achievable,
        "delta_kg": round(achievable - target, 3),
        "bar_kg": bar,
        "unit": unit,
        "per_side": per_side,
        "stack_text": (
            f"{bar:g} {unit} bar + {stack_text} {unit} per side"
            if per_side else f"{bar:g} {unit} bar only"
        ),
    }
