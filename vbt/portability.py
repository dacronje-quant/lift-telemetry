"""Import, convert and export workout logs (Motra, Strong, Hevy) using only the stdlib.

All parsers return a list of canonical workouts: weights in kg, distances in metres,
durations in seconds and timestamps as naive local ISO-8601 strings.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_HISTORY = Path(__file__).resolve().parents[1] / "data/history/imported_workouts.json"

IMPORT_FORMATS = (
    "auto", "motra", "motra-xlsx", "motra-csv", "strong-csv", "hevy-csv", "hevy-api", "json",
)
EXPORT_FORMATS = ("strong-csv", "hevy-csv", "json", "markdown")

STRONG_COLUMNS = [
    "Date", "Workout Name", "Duration", "Exercise Name", "Set Order", "Weight", "Reps",
    "Distance", "Seconds", "Notes", "Workout Notes", "RPE",
]
HEVY_COLUMNS = [
    "title", "start_time", "end_time", "description", "exercise_title", "superset_id",
    "exercise_notes", "set_index", "set_type", "weight_kg", "reps", "distance_km",
    "duration_seconds", "rpe",
]

_LB = 0.45359237
_WEIGHT = {"kg": 1.0, "kgs": 1.0, "lb": _LB, "lbs": _LB, "pounds": _LB}
_DISTANCE = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometers": 1000.0, "kilometres": 1000.0,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
    "yd": 0.9144, "yds": 0.9144, "yards": 0.9144, "ft": 0.3048, "feet": 0.3048,
}
_EPOCH = datetime(1899, 12, 30)
_EPOCH_1904 = datetime(1904, 1, 1)
_MAX_SERIAL = 2958466
_MAX_PART_BYTES = 256 * 1024 * 1024

_META = {
    "workout start", "workout end", "total duration", "burned calories", "total tvl",
    "effort", "avg hr", "note", "heart rate zones", "all sets",
}

# Canonical field -> accepted column names (normalised by _label), per source.
_COLUMNS: dict[str, dict[str, tuple[str, ...]]] = {
    "motra": {
        "title": ("workout name", "workout title", "workout", "title"),
        "start": ("workout start", "start time", "date", "start"),
        "end": ("workout end", "end time", "end"),
        "workout_duration": ("total duration", "workout duration"),
        "workout_notes": ("workout note", "workout notes"),
        "calories": ("burned calories", "calories"),
        "avg_hr": ("avg hr",),
        "exercise": ("exercise", "exercise name"),
        "weight": ("weight",),
        "weight_unit": ("weight unit",),
        "reps": ("reps",),
        "duration": ("time", "seconds", "duration"),
        "distance": ("distance",),
        "distance_unit": ("distance unit",),
        "rest": ("rest",),
        "rpe": ("effort", "rpe"),
        "notes": ("note", "notes"),
        "set_type": ("set type",),
        "auto": ("auto detected",),
    },
    "strong": {
        "title": ("workout name",),
        "start": ("date",),
        "workout_duration": ("duration", "workout duration"),
        "workout_notes": ("workout notes",),
        "exercise": ("exercise name",),
        "weight": ("weight",),
        "weight_unit": ("weight unit",),
        "reps": ("reps",),
        "duration": ("seconds",),
        "distance": ("distance",),
        "distance_unit": ("distance unit",),
        "rpe": ("rpe",),
        "notes": ("notes",),
        "set_type": ("set order",),
    },
    "hevy": {
        "title": ("title",),
        "start": ("start time",),
        "end": ("end time",),
        "workout_notes": ("description",),
        "exercise": ("exercise title",),
        "weight": ("weight",),
        "reps": ("reps",),
        "duration": ("duration",),
        "distance": ("distance",),
        "rpe": ("rpe",),
        "notes": ("exercise notes",),
        "set_type": ("set type",),
    },
}


# --------------------------------------------------------------------------- values


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _tidy(n: float | None) -> int | float | None:
    if n is None:
        return None
    n = round(n, 3)
    return int(n) if n == int(n) else n


def _num(v: Any) -> float | None:
    """Parse the first number in a value, accepting '1,234.5', '22,5' and '100 kg'."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) if math.isfinite(v) else None
    if not isinstance(v, str):
        return None
    m = re.search(r"[-+]?(?:\d[\d.,]*|[.,]\d+)", v)
    if not m:
        return None
    s = m.group().rstrip(".,")
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _measure(v: Any, factors: dict[str, float], *units: str) -> float | None:
    """Convert to base units; a unit in the cell itself beats the supplied fallbacks."""
    n = _num(v)
    if n is None:
        return None
    own = re.search(r"([a-z]+)\.?\s*$", v.lower()) if isinstance(v, str) else None
    for unit in (own.group(1) if own else "", *units):
        if unit in factors:
            return round(n * factors[unit], 3)
    return round(n, 3)


def _dur(v: Any) -> int | None:
    """Parse a duration in seconds from Excel times, 'h:mm:ss', 'm:ss', '1h 5m' or numbers."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, timedelta):
        return round(v.total_seconds())
    if isinstance(v, datetime):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, (int, float)):
        if not math.isfinite(v):
            return None
        return round(v * 86400) if 0 < v < 1 else round(v)
    s = str(v).strip().lower()
    if m := re.match(r"\d+(?::\d+(?:\.\d+)?){1,2}", s):
        total = 0.0
        for part in m.group().split(":"):
            total = total * 60 + float(part)
        return round(total)
    if parts := re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", s):
        return round(sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts))
    n = _num(s)
    return None if n is None else round(n)


@lru_cache(maxsize=4096)
def _parse_dt(raw: str) -> datetime | None:
    s = re.sub(r"\s+", " ", raw).strip()
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        pass
    s = re.sub(r",|\bat\b", " ", s, flags=re.I)
    s = re.sub(r"^\s*(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?\s+", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    # Slash dates are ambiguous: AM/PM implies US month-first, otherwise day-first.
    slashes = ["%d/%m/%Y", "%m/%d/%Y"]
    if re.search(r"[ap]m$", s, flags=re.I):
        slashes.reverse()
    days = ["%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y", "%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y"]
    for day in days + slashes:
        for clock in ("", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M:%S %p"):
            try:
                return datetime.strptime(s, day + clock)
            except ValueError:
                continue
    return None


def _dt(v: Any) -> datetime | None:
    """Parse a timestamp to naive local time; aware values use the system timezone."""
    if isinstance(v, datetime):
        d: datetime | None = v
    elif isinstance(v, date):
        d = datetime(v.year, v.month, v.day)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        if 20000 < v < 80000:
            d = _EPOCH + timedelta(seconds=round(v * 86400))
        elif 1e8 < v < 1e14:
            d = datetime.fromtimestamp(v / 1000 if v > 1e11 else v)
        else:
            d = None
    else:
        d = _parse_dt(v) if isinstance(v, str) and v.strip() else None
    return d.astimezone().replace(tzinfo=None) if d and d.tzinfo else d


def _rpe(v: Any) -> int | float | None:
    n = _num(v)
    if n is None:
        return None
    if isinstance(v, str) and "rir" in v.lower():
        n = 10 - n
    return _tidy(n) if 0 < n <= 10 else None


def _label(cell: Any) -> tuple[str, str]:
    """Split a header such as 'Weight (kg)' or 'weight_kg' into (name, unit)."""
    if not isinstance(cell, str):
        return "", ""
    s = re.sub(r"[\s_]+", " ", cell.lower()).strip().rstrip(":").strip()
    m = re.fullmatch(r"(.+?)(?: ?\(([^)]*)\)| (kgs?|lbs?|km|miles|meters|seconds))", s)
    return (m[1].strip(), (m[2] or m[3] or "").strip()) if m else (s, "")


# --------------------------------------------------------------------------- canonical model


def _make_set(exercise: str, **values: Any) -> dict[str, Any]:
    return {
        "exercise": exercise, "kg": None, "reps": None, "rpe": None, "warmup": False,
        "set": None, "rest_s": None, "duration_s": None, "distance_m": None, "notes": "",
        "auto_detected": False,
    } | values


def _workout(
    source: str,
    title: str,
    start: datetime | None,
    end: datetime | None,
    sets: list[dict[str, Any]],
    *,
    uid: str = "",
    duration_s: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    title = title or "Workout"
    span = round((end - start).total_seconds()) if start and end and end >= start else None
    if duration_s and span and abs(duration_s * 60 - span) <= 60:
        duration_s *= 60  # 'h:mm' was read as 'm:ss'; start and end times disambiguate it
    duration_s = duration_s or span
    if start and end is None and duration_s:
        end = start + timedelta(seconds=duration_s)
    counts: Counter[str] = Counter()
    for s in sets:
        counts[s["exercise"]] += 1
        s["set"] = counts[s["exercise"]]
    slug = re.sub(r"\W+", "-", title.lower()).strip("-") or "workout"
    stamp = start.strftime("%Y%m%dT%H%M%S") if start else "undated"
    return {
        "id": uid or f"{source}-{stamp}-{slug}",
        "date": start.date().isoformat() if start else None,
        "start_local": start.isoformat(timespec="seconds") if start else None,
        "end_local": end.isoformat(timespec="seconds") if end else None,
        "title": title,
        "duration_s": duration_s,
        "calories": None,
        "avg_hr": None,
        "hr_zones": None,
        "effort": None,
        "notes": "",
        "source": source,
        "sets": sets,
    } | extra


def _set_kind(kind: str) -> tuple[bool, str]:
    """Return (is_warmup, note), where the note preserves special set types."""
    k = kind.strip().lower()
    if k == "w" or "warm" in k:
        return True, ""
    if not k or _num(k) is not None or k.startswith(("normal", "work", "regular", "standard")):
        return False, ""
    name = {"d": "drop set", "dropset": "drop set", "f": "failure"}.get(k, k)
    return False, f"Set type: {name}"


def _join(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


class _Table:
    """Maps canonical field names onto the columns of one header row."""

    def __init__(self, header: list[Any], source: str) -> None:
        names: dict[str, tuple[int, str]] = {}
        for i, cell in enumerate(header):
            name, unit = _label(cell)
            names.setdefault(name, (i, unit))
        self.cols = {
            field: next((names[a] for a in aliases if a in names), None)
            for field, aliases in _COLUMNS[source].items()
        }

    def get(self, row: list[Any], field: str) -> Any:
        col = self.cols.get(field)
        return row[col[0]] if col and col[0] < len(row) else None

    def unit(self, row: list[Any], field: str) -> str:
        col = self.cols.get(field)
        return _text(self.get(row, f"{field}_unit")).lower() or (col[1] if col else "")

    def build_set(self, row: list[Any], exercise: str, default_unit: str) -> dict[str, Any]:
        warmup, tag = _set_kind(_text(self.get(row, "set_type")))
        far = "km" if default_unit.lower().startswith("kg") else "mi"
        duration = _dur(self.get(row, "duration")) or None
        distance = _measure(
            self.get(row, "distance"), _DISTANCE, self.unit(row, "distance"), far
        ) or None
        reps = _tidy(_num(self.get(row, "reps")))
        if reps == 0 and (duration or distance):
            reps = None
        return _make_set(
            exercise,
            kg=_measure(
                self.get(row, "weight"), _WEIGHT, self.unit(row, "weight"), default_unit.lower()
            ),
            reps=reps,
            rpe=_rpe(self.get(row, "rpe")),
            warmup=warmup,
            rest_s=_dur(self.get(row, "rest")) or None,
            duration_s=duration,
            distance_m=distance,
            notes=_join(_text(self.get(row, "notes")), tag),
            auto_detected=_text(self.get(row, "auto")).lower() in {"true", "yes", "y", "1"},
        )


# --------------------------------------------------------------------------- xlsx reader


def _part(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > _MAX_PART_BYTES:
        raise ValueError(f"XLSX part too large: {name}")
    return ET.fromstring(zf.read(info))


def _rich_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(t.text or "" for t in node.findall("{*}t") + node.findall("{*}r/{*}t"))


def _format_kind(fmt_id: int, custom: dict[int, str]) -> str:
    """Classify a number format as 'date', 'time' or '' (plain number)."""
    if fmt_id in custom:
        code = re.sub(
            r'"[^"]*"|\\.|\[(?!h+\]|m+\]|s+\])[^\]]*\]', "", custom[fmt_id].lower()
        )
        if re.search(r"[yd]", code):
            return "date"
        return "time" if re.search(r"[hms]", code) else ""
    if 14 <= fmt_id <= 17 or fmt_id == 22 or 27 <= fmt_id <= 36 or 50 <= fmt_id <= 58:
        return "date"
    return "time" if 18 <= fmt_id <= 21 or 45 <= fmt_id <= 47 else ""


def _style_kinds(root: ET.Element | None) -> list[str]:
    if root is None:
        return []
    custom = {
        int(n.get("numFmtId", "0")): n.get("formatCode", "")
        for n in root.iterfind("{*}numFmts/{*}numFmt")
    }
    return [
        _format_kind(int(xf.get("numFmtId", "0")), custom)
        for xf in root.iterfind("{*}cellXfs/{*}xf")
    ]


def _first_sheet(zf: zipfile.ZipFile, workbook: ET.Element) -> ET.Element:
    sheet = workbook.find("{*}sheets/{*}sheet")
    if sheet is None:
        raise ValueError("XLSX workbook contains no sheets")
    rel_id = next((v for k, v in sheet.attrib.items() if k.endswith("}id")), None)
    rels = _part(zf, "xl/_rels/workbook.xml.rels")
    target = "worksheets/sheet1.xml"
    if rels is not None:
        for rel in rels:
            if rel.get("Id") == rel_id:
                target = rel.get("Target", target)
                break
    root = _part(zf, target.lstrip("/") if target.startswith("/") else f"xl/{target}")
    if root is None:
        raise ValueError(f"XLSX worksheet not found: {target}")
    return root


def _cell_value(cell: ET.Element, shared: list[str], kinds: list[str], epoch: datetime) -> Any:
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return _rich_text(cell.find("{*}is"))
    raw = cell.findtext("{*}v")
    if raw is None or kind == "e":
        return None
    if kind == "s":
        return shared[int(raw)]
    if kind == "b":
        return raw.strip() in {"1", "true"}
    if kind == "d":
        return _dt(raw) or raw
    if kind == "str":
        return raw
    try:
        value = float(raw)
    except ValueError:
        return raw
    style = int(cell.get("s", "0"))
    fmt = kinds[style] if style < len(kinds) else ""
    if fmt and 0 <= value < _MAX_SERIAL:
        delta = timedelta(seconds=round(value * 86400))
        return delta if fmt == "time" and value < 1000 else epoch + delta
    return int(value) if value.is_integer() else value


def read_xlsx_rows(src: str | Path | bytes) -> list[list[Any]]:
    """Read the first worksheet as a dense list of rows, keeping blank rows and cells.

    Date-formatted cells become datetime; time-only cells become timedelta.
    """
    with zipfile.ZipFile(io.BytesIO(src) if isinstance(src, bytes) else src) as zf:
        workbook = _part(zf, "xl/workbook.xml")
        if workbook is None:
            raise ValueError("not an XLSX file: xl/workbook.xml is missing")
        strings = _part(zf, "xl/sharedStrings.xml")
        shared = [] if strings is None else [_rich_text(si) for si in strings.iterfind("{*}si")]
        kinds = _style_kinds(_part(zf, "xl/styles.xml"))
        props = workbook.find("{*}workbookPr")
        is_1904 = props is not None and props.get("date1904") in {"1", "true"}
        epoch = _EPOCH_1904 if is_1904 else _EPOCH
        sheet = _first_sheet(zf, workbook)

    rows: list[list[Any]] = []
    position = 0
    for node in sheet.iterfind("{*}sheetData/{*}row"):
        position = int(node.get("r", position + 1))
        values: list[Any] = []
        col = -1
        for cell in node.iterfind("{*}c"):
            letters = re.match(r"[A-Z]+", cell.get("r", "").upper())
            if letters:
                col = 0
                for ch in letters.group():
                    col = col * 26 + ord(ch) - 64
                col -= 1
            else:
                col += 1
            value = _cell_value(cell, shared, kinds, epoch)
            if value is not None:
                values.extend([None] * (col + 1 - len(values)))
                values[col] = value
        if values:
            rows.extend([] for _ in range(position - 1 - len(rows)))
            rows.append(values)
    return rows


# --------------------------------------------------------------------------- parsers


def _meta_name(cell: Any) -> str:
    name = _label(cell)[0]
    zone = re.fullmatch(r"(?:hr |heart rate )?zone ?([1-5])(?: ?[:(\-–].*)?", name)
    if zone:
        return f"zone {zone[1]}"
    return name if name in _META else ""


def _motra_meta(rows: list[list[Any]]) -> dict[str, Any]:
    """Collect metadata whose value sits right of its label or directly beneath it."""
    out: dict[str, Any] = {}
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            name = _meta_name(cell)
            if not name or name in out:
                continue
            value = next((v for v in row[c + 1:] if not _blank(v)), None)
            if value is None or _meta_name(value):
                below = rows[r + 1] if r + 1 < len(rows) else []
                value = below[c] if c < len(below) else None
                if _blank(value) or _meta_name(value):
                    value = None
            out[name] = value
    return out


def _motra_sets(rows: list[list[Any]], default_unit: str) -> list[dict[str, Any]]:
    table = _Table(rows[0], "motra")
    sets: list[dict[str, Any]] = []
    exercise = ""
    for row in rows[1:]:
        name = _text(table.get(row, "exercise"))
        if name.lower() == "exercise":
            continue
        exercise = name or exercise
        has_data = any(
            not _blank(table.get(row, f)) for f in ("weight", "reps", "duration", "distance")
        )
        if exercise and has_data:
            sets.append(table.build_set(row, exercise, default_unit))
    return sets


def parse_motra_block_xlsx(rows: list[list[Any]], default_unit: str = "kg") -> list[dict[str, Any]]:
    """Parse Motra's export, where workouts are stacked as title/metadata/'All Sets' blocks."""
    labels = [{_label(c)[0] for c in row} for row in rows]
    starts = [i for i, ls in enumerate(labels) if "workout start" in ls and "exercise" not in ls]

    heads: list[tuple[int, int, str]] = []  # (first row of block, 'Workout Start' row, title)
    for k, i in enumerate(starts):
        floor = starts[k - 1] if k else -1
        first, title = i, ""
        for j in range(i - 1, floor, -1):
            cells = [c for c in rows[j] if not _blank(c)]
            if not cells:
                continue
            # Later blocks follow a set table, so a multi-cell row there is a set, not a title.
            if (k == 0 or len(cells) == 1) and not _meta_name(cells[0]):
                first, title = j, _text(cells[0])
            break
        heads.append((first, i, title))

    workouts = []
    for k, (_, i, title) in enumerate(heads):
        stop = heads[k + 1][0] if k + 1 < len(heads) else len(rows)
        table_at = next(
            (
                j for j in range(i, stop)
                if "exercise" in labels[j] and labels[j] & {"reps", "weight", "time"}
            ),
            stop,
        )
        meta = _motra_meta(rows[i:table_at])
        zones = {
            f"zone_{n}": seconds
            for n in range(1, 6)
            if (seconds := _dur(meta.get(f"zone {n}"))) is not None
        }
        effort = _tidy(_num(meta.get("effort")))
        workouts.append(
            _workout(
                "motra",
                title,
                _dt(meta.get("workout start")),
                _dt(meta.get("workout end")),
                _motra_sets(rows[table_at:stop], default_unit) if table_at < stop else [],
                duration_s=_dur(meta.get("total duration")),
                calories=_tidy(_num(meta.get("burned calories"))),
                avg_hr=_tidy(_num(meta.get("avg hr"))),
                hr_zones=zones or None,
                effort=effort if effort is not None else _text(meta.get("effort")) or None,
                notes=_text(meta.get("note")),
            )
        )
    return workouts


def _csv_rows(text: str) -> list[list[str]]:
    text = text.lstrip("\ufeff")
    line = next((ln for ln in text.splitlines() if re.search(r"[,;\t]", ln)), "")
    delimiter = max(",;\t", key=line.count)
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


def _parse_flat(rows: list[list[Any]], source: str, default_unit: str) -> list[dict[str, Any]]:
    """Parse a one-row-per-set table, grouping rows by workout start and title."""
    wanted = set(_COLUMNS[source]["exercise"])
    header = next((i for i, r in enumerate(rows) if wanted & {_label(c)[0] for c in r}), None)
    if header is None:
        raise ValueError(f"no exercise column found; not a recognised {source} export")
    table = _Table(rows[header], source)
    groups: dict[tuple[str, str], tuple[list[Any], list[dict[str, Any]]]] = {}
    seen_notes: set[tuple[Any, ...]] = set()

    for row in rows[header + 1:]:
        if all(_blank(c) for c in row):
            continue
        key = (_text(table.get(row, "start")), _text(table.get(row, "title")))
        sets = groups.setdefault(key, (row, []))[1]
        exercise = _text(table.get(row, "exercise"))
        if not exercise:
            continue
        order = _text(table.get(row, "set_type")).lower()
        if source == "strong" and order in {"rest timer", "note"}:
            if sets and order == "note":
                sets[-1]["notes"] = _join(sets[-1]["notes"], _text(table.get(row, "notes")))
            elif sets:
                sets[-1]["rest_s"] = _dur(table.get(row, "duration")) or None
            continue
        entry = table.build_set(row, exercise, default_unit)
        if source == "hevy":  # exercise-level notes repeat on every row; keep the first
            note = _text(table.get(row, "notes"))
            if note and (key, exercise, note) in seen_notes:
                entry["notes"] = _set_kind(order)[1]
            seen_notes.add((key, exercise, note))
        sets.append(entry)

    return [
        _workout(
            source,
            _text(table.get(row, "title")),
            _dt(table.get(row, "start")),
            _dt(table.get(row, "end")),
            sets,
            duration_s=_dur(table.get(row, "workout_duration")),
            calories=_tidy(_num(table.get(row, "calories"))),
            avg_hr=_tidy(_num(table.get(row, "avg_hr"))),
            notes=_text(table.get(row, "workout_notes")),
        )
        for row, sets in groups.values()
    ]


def _parse_motra_rows(rows: list[list[Any]], default_unit: str) -> list[dict[str, Any]]:
    return parse_motra_block_xlsx(rows, default_unit) or _parse_flat(rows, "motra", default_unit)


def parse_motra_csv(text: str, default_unit: str = "kg") -> list[dict[str, Any]]:
    """Parse Motra CSV, either in the stacked block layout or as one row per set."""
    return _parse_motra_rows(_csv_rows(text), default_unit)


def parse_strong_csv_all(text: str, default_unit: str = "kg") -> list[dict[str, Any]]:
    """Parse every workout in a Strong CSV; unlabelled distances are km (kg) or miles (lb)."""
    return _parse_flat(_csv_rows(text), "strong", default_unit)


def parse_hevy_csv_all(text: str, default_unit: str = "kg") -> list[dict[str, Any]]:
    """Parse every workout in a Hevy CSV export."""
    return _parse_flat(_csv_rows(text), "hevy", default_unit)


def _json_items(data: Any) -> list[dict[str, Any]]:
    """Unwrap a list, {'workouts': []}, {'events': []}, {'workout': {}} or a bare workout."""
    if isinstance(data, dict):
        for key in ("workouts", "events"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError("JSON does not contain a list of workouts")
    items = [d.get("workout", d) if isinstance(d, dict) else d for d in data]
    return [d for d in items if isinstance(d, dict) and ("exercises" in d or "sets" in d)]


def parse_hevy_api_all(data: Any) -> list[dict[str, Any]]:
    """Parse decoded Hevy API JSON (workout pages, events or a single workout)."""
    workouts = []
    for w in _json_items(data):
        sets = []
        for exercise in w.get("exercises") or []:
            name = _text(exercise.get("title")) or "Unknown exercise"
            for i, s in enumerate(exercise.get("sets") or []):
                warmup, tag = _set_kind(_text(s.get("type")))
                note = _text(exercise.get("notes")) if i == 0 else ""
                sets.append(
                    _make_set(
                        name,
                        kg=_measure(s.get("weight_kg"), _WEIGHT, "kg"),
                        reps=_tidy(_num(s.get("reps"))),
                        rpe=_rpe(s.get("rpe")),
                        warmup=warmup,
                        duration_s=_dur(s.get("duration_seconds")) or None,
                        distance_m=_measure(s.get("distance_meters"), _DISTANCE, "m") or None,
                        notes=_join(note, tag),
                    )
                )
        workouts.append(
            _workout(
                "hevy",
                _text(w.get("title")),
                _dt(w.get("start_time")),
                _dt(w.get("end_time")),
                sets,
                uid=_text(w.get("id")),
                notes=_text(w.get("description")),
            )
        )
    return workouts


def _parse_canonical(data: Any) -> list[dict[str, Any]]:
    workouts = []
    for w in _json_items(data):
        sets = [
            _make_set(_text(s.get("exercise")) or "Unknown exercise")
            | {k: v for k, v in s.items() if k != "exercise"}
            for s in w.get("sets") or []
        ]
        base = _workout(
            _text(w.get("source")) or "json",
            _text(w.get("title")),
            _dt(w.get("start_local") or w.get("date")),
            _dt(w.get("end_local")),
            sets,
            duration_s=_dur(w.get("duration_s")),
        )
        workouts.append(
            base | {k: v for k, v in w.items() if k in base and k != "sets" and v is not None}
        )
    return workouts


# --------------------------------------------------------------------------- public API


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _detect(raw: bytes) -> str:
    if raw.startswith(b"PK"):
        return "motra-xlsx"
    text = _decode(raw).lstrip()
    if text.startswith(("{", "[")):
        items = _json_items(json.loads(text))
        return "json" if items and "exercises" not in items[0] else "hevy-api"
    for row in _csv_rows(text)[:5]:
        names = {_label(c)[0] for c in row}
        if {"exercise title", "start time"} <= names:
            return "hevy-csv"
        if {"workout name", "exercise name"} <= names:
            return "strong-csv"
    return "motra-csv"


def _unit_warnings(rows: list[list[Any]], default_unit: str) -> list[str]:
    labels = [_label(c) for row in rows for c in row]
    names = {name for name, _ in labels}
    warnings = []
    for field, factors, assumed in (
        ("weight", _WEIGHT, default_unit),
        ("distance", _DISTANCE, "km" if default_unit == "kg" else "miles"),
    ):
        units = [unit for name, unit in labels if name == field]
        if units and f"{field} unit" not in names and any(u not in factors for u in units):
            warnings.append(f"{field} column has no unit; assumed {assumed} where cells lack one")
    return warnings


def import_workouts_file(
    src: str | Path | bytes, fmt: str = "auto", default_unit: str = "kg"
) -> dict[str, Any]:
    """Import a workout file from a path or raw bytes, detecting its format by default."""
    unit = {"kg": "kg", "kgs": "kg", "lb": "lb", "lbs": "lb"}.get(default_unit.lower())
    if unit is None:
        raise ValueError(f"default_unit must be 'kg' or 'lb', got {default_unit!r}")
    fmt = {"strong": "strong-csv", "hevy": "hevy-csv"}.get(fmt.lower(), fmt.lower())
    if fmt not in IMPORT_FORMATS:
        raise ValueError(f"unsupported import format: {fmt}")
    raw = src if isinstance(src, bytes) else Path(src).read_bytes()
    if fmt == "auto":
        fmt = _detect(raw)
    elif fmt == "motra":
        fmt = "motra-xlsx" if raw.startswith(b"PK") else "motra-csv"

    warnings: list[str] = []
    if fmt in {"hevy-api", "json"}:
        data = json.loads(_decode(raw))
        workouts = parse_hevy_api_all(data) if fmt == "hevy-api" else _parse_canonical(data)
    elif fmt == "motra-xlsx":
        rows = read_xlsx_rows(raw)
        workouts = _parse_motra_rows(rows, unit)
        warnings += _unit_warnings(rows, unit)
    else:
        text = _decode(raw)
        parser = {
            "motra-csv": parse_motra_csv,
            "strong-csv": parse_strong_csv_all,
            "hevy-csv": parse_hevy_csv_all,
        }[fmt]
        workouts = parser(text, unit)
        warnings += _unit_warnings(_csv_rows(text), unit)

    if not workouts:
        warnings.append("no workouts found")
    for w in workouts:
        if not w["date"]:
            warnings.append(f"{w['title']}: missing or unrecognised start date")
        if not w["sets"]:
            warnings.append(f"{w['title']} ({w['date'] or 'undated'}): no sets found")
    return {
        "format": fmt,
        "workouts": workouts,
        "summary": {
            "n_workouts": len(workouts),
            "n_sets": sum(len(w["sets"]) for w in workouts),
            "exercises": sorted({s["exercise"] for w in workouts for s in w["sets"]}),
            "warnings": warnings,
        },
    }


def _iso_date(value: str | date) -> str:
    parsed = _dt(value)
    if parsed is None:
        raise ValueError(f"unrecognised date: {value!r}")
    return parsed.date().isoformat()


def pick_workout_for_date(
    workouts: list[dict[str, Any]], target_date: str | date | None = None
) -> dict[str, Any] | None:
    """Return the fullest workout on target_date, or the most recent one if no date is given."""
    if target_date is None:
        return max(
            workouts, key=lambda w: (w.get("date") or "", w.get("start_local") or ""), default=None
        )
    day = _iso_date(target_date)
    return max(
        (w for w in workouts if w.get("date") == day),
        key=lambda w: (len(w.get("sets") or []), w.get("start_local") or ""),
        default=None,
    )


def _load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    workouts = data.get("workouts") if isinstance(data, dict) else data
    if not isinstance(workouts, list):
        raise ValueError(f"unexpected history layout in {path}")
    return workouts


def save_imported_workouts(
    workouts: list[dict[str, Any]], history_path: str | Path = DEFAULT_HISTORY
) -> dict[str, Any]:
    """Merge workouts into the history file, skipping ones already present."""

    def key(w: dict[str, Any]) -> tuple[Any, str, int]:
        return w.get("date"), (w.get("title") or "").lower(), len(w.get("sets") or [])

    path = Path(history_path)
    history = _load_history(path)
    seen = {key(w) for w in history}
    added = 0
    for w in workouts:
        if key(w) not in seen:
            seen.add(key(w))
            history.append(w)
            added += 1
    if added:
        history.sort(key=lambda w: (w.get("date") or "", w.get("start_local") or ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps({"workouts": history}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    return {"added": added, "total": len(history), "path": str(path)}


# --------------------------------------------------------------------------- exporters


def _fmt(n: float | None, empty: str = "") -> str:
    if n is None:
        return empty
    n = round(n, 6)
    return str(int(n)) if n == int(n) else str(n)


def _fmt_duration(seconds: float | None) -> str:
    if not seconds:
        return ""
    if seconds < 60:
        return f"{round(seconds)}s"
    hours, minutes = divmod(round(seconds / 60), 60)
    return " ".join(p for p in (f"{hours}h" if hours else "", f"{minutes}m" if minutes else "") if p)


def _km(s: dict[str, Any]) -> float | None:
    metres = s.get("distance_m")
    return None if metres is None else metres / 1000


def _start(w: dict[str, Any]) -> datetime | None:
    return _dt(w.get("start_local") or w.get("date"))


def _strong_rows(workouts: list[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for w in workouts:
        start = _start(w)
        working: Counter[str] = Counter()
        for s in w.get("sets") or []:
            if s.get("warmup"):
                order = "W"
            else:
                working[s["exercise"]] += 1
                order = str(working[s["exercise"]])
            rows.append([
                start.strftime("%Y-%m-%d %H:%M:%S") if start else "",
                w.get("title") or "Workout",
                _fmt_duration(w.get("duration_s")),
                s["exercise"],
                order,
                _fmt(s.get("kg"), "0"),
                _fmt(s.get("reps"), "0"),
                _fmt(_km(s), "0"),
                _fmt(s.get("duration_s"), "0"),
                s.get("notes") or "",
                w.get("notes") or "",
                _fmt(s.get("rpe")),
            ])
    return rows


def _hevy_time(d: datetime | None) -> str:
    return f"{d.day} {d:%b %Y, %H:%M}" if d else ""


def _hevy_rows(workouts: list[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for w in workouts:
        notes: dict[str, dict[str, None]] = {}  # dict keys keep unique notes in order
        for s in w.get("sets") or []:
            bucket = notes.setdefault(s["exercise"], {})
            if s.get("notes"):
                bucket[s["notes"]] = None
        index: Counter[str] = Counter()
        for s in w.get("sets") or []:
            name = s["exercise"]
            rows.append([
                w.get("title") or "Workout",
                _hevy_time(_start(w)),
                _hevy_time(_dt(w.get("end_local"))),
                w.get("notes") or "",
                name,
                "",
                "; ".join(notes[name]),
                str(index[name]),
                "warmup" if s.get("warmup") else "normal",
                _fmt(s.get("kg")),
                _fmt(s.get("reps")),
                _fmt(_km(s)),
                _fmt(s.get("duration_s")),
                _fmt(s.get("rpe")),
            ])
            index[name] += 1
    return rows


def _to_csv(header: list[str], rows: list[list[str]]) -> str:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _to_markdown(workouts: list[dict[str, Any]]) -> str:
    def clean(v: Any) -> str:
        return re.sub(r"\s+", " ", _text(v)).replace("|", "\\|")

    blocks = []
    for w in workouts:
        lines = [f"## {clean(w.get('title') or 'Workout')} ({w.get('date') or 'undated'})", ""]
        facts = [
            ("Start", w.get("start_local")),
            ("Duration", _fmt_duration(w.get("duration_s"))),
            ("Calories", w.get("calories")),
            ("Avg HR", w.get("avg_hr")),
            ("Effort", w.get("effort")),
            ("Notes", w.get("notes")),
        ]
        facts += [
            (zone.replace("_", " ").title(), f"{seconds}s")
            for zone, seconds in (w.get("hr_zones") or {}).items()
        ]
        lines += [f"- {name}: {clean(v)}" for name, v in facts if v not in (None, "")]
        lines += [
            "",
            "| Exercise | Set | Weight (kg) | Reps | RPE | Time (s) | Distance (m) | Rest (s) | Notes |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in w.get("sets") or []:
            cells = [
                clean(s["exercise"]),
                f"{_fmt(s.get('set'))}{' (warmup)' if s.get('warmup') else ''}",
                *(_fmt(s.get(k)) for k in ("kg", "reps", "rpe", "duration_s", "distance_m", "rest_s")),
                clean(s.get("notes")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        blocks.append("\n".join(lines))
    return "# Workouts\n\n" + "\n\n".join(blocks) + "\n"


def export_workouts(workouts: list[dict[str, Any]], fmt: str = "strong-csv") -> str:
    """Serialise workouts; CSV weights are in kg and distances in km."""
    if fmt == "strong-csv":
        return _to_csv(STRONG_COLUMNS, _strong_rows(workouts))
    if fmt == "hevy-csv":
        return _to_csv(HEVY_COLUMNS, _hevy_rows(workouts))
    if fmt == "json":
        return json.dumps({"workouts": workouts}, indent=2, ensure_ascii=False) + "\n"
    if fmt == "markdown":
        return _to_markdown(workouts)
    raise ValueError(f"unsupported export format: {fmt}")


# --------------------------------------------------------------------------- CLI


def _emit(text: str, output: Path | None) -> None:
    if output is None:
        sys.stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8", newline="")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vbt.portability", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("file", type=Path)
    source.add_argument("--format", choices=IMPORT_FORMATS, default="auto")
    source.add_argument("--unit", choices=("kg", "lb"), default="kg",
                        help="unit for weights the file does not label")
    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--to", choices=EXPORT_FORMATS, default="strong-csv")
    target.add_argument("-o", "--output", type=Path, help="write here instead of stdout")
    history = argparse.ArgumentParser(add_help=False)
    history.add_argument("--history", type=Path, default=DEFAULT_HISTORY)

    imp = sub.add_parser("import", parents=[source, history], help="merge a file into history")
    imp.add_argument("--dry-run", action="store_true", help="parse and summarise without saving")
    sub.add_parser("convert", parents=[source, target], help="convert a file to another format")
    exp = sub.add_parser("export", parents=[history, target], help="export saved history")
    exp.add_argument("--date", help="only export workouts on this date")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "export":
            if not args.history.exists():
                raise ValueError(f"history file not found: {args.history}")
            workouts = _load_history(args.history)
            if args.date:
                day = _iso_date(args.date)
                workouts = [w for w in workouts if w.get("date") == day]
            _emit(export_workouts(workouts, args.to), args.output)
            return 0

        result = import_workouts_file(args.file, args.format, args.unit)
        if args.command == "convert":
            for warning in result["summary"]["warnings"]:
                print(f"warning: {warning}", file=sys.stderr)
            _emit(export_workouts(result["workouts"], args.to), args.output)
            return 0

        report = {"format": result["format"], "summary": result["summary"]}
        if not args.dry_run:
            report["saved"] = save_imported_workouts(result["workouts"], args.history)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
