"""Pure-Python MCP (Model Context Protocol) server for lift-telemetry.

Implements JSON-RPC 2.0 over stdio and Streamable HTTP without an MCP SDK.

Integration contract: domain logic lives in other ``vbt`` modules, imported only
when a tool runs. ``BACKENDS`` maps each tool to a ``"module:function"`` target,
called with the tool's arguments as keywords. The targets are assumed names, not
verified against the repository: adjust the table where they differ, or pass
callables via ``MCPServer(backends={...})``. An unresolvable target produces a
tool error rather than a crash. ``calculate_plates`` is self-contained.

Usage: python -m vbt.mcp_server [--http --host 127.0.0.1 --port 8766]
"""

import argparse
import contextlib
import dataclasses
import datetime as dt
import enum
import importlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger("vbt.mcp_server")

PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_VERSIONS = (PROTOCOL_VERSION, "2024-11-05")
SERVER_INFO = {"name": "lift-telemetry", "version": "1.0.0"}
MAX_BODY_BYTES = 16 * 1024 * 1024
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_ORIGINS_ENV = "VBT_MCP_ALLOWED_ORIGINS"  # comma-separated extra origins

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002

KG_PER_LB = 0.45359237
PLATES = {
    "kg": (25.0, 20.0, 15.0, 10.0, 5.0, 2.5, 1.25),
    "lb": (45.0, 35.0, 25.0, 10.0, 5.0, 2.5),
}

Backend = str | Callable[..., Any]


class RpcError(Exception):
    """An error reported to the client as a JSON-RPC error object."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def calculate_plates(target_kg: float, bar_kg: float = 20.0, unit: str = "kg") -> dict[str, Any]:
    """Return per-side plates for the heaviest load not exceeding the target.

    Target and bar are always kilograms; ``unit`` selects the plate inventory.
    """
    if target_kg < bar_kg:
        raise ValueError(f"target_kg ({target_kg}) is lighter than the bar ({bar_kg})")
    kg_per_unit = KG_PER_LB if unit == "lb" else 1.0
    remaining = (target_kg - bar_kg) / kg_per_unit / 2
    per_side: list[dict[str, Any]] = []
    side_total = 0.0
    for plate in PLATES[unit]:
        count = int((remaining + 1e-6) // plate)
        if count:
            per_side.append({"plate": plate, "count": count})
            side_total += plate * count
            remaining -= plate * count
    achieved_kg = bar_kg + 2 * side_total * kg_per_unit
    return {
        "unit": unit,
        "target_kg": target_kg,
        "bar_kg": bar_kg,
        "per_side": per_side,
        "achieved_kg": round(achieved_kg, 3),
        "achieved_in_unit": round(achieved_kg / kg_per_unit, 3),
        "shortfall_kg": round(max(0.0, target_kg - achieved_kg), 3),
    }


def _list_sessions() -> list[dict[str, Any]]:
    from pathlib import Path
    from vbt.io import is_excluded
    from vbt.pipeline import SESSIONS
    out: list[dict[str, Any]] = []
    for p in sorted(Path(SESSIONS).iterdir()):
        aj = p / "analysis.json"
        if not aj.exists():
            continue
        a = json.loads(aj.read_text(encoding="utf-8"))
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {}
        out.append({
            "session_id": p.name,
            "date": a.get("date"),
            "title": meta.get("title"),
            "windows_source": a.get("windows_source"),
            "excluded_from_learning": is_excluded(p),
            "summary": a.get("summary"),
        })
    return out


def _get_workout_telemetry(session_id: str) -> dict[str, Any]:
    from pathlib import Path
    from vbt.pipeline import SESSIONS
    d = Path(SESSIONS) / Path(session_id).name
    aj = d / "analysis.json"
    if not aj.exists():
        raise ValueError(f"Session '{session_id}' not found")
    analysis = json.loads(aj.read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    return {"meta": meta, "analysis": analysis}


def _get_muscle_recovery() -> dict[str, Any]:
    from vbt.recovery import compute_recovery
    return compute_recovery()


def _set_muscle_override(muscle: str, readiness_pct: float, note: str = "") -> dict[str, Any]:
    from vbt.recovery import compute_recovery, set_override
    entry = set_override(muscle, readiness_pct, note=note)
    rec = compute_recovery()
    return {"override": entry, "muscle_state": rec["muscles"].get(muscle.lower()), "overall_readiness_pct": rec["overall_readiness_pct"]}


def _get_muscle_balance(days: int = 30, metric: str = "sets") -> dict[str, Any]:
    from vbt.recovery import muscle_balance_radar
    return muscle_balance_radar(days=days, metric=metric)


def _get_exercise_progression(exercise: str) -> dict[str, Any]:
    from vbt.planner import progressive_overload
    return progressive_overload(exercise)


def _generate_smart_workout(split: str = "auto", equipment: list[str] | None = None, n_exercises: int = 6) -> dict[str, Any]:
    from vbt.planner import generate_workout
    return generate_workout(split=split, equipment=equipment, n_exercises=n_exercises)


def _calculate_plates(target_kg: float, bar_kg: float = 20.0, unit: str = "kg") -> dict[str, Any]:
    from vbt.planner import plate_calculator
    return plate_calculator(target_kg, bar_kg=bar_kg, unit=unit)


def _get_personal_learning_status() -> dict[str, Any]:
    from vbt.calibrate import load_calibrated
    from vbt.learning import collect
    data = collect()
    data["calibrated_exercises"] = list(load_calibrated().values())
    return data


def _run_sensor_only_inference(session_id: str) -> dict[str, Any]:
    from pathlib import Path
    from vbt.infer import shadow_test
    from vbt.pipeline import SESSIONS, load_session, logged_sets
    d, meta, log, data = load_session(Path(session_id).name)
    sj = d / "sets.json"
    truth = json.loads(sj.read_text(encoding="utf-8"))["sets"] if sj.exists() else []
    placement = (meta.get("sensor_info") or {}).get("placement") or "wrist"
    return shadow_test(d, data, logged_sets(log), truth, SESSIONS, placement=placement)


def _search_exercise_catalog(query: str | None = None, muscle: str | None = None, equipment: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
    from vbt.catalog import search_exercises
    return search_exercises(query=query, muscle=muscle, equipment=equipment, limit=limit)


def _convert_motra_export(content_or_path: str, fmt: str = "strong-csv") -> dict[str, Any]:
    import tempfile
    from pathlib import Path
    from vbt.portability import export_workouts, import_workouts_file
    p = Path(content_or_path)
    if len(content_or_path) < 4096 and "\n" not in content_or_path and p.exists():
        imp = import_workouts_file(p)
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tf:
            tf.write(content_or_path)
            tmp = Path(tf.name)
        try:
            imp = import_workouts_file(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    return {"format": fmt, "summary": imp["summary"], "content": export_workouts(imp["workouts"], fmt=fmt)}


BACKENDS: dict[str, Backend] = {
    "list_sessions": _list_sessions,
    "get_workout_telemetry": _get_workout_telemetry,
    "get_muscle_recovery": _get_muscle_recovery,
    "set_muscle_override": _set_muscle_override,
    "get_muscle_balance": _get_muscle_balance,
    "get_exercise_progression": _get_exercise_progression,
    "generate_smart_workout": _generate_smart_workout,
    "calculate_plates": _calculate_plates,
    "get_personal_learning_status": _get_personal_learning_status,
    "run_sensor_only_inference": _run_sensor_only_inference,
    "search_exercise_catalog": _search_exercise_catalog,
    "convert_motra_export": _convert_motra_export,
}


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: tuple[str, ...] = (),
    read_only: bool = True,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    annotations: dict[str, Any] = {"readOnlyHint": read_only, "openWorldHint": False}
    if not read_only:
        annotations.update(destructiveHint=False, idempotentHint=True)
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": annotations,
    }


def _text(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "description": description, **extra}


def _optional_text(description: str) -> dict[str, Any]:
    return {"type": ["string", "null"], "default": None, "description": description}


TOOLS: list[dict[str, Any]] = [
    _tool("list_sessions", "List recorded workout sessions."),
    _tool(
        "get_workout_telemetry",
        "Get the telemetry of one workout session.",
        {"session_id": _text("Session identifier from list_sessions.")},
        ("session_id",),
    ),
    _tool("get_muscle_recovery", "Get current recovery and readiness per muscle."),
    _tool(
        "set_muscle_override",
        "Manually override the readiness of a muscle.",
        {
            "muscle": _text("Muscle name."),
            "readiness_pct": {
                "type": "number",
                "minimum": 0,
                "maximum": 100,
                "description": "Readiness percentage.",
            },
            "note": {"type": "string", "default": "", "description": "Reason for the override."},
        },
        ("muscle", "readiness_pct"),
        read_only=False,
    ),
    _tool(
        "get_muscle_balance",
        "Get the distribution of training across muscles over a recent period.",
        {
            "days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 3650,
                "default": 30,
                "description": "Look-back window in days.",
            },
            "metric": _text("Balance metric, for example 'sets'.", default="sets"),
        },
    ),
    _tool(
        "get_exercise_progression",
        "Get historical progression for an exercise.",
        {"exercise": _text("Exercise name or identifier.")},
        ("exercise",),
    ),
    _tool(
        "generate_smart_workout",
        "Generate a workout for a split and the available equipment.",
        {
            "split": _text("Training split, or 'auto' to choose one.", default="auto"),
            "equipment": {
                "type": ["array", "null"],
                "items": {"type": "string", "minLength": 1},
                "default": None,
                "description": "Available equipment; null means no restriction.",
            },
            "n_exercises": {
                "type": "integer",
                "minimum": 1,
                "maximum": 30,
                "default": 6,
                "description": "Number of exercises.",
            },
        },
    ),
    _tool(
        "calculate_plates",
        "Calculate plates per side, rounding down to the nearest loadable weight.",
        {
            "target_kg": {
                "type": "number",
                "minimum": 0,
                "maximum": 2000,
                "description": "Total target weight in kilograms, including the bar.",
            },
            "bar_kg": {
                "type": "number",
                "minimum": 0,
                "maximum": 100,
                "default": 20.0,
                "description": "Bar weight in kilograms.",
            },
            "unit": {
                "type": "string",
                "enum": ["kg", "lb"],
                "default": "kg",
                "description": "Plate inventory to use; weights are always passed in kg.",
            },
        },
        ("target_kg",),
    ),
    _tool("get_personal_learning_status", "Get personal model learning status and scoreboard."),
    _tool(
        "run_sensor_only_inference",
        "Run sensor-only inference on a recorded session.",
        {"session_id": _text("Session identifier from list_sessions.")},
        ("session_id",),
    ),
    _tool(
        "search_exercise_catalog",
        "Search the exercise catalog by text, muscle, or equipment.",
        {
            "query": _optional_text("Free-text search."),
            "muscle": _optional_text("Muscle filter."),
            "equipment": _optional_text("Equipment filter."),
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 500,
                "default": 25,
                "description": "Maximum number of results.",
            },
        },
    ),
    _tool(
        "convert_motra_export",
        "Convert a Motra export to another format.",
        {
            "content_or_path": _text("Export content, or a path to an export file."),
            "fmt": _text("Output format.", default="strong-csv"),
        },
        ("content_or_path",),
    ),
]
TOOLS_BY_NAME = {tool["name"]: tool for tool in TOOLS}


def _resource(uri: str, name: str, description: str) -> dict[str, str]:
    return {
        "uri": uri,
        "name": name,
        "description": description,
        "mimeType": "application/json",
    }


RESOURCES = [
    _resource("vbt://recovery/current", "Current recovery", "Current recovery per muscle."),
    _resource("vbt://sessions/index", "Session index", "Index of recorded sessions."),
    _resource("vbt://learning/scoreboard", "Learning scoreboard", "Personal learning status."),
    _resource("vbt://catalog/exercises", "Exercise catalog", "The exercise catalog."),
]
RESOURCE_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "vbt://recovery/current": ("get_muscle_recovery", {}),
    "vbt://sessions/index": ("list_sessions", {}),
    "vbt://learning/scoreboard": ("get_personal_learning_status", {}),
    "vbt://catalog/exercises": (
        "search_exercise_catalog",
        {"query": None, "muscle": None, "equipment": None, "limit": 100_000},
    ),
}


def _is_type(value: Any, name: str) -> bool:
    match name:
        case "null":
            return value is None
        case "string":
            return isinstance(value, str)
        case "array":
            return isinstance(value, list)
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "number":
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )
    return False


def _validate(value: Any, schema: Mapping[str, Any], label: str) -> None:
    """Validate a value against the JSON Schema subset used by ``TOOLS``."""
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    if not any(_is_type(value, name) for name in types):
        raise RpcError(INVALID_PARAMS, f"{label} must be of type {' or '.join(types)}")
    if value is None:
        return
    if "enum" in schema and value not in schema["enum"]:
        raise RpcError(INVALID_PARAMS, f"{label} must be one of {schema['enum']}")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        raise RpcError(INVALID_PARAMS, f"{label} must not be empty")
    if "minimum" in schema and value < schema["minimum"]:
        raise RpcError(INVALID_PARAMS, f"{label} must be >= {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise RpcError(INVALID_PARAMS, f"{label} must be <= {schema['maximum']}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{label}[{index}]")


def _bind_arguments(schema: Mapping[str, Any], arguments: Any) -> dict[str, Any]:
    """Validate tool arguments and fill in schema defaults."""
    if not isinstance(arguments, dict):
        raise RpcError(INVALID_PARAMS, "arguments must be an object")
    properties = schema["properties"]
    if unknown := sorted(arguments.keys() - properties.keys()):
        raise RpcError(INVALID_PARAMS, f"Unknown arguments: {', '.join(unknown)}")
    if missing := [key for key in schema.get("required", ()) if key not in arguments]:
        raise RpcError(INVALID_PARAMS, f"Missing arguments: {', '.join(missing)}")
    for key, value in arguments.items():
        _validate(value, properties[key], key)
    defaults = {key: spec["default"] for key, spec in properties.items() if "default" in spec}
    return defaults | arguments


def _jsonable(value: Any) -> Any:
    """Convert common Python and array-like values to strict JSON values."""
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(_jsonable(key)): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    for method in ("model_dump", "tolist"):
        if callable(convert := getattr(value, method, None)):
            return _jsonable(convert())
    return str(value)


def _to_text(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False)


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _resolve_backend(target: Backend) -> Callable[..., Any]:
    if callable(target):
        return target
    module_name, _, attribute = target.partition(":")
    try:
        return getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"Backend '{target}' is unavailable: {exc}") from exc


class MCPServer:
    """Transport-independent MCP message handler."""

    def __init__(self, backends: Mapping[str, Backend] | None = None) -> None:
        self._backends = BACKENDS | dict(backends or {})
        self._methods: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "initialize": self._initialize,
            "ping": lambda params: {},
            "tools/list": lambda params: {"tools": TOOLS},
            "tools/call": self._call_tool,
            "resources/list": lambda params: {"resources": RESOURCES},
            "resources/read": self._read_resource,
        }

    def handle_message(self, msg: dict) -> dict | None:
        """Handle one message; notifications and client responses yield None."""
        if not isinstance(msg, dict):
            return _error(None, INVALID_REQUEST, "Message must be an object")
        request_id = msg.get("id")
        valid_id = isinstance(request_id, (str, int, float)) and not isinstance(request_id, bool)
        reply_id = request_id if valid_id else None
        if msg.get("jsonrpc") != "2.0":
            return _error(reply_id, INVALID_REQUEST, "jsonrpc must be '2.0'")
        if "method" not in msg and ("result" in msg or "error" in msg):
            return None
        method = msg.get("method")
        if not isinstance(method, str):
            return _error(reply_id, INVALID_REQUEST, "method must be a string")
        if "id" not in msg:
            log.debug("Notification: %s", method)
            return None
        if not valid_id:
            return _error(None, INVALID_REQUEST, "id must be a string or number")

        try:
            handler = self._methods.get(method)
            if handler is None:
                raise RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            return {"jsonrpc": "2.0", "id": request_id, "result": handler(params)}
        except RpcError as exc:
            return _error(request_id, exc.code, exc.message)
        except Exception:
            log.exception("Unhandled error in %s", method)
            return _error(request_id, INTERNAL_ERROR, "Internal error")

    def handle_payload(self, payload: Any) -> dict | list[dict] | None:
        """Handle a decoded message or JSON-RPC batch."""
        if not isinstance(payload, list):
            return self.handle_message(payload)
        if not payload:
            return _error(None, INVALID_REQUEST, "Batch must not be empty")
        replies = [reply for item in payload if (reply := self.handle_message(item)) is not None]
        return replies or None

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        return {
            "protocolVersion": requested if requested in SUPPORTED_VERSIONS else PROTOCOL_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": SERVER_INFO,
        }

    def _invoke(self, name: str, arguments: dict[str, Any]) -> Any:
        return _resolve_backend(self._backends[name])(**arguments)

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        tool = TOOLS_BY_NAME.get(name) if isinstance(name, str) else None
        if tool is None:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        arguments = _bind_arguments(tool["inputSchema"], params.get("arguments", {}))
        try:
            result = self._invoke(name, arguments)
            text = result if isinstance(result, str) else _to_text(result)
            failed = False
        except Exception as exc:
            log.exception("Tool %s failed", name)
            text, failed = f"{type(exc).__name__}: {exc}", True
        return {"content": [{"type": "text", "text": text}], "isError": failed}

    def _read_resource(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise RpcError(INVALID_PARAMS, "uri must be a string")
        if uri not in RESOURCE_CALLS:
            raise RpcError(RESOURCE_NOT_FOUND, f"Resource not found: {uri}")
        name, arguments = RESOURCE_CALLS[uri]
        try:
            text = _to_text(self._invoke(name, arguments))
        except Exception as exc:
            log.exception("Resource %s failed", uri)
            raise RpcError(INTERNAL_ERROR, f"{type(exc).__name__}: {exc}") from exc
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}


def _process_raw(server: MCPServer, raw: str | bytes) -> tuple[dict | list[dict] | None, bool]:
    """Decode and handle raw JSON, returning the reply and whether it parsed."""
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        return _error(None, PARSE_ERROR, "Parse error"), False
    return server.handle_payload(payload), True


def run_stdio() -> None:
    """Serve newline-delimited JSON-RPC on stdin/stdout until EOF."""
    server = MCPServer()
    output = sys.stdout
    for stream in (sys.stdin, output):
        if callable(reconfigure := getattr(stream, "reconfigure", None)):
            reconfigure(encoding="utf-8")
    # Stray prints from backends must not corrupt the protocol stream.
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            if not line.strip():
                continue
            reply, _ = _process_raw(server, line)
            if reply is not None:
                output.write(json.dumps(reply, allow_nan=False) + "\n")
                output.flush()


def _origin_allowed(origin: str | None) -> bool:
    """Reject untrusted browser origins to prevent DNS-rebinding attacks."""
    if origin is None:
        return True
    extra = {item.strip() for item in os.environ.get(ALLOWED_ORIGINS_ENV, "").split(",")}
    if origin in extra - {""}:
        return True
    try:
        parsed = urlsplit(origin)
        return parsed.scheme in ("http", "https") and parsed.hostname in LOOPBACK_HOSTS
    except ValueError:
        return False


def _http_exchange(server: MCPServer, body: bytes) -> tuple[int, bytes]:
    reply, parsed = _process_raw(server, body)
    if reply is None:
        return 202, b""
    return (200 if parsed else 400), json.dumps(reply, allow_nan=False).encode()


def _http_error(message: str) -> bytes:
    return json.dumps(_error(None, INVALID_REQUEST, message)).encode()


def mount_mcp_http(app: Any, path: str = "/mcp") -> None:
    """Attach a stateless Streamable HTTP endpoint to a FastAPI application."""
    from fastapi import Request, Response
    from starlette.concurrency import run_in_threadpool

    server = MCPServer()

    def respond(status: int, body: bytes) -> Response:
        return Response(body, status_code=status, media_type="application/json" if body else None)

    async def mcp_post(request: Request):
        if not _origin_allowed(request.headers.get("origin")):
            return respond(403, _http_error("Origin not allowed"))
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_BODY_BYTES:
                return respond(413, _http_error("Request body too large"))
        return respond(*await run_in_threadpool(_http_exchange, server, bytes(body)))

    async def mcp_unsupported():
        return Response(status_code=405, headers={"Allow": "POST"})

    app.add_api_route(
        path, mcp_post, methods=["POST"], include_in_schema=False, response_model=None
    )
    app.add_api_route(
        path,
        mcp_unsupported,
        methods=["GET", "DELETE"],
        include_in_schema=False,
        response_model=None,
    )


def _make_http_handler(server: MCPServer) -> type[BaseHTTPRequestHandler]:
    class MCPRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def _send(self, status: int, body: bytes = b"", close: bool = False) -> None:
            self.send_response(status)
            if body:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status == 405:
                self.send_header("Allow", "POST")
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _reject(self, status: int, message: str) -> None:
            # The body is unread, so the connection cannot be reused.
            self._send(status, _http_error(message), close=True)

        def do_POST(self) -> None:
            if urlsplit(self.path).path.rstrip("/") != "/mcp":
                return self._reject(404, "Not found")
            if not _origin_allowed(self.headers.get("Origin")):
                return self._reject(403, "Origin not allowed")
            length = self.headers.get("Content-Length", "")
            if self.headers.get("Transfer-Encoding") or not (
                length.isascii() and length.isdigit()
            ):
                return self._reject(411, "A valid Content-Length is required")
            if len(length) > 12 or int(length) > MAX_BODY_BYTES:
                return self._reject(413, "Request body too large")
            self._send(*_http_exchange(server, self.rfile.read(int(length))))

        def _unsupported(self) -> None:
            self._reject(405, "Method not allowed")

        do_GET = do_DELETE = _unsupported

        def log_message(self, format: str, *args: Any) -> None:
            log.info("%s %s", self.address_string(), format % args)

    return MCPRequestHandler


def serve_http(host: str = "127.0.0.1", port: int = 8766) -> None:
    """Serve MCP at ``/mcp`` using only the standard library."""
    if host not in LOOPBACK_HOSTS:
        log.warning("Binding to %s exposes an unauthenticated server to the network", host)
    with ThreadingHTTPServer((host, port), _make_http_handler(MCPServer())) as httpd:
        log.info("MCP server listening on http://%s:%d/mcp", host, httpd.server_port)
        with contextlib.suppress(KeyboardInterrupt):
            httpd.serve_forever()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog=f"python -m vbt.{Path(__file__).stem}", description="lift-telemetry MCP server"
    )
    parser.add_argument("--http", action="store_true", help="serve HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    parser.add_argument("--port", type=int, default=8766, help="HTTP port")
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.http:
        serve_http(args.host, args.port)
    else:
        with contextlib.suppress(KeyboardInterrupt):
            run_stdio()


if __name__ == "__main__":
    main()
