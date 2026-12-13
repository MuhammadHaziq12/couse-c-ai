"""
Mission 06 - Part 2: Communications & Protocol Officer
Tool protocol, a strict JSON-Schema contract validator (written from scratch) and an error-bounded dispatcher.

The LLM-facing contract: a tool call arrives as a JSON string (or dict)
    {"tool": "<name>", "arguments": {...}}
Every call goes through:  parse JSON -> look up tool -> validate arguments against the tool's JSON Schema
-> execute inside try/except. Whatever happens, dispatch() returns a string observation and never raises:
    "Observation: <tool result>"                 on success
    "Tool Execution Error: <msg>"                 on any failure (bad JSON, unknown tool, schema, tool exception)
The error string is fed back into the agent's context so the next deliberation cycle can correct it.
"""

import json
import math
from typing import Any, Callable, Dict, List, Union


# ----------------------------------------------------------------------------- 1. tools
def navigate_warp_vector(x: float, y: float, z: float) -> str:
    """Set the warp heading. The vector must be finite and non-zero; it is normalised to a unit heading."""
    for name, v in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(v):
            raise ValueError(f"warp component {name}={v} is not finite")
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError("zero warp vector: a heading needs a direction")
    ux, uy, uz = x / norm, y / norm, z / norm
    return f"Warp heading locked to unit vector [{ux:+.3f}, {uy:+.3f}, {uz:+.3f}] (|v| = {norm:.3f})."


def adjust_plasma_shields(intensity: int) -> str:
    """Set the plasma shield intensity in percent [0, 100]."""
    if intensity < 0:
        raise ValueError(f"negative shield intensity ({intensity}%) is physically impossible; valid range is 0-100")
    if intensity > 100:
        raise ValueError(f"shield intensity {intensity}% exceeds emitter capacity; valid range is 0-100")
    return f"Plasma shield harmonics set to {intensity}%."


SENSOR_DB = {
    "homunculus_core": "Severe plasma flare; gravitational shear 9.4 g; dust density critical at azimuth 142.",
    "eta_carinae_b": "Secondary O-type companion; luminosity ~1e5 L_sun; wind collision zone active.",
    "escape_corridor": "Clear gravitational corridor along heading [-0.85, 0.52, 0.05]; radiation moderate.",
    "dust_lane": "Dense dust lane; optical sensors degraded; shear 3.1 g.",
}


def query_sensor_array(target: str) -> str:
    """Return the sensor telemetry for a named target."""
    key = target.strip().lower()
    if key not in SENSOR_DB:
        raise ValueError(f"target '{target}' not resolvable; known targets: {sorted(SENSOR_DB)}")
    return f"[{key}] {SENSOR_DB[key]}"


TOOL_REGISTRY: Dict[str, Callable[..., str]] = {
    "navigate_warp_vector": navigate_warp_vector,
    "adjust_plasma_shields": adjust_plasma_shields,
    "query_sensor_array": query_sensor_array,
}

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "navigate_warp_vector": {
        "type": "object",
        "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
        "required": ["x", "y", "z"],
        "additionalProperties": False,
    },
    "adjust_plasma_shields": {
        "type": "object",
        "properties": {"intensity": {"type": "integer"}},     # range is enforced by the tool itself
        "required": ["intensity"],
        "additionalProperties": False,
    },
    "query_sensor_array": {
        "type": "object",
        "properties": {"target": {"type": "string", "minLength": 1, "maxLength": 64,
                                  "pattern": r"^[A-Za-z0-9_\- ]+$"}},
        "required": ["target"],
        "additionalProperties": False,
    },
}

# envelope every LLM tool call must follow
CALL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"tool": {"type": "string", "enum": sorted(TOOL_REGISTRY)}, "arguments": {"type": "object"}},
    "required": ["tool", "arguments"],
    "additionalProperties": False,
}


# ----------------------------------------------------------------------------- 2. JSON-Schema validator
class SchemaValidationError(ValueError):
    pass


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":   # bool is a subclass of int in Python: exclude it; 3.0 is not an integer here
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "null":
        return value is None
    raise SchemaValidationError(f"unsupported schema type '{expected}'")


def validate(instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    """Strict subset of JSON Schema (draft 2020-12): type, required, properties, additionalProperties,
    enum, minimum/maximum, minLength/maxLength, pattern, items. Returns a list of error messages."""
    import re
    errors: List[str] = []
    t = schema.get("type")
    if t is not None and not _type_ok(instance, t):
        return [f"{path}: expected {t}, got {type(instance).__name__} ({instance!r})"]
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is not one of {schema['enum']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: {instance!r} does not match pattern {schema['pattern']}")
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required property '{req}'")
        if schema.get("additionalProperties", True) is False:
            for k in instance:
                if k not in props:
                    errors.append(f"{path}: unexpected property '{k}'")
        for k, sub in props.items():
            if k in instance:
                errors += validate(instance[k], sub, f"{path}.{k}")
    if isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors += validate(item, schema["items"], f"{path}[{i}]")
    return errors


# ----------------------------------------------------------------------------- 3. dispatcher + error boundary
class ActionDispatcher:
    def __init__(self, registry=TOOL_REGISTRY, schemas=TOOL_SCHEMAS):
        self.registry, self.schemas = registry, schemas
        self.log: List[Dict[str, Any]] = []

    def dispatch(self, call: Union[str, Dict[str, Any]]) -> str:
        """Never raises: every outcome is returned as an observation string."""
        try:
            payload = json.loads(call) if isinstance(call, (str, bytes)) else call
        except (json.JSONDecodeError, TypeError) as e:
            return self._err(call, f"invalid JSON payload ({e.msg if hasattr(e, 'msg') else e})")
        errs = validate(payload, CALL_SCHEMA)
        if errs:
            return self._err(call, "malformed tool call - " + "; ".join(errs))
        name, args = payload["tool"], payload["arguments"]
        errs = validate(args, self.schemas[name], path=f"{name}.arguments")
        if errs:
            return self._err(call, "schema validation failed - " + "; ".join(errs))
        try:                                                       # error boundary around the real tool
            result = self.registry[name](**args)
        except Exception as e:                                     # noqa: BLE001 - boundary is intentional
            return self._err(call, f"{type(e).__name__}: {e}")
        self.log.append({"call": payload, "ok": True})
        return f"Observation: {result}"

    def _err(self, call, msg: str) -> str:
        self.log.append({"call": call, "ok": False, "error": msg})
        return f"Tool Execution Error: {msg}"


if __name__ == "__main__":
    d = ActionDispatcher()
    print("=== Part 2: Tool Protocol & Action Dispatcher ===")
    cases = [
        ('valid sensor query', '{"tool": "query_sensor_array", "arguments": {"target": "escape_corridor"}}'),
        ('valid warp vector', {"tool": "navigate_warp_vector", "arguments": {"x": -0.85, "y": 0.52, "z": 0.05}}),
        ('negative shields -> ValueError in tool', {"tool": "adjust_plasma_shields", "arguments": {"intensity": -20}}),
        ('broken JSON', '{"tool": "adjust_plasma_shields", "arguments": {"intensity": 80'),
        ('string where integer expected', {"tool": "adjust_plasma_shields", "arguments": {"intensity": "80"}}),
        ('bool is not an integer', {"tool": "adjust_plasma_shields", "arguments": {"intensity": True}}),
        ('missing + extra argument', {"tool": "navigate_warp_vector", "arguments": {"x": 1, "y": 2, "w": 3}}),
        ('unknown tool', {"tool": "fire_photon_torpedo", "arguments": {}}),
        ('zero vector -> ValueError in tool', {"tool": "navigate_warp_vector", "arguments": {"x": 0, "y": 0, "z": 0}}),
        ('injection-looking target', {"tool": "query_sensor_array", "arguments": {"target": "core; rm -rf /"}}),
        ('valid shields', '{"tool": "adjust_plasma_shields", "arguments": {"intensity": 80}}'),
    ]
    for label, call in cases:
        print(f"- {label:<38} -> {d.dispatch(call)}")
    ok = sum(e["ok"] for e in d.log)
    print(f"\n{len(cases)} calls dispatched: {ok} succeeded, {len(cases) - ok} returned error observations, 0 exceptions escaped.")
