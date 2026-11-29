"""
Mission 12 — Part 2: Communications & Protocol Officer
JSON-RPC 2.0 Frame Validator & stdio Banner Sanitizer (Ship Anomaly 12 Defense)
Waypoint: SEC-12-M33 (Triangulum Galaxy / NGC 604)
"""

import json
from typing import Any, Dict


class JSONRPCFrameSanitizer:
    """Strips non-JSON stdout banner pollution and enforces strict JSON-RPC 2.0 compliance."""

    def sanitize_and_parse(self, raw_stdout: str) -> Dict[str, Any]:
        # Strip prepended non-JSON log lines (common stdio transport hazard)
        start_idx = raw_stdout.find("{")
        if start_idx == -1:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: no JSON object found in stdout"},
            }

        json_str = raw_stdout[start_idx:].strip()
        try:
            frame = json.loads(json_str)
        except json.JSONDecodeError:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: malformed JSON syntax"},
            }

        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": frame.get("id") if isinstance(frame, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request: jsonrpc must be '2.0'"},
            }

        has_method = "method" in frame
        has_result = "result" in frame
        has_error = "error" in frame

        # Mutually exclusive result vs error for responses; must have at least one valid body key
        if (has_result and has_error) or not (has_method or has_result or has_error):
            return {
                "jsonrpc": "2.0",
                "id": frame.get("id"),
                "error": {"code": -32600, "message": "Invalid Request: ambiguous or empty JSON-RPC payload"},
            }

        return frame


if __name__ == "__main__":
    sanitizer = JSONRPCFrameSanitizer()

    # 1. Polluted stdio stream (banner noise before valid JSON frame)
    polluted = 'INFO: Booting NGC-604 relay...\nDEBUG: Ready\n{"jsonrpc": "2.0", "id": 10, "result": {"status": "ok"}}'
    parsed = sanitizer.sanitize_and_parse(polluted)
    assert parsed["result"]["status"] == "ok"

    # 2. Corrupt JSON syntax -> -32700 Parse error
    corrupt = '{"jsonrpc": "2.0", "id": 11, "result": '
    assert sanitizer.sanitize_and_parse(corrupt)["error"]["code"] == -32700

    # 3. Missing jsonrpc: "2.0" -> -32600 Invalid Request
    missing_ver = '{"id": 12, "method": "tools/list"}'
    assert sanitizer.sanitize_and_parse(missing_ver)["error"]["code"] == -32600

    # 4. Both result and error simultaneously -> -32600 Invalid Request
    ambiguous = '{"jsonrpc": "2.0", "id": 13, "result": "ok", "error": {"code": -32000, "message": "fail"}}'
    assert sanitizer.sanitize_and_parse(ambiguous)["error"]["code"] == -32600

    print("[PASS] Protocol: JSON-RPC 2.0 Frame Validator & stdio Banner Sanitizer Confirmed.")
