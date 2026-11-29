"""
Mission 12 — Part 1: Systems Architect
Stateless MCP Server Hub (MCP 2026-07-28 Specification)
Waypoint: SEC-12-M33 (Triangulum Galaxy / NGC 604)
"""

import json
from typing import Any, Dict


class MCPStatelessServer:
    """2026-07-28 compliant stateless MCP Server with per-request _meta validation."""

    SUPPORTED_VERSION = "2026-07-28"

    def __init__(self, replica_id: str = "pod-a"):
        self.replica_id = replica_id
        self.tools: Dict[str, Dict[str, Any]] = {
            "spectroscopy_scan": {
                "description": "Scan ionized hydrogen filaments in Triangulum NGC 604.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"sector": {"type": "string"}},
                    "required": ["sector"],
                },
            },
            "gravity_well_telemetry": {
                "description": "Read local gravitational shear telemetry across Messier 33.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"quadrant": {"type": "string"}},
                    "required": ["quadrant"],
                },
            },
        }
        self.resources: Dict[str, str] = {
            "sensor://ngc604/spectrum": "H-alpha peak: 656.28 nm | O-III doublet: 500.7 nm | Status: NOMINAL",
            "ship://aura/subsystem12": "Universal Tool Gateway & Sensor Interlink — Target Integrity: 85.2%",
        }
        self.prompts: Dict[str, str] = {
            "triangulum_audit": "Audit all active NGC 604 sensor relays and report anomalous JSON-RPC frames."
        }

    def handle_request(self, payload: str) -> str:
        try:
            req = json.loads(payload)
        except json.JSONDecodeError:
            return self._error(None, -32700, "Parse error")

        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
            return self._error(req.get("id") if isinstance(req, dict) else None, -32600, "Invalid Request: missing jsonrpc 2.0")

        req_id = req.get("id")
        meta = req.get("_meta")
        if not isinstance(meta, dict) or meta.get("protocolVersion") != self.SUPPORTED_VERSION:
            return self._error(
                req_id,
                -32600,
                f"Invalid Request: _meta.protocolVersion must be '{self.SUPPORTED_VERSION}'.",
            )

        method = req.get("method")
        params = req.get("params", {}) or {}

        if method == "tools/list":
            return self._success(req_id, {"replica": self.replica_id, "tools": self.tools})
        if method == "tools/call":
            tool_name = params.get("name")
            if tool_name not in self.tools:
                return self._error(req_id, -32602, f"Invalid params: unknown tool '{tool_name}'")
            return self._success(
                req_id,
                {
                    "replica": self.replica_id,
                    "tool": tool_name,
                    "content": [{"type": "text", "text": f"Executed {tool_name} cleanly on {self.replica_id}."}],
                },
            )
        if method == "resources/read":
            uri = params.get("uri")
            if uri not in self.resources:
                return self._error(req_id, -32602, f"Invalid params: unknown resource URI '{uri}'")
            return self._success(req_id, {"replica": self.replica_id, "uri": uri, "text": self.resources[uri]})
        if method == "prompts/get":
            name = params.get("name")
            if name not in self.prompts:
                return self._error(req_id, -32602, f"Invalid params: unknown prompt '{name}'")
            return self._success(req_id, {"replica": self.replica_id, "name": name, "prompt": self.prompts[name]})

        return self._error(req_id, -32601, f"Method not found: '{method}'")

    def _success(self, req_id: Any, result: Any) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _error(self, req_id: Any, code: int, message: str) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


if __name__ == "__main__":
    pod_a = MCPStatelessServer(replica_id="pod-a")
    pod_b = MCPStatelessServer(replica_id="pod-b")

    # 1. Request routed to Pod A
    list_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "_meta": {"protocolVersion": "2026-07-28", "capabilities": {"elicitation": True}},
    })
    resp_a = json.loads(pod_a.handle_request(list_req))
    assert "result" in resp_a and "spectroscopy_scan" in resp_a["result"]["tools"]

    # 2. Stateless Failover: next request routed to Pod B with zero prior handshake
    call_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "spectroscopy_scan", "arguments": {"sector": "SEC-12-M33"}},
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    resp_b = json.loads(pod_b.handle_request(call_req))
    assert resp_b["result"]["replica"] == "pod-b"

    # 3. Resource & Prompt checks
    res_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "resources/read",
        "params": {"uri": "sensor://ngc604/spectrum"},
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    assert "H-alpha" in json.loads(pod_b.handle_request(res_req))["result"]["text"]

    # 4. Reject outdated protocol version
    bad_ver_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/list",
        "_meta": {"protocolVersion": "2024-11-05"},
    })
    assert json.loads(pod_a.handle_request(bad_ver_req))["error"]["code"] == -32600

    print("[PASS] Architect: Stateless 2026-07-28 MCP Server & Replica Failover Confirmed.")
