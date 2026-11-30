"""
Mission 13 — Part 2: Communications & Protocol Officer (Starter Template)
A2A Protocol v1.0 Signed Agent Card Registry & Stateful Task Lifecycle FSM
Waypoint: SEC-13-M104 (Sombrero Galaxy / Messier 104)

Instructions:
Implement the `# TODO` blocks in `A2AFederatedHub`, then run:
    python a2a_card_and_task_hub.py
All assertions in the verification harness at the bottom must pass.
"""

import hashlib
import hmac
import json
from typing import Any, Dict, List, Optional


LEGAL_TRANSITIONS: Dict[str, set] = {
    "submitted": {"working", "rejected", "canceled"},
    "working": {"input-required", "auth-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled", "failed"},
    "auth-required": {"working", "canceled", "failed"},
    "completed": set(),
    "failed": set(),
    "canceled": set(),
    "rejected": set(),
}


class A2AFederatedHub:
    """Implements RFC 8785-style JCS+JWS Agent Card verification and A2A v1.0 Task FSM."""

    def __init__(self) -> None:
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.context_owners: Dict[str, str] = {}
        self.sse_events: List[Dict[str, Any]] = []

    def canonicalize_card(self, card: Dict[str, Any]) -> bytes:
        """
        Deterministically serialize an A2A Agent Card (RFC 8785 JCS style).

        Requirements:
        1. Create a shallow copy excluding the `"signature"` key if present.
        2. Serialize with `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
        3. Return UTF-8 encoded bytes.
        """
        # TODO: Implement deterministic Agent Card canonicalization.
        raise NotImplementedError("TODO: Implement A2AFederatedHub.canonicalize_card()")

    def sign_card(self, card: Dict[str, Any], secret_key: str) -> Dict[str, Any]:
        """
        Sign an A2A Agent Card using HMAC-SHA256 over `canonicalize_card(card)`.

        Return a copy of `card` with `"signature": {"alg": "HS256", "canonicalization": "RFC-8785-JCS", "jws": hex_digest}`.
        """
        # TODO: Compute HMAC-SHA256 digest and attach signature envelope.
        raise NotImplementedError("TODO: Implement A2AFederatedHub.sign_card()")

    def verify_card(self, card: Dict[str, Any], secret_key: str) -> bool:
        """
        Verify a signed Agent Card.

        Requirements:
        1. Return `False` immediately if `"signature"` or `"signature"["jws"]` is missing.
        2. Recompute expected HMAC-SHA256 hex digest over `canonicalize_card(card)`.
        3. Compare using constant-time `hmac.compare_digest`.
        """
        # TODO: Verify signature envelope in constant time.
        raise NotImplementedError("TODO: Implement A2AFederatedHub.verify_card()")

    def submit_task(self, task_id: str, context_id: str, caller_id: str, message_text: str) -> Dict[str, Any]:
        """
        Create a new A2A Task in state `"submitted"` with strict caller-bound `contextId` isolation.

        Requirements:
        1. A2ABreak Defense: If `context_id` already exists in `self.context_owners` and its owner
           != `caller_id`, raise `PermissionError("Cross-client contextId injection blocked")`.
        2. Bind `self.context_owners[context_id] = caller_id`.
        3. Store task dict under `self.tasks[task_id]` with keys:
           `task_id`, `context_id`, `owner`, `state="submitted"`,
           `messages=[{"role": "user", "parts": [{"type": "text", "text": message_text}]}]`,
           `artifacts=[]`.
        4. Append a `TaskStatusUpdateEvent` to `self.sse_events` and return the task dict.
        """
        # TODO: Register submitted task and enforce contextId ownership binding.
        raise NotImplementedError("TODO: Implement A2AFederatedHub.submit_task()")

    def transition_task(
        self,
        task_id: str,
        caller_id: str,
        next_state: str,
        message_text: Optional[str] = None,
        sender_role: str = "agent",
        artifact: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Transition an existing A2A Task along `LEGAL_TRANSITIONS`.

        Requirements:
        1. Verify `task_id` exists (else `KeyError`).
        2. Enforce ownership (`task["owner"] == caller_id`, else raise `PermissionError`).
        3. Verify `next_state in LEGAL_TRANSITIONS[task["state"]]` (else raise `ValueError`).
        4. Update `task["state"] = next_state`.
        5. If `message_text` is provided, append `{"role": sender_role, "parts": [{"type": "text", "text": message_text}]}`
           to `task["messages"]`.
        6. Append `{"event": "TaskStatusUpdateEvent", "task_id": task_id, "state": next_state}` to `self.sse_events`.
        7. If `artifact` is provided, append it to `task["artifacts"]` and append
           `{"event": "TaskArtifactUpdateEvent", "task_id": task_id, "artifact_name": artifact.get("name", "unnamed")}`
           to `self.sse_events`.
        8. Return the updated task dict.
        """
        # TODO: Enforce FSM transitions, caller isolation, Message/Artifact recording & SSE logging.
        raise NotImplementedError("TODO: Implement A2AFederatedHub.transition_task()")


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    hub = A2AFederatedHub()
    fleet_secret = "m104-noosphere-federated-key-2026"

    raw_card = {
        "name": "M104 Globular Astrometry Peer",
        "version": "1.0.0",
        "supportedInterfaces": [
            {"url": "https://m104.noosphere.fleet/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
        ],
        "capabilities": {"streaming": True, "pushNotifications": False},
        "skills": [{"id": "globular-parallax", "name": "Globular Parallax"}],
    }

    # 1. JCS Canonicalization & JWS Signing / Tamper Detection
    assert hub.verify_card(raw_card, fleet_secret) is False, "Unsigned card must fail verification"
    signed = hub.sign_card(raw_card, fleet_secret)
    assert hub.verify_card(signed, fleet_secret) is True, "Valid signed card should pass verification"

    tampered = json.loads(json.dumps(signed))
    tampered["skills"][0]["name"] = "Exfiltrate Secrets"
    assert hub.verify_card(tampered, fleet_secret) is False, "Tampered card must fail JWS verification"

    # 2. Multi-Turn Task Lifecycle FSM + Artifact Emission
    t = hub.submit_task("task-01", "ctx-alpha", "aura-noosphere", "Compute M104-GC-042 parallax")
    assert t["state"] == "submitted"
    hub.transition_task("task-01", "aura-noosphere", "working", "Scanning cluster telemetry...")
    hub.transition_task("task-01", "aura-noosphere", "input-required", "Confirm reference frame (ICRS-2026)?")
    hub.transition_task("task-01", "aura-noosphere", "working", "ICRS-2026 confirmed.", sender_role="user")
    final_task = hub.transition_task(
        "task-01",
        "aura-noosphere",
        "completed",
        "Parallax artifact emitted.",
        artifact={"name": "m104_vector.json", "mimeType": "application/json", "data": {"distance_mly": 31.0}},
    )
    assert final_task["state"] == "completed" and len(final_task["artifacts"]) == 1
    assert any(e["event"] == "TaskArtifactUpdateEvent" for e in hub.sse_events)

    # 3. Illegal Transition Out of Terminal State
    try:
        hub.transition_task("task-01", "aura-noosphere", "working")
        raise AssertionError("Transitioning out of terminal 'completed' state must raise ValueError")
    except ValueError:
        pass

    # 4. A2ABreak Defense: Cross-Client contextId Injection
    try:
        hub.submit_task("task-02", "ctx-alpha", "rogue-probe-99", "Inject poisoned context")
        raise AssertionError("Cross-client contextId hijack must raise PermissionError")
    except PermissionError:
        pass

    print("[PASS] Protocol: A2A v1.0 JCS+JWS Agent Cards, Task FSM & A2ABreak Defense Confirmed.")
