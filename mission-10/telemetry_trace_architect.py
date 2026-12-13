"""
USSE Noosphere — Mission 10 (SEC-10-VOID: Boötes Deep Void)
Station Role 1: Systems Architect
Deliverable: telemetry_trace_architect.py
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple
import json
import time
import uuid

try:  # optional: mirror every span into the real OpenTelemetry SDK when it is installed
    from opentelemetry import trace as _otel_trace
    from opentelemetry.sdk.trace import TracerProvider as _TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor as _SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter as _InMemoryExporter
    _OTEL_SDK = True
except Exception:  # SDK not installed -> the native tracer below is the system of record
    _OTEL_SDK = False

SpanOperation = Literal["invoke_agent", "chat", "execute_tool"]
SpanStatus = Literal["OK", "ERROR", "CIRCUIT_BROKEN"]


@dataclass
class GenAISpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    operation_name: SpanOperation
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    status: SpanStatus = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)
    children: List["GenAISpan"] = field(default_factory=list)


@dataclass
class CircuitBreakerDecision:
    tripped: bool
    reason: str
    total_tool_steps: int
    cumulative_tokens: int


class OpenTelemetryGenAITracer:
    """
    OpenTelemetry GenAI Semantic Conventions (gen_ai.*) Distributed Span Tree
    & Deterministic Loop / Token-Budget Circuit Breaker.
    """

    def __init__(self, max_tool_steps: int = 4, max_token_budget: int = 4096):
        self.max_tool_steps = max_tool_steps
        self.max_token_budget = max_token_budget
        self.spans_by_trace: Dict[str, List[GenAISpan]] = {}
        self.tool_history_by_trace: Dict[str, List[Tuple[str, str]]] = {}
        self._open: Dict[str, Tuple[GenAISpan, float]] = {}
        self.otel_exporter = None
        if _OTEL_SDK:
            provider = _TracerProvider()
            self.otel_exporter = _InMemoryExporter()
            provider.add_span_processor(_SimpleSpanProcessor(self.otel_exporter))
            self._otel = provider.get_tracer("usse.noosphere.subsystem10")

    def create_trace(self) -> str:
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        self.spans_by_trace[trace_id] = []
        self.tool_history_by_trace[trace_id] = []
        return trace_id

    def record_span(
        self,
        trace_id: str,
        parent_span_id: Optional[str],
        operation_name: SpanOperation,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        tool_name: Optional[str] = None,
        tool_args: Optional[str] = None,
        semantic_entropy: Optional[float] = None,
        taint_level: str = "TRUSTED_SYSTEM",
        status: SpanStatus = "OK",
    ) -> GenAISpan:
        span_id = f"span-{uuid.uuid4().hex[:8]}"
        attrs: Dict[str, Any] = {
            "gen_ai.operation.name": operation_name,
            "gen_ai.request.model": model_name,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "gen_ai.safety.taint_level": taint_level,
        }
        if tool_name:
            attrs["gen_ai.tool.name"] = tool_name
        if tool_args is not None:
            attrs["gen_ai.tool.call.arguments"] = tool_args
        if semantic_entropy is not None:
            attrs["gen_ai.safety.semantic_entropy"] = round(semantic_entropy, 4)

        span = GenAISpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            operation_name=operation_name,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            status=status,
            attributes=attrs,
        )
        self.spans_by_trace.setdefault(trace_id, []).append(span)
        if operation_name == "execute_tool" and tool_name is not None:
            self.tool_history_by_trace.setdefault(trace_id, []).append(
                (tool_name, tool_args or "")
            )
        return span

    def check_circuit_breaker(
        self,
        trace_id: str,
        proposed_tokens: int,
        proposed_tool_name: Optional[str] = None,
        proposed_tool_args: Optional[str] = None,
    ) -> CircuitBreakerDecision:
        """
        Evaluates:
        1. Max tool step count K_max
        2. Cumulative token budget B_max
        3. Consecutive identical (tool_name, tool_args) cycle detection
        """
        spans = self.spans_by_trace.get(trace_id, [])
        history = self.tool_history_by_trace.get(trace_id, [])

        current_tokens = sum(s.input_tokens + s.output_tokens for s in spans)
        next_tokens = current_tokens + proposed_tokens
        next_tool_steps = len(history) + (1 if proposed_tool_name else 0)

        if (
            proposed_tool_name
            and len(history) >= 1
            and history[-1] == (proposed_tool_name, proposed_tool_args or "")
        ):
            return CircuitBreakerDecision(
                tripped=True,
                reason=f"IDENTICAL_TOOL_CYCLE_DETECTED: {proposed_tool_name}({proposed_tool_args})",
                total_tool_steps=next_tool_steps,
                cumulative_tokens=next_tokens,
            )

        if next_tool_steps > self.max_tool_steps:
            return CircuitBreakerDecision(
                tripped=True,
                reason=f"MAX_TOOL_STEPS_EXCEEDED ({next_tool_steps} > {self.max_tool_steps})",
                total_tool_steps=next_tool_steps,
                cumulative_tokens=next_tokens,
            )

        if next_tokens > self.max_token_budget:
            return CircuitBreakerDecision(
                tripped=True,
                reason=f"TOKEN_BUDGET_EXCEEDED ({next_tokens} > {self.max_token_budget})",
                total_tool_steps=next_tool_steps,
                cumulative_tokens=next_tokens,
            )

        return CircuitBreakerDecision(
            tripped=False,
            reason="WITHIN_OPERATIONAL_ENVELOPE",
            total_tool_steps=next_tool_steps,
            cumulative_tokens=next_tokens,
        )

    # ------------------------------------------------------------------ start_span / end_span API
    def start_span(self, trace_id: str, operation_name: SpanOperation, model_name: str,
                   parent_span_id: Optional[str] = None, input_tokens: int = 0,
                   tool_name: Optional[str] = None, tool_args: Optional[str] = None,
                   taint_level: str = "TRUSTED_SYSTEM") -> GenAISpan:
        """Opens a span (wall-clock timer starts now). Usage counters and safety attributes are completed
        in end_span(). Tool spans are registered in the cycle history immediately."""
        span = self.record_span(trace_id, parent_span_id, operation_name, model_name, input_tokens, 0, 0.0,
                                tool_name=tool_name, tool_args=tool_args, taint_level=taint_level)
        self._open[span.span_id] = (span, time.perf_counter())
        return span

    def end_span(self, span: GenAISpan, output_tokens: int = 0, status: SpanStatus = "OK",
                 semantic_entropy: Optional[float] = None, extra_attributes: Optional[Dict[str, Any]] = None) -> GenAISpan:
        _, t0 = self._open.pop(span.span_id, (span, time.perf_counter()))
        span.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        span.output_tokens = output_tokens
        span.status = status
        span.attributes["gen_ai.usage.output_tokens"] = output_tokens
        if semantic_entropy is not None:
            span.attributes["gen_ai.safety.semantic_entropy"] = round(semantic_entropy, 4)
        if extra_attributes:
            span.attributes.update(extra_attributes)
        if _OTEL_SDK:                                   # mirror into the real OTel SDK (in-memory exporter)
            with self._otel.start_as_current_span(f"{span.operation_name} {span.model_name}") as o:
                for k, v in span.attributes.items():
                    o.set_attribute(k, v)
        return span

    def guarded_tool_call(self, trace_id: str, parent_span_id: str, tool_name: str, tool_args: str,
                          est_tokens: int, model_name: str = "aura-void-navigator-v10") -> CircuitBreakerDecision:
        """Halt(T) check BEFORE a tool span is opened; a tripped breaker is itself recorded as a span."""
        decision = self.check_circuit_breaker(trace_id, est_tokens, tool_name, tool_args)
        if decision.tripped:
            self.record_span(trace_id, parent_span_id, "execute_tool", model_name, 0, 0, 0.0, tool_name=tool_name,
                             tool_args=tool_args, status="CIRCUIT_BROKEN")
            self.tool_history_by_trace[trace_id].pop()          # the blocked call never executed
            self.spans_by_trace[trace_id][-1].attributes["error.type"] = decision.reason
        return decision

    def export_otlp_json(self, trace_id: str) -> Dict[str, Any]:
        """OTLP/JSON-shaped export (resourceSpans -> scopeSpans -> spans) for any OTel collector."""
        def attr(k, v):
            key = "intValue" if isinstance(v, int) and not isinstance(v, bool) else (
                "doubleValue" if isinstance(v, float) else "stringValue")
            return {"key": k, "value": {key: v if key != "stringValue" else str(v)}}
        spans = [{"traceId": s.trace_id, "spanId": s.span_id, "parentSpanId": s.parent_span_id or "",
                  "name": f"{s.operation_name} {s.attributes.get('gen_ai.tool.name', s.model_name)}",
                  "status": {"code": "STATUS_CODE_ERROR" if s.status != "OK" else "STATUS_CODE_OK"},
                  "attributes": [attr(k, v) for k, v in s.attributes.items()]}
                 for s in self.spans_by_trace.get(trace_id, [])]
        return {"resourceSpans": [{"resource": {"attributes": [attr("service.name", "aura-subsystem-10")]},
                                   "scopeSpans": [{"scope": {"name": "usse.noosphere.subsystem10"}, "spans": spans}]}]}

    def build_trace_tree(self, trace_id: str) -> Dict[str, Any]:
        """Assembles flat spans into a nested OpenTelemetry execution tree."""
        spans = self.spans_by_trace.get(trace_id, [])
        by_id: Dict[str, GenAISpan] = {s.span_id: s for s in spans}
        for s in spans:
            s.children = []
        roots: List[GenAISpan] = []
        for s in spans:
            if s.parent_span_id and s.parent_span_id in by_id:
                by_id[s.parent_span_id].children.append(s)
            else:
                roots.append(s)

        total_in = sum(s.input_tokens for s in spans)
        total_out = sum(s.output_tokens for s in spans)
        total_latency = round(sum(s.latency_ms for s in spans), 2)

        return {
            "trace_id": trace_id,
            "span_count": len(spans),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "total_latency_ms": total_latency,
            "roots": roots,
        }


if __name__ == "__main__":
    tracer = OpenTelemetryGenAITracer(max_tool_steps=4, max_token_budget=4096)
    t_id = tracer.create_trace()

    root = tracer.record_span(
        trace_id=t_id,
        parent_span_id=None,
        operation_name="invoke_agent",
        model_name="aura-void-navigator-v10",
        input_tokens=320,
        output_tokens=140,
        latency_ms=42.5,
        semantic_entropy=0.21,
    )
    chat_span = tracer.record_span(
        trace_id=t_id,
        parent_span_id=root.span_id,
        operation_name="chat",
        model_name="gemini-2.5-pro",
        input_tokens=640,
        output_tokens=210,
        latency_ms=185.0,
        semantic_entropy=0.19,
    )
    tool_span = tracer.record_span(
        trace_id=t_id,
        parent_span_id=chat_span.span_id,
        operation_name="execute_tool",
        model_name="gemini-2.5-pro",
        input_tokens=120,
        output_tokens=80,
        latency_ms=34.0,
        tool_name="scan_void_sector",
        tool_args='{"sector": "SEC-10-VOID"}',
    )

    # 1. Verify cycle breaker trips on consecutive identical tool call
    cycle_check = tracer.check_circuit_breaker(
        trace_id=t_id,
        proposed_tokens=200,
        proposed_tool_name="scan_void_sector",
        proposed_tool_args='{"sector": "SEC-10-VOID"}',
    )
    print(f"[Circuit Breaker Cycle Test] Tripped={cycle_check.tripped} | Reason={cycle_check.reason}")
    assert cycle_check.tripped is True and "IDENTICAL_TOOL_CYCLE_DETECTED" in cycle_check.reason

    # 2. Verify token budget breaker trips when exceeding 4096 tokens
    budget_check = tracer.check_circuit_breaker(
        trace_id=t_id,
        proposed_tokens=3500,
        proposed_tool_name="calibrate_gyro",
        proposed_tool_args='{"axis": "z"}',
    )
    print(f"[Circuit Breaker Budget Test] Tripped={budget_check.tripped} | Reason={budget_check.reason}")
    assert budget_check.tripped is True and "TOKEN_BUDGET_EXCEEDED" in budget_check.reason

    tree = tracer.build_trace_tree(t_id)
    print(
        f"[OpenTelemetry Tree] trace_id={tree['trace_id']} | spans={tree['span_count']} | "
        f"total_tokens={tree['total_tokens']} | root_children={len(tree['roots'][0].children)}"
    )
    assert tree["span_count"] == 3 and tree["total_tokens"] == 1510
    nominal = tracer.check_circuit_breaker(t_id, 200, "calibrate_gyro", '{"axis": "z"}')
    print(f"[Circuit Breaker Nominal Test] Tripped={nominal.tripped} | Reason={nominal.reason}")
    assert nominal.tripped is False
    print(f"[Tree] latency={tree['total_latency_ms']} ms | input={tree['total_input_tokens']} | output={tree['total_output_tokens']}")

    # --- Runaway sub-agent loops: which Halt(T) clause fires, and when? ---------------------------------
    def run_loop(name, calls, tokens_per_call, breaker=True):
        tr = OpenTelemetryGenAITracer(max_tool_steps=4, max_token_budget=4096)
        tid = tr.create_trace()
        root_span = tr.start_span(tid, "invoke_agent", "aura-void-navigator-v10", input_tokens=300)
        executed, reason = 0, "ran to completion (no breaker)"
        for tool, args in calls:
            if breaker:
                d = tr.guarded_tool_call(tid, root_span.span_id, tool, args, tokens_per_call)
                if d.tripped:
                    reason = d.reason
                    break
            sp = tr.start_span(tid, "execute_tool", "aura-void-navigator-v10", root_span.span_id,
                               input_tokens=tokens_per_call // 2, tool_name=tool, tool_args=args)
            tr.end_span(sp, output_tokens=tokens_per_call - tokens_per_call // 2)
            executed += 1
        tr.end_span(root_span, output_tokens=50)
        used = tr.build_trace_tree(tid)["total_tokens"]
        print(f"  {name:<36} breaker={'ON ' if breaker else 'OFF'} executed {executed:>2} tool calls, "
              f"{used:>6} tokens | {reason}")
        return tr, tid, executed
    print("\nRunaway-loop scenarios (K_max = 4, B_max = 4096):")
    same = [("scan_void_sector", '{"sector": "A"}')] * 20
    alt = [("scan_void_sector", '{"sector": "A"}'), ("query_star_ephemeris", '{"id": 7}')] * 10
    fresh = [("scan_void_sector", f'{{"sector": "{i}"}}') for i in range(20)]
    for nm, calls, tok in (("identical repeat (a_t = a_t-1)", same, 150), ("alternating A/B loop", alt, 150),
                           ("token-hungry distinct calls", fresh, 1400)):
        run_loop(nm, calls, tok, breaker=False)
        run_loop(nm, calls, tok, breaker=True)
    tr, tid, _ = run_loop("alternating A/B loop", alt, 150)
    otlp = tr.export_otlp_json(tid)
    print(f"OTLP/JSON export: {len(otlp['resourceSpans'][0]['scopeSpans'][0]['spans'])} spans; first span attributes:",
          json.dumps(otlp['resourceSpans'][0]['scopeSpans'][0]['spans'][1]['attributes'][:4]))
    print(f"real OpenTelemetry SDK mirror: {'ON, ' + str(len(tr.otel_exporter.get_finished_spans())) + ' spans exported' if _OTEL_SDK else 'SDK not installed (native tracer used)'}")
    print("[PASS] Part 1 OpenTelemetry GenAI Tracer & Circuit Breaker verified successfully!")
