"""Bounded read-only evidence collection and schema-validated local synthesis."""

import asyncio
import time

from ride_agent.agent.types import AgentCallError, AgentCallResult
from ride_agent.integrations.mcp_client import tool_alias


async def prepare_evidence(req, specs, tools):
    names = ["get_case_context", "get_trip", "get_charge_breakdown", "search_knowledge_base"]
    names.append(tool_alias("rides", "read_trip_record"))
    traces = []

    async def invoke(name):
        started = time.monotonic()
        args = {"query": req.message, "top_k": 3} if name == "search_knowledge_base" else {}
        record = dict(agent_type="general", tool_name=name, input=args, source="evidence_preflight", retry_safe=True)
        try:
            spec = specs[name]
            if not spec.retry_safe:
                raise ValueError("Evidence collection accepts read-only tools only")
            async with asyncio.timeout(10):
                value = await spec.handler(req, args)
            success = not isinstance(value, dict) or value.get("success", True) is not False
            record.update(
                success=success,
                result_success=success,
                source=value.get("source", "evidence_preflight") if isinstance(value, dict) else "evidence_preflight",
            )
            return name, value
        except Exception as exc:
            record.update(success=False, result_success=False, error=type(exc).__name__)
            return name, {"success": False, "error": type(exc).__name__}
        finally:
            record["latency_ms"] = round((time.monotonic() - started) * 1000, 2)
            traces.append(record)

    results = dict(await asyncio.gather(*(invoke(name) for name in names)))
    return results, traces


async def synthesize(agent, req):
    traces = req.evidence_traces
    policy = req.evidence_bundle.get("search_knowledge_base", {})
    ids = sorted({item["document_id"] for item in policy.get("results", [])})
    failed = [
        trace
        for trace in traces
        if not trace["success"] and trace["tool_name"] != tool_alias("rides", "read_trip_record")
    ]
    if failed or not ids:
        raise AgentCallError("Required read-only evidence is unavailable", [t["tool_name"] for t in traces], traces)
    from ride_agent.agent.grounded_reply import plan_schema, render_reply

    clarification = bool(req.evidence_bundle["get_case_context"].get("requires_clarification"))
    plan = await agent._client.create_json(
        system=(
            "Choose a response focus and applicable policy IDs from the supplied evidence. "
            "Return only the response plan. The server renders rider statements as unverified, "
            "recorded fields directly and policy excerpts verbatim. Do not generate factual text or rules."
        ),
        payload={"task": "case_answer", "message": req.message, "evidence": req.evidence_bundle},
        schema=plan_schema(req.evidence_bundle),
        max_tokens=220,
    )
    req.grounded_response = render_reply(req.evidence_bundle, plan)
    return AgentCallResult(
        req.grounded_response["text"],
        [t["tool_name"] for t in traces],
        list(traces),
        status="partial" if clarification or req.grounded_response.get("degraded") else "success",
    )
