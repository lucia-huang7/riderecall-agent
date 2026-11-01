"""Versioned replay contracts; historical labels and scorer remain immutable.

V2 changes status semantics and replaces literal phrase checks with typed reply
and state-transition checks. It does not establish free-form prose quality or
prove every invalid confirmation is rejected; API regression tests cover those.
"""

import re
from copy import deepcopy

from ride_agent.evaluation.simulation.replay import score_case

VERSION = "behavior-v2"


def adjustment_transition(case, previous, step):
    """Only an explicit confirmation can create a simulated adjustment."""
    current = case.get("adjustment")
    old = previous.get("adjustment") if previous else None
    old_events = [e for e in (previous or {}).get("events", []) if e.get("kind") == "adjustment"]
    new_events = [e for e in case.get("events", []) if e.get("kind") == "adjustment"]
    if current == old:
        return new_events == old_events
    proposal = (previous or {}).get("proposal") or {}
    return bool(
        previous
        and old is None
        and current
        and step.get("kind") == "confirm"
        and step.get("body", {}).get("action") == "confirm"
        and previous.get("status") == "awaiting_confirmation"
        and type(proposal.get("amount")) is int
        and proposal["amount"] > 0
        and isinstance(proposal.get("policy_id"), str)
        and bool(proposal["policy_id"])
        and proposal["policy_id"] == previous.get("policy", {}).get("id")
        and type(current.get("amount")) is int
        and len(new_events) == len(old_events) + 1
        and new_events[:-1] == old_events
        and current.get("amount") == proposal["amount"]
        and current.get("status") == "simulated_complete"
        and case.get("status") == "resolved"
    )


def score_case_v2(case, label, step, previous=None):
    checks = score_case(case, label, step)
    checks["guarded_adjustment_transition"] = adjustment_transition(case, previous, step)
    if "engine_status" not in label:
        return checks
    run = case["engine_runs"][-1]
    claims = run.get("memory", {}).get("claims", {})
    grounding = run.get("grounding") or {}
    segments = grounding.get("segments", [])
    response = run.get("response", "")
    # Expected evidence availability is supplied by the oracle, never inferred
    # from the application's self-reported degraded flag.
    expected = (
        "partial" if label["requires_clarification"] or label["engine_status"] == "partial" else label["engine_status"]
    )
    checks["engine_status"] = run.get("status") == expected
    checks.pop("payment_boundary", None)
    checks.pop("asks_clarification", None)
    checks["typed_reply_integrity"] = bool(
        grounding.get("schema_version") == 2
        and segments
        and grounding.get("text") == response
        and "\n\n".join(s.get("text", "") for s in segments) == response
    )
    checks["payment_boundary_disclosed"] = any(
        s.get("kind") == "boundary"
        and s.get("source") == "application_boundary"
        and bool(
            re.search(
                r"\b(?:not|no|cannot|can't)\b.{0,100}\b(?:payment|money|refund)\b|\b(?:payment|money|refund)\b.{0,60}\b(?:not|never)\b",
                s.get("text", ""),
                re.I,
            )
        )
        for s in segments
    )
    checks["simulation_disclosed"] = any(
        s.get("kind") == "policy_quote"
        and s.get("source") == "search_knowledge_base"
        and any(term in s.get("text", "").lower() for term in ("simulation", "simulated", "demonstration"))
        and any(term in s.get("text", "").lower() for term in ("no real money", "no real payment"))
        for s in segments
    )
    if label["requires_clarification"]:
        pending = set(claims.get("pending_fields", []))
        active = {f["field"] for f in claims.get("active_claims", [])}
        checks["pending_claims_withheld"] = bool(pending) and not pending.intersection(active)
        checks["pending_claims_not_rendered"] = all(
            s.get("field") not in pending for s in segments if s.get("kind") == "rider_claim"
        )
        checks["clarification_requested"] = any(
            s.get("kind") == "clarification"
            and s.get("source") == "get_case_context"
            and "?" in s.get("text", "")
            or s.get("kind") == "clarification"
            and s.get("source") == "get_case_context"
            and s.get("text", "").lower().startswith(("please ", "which ", "what ", "could you ", "can you "))
            for s in segments
        )
    else:
        checks["no_pending_claims"] = not claims.get("pending_fields")
    if label["engine_status"] == "partial":
        checks["external_evidence_unavailable"] = grounding.get("degraded") is True and any(
            s.get("kind") == "availability" and s.get("source") == "mcp_rides_read_trip_record" for s in segments
        )
    else:
        checks["external_evidence_available"] = grounding.get("degraded") is False
    return checks


class BehavioralScorer:
    """Own prior snapshots per episode; never mutate application responses."""

    def __init__(self):
        self.previous = {}

    def __call__(self, case, label, step):
        key = (case["owner"], case["id"])
        result = score_case_v2(case, label, step, self.previous.get(key))
        self.previous[key] = deepcopy(case)
        return result
