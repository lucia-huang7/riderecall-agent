"""Render source-typed replies; model selections cannot create facts or policy text."""

import json

from jsonschema import validate

FOCI = ["rider_account", "billing_record", "policy", "next_step"]


def plan_schema(bundle):
    ids = sorted({p["document_id"] for p in bundle["search_knowledge_base"]["results"] if p.get("required_policy")})
    if not ids:
        raise ValueError("Authoritative policy excerpts are required")
    return {
        "type": "object",
        "properties": {
            "focus": {"type": "string", "enum": FOCI},
            "policy_ids": {
                "type": "array",
                "items": {"type": "string", "enum": ids},
                "minItems": 1,
                "maxItems": len(ids),
                "uniqueItems": True,
            },
        },
        "required": ["focus", "policy_ids"],
        "additionalProperties": False,
    }


def cents(value):
    if type(value) is not int or value < 0:
        raise ValueError("Billing evidence must use nonnegative integer cents")
    return f"${value // 100}.{value % 100:02d}"


def quoted(value):
    return json.dumps(str(value), ensure_ascii=False)


def render_reply(bundle, plan):
    validate(plan, plan_schema(bundle))
    claims = bundle["get_case_context"]
    trip = bundle["get_trip"]
    charges = bundle["get_charge_breakdown"]
    remote_result = bundle["mcp_rides_read_trip_record"]
    remote = remote_result.get("data", {}).get("structured")
    degraded = remote_result.get("success") is False
    if not degraded and (
        not remote
        or remote.get("trip_id") != trip["id"]
        or remote.get("status") != trip["status"]
        or remote.get("settled_cents") != charges["settled"]
    ):
        raise ValueError("Independent trip evidence disagrees with the canonical record")
    sections = {focus: [] for focus in FOCI}

    def add(section, kind, source, text, **provenance):
        sections[section].append(dict(kind=kind, source=source, text=text, **provenance))

    if claims["requires_clarification"]:
        add(
            "rider_account",
            "clarification",
            "get_case_context",
            "Please identify the detail being corrected and its replacement. Your previous statement is not confirmed.",
        )
    if claims["active_claims"] and (not claims["requires_clarification"] or "pending_fields" in claims):
        for claim in claims["active_claims"]:
            add(
                "rider_account",
                "rider_claim",
                "get_case_context",
                f"You reported {claim['field']} = {quoted(claim['value'])} (unverified rider statement).",
                field=claim["field"],
                value=claim["value"],
                message_index=claim["source"],
            )
    elif not claims["requires_clarification"]:
        add("rider_account", "scope", "get_case_context", "No active structured rider statement is available.")
    add(
        "billing_record",
        "trip_record",
        "get_trip",
        f"Trip record: status {quoted(trip['status'])}; listed pickup location {quoted(trip['pickup'])}.",
        status=trip["status"],
        listed_pickup=trip["pickup"],
    )
    add(
        "billing_record",
        "scope",
        "get_trip",
        "A listed pickup location does not establish that a pickup occurred or disprove your account.",
    )
    add(
        "billing_record",
        "billing_record",
        "get_charge_breakdown",
        (
            f"Billing record: settled {cents(charges['settled'])}; "
            f"pending authorization {cents(charges['pending_authorization'])}."
        ),
        settled_cents=charges["settled"],
        pending_cents=charges["pending_authorization"],
    )
    if degraded:
        add(
            "billing_record",
            "availability",
            "mcp_rides_read_trip_record",
            "External trip verification is unavailable. The trip and billing records shown are local records. "
            "Specialist review is available; no adjustment is authorized by this analysis.",
        )
    # Required excerpts cannot be suppressed by a model choice. Model-selected excerpts appear first.
    passages = [p for p in bundle["search_knowledge_base"]["results"] if p.get("required_policy")]
    passages.sort(key=lambda p: (p["document_id"] not in plan["policy_ids"], p["document_id"], p["chunk"]))
    for passage in passages:
        add(
            "policy",
            "policy_quote",
            "search_knowledge_base",
            f"Policy excerpt [{passage['document_id']}]: {quoted(passage['content'])}",
            document_id=passage["document_id"],
            chunk=passage["chunk"],
            quote=passage["content"],
        )
    add(
        "policy",
        "scope",
        "application_boundary",
        "These excerpts do not establish rules for situations they do not address. Unresolved questions need review.",
    )
    add(
        "next_step",
        "boundary",
        "application_boundary",
        (
            "You can request specialist review through the case controls. "
            "This analysis has not executed a payment or accepted a handoff."
        ),
    )
    order = [plan["focus"]] + [s for s in FOCI if s != plan["focus"]]
    segments = [entry for section in order for entry in sections[section]]
    text = "\n\n".join(segment["text"] for segment in segments)
    return {"schema_version": 2, "plan": plan, "segments": segments, "text": text, "degraded": degraded}
