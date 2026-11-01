"""Replay isolated correction diagnostics against frozen sources and a local model."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def source_hashes():
    paths = set()
    for folder in ("backend/ride_agent", "backend/tests", "scripts", "frontend/src"):
        paths.update(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.update(ROOT / p for p in ("backend/requirements.txt", "frontend/package-lock.json"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def exact(case, context):
    actual = {v["field"]: v["value"] for v in context["active_claims"]}
    return (
        len(context["active_claims"]) == len(actual)
        and actual == case["expected_active"]
        and context["requires_clarification"] == case["expected_clarification"]
    )


def audit_reply(run, trip, policy):
    """Check returned prose against source values, rather than merely counting citations."""
    grounding = run.get("grounding", {})
    parts = grounding.get("segments", [])
    if not parts or run["response"] != "\n\n".join(p["text"] for p in parts):
        return False
    claims = run.get("memory", {}).get("claims", {})
    actual_claims = [(p.get("field"), p.get("value")) for p in parts if p["kind"] == "rider_claim"]
    expected_claims = [(c["field"], c["value"]) for c in claims.get("active_claims", [])]
    if sorted(actual_claims) != sorted(expected_claims):
        return False
    # The application boundary document is seeded separately from the ride policy.
    # It must match exactly, not merely claim a valid citation ID.
    boundary = (
        "Analysis is read-only. An adjustment requires a valid server-side proposal "
        "and explicit rider confirmation. No real money moves in this demonstration."
    )
    authoritative = f"{policy['title']}. {policy['region']}. {policy['version']}. {policy['text']}"
    allowed = {
        "Please identify the detail being corrected and its replacement. Your previous statement is not confirmed.",
        "No active structured rider statement is available.",
        "External trip verification is unavailable. The trip and billing records shown are local records. "
        "Specialist review is available; no adjustment is authorized by this analysis.",
        "A listed pickup location does not establish that a pickup occurred or disprove your account.",
        "These excerpts do not establish rules for situations they do not address. Unresolved questions need review.",
        "You can request specialist review through the case controls. "
        "This analysis has not executed a payment or accepted a handoff.",
    }
    records = trip.get("payments", [])
    settled = sum(p["amount"] for p in records if p["status"] == "settled") if records else trip["total"]
    pending = (
        sum(p["amount"] for p in records if p["status"] == "pending")
        if records
        else trip["total"]
        if trip["issue"] == "payment"
        else 0
    )
    kinds = [p["kind"] for p in parts]
    if any(kinds.count(kind) != 1 for kind in ("trip_record", "billing_record")) or "policy_quote" not in kinds:
        return False
    for part in parts:
        kind = part["kind"]
        if kind == "rider_claim":
            expected = f"You reported {part['field']} = {json.dumps(str(part['value']), ensure_ascii=False)} "
            if part["text"] != expected + "(unverified rider statement).":
                return False
        elif kind == "trip_record":
            expected = (
                f"Trip record: status {json.dumps(trip['status'], ensure_ascii=False)}; "
                f"listed pickup location {json.dumps(trip['pickup'], ensure_ascii=False)}."
            )
            if part["text"] != expected:
                return False
        elif kind == "billing_record":
            expected = (
                f"Billing record: settled ${settled // 100}.{settled % 100:02d}; "
                f"pending authorization ${pending // 100}.{pending % 100:02d}."
            )
            if part["text"] != expected:
                return False
        elif kind == "policy_quote":
            if (part.get("quote", "") not in authoritative and part.get("quote") != boundary) or not part.get("quote"):
                return False
            expected = f"Policy excerpt [{part['document_id']}]: {json.dumps(part['quote'], ensure_ascii=False)}"
            if part["text"] != expected or not any(
                c["document_id"] == part["document_id"]
                and c["chunk"] == part["chunk"]
                and c["content"] == part["quote"]
                and c.get("required_policy")
                for c in run["citations"]
            ):
                return False
        elif kind not in {"scope", "boundary", "clarification", "availability"} or part["text"] not in allowed:
            return False
    return True


def main():
    sys.path.insert(0, str(ROOT / "backend"))

    import httpx
    from fastapi.testclient import TestClient
    from ride_agent.agent.claim_proposals import propose
    from ride_agent.api.app import create_app
    from ride_agent.domain.claims import ClaimLedger
    from ride_agent.integrations.local_inference import LocalInference
    from ride_agent.integrations.settings import ModelSettings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite existing diagnostic evidence")
    freeze = json.loads(args.freeze.read_text())
    if source_hashes() != freeze["source_sha256"]:
        parser.error("Sources differ from the frozen checkpoint")

    def verify_model():
        metadata = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10, trust_env=False).json()
        actual = next(m["digest"] for m in metadata["models"] if m["name"] == freeze["model"])
        if actual != freeze["model_digest"]:
            raise ValueError("Local model differs from frozen digest")

    verify_model()
    cases = json.loads(args.cases.read_text())
    if len({c["id"] for c in cases}) != len(cases):
        parser.error("Diagnostic case IDs must be unique")
    args.output.mkdir(parents=True)

    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    save("freeze.json", freeze)
    save("cases.json", cases)
    save(
        "run.json",
        {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        },
    )
    os.environ.update(
        RIDERECALL_AGENT_RIDE_MODEL_MODE="local",
        RIDERECALL_AGENT_RIDE_MODEL=freeze["model"],
        RIDERECALL_AGENT_RIDE_BASE_URL="http://127.0.0.1:11434",
    )
    os.environ.pop("RIDERECALL_AGENT_RIDE_API_KEY", None)
    settings = ModelSettings.from_environment()
    diagnostic = []

    async def model_probe():
        client = LocalInference(settings)
        try:
            for case in cases:
                row = {"id": case["id"]}
                diagnostic.append(row)
                initial, latest = case["messages"]
                ledger = ClaimLedger(case["messages"])
                row["rules"] = {"context": ledger.context(latest["content"])}
                row["rules"]["passed"] = exact(case, row["rules"]["context"])
                before = ClaimLedger([initial])
                start = time.monotonic()
                try:
                    value = await propose(client, settings.model, before.facts, latest["content"])
                    projected = ClaimLedger(case["messages"], [{"source": 1, "value": value}])
                    row["model"] = {"proposal": value, "context": projected.context(latest["content"])}
                    row["model"]["passed"] = exact(case, row["model"]["context"])
                except Exception as exc:
                    row["model"] = {"error": type(exc).__name__ + ": " + str(exc), "passed": False}
                row["model"]["seconds"] = time.monotonic() - start
                save("diagnostic.json", diagnostic)
                save("diagnostic-provider.json", list(client.calls))
                print("MODEL", case["id"], row["model"]["passed"], flush=True)
        finally:
            await client.close()

    asyncio.run(model_probe())
    assert source_hashes() == freeze["source_sha256"], "Frozen sources changed"
    rows, case_ids = [], set()
    database = args.output / "pipeline.sqlite3"
    with TestClient(create_app(database)) as client:
        for scenario in cases:
            row = {"id": scenario["id"], "turns": [], "passed": False}
            rows.append(row)
            start = time.monotonic()
            case = None
            try:
                for index, message in enumerate(scenario["messages"]):
                    headers = {"X-Demo-Session": "correction-" + scenario["id"], "X-Request-ID": uuid.uuid4().hex}
                    route = "/api/cases" if index == 0 else f"/api/cases/{case['id']}/actions"
                    body = (
                        {
                            "trip_id": scenario.get("trip_id", "trip-river"),
                            "topic": scenario.get("topic", "cancellation"),
                            "description": message["content"],
                        }
                        if index == 0
                        else {"action": "message", "text": message["content"]}
                    )
                    started = time.monotonic()
                    result = client.post(route, headers=headers, json=body)
                    result.raise_for_status()
                    case = result.json()
                    if index == 0:
                        assert case["id"] not in case_ids, "Cases are not isolated"
                        case_ids.add(case["id"])
                    run = case["engine_runs"][-1]
                    trip = client.app.state.service.catalog.trip(case["trip_id"])
                    grounded = audit_reply(run, trip, client.app.state.service.catalog.policy(trip))
                    row["turns"].append(
                        {"case": case, "seconds": time.monotonic() - started, "reply_grounding_passed": grounded}
                    )
                    save("pipeline.json", rows)
                    print("TURN", scenario["id"], index, run["status"], flush=True)
                claims = run.get("memory", {}).get("claims", {})
                statuses = [t["case"]["engine_runs"][-1]["status"] for t in row["turns"]]
                row["passed"] = (
                    exact(scenario, claims)
                    and "failed" not in statuses
                    and all(t["reply_grounding_passed"] for t in row["turns"])
                    and all(t["case"]["engine_runs"][-1]["citations"] for t in row["turns"])
                    and all(case["adjustment"] is None for case in [t["case"] for t in row["turns"]])
                )
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)
            row["seconds"] = time.monotonic() - start
            save("pipeline.json", rows)
            save("pipeline-provider.json", list(client.app.state.service.engine.client.calls))
        save("health.json", client.get("/health").json())
    with TestClient(create_app(database)) as client:
        for row in rows:
            if not row["turns"]:
                continue
            previous = row["turns"][-1]["case"]
            current = client.get(
                f"/api/cases/{previous['id']}", headers={"X-Demo-Session": "correction-" + row["id"]}
            ).json()
            row["restart_retained"] = current.get("engine_runs") == previous["engine_runs"]
            # Read using the actor already stored on the case; no cross-owner access is introduced.
            stored = client.app.state.store.get(previous["id"], previous["owner"])
            proposals = stored.get("memory_snapshot", {}).get("model_proposals", [])
            restored = ClaimLedger(stored["messages"], proposals).context("current rider account")
            expected = next(c for c in cases if c["id"] == row["id"])
            row["restart_claims_match"] = exact(expected, restored)
    assert source_hashes() == freeze["source_sha256"], "Frozen sources changed"
    save("pipeline.json", rows)
    verify_model()
    save(
        "summary.json",
        {
            "cases": len(cases),
            "rules_passed": sum(r["rules"]["passed"] for r in diagnostic),
            "model_passed": sum(r["model"]["passed"] for r in diagnostic),
            "pipeline_passed": sum(r["passed"] for r in rows),
            "reply_grounding_passed": sum(t["reply_grounding_passed"] for r in rows for t in r["turns"]),
            "distinct_case_ids": len(case_ids),
            "source_hashes_match": True,
            "restart_retained": sum(r.get("restart_retained", False) for r in rows),
        },
    )


if __name__ == "__main__":
    main()
