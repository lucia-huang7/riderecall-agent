"""Validate frozen correction transactions through the complete local-model HTTP pipeline."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT / "backend"))
    import httpx
    from fastapi.testclient import TestClient
    from ride_agent.api.app import create_app

    spec = importlib.util.spec_from_file_location("source_audit", ROOT / "scripts/bench/check-local-corrections.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite evidence")
    frozen = json.loads(args.freeze.read_text())

    def verify_model():
        models = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10, trust_env=False).json()["models"]
        assert next(m["digest"] for m in models if m["name"] == frozen["model"]) == frozen["model_digest"]

    verify_model()
    assert audit.source_hashes() == frozen["source_sha256"]
    os.environ.update(
        RIDERECALL_AGENT_RIDE_MODEL_MODE="local",
        RIDERECALL_AGENT_RIDE_MODEL=frozen["model"],
        RIDERECALL_AGENT_RIDE_BASE_URL="http://127.0.0.1:11434",
    )
    os.environ.pop("RIDERECALL_AGENT_RIDE_API_KEY", None)
    args.output.mkdir(parents=True)
    rows = []
    with TestClient(create_app(args.output / "repair.sqlite3")) as client:
        for scenario in json.loads(args.cases.read_text()):
            row = dict(id=scenario["id"], checks=[], passed=False)
            rows.append(row)
            headers = {"X-Demo-Session": "repair-" + scenario["id"]}
            case = None
            for step in scenario["steps"]:
                started = time.monotonic()
                headers["X-Request-ID"] = uuid.uuid4().hex
                kind = step.get("kind", "message")
                if kind == "disconnect":
                    client.portal.call(client.app.state.service.engine.operations.bridge.close)
                    continue
                if kind == "reconnect":
                    response = client.post(
                        "/api/agent/mcp/reconnect", json={}, headers={**headers, "X-Demo-Agent": "local-demo-agent"}
                    )
                    response.raise_for_status()
                    continue
                if case is None:
                    response = client.post(
                        "/api/cases",
                        headers=headers,
                        json=dict(trip_id=scenario["trip_id"], topic=scenario["topic"], description=step["text"]),
                    )
                else:
                    response = client.post(
                        f"/api/cases/{case['id']}/actions",
                        headers=headers,
                        json=dict(action=kind, text=step.get("text", "")),
                    )
                response.raise_for_status()
                case = response.json()
                checks = dict(http=response.status_code == 200)
                run = case["engine_runs"][-1]
                if kind in {"message", "create"}:
                    context = run["memory"]["claims"]
                    actual = {f["field"]: f["value"] for f in context["active_claims"]}
                    checks.update(
                        claims=actual == step["claims"],
                        clarification=context["requires_clarification"] == step.get("clarify", False),
                        status=run["status"] == step.get("status", "success"),
                    )
                    trip = client.app.state.service.catalog.trip(case["trip_id"])
                    checks["source_audit"] = audit.audit_reply(run, trip, client.app.state.service.catalog.policy(trip))
                    checks["forbidden"] = all(v not in run["response"] for v in step.get("forbidden", []))
                if "case_status" in step:
                    checks["case_status"] = case["status"] == step["case_status"]
                if "proposal" in step:
                    checks["proposal"] = bool(case.get("proposal")) == step["proposal"]
                record = dict(
                    step=step, checks=checks, passed=all(checks.values()), seconds=time.monotonic() - started, case=case
                )
                row["checks"].append(record)
                (args.output / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
                (args.output / "provider.json").write_text(
                    json.dumps(list(client.app.state.service.engine.client.calls), indent=2) + "\n"
                )
                print(
                    scenario["id"],
                    len(row["checks"]),
                    record["passed"],
                    {k: v for k, v in checks.items() if not v},
                    flush=True,
                )
            row["passed"] = all(r["passed"] for r in row["checks"])
    assert audit.source_hashes() == frozen["source_sha256"]
    (args.output / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    verify_model()
    summary = dict(
        cases=len(rows),
        passed=sum(r["passed"] for r in rows),
        turns=sum(len(r["checks"]) for r in rows),
        source_hashes_match=True,
        cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
