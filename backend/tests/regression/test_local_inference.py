"""Validate local-provider trust boundaries without model downloads or network access."""

import json

import httpx
import pytest
from ride_agent.agent.claim_proposals import propose, validate_proposal
from ride_agent.domain.claims import ClaimLedger
from ride_agent.integrations.local_inference import LocalInference
from ride_agent.integrations.settings import ModelSettings


def facts():
    return ClaimLedger([dict(role="rider", content="My entrance is Cedar Door.")]).facts


def proposal(**overrides):
    update = dict(field="entrance", old_value="Cedar Door", new_value="Pine Door", source_quote="Pine Door")
    update.update(overrides)
    return dict(updates=[update], requires_clarification=False)


def test_source_verified_versions_replay_without_replacing_trip_facts():
    messages = [
        dict(role="rider", content="My entrance is Cedar Door."),
        dict(role="rider", content="Oops. Pine Door is where I was."),
    ]
    ledger = ClaimLedger(messages, [dict(source=1, value=proposal())])
    assert ledger.context("entrance")["active_claims"][0]["value"] == "Pine Door"
    assert any(not f["active"] and f["value"] == "Cedar Door" for f in ledger.facts)
    assert ledger.revisions[0]["source"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(old_value="Unknown Door"),
        dict(new_value="Invented Door"),
        dict(field="trip_total"),
        dict(source_quote="Not in the message"),
    ],
)
def test_unverifiable_model_updates_are_rejected(changes):
    with pytest.raises(Exception):
        validate_proposal(proposal(**changes), facts(), "Oops. Pine Door is where I was.")


def test_quoted_third_party_cannot_mutate_claims():
    with pytest.raises(ValueError, match="Nonassertive"):
        validate_proposal(proposal(), facts(), "The driver said Pine Door. That is not my statement.")


def test_unavailable_or_ambiguous_projection_withholds_old_claims():
    ledger = ClaimLedger(
        [dict(role="rider", content="My entrance is Cedar Door."), dict(role="rider", content="That was wrong.")],
        [dict(source=1, value=dict(updates=[], requires_clarification=True), error="provider_timeout")],
    )
    context = ledger.context("entrance")
    assert context["requires_clarification"] and not context["active_claims"] and not context["account"]
    assert ledger.facts[0]["value"] == "Cedar Door"  # Historical evidence is retained.


def test_local_mode_has_no_api_credential(monkeypatch):
    monkeypatch.setenv("RIDERECALL_AGENT_RIDE_MODEL_MODE", "local")
    monkeypatch.setenv("RIDERECALL_AGENT_RIDE_MODEL", "test-model")
    monkeypatch.delenv("RIDERECALL_AGENT_RIDE_API_KEY", raising=False)
    monkeypatch.delenv("RIDERECALL_AGENT_RIDE_BASE_URL", raising=False)
    assert ModelSettings.from_environment().api_key == ""
    monkeypatch.setenv("RIDERECALL_AGENT_RIDE_BASE_URL", "http://example.com")
    with pytest.raises(ValueError, match="loopback"):
        ModelSettings.from_environment()


@pytest.mark.asyncio
async def test_native_schema_and_no_thinking_are_sent_and_response_is_validated():
    model = LocalInference(ModelSettings("local", "test-model", base_url="http://127.0.0.1:11434"))
    await model._http.aclose()
    calls = []

    def transport(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["think"] is False and body["format"]["additionalProperties"] is False
        return httpx.Response(
            200,
            json=dict(
                done_reason="stop",
                message=dict(
                    content=json.dumps(dict(operations=[dict(field="entrance", action="replace", value="Pine Door")]))
                ),
            ),
        )

    model._http = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(transport))
    value = await propose(model, "test-model", facts(), "Pine Door is where I was.")
    assert value["updates"][0]["new_value"] == "Pine Door" and len(calls) == 1
    await model.close()


def test_local_admission_has_one_slot_and_a_bounded_request_budget(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from ride_agent.api.app import create_app

    monkeypatch.setenv("RIDERECALL_AGENT_RIDE_MODEL_MODE", "local")
    monkeypatch.setenv("RIDERECALL_AGENT_RIDE_MODEL", "test-model")
    monkeypatch.delenv("RIDERECALL_AGENT_RIDE_BASE_URL", raising=False)
    with TestClient(create_app(tmp_path / "admission.sqlite3")) as client:
        admission = client.app.state.service.admission
        assert admission.capacity == admission.per_owner == 1
        assert admission.timeout_seconds == 120
        assert client.get("/health").json()["api_key_required"] is False


@pytest.mark.asyncio
async def test_model_transport_failure_is_not_retried_or_reported_as_success():
    model = LocalInference(ModelSettings("local", "test-model", base_url="http://127.0.0.1:11434"))
    await model._http.aclose()
    calls = []

    def transport(request):
        calls.append(request)
        raise httpx.ReadTimeout("deliberate provider timeout", request=request)

    model._http = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(transport))
    with pytest.raises(httpx.ReadTimeout):
        await propose(model, "test-model", facts(), "Pine Door is where I was.")
    assert len(calls) == 1 and model.calls[-1]["error"] == "ReadTimeout"
    await model.close()


@pytest.mark.asyncio
async def test_evidence_preflight_executes_each_required_read_once():
    from ride_agent.agent.evidence import prepare_evidence
    from ride_agent.agent.tools import AgentToolSpec
    from ride_agent.agent.types import Request

    calls = []

    async def read(req, args):
        calls.append(dict(args))
        return {"success": True}

    names = [
        "get_case_context",
        "get_trip",
        "get_charge_breakdown",
        "search_knowledge_base",
        "mcp_rides_read_trip_record",
    ]
    specs = {name: AgentToolSpec(name, "Read evidence", {}, read) for name in names}
    request = Request(message="Please review the pickup", user_id="rider", conv_id="case")
    bundle, traces = await prepare_evidence(request, specs, None)
    assert set(bundle) == set(names) and len(calls) == 5
    assert all(t["success"] for t in traces)
    del specs["mcp_rides_read_trip_record"]
    _, traces = await prepare_evidence(request, specs, None)
    assert any(not t["success"] and t["tool_name"] == "mcp_rides_read_trip_record" for t in traces)
