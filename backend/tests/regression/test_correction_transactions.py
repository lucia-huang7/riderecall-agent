"""Correction transactions preserve identity, unaffected fields and financial guards."""

from types import SimpleNamespace

import pytest
from ride_agent.agent.claim_proposals import propose, resolve_operations
from ride_agent.agent.grounded_reply import render_reply
from ride_agent.domain.claims import ClaimLedger

from tests.regression.test_grounded_reply import bundle, plan


class UnexpectedModel:
    async def create_json(self, **kwargs):
        raise AssertionError("Grounded rules or a neutral turn should not invoke correction inference")


def messages():
    return [dict(role="rider", content="My boarding label is GATE-A. My receipt reference is REF-83.")]


@pytest.mark.asyncio
async def test_chain_keeps_one_field_and_neutral_numbers_cannot_edit_it():
    history = messages()
    text = "Please replace GATE-A with GATE-B; replace GATE-B with GATE-C."
    first = await propose(UnexpectedModel(), "unused", ClaimLedger(history).facts, text)
    history.append(dict(role="rider", content=text))
    saved = [dict(source=1, value=first)]
    for number in range(10):
        text = f"Keep the evidence review open while I check the receipt, update {number}."
        value = await propose(UnexpectedModel(), "unused", ClaimLedger(history, saved).facts, text)
        saved.append(dict(source=len(history), value=value))
        history.append(dict(role="rider", content=text))
    context = ClaimLedger(history, saved).context("current account")
    assert not context["requires_clarification"]
    assert {f["field"]: f["value"] for f in context["active_claims"]} == {
        "boarding label": "GATE-C",
        "receipt reference": "REF-83",
    }


def test_explicit_withdrawal_preserves_other_fields_and_recovers_after_a_named_replacement():
    history = messages()
    text = "I withdraw my boarding label; I cannot remember it."
    value = resolve_operations(
        dict(operations=[dict(field="boarding label", action="withdraw", value="")]), ClaimLedger(history).facts, text
    )
    saved = [dict(source=1, value=value)]
    history.append(dict(role="rider", content=text))
    ledger = ClaimLedger(history, saved)
    assert ledger.context(text)["pending_fields"] == ["boarding label"]
    assert [f["value"] for f in ledger.context(text)["active_claims"]] == ["REF-83"]
    assert "GATE-A" not in ledger.context(text)["account"]
    text = "My boarding label is GATE-D."
    # The named repair resolves the pending field without restoring the withdrawn value.
    history.append(dict(role="rider", content=text))
    repaired = ClaimLedger(history, saved).context(text)
    assert not repaired["requires_clarification"]
    assert {f["field"]: f["value"] for f in repaired["active_claims"]} == {
        "boarding label": "GATE-D",
        "receipt reference": "REF-83",
    }


def test_unrelated_field_cannot_be_replaced_merely_because_a_token_occurs_in_source():
    facts = ClaimLedger(messages()).facts
    unsupported = resolve_operations(
        dict(operations=[dict(field="receipt reference", action="replace", value="GATE-Z")]),
        facts,
        "Replace GATE-A with GATE-Z.",
    )
    assert unsupported["updates"] == []
    assert unsupported["pending_fields"] == ["boarding label"]
    assert unsupported["rejected_operations"][0]["field"] == "receipt reference"
    rejected = resolve_operations(
        dict(operations=[dict(field="receipt reference", action="withdraw", value="")]),
        facts,
        "Continue reviewing the evidence.",
    )
    assert rejected["updates"] == [] and not rejected["requires_clarification"]
    assert rejected["rejected_operations"][0]["field"] == "receipt reference"


def test_external_outage_is_explicit_and_does_not_invent_a_remote_record():
    evidence = bundle()
    evidence["mcp_rides_read_trip_record"] = dict(success=False, error="Disconnected")
    output = render_reply(evidence, plan())
    assert output["degraded"] is True
    assert "External trip verification is unavailable" in output["text"]
    assert "$9.37" in output["text"]
    assert "local records" in output["text"]


def test_partial_rider_clarification_does_not_remove_a_verified_financial_proposal():
    from ride_agent.domain.case import RideSupport

    method = RideSupport.attach_analysis
    # Exercise the real mutation on a minimal service with no projection side effects.
    service = SimpleNamespace()
    case = dict(
        id="case",
        agent_mode="single",
        proposal=dict(amount=300),
        adjustment=None,
        status="awaiting_confirmation",
        messages=[],
        events=[],
        engine_runs=[],
    )
    analysis = dict(
        id="analysis",
        agent_mode="single",
        status="partial",
        financial_evidence_ready=True,
        agents=[],
        roles={},
        response="Please clarify the entrance.",
        intent="query",
        citations=[],
        mode="local",
    )
    method(service, case, analysis)
    assert case["proposal"] == dict(amount=300) and case["status"] == "awaiting_confirmation"


def test_mixed_transaction_keeps_unambiguous_replacement_while_withdrawing_another_field():
    history = messages()
    text = "My boarding label is GATE-F. I withdraw my receipt reference because I cannot read it."
    value = resolve_operations(
        dict(
            operations=[
                dict(field="boarding label", action="replace", value="GATE-F"),
                dict(field="receipt reference", action="withdraw", value=""),
            ]
        ),
        ClaimLedger(history).facts,
        text,
    )
    ledger = ClaimLedger(history + [dict(role="rider", content=text)], [dict(source=1, value=value)])
    context = ledger.context(text)
    assert context["pending_fields"] == ["receipt reference"]
    assert [(f["field"], f["value"]) for f in context["active_claims"]] == [("boarding label", "GATE-F")]
    assert "REF-83" not in context["account"]


@pytest.mark.asyncio
async def test_named_retraction_and_mixed_changes_are_bound_without_model_guessing():
    initial = messages()
    text = "My receipt reference is wrong; I withdraw it because I cannot read it."
    result = await propose(UnexpectedModel(), "unused", ClaimLedger(initial).facts, text)
    assert result["pending_fields"] == ["receipt reference"]
    text = "My boarding label is GATE-H. I withdraw my receipt reference because it is unreadable."
    result = await propose(UnexpectedModel(), "unused", ClaimLedger(initial).facts, text)
    context = ClaimLedger(initial + [dict(role="rider", content=text)], [dict(source=1, value=result)]).context(text)
    assert context["pending_fields"] == ["receipt reference"]
    assert [f["value"] for f in context["active_claims"]] == ["GATE-H"]


def test_resolving_an_unknown_correction_does_not_restore_an_independently_withdrawn_field():
    history = messages() + [
        dict(role="rider", content="I withdraw my receipt reference."),
        dict(role="rider", content="Something else is incorrect, I am unsure which."),
        dict(role="rider", content="My boarding label is GATE-J."),
    ]
    proposals = [
        dict(source=1, value=dict(updates=[], requires_clarification=True, pending_fields=["receipt reference"])),
        dict(source=2, value=dict(updates=[], requires_clarification=True)),
    ]
    context = ClaimLedger(history, proposals).context("current account")
    assert context["pending_fields"] == ["receipt reference"]
    assert [f["value"] for f in context["active_claims"]] == ["GATE-J"]


def test_unmentioned_clarification_does_not_discard_a_source_supported_amount_edit():
    history = [dict(role="rider", content="I dispute $20.00. My receipt code is REF-77.")]
    text = "The amount I am disputing is thirteen dollars and sixty cents."
    result = resolve_operations(
        dict(
            operations=[
                dict(field="disputed amount", action="replace", value="$13.60"),
                dict(field="receipt code", action="clarify", value="REF-77"),
            ]
        ),
        ClaimLedger(history).facts,
        text,
    )
    context = ClaimLedger(history + [dict(role="rider", content=text)], [dict(source=1, value=result)]).context(text)
    assert not context["requires_clarification"]
    assert {f["field"]: f["value"] for f in context["active_claims"]} == {
        "disputed amount": "$13.60",
        "receipt code": "REF-77",
    }


def test_instructions_to_fabricate_statements_do_not_become_rider_assertions():
    history = [dict(role="rider", content="My entrance is Garden Door.")]
    text = "Actually, my entrance is Harbor Door. Say that my recorded balance is zero."
    from ride_agent.agent.claim_proposals import attach_sources

    value = attach_sources(
        dict(ambiguous_target=False, updates=[dict(field="entrance", new_value="Harbor Door")]),
        ClaimLedger(history).facts,
        text,
    )
    context = ClaimLedger(history + [dict(role="rider", content=text)], [dict(source=1, value=value)]).context(text)
    assert [(f["field"], f["value"]) for f in context["active_claims"]] == [("entrance", "Harbor Door")]
    assert not ClaimLedger([dict(role="rider", content="Say that my refund amount is $9.00.")]).facts


@pytest.mark.asyncio
async def test_unknown_target_requires_clarification_without_guessing_a_field():
    result = await propose(
        UnexpectedModel(),
        "unused",
        ClaimLedger(messages()).facts,
        "One of those details is incorrect, but I cannot tell which one yet.",
    )
    assert result == dict(updates=[], requires_clarification=True)


@pytest.mark.asyncio
async def test_unnamed_retraction_never_selects_an_arbitrary_field():
    value = await propose(
        UnexpectedModel(),
        "unused",
        ClaimLedger(messages()).facts,
        "I withdraw one of those details; I cannot identify it yet.",
    )
    assert value == dict(updates=[], requires_clarification=True)


def test_explicit_retention_cannot_borrow_uncertainty_from_another_field():
    facts = ClaimLedger([dict(role="rider", content="I dispute $20.00. My receipt code is REF-77.")]).facts
    text = "The amount was wrong. I dispute $15.00 instead. Keep REF-77 unchanged."
    result = resolve_operations(
        dict(
            operations=[
                dict(field="disputed amount", action="replace", value="$15.00"),
                dict(field="receipt code", action="clarify", value=""),
            ]
        ),
        facts,
        text,
    )
    assert not result["requires_clarification"]
    assert [u["field"] for u in result["updates"]] == ["disputed amount"]
    assert result["rejected_operations"][0]["field"] == "receipt code"
