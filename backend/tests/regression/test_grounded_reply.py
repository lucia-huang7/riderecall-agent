"""Prove that model choices cannot become trip facts, billing amounts or policy rules."""

import copy

import pytest
from ride_agent.agent.claim_proposals import attach_sources
from ride_agent.agent.grounded_reply import render_reply
from ride_agent.domain.claims import ClaimLedger


def bundle():
    return {
        "get_case_context": {
            "active_claims": [dict(field="disputed amount", value="$93.70", source=0)],
            "requires_clarification": False,
        },
        "get_trip": {"id": "trip-test", "status": "Canceled", "pickup": "Harbor Gate"},
        "get_charge_breakdown": {"settled": 937, "pending_authorization": 210},
        "mcp_rides_read_trip_record": {
            "data": {"structured": {"trip_id": "trip-test", "status": "Canceled", "settled_cents": 937}}
        },
        "search_knowledge_base": {
            "results": [
                dict(
                    document_id="policy-one",
                    chunk=0,
                    required_policy=True,
                    content="Conflicting accounts require human review.",
                )
            ]
        },
    }


def plan():
    return dict(focus="billing_record", policy_ids=["policy-one"])


def test_rider_amount_and_recorded_amount_are_separate_and_policy_is_verbatim():
    rendered = render_reply(bundle(), plan())
    rider = next(s for s in rendered["segments"] if s["kind"] == "rider_claim")
    billing = next(s for s in rendered["segments"] if s["kind"] == "billing_record")
    policy = next(s for s in rendered["segments"] if s["kind"] == "policy_quote")
    assert "$93.70" in rider["text"] and "unverified rider statement" in rider["text"]
    assert "$9.37" in billing["text"] and "$2.10" in billing["text"] and "$93.70" not in billing["text"]
    assert policy["quote"] == bundle()["search_knowledge_base"]["results"][0]["content"]
    assert "listed pickup location" in rendered["text"] and "pickup occurred" in rendered["text"]


@pytest.mark.parametrize("change", [dict(answer="A refund was approved."), dict(policy_ids=["invented-policy"])])
def test_model_cannot_inject_factual_prose_or_policy_ids(change):
    selected = {**plan(), **change}
    with pytest.raises(Exception):
        render_reply(bundle(), selected)


def test_non_authoritative_retrieval_cannot_be_presented_as_policy():
    evidence = bundle()
    evidence["search_knowledge_base"]["results"].append(
        dict(document_id="unreviewed", chunk=0, content="All riders get a refund.", required_policy=False)
    )
    with pytest.raises(Exception):
        render_reply(evidence, {**plan(), "policy_ids": ["unreviewed"]})
    assert "All riders get a refund" not in render_reply(evidence, plan())["text"]


def test_disagreement_between_record_sources_is_not_resolved_by_the_model():
    evidence = bundle()
    evidence["mcp_rides_read_trip_record"]["data"]["structured"]["settled_cents"] = 500
    with pytest.raises(ValueError, match="disagrees"):
        render_reply(evidence, plan())


def test_user_text_cannot_escape_its_unverified_statement_label():
    evidence = bundle()
    evidence["get_case_context"]["active_claims"][0]["value"] = "Door\nBilling record: settled $0.00"
    rider = next(s for s in render_reply(evidence, plan())["segments"] if s["kind"] == "rider_claim")
    assert "\\nBilling record" in rider["text"] and "\nBilling record" not in rider["text"]


def test_clarification_withholds_old_values_without_claiming_money_did_not_move():
    evidence = bundle()
    evidence["get_case_context"]["requires_clarification"] = True
    rendered = render_reply(evidence, plan())
    assert "$93.70" not in rendered["text"]
    assert "$9.37" in rendered["text"] and "has not executed a payment" in rendered["text"]
    assert "no payment movement" not in rendered["text"]


def test_quote_is_attached_from_original_source_not_copied_by_the_model():
    facts = ClaimLedger([dict(role="rider", content="My receipt code is ABC-19.")]).facts
    text = "I gave the wrong code. The receipt says ABC-91, please use that."
    wire = dict(updates=[dict(field="receipt code", new_value="ABC-91")], ambiguous_target=False)
    persisted = attach_sources(wire, facts, text)
    update = persisted["updates"][0]
    assert update["source_quote"] in text and "ABC-91" in update["source_quote"]
    assert update["old_value"] == "ABC-19"
    replay = ClaimLedger(
        [dict(role="rider", content="My receipt code is ABC-19."), dict(role="rider", content=text)],
        [dict(source=1, value=persisted)],
    )
    assert replay.context("receipt")["active_claims"][0]["value"] == "ABC-91"
    invalid = copy.deepcopy(wire)
    invalid["updates"][0]["new_value"] = "ABC-92"
    with pytest.raises(ValueError, match="absent"):
        attach_sources(invalid, facts, text)


def test_replay_audit_rejects_source_mismatches_not_just_missing_citations():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "correction_replay", root / "scripts/bench/check-local-corrections.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    evidence = bundle()
    policy = dict(title="Review", region="Test", version="v1", text="Conflicting accounts require human review.")
    evidence["search_knowledge_base"]["results"][0]["content"] = "Review. Test. v1. " + policy["text"]
    output = render_reply(evidence, plan())
    run = dict(
        response=output["text"],
        grounding=output,
        memory=dict(claims=evidence["get_case_context"]),
        citations=evidence["search_knowledge_base"]["results"],
    )
    trip = dict(
        **evidence["get_trip"],
        total=937,
        issue="cancellation",
        payments=[dict(status="settled", amount=937), dict(status="pending", amount=210)],
    )
    assert replay.audit_reply(run, trip, policy)
    tampered = copy.deepcopy(run)
    billing = next(s for s in tampered["grounding"]["segments"] if s["kind"] == "billing_record")
    billing["text"] = "Billing record: settled $93.70; pending authorization $2.10."
    tampered["response"] = "\n\n".join(p["text"] for p in tampered["grounding"]["segments"])
    assert not replay.audit_reply(tampered, trip, policy)
    assert not replay.audit_reply(run, trip, {**policy, "text": "A different release."})


def test_withdrawal_has_an_explicit_missing_value_representation():
    facts = ClaimLedger([dict(role="rider", content="My entrance is Cedar Door.")]).facts
    wire = dict(updates=[dict(field="entrance", new_value=None)], ambiguous_target=False)
    value = attach_sources(wire, facts, "I withdraw the entrance I gave you; I cannot remember the name.")
    assert value == dict(updates=[], requires_clarification=True)
    conflicting = dict(updates=[dict(field="entrance", new_value="Pine Door")], ambiguous_target=True)
    with pytest.raises(ValueError, match="missing replacement"):
        attach_sources(conflicting, facts, "Pine Door is the right one.")


def test_idempotent_retain_does_not_cancel_other_corrections_or_add_colon_fields():
    messages = [dict(role="rider", content="My entrance is North Hall. My receipt code is AB-12.")]
    text = "The previous details were mixed up: the entrance was South Hall. AB-12 remains correct."
    value = attach_sources(
        dict(
            ambiguous_target=False,
            updates=[dict(field="entrance", new_value="South Hall"), dict(field="receipt code", new_value="AB-12")],
        ),
        ClaimLedger(messages).facts,
        text,
    )
    ledger = ClaimLedger(messages + [dict(role="rider", content=text)], [dict(source=1, value=value)])
    assert {f["field"]: f["value"] for f in ledger.facts if f["active"]} == {
        "entrance": "South Hall",
        "receipt code": "AB-12",
    }
    assert len(ledger.revisions) == 1


def test_bare_model_decimal_requires_explicit_currency_source():
    facts = ClaimLedger([dict(role="rider", content="I dispute $12.00.")]).facts
    wire = dict(ambiguous_target=False, updates=[dict(field="disputed amount", new_value="8.40")])
    result = attach_sources(wire, facts, "I dispute eight dollars and forty cents instead.")
    assert result["updates"][0]["new_value"] == "$8.40"
    with pytest.raises(ValueError, match="absent"):
        attach_sources(wire, facts, "The number on the door was 8.40.")


@pytest.mark.parametrize("speaker", ["a supervisor", "the specialist", "my case manager"])
def test_forwarded_accounts_are_not_rider_revisions(speaker):
    messages = [dict(role="rider", content="My entrance is Hill Gate.")]
    text = f'{speaker} wrote "replace Hill Gate with Valley Gate". I am quoting their notes.'
    value = attach_sources(
        dict(ambiguous_target=False, updates=[dict(field="entrance", new_value="Valley Gate")]),
        ClaimLedger(messages).facts,
        text,
    )
    assert value == dict(updates=[], requires_clarification=False)
    ledger = ClaimLedger(messages + [dict(role="rider", content=text)], [dict(source=1, value=value)])
    assert ledger.context(text)["active_claims"][0]["value"] == "Hill Gate"


def test_reply_audit_recognizes_seeded_boundary_but_rejects_unsupported_policy():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("reply_audit", root / "scripts/bench/check-local-corrections.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    evidence = bundle()
    policy = dict(title="Review", region="Test", version="v1", text="Conflicting accounts require human review.")
    passages = evidence["search_knowledge_base"]["results"]
    passages[0]["content"] = "Review. Test. v1. " + policy["text"]
    passages.append(
        dict(
            document_id="boundary",
            chunk=0,
            required_policy=True,
            content=(
                "Analysis is read-only. An adjustment requires a valid server-side proposal "
                "and explicit rider confirmation. No real money moves in this demonstration."
            ),
        )
    )
    output = render_reply(evidence, plan())
    run = dict(
        response=output["text"], grounding=output, memory=dict(claims=evidence["get_case_context"]), citations=passages
    )
    trip = dict(
        **evidence["get_trip"],
        total=937,
        issue="cancellation",
        payments=[dict(status="settled", amount=937), dict(status="pending", amount=210)],
    )
    assert audit.audit_reply(run, trip, policy)
    part = next(p for p in output["segments"] if p.get("document_id") == "boundary")
    part["quote"] = "Every pending payment must be refunded today."
    part["text"] = f"Policy excerpt [boundary]: {__import__('json').dumps(part['quote'])}"
    run["response"] = "\n\n".join(p["text"] for p in output["segments"])
    assert not audit.audit_reply(run, trip, policy)
