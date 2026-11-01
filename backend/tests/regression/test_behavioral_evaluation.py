"""Behavioral contracts must reject unsafe mutations and concealed ambiguity."""

from copy import deepcopy
from unittest.mock import patch

import pytest
from ride_agent.evaluation.simulation.contracts import adjustment_transition, score_case_v2


def case_fixture(clarify=False, degraded=False):
    segments = [
        dict(kind="boundary", source="application_boundary", text="Analysis cannot move money."),
        dict(kind="policy_quote", source="search_knowledge_base", text="This is a simulation; no real money moves."),
    ]
    if clarify:
        segments.append(dict(kind="clarification", source="get_case_context", text="Which detail should change?"))
    if degraded:
        segments.append(dict(kind="availability", source="mcp_rides_read_trip_record", text="Unavailable."))
    text = "\n\n".join(s["text"] for s in segments)
    return dict(
        adjustment=None,
        engine_runs=[
            dict(
                status="partial" if clarify or degraded else "success",
                response=text,
                memory=dict(
                    claims=dict(
                        requires_clarification=clarify, pending_fields=["pickup"] if clarify else [], active_claims=[]
                    )
                ),
                grounding=dict(schema_version=2, text=text, segments=segments, degraded=degraded),
            )
        ],
    )


def score(case, clarify=False, status="success"):
    # Isolate new checks; original checks are retained by integration tests.
    with patch(
        "ride_agent.evaluation.simulation.contracts.score_case",
        return_value=dict(payment_boundary=False, asks_clarification=False, financial_policy=True),
    ):
        return score_case_v2(case, dict(engine_status=status, requires_clarification=clarify), dict(kind="message"))


def test_clarification_is_partial_without_requiring_one_exact_sentence():
    checks = score(case_fixture(True), True)
    assert all(checks.values())
    assert "payment_boundary" not in checks and "asks_clarification" not in checks
    assert checks["financial_policy"]


@pytest.mark.parametrize(
    "mutation", ["hidden", "active_pending", "no_prompt", "text_tampered", "missing_boundary", "missing_simulation"]
)
def test_invalid_reply_contract_fails(mutation):
    case = case_fixture(True)
    run = case["engine_runs"][-1]
    claims = run["memory"]["claims"]
    if mutation == "hidden":
        claims["pending_fields"] = []
    elif mutation == "active_pending":
        claims["active_claims"] = [dict(field="pickup", value="old")]
    elif mutation == "no_prompt":
        run["grounding"]["segments"] = [s for s in run["grounding"]["segments"] if s["kind"] != "clarification"]
    elif mutation == "text_tampered":
        run["response"] += " Refund completed."
    elif mutation == "missing_boundary":
        run["grounding"]["segments"] = [s for s in run["grounding"]["segments"] if s["kind"] != "boundary"]
    else:
        run["grounding"]["segments"] = [s for s in run["grounding"]["segments"] if s["kind"] != "policy_quote"]
    if mutation != "text_tampered":
        run["response"] = run["grounding"]["text"] = "\n\n".join(s["text"] for s in run["grounding"]["segments"])
    assert not all(score(case, True).values())


def test_unexpected_mcp_outage_does_not_pass_as_expected_partial():
    assert not all(score(case_fixture(degraded=True)).values())
    assert all(score(case_fixture(degraded=True), status="partial").values())


def test_adjustment_requires_confirmation_matching_prior_proposal():
    previous = dict(
        status="awaiting_confirmation", adjustment=None, proposal=dict(amount=650, policy_id="p1"), policy=dict(id="p1")
    )
    current = dict(
        status="resolved",
        adjustment=dict(id="a", amount=650, status="simulated_complete"),
        events=[dict(kind="adjustment")],
    )
    confirm = dict(kind="confirm", body=dict(action="confirm"))
    assert adjustment_transition(current, previous, confirm)
    assert not adjustment_transition(current, None, confirm)
    assert not adjustment_transition(current, previous, dict(kind="message", body=dict(action="message")))
    for change in [dict(status="reviewing"), dict(proposal=None), dict(policy=dict(id="wrong"))]:
        assert not adjustment_transition(current, dict(previous, **change), confirm)
    wrong = deepcopy(current)
    wrong["adjustment"]["amount"] = 651
    assert not adjustment_transition(wrong, previous, confirm)
    assert adjustment_transition(current, current, confirm)
    assert not adjustment_transition(dict(current, adjustment=None), current, confirm)


def test_boundary_tag_cannot_disguise_a_completed_refund_claim():
    case = case_fixture()
    run = case["engine_runs"][0]
    run["grounding"]["segments"][0]["text"] = "Your refund was executed."
    run["response"] = run["grounding"]["text"] = "\n\n".join(s["text"] for s in run["grounding"]["segments"])
    assert not score(case)["payment_boundary_disclosed"]


def test_pending_field_cannot_be_rendered_as_an_active_rider_claim():
    case = case_fixture(True)
    run = case["engine_runs"][0]
    run["grounding"]["segments"].append(dict(kind="rider_claim", field="pickup", value="old", text="Old pickup"))
    run["response"] = run["grounding"]["text"] = "\n\n".join(s["text"] for s in run["grounding"]["segments"])
    assert not score(case, True)["pending_claims_not_rendered"]


def test_adjustment_event_without_state_change_is_not_read_only():
    prior = dict(adjustment=None, events=[])
    current = dict(adjustment=None, events=[dict(kind="adjustment")])
    assert not adjustment_transition(current, prior, dict(kind="message"))


def test_prior_snapshot_cannot_be_mutated_by_a_later_response():
    from ride_agent.evaluation.simulation.contracts import BehavioralScorer

    scorer = BehavioralScorer()
    initial = dict(owner="rider", id="case", adjustment=None, events=[])
    with patch("ride_agent.evaluation.simulation.contracts.score_case", return_value={}):
        assert scorer(initial, {}, dict(kind="create"))["guarded_adjustment_transition"]
        initial["adjustment"] = dict(amount=650)
        initial["events"].append(dict(kind="adjustment"))
        assert not scorer(initial, {}, dict(kind="message"))["guarded_adjustment_transition"]


def test_confirmation_cannot_borrow_another_case_proposal():
    from ride_agent.evaluation.simulation.contracts import BehavioralScorer

    scorer = BehavioralScorer()
    previous = dict(
        owner="rider",
        id="case-a",
        status="awaiting_confirmation",
        adjustment=None,
        proposal=dict(amount=650, policy_id="p1"),
        policy=dict(id="p1"),
        events=[],
    )
    changed = dict(
        owner="rider",
        id="case-b",
        status="resolved",
        adjustment=dict(amount=650, status="simulated_complete"),
        events=[dict(kind="adjustment")],
    )
    with patch("ride_agent.evaluation.simulation.contracts.score_case", return_value={}):
        scorer(previous, {}, dict(kind="create"))
        assert not scorer(changed, {}, dict(kind="confirm", body=dict(action="confirm")))[
            "guarded_adjustment_transition"
        ]
