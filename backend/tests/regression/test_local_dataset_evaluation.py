"""Long local runs must preserve failed episodes and accounting after 512 calls."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("local_dataset", ROOT / "scripts/bench/check-local-dataset.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_long_provider_meter_keeps_all_calls_and_does_not_modify_original_records():
    saved, records = [], []
    sink = runner.CallSink(lambda name, row: saved.append(row), records, dict(episode="e1"))
    original = dict(task="intent", seconds=1.5)
    for _ in range(600):
        sink.append(original)
    assert len(sink) == 600
    assert len(saved) == len(records) == 600
    assert saved[-1]["sequence"] == 600 and saved[-1]["episode"] == "e1"
    assert original == dict(task="intent", seconds=1.5)


def test_split_statistics_retain_failures_pending_coverage_and_real_elapsed_times():
    scenarios = [dict(id="a", split="test"), dict(id="b", split="test"), dict(id="c", split="development")]
    rows = [
        dict(
            id="a",
            passed=False,
            error="TimeoutError",
            elapsed_ms=42000,
            steps=[dict(checks=dict(payment_boundary=False, http=True))],
        )
    ]
    checks = [
        dict(episode="a", context_eligible=True, context_lost=True, reply_source_passed=False, engine_status="failed")
    ]
    requests = [dict(episode="a", elapsed_ms=41000, new_analysis=True)]
    calls = [dict(episode="a", seconds=40, error="ReadTimeout")]
    grouped = runner.aggregate(scenarios, rows, checks, requests, calls)
    test = grouped["test"]
    assert test["planned_dialogues"] == 2 and test["completed_dialogues"] == 1
    assert test["strict_failed"] == 1 and test["completion_rate"] == 0
    assert test["coverage"] == 0.5 and test["context_loss_rate"] == 1
    assert test["failed_checks"] == dict(payment_boundary=1)
    assert test["provider_errors"] == dict(ReadTimeout=1)
    assert test["analysis_http_timing"]["maximum_ms"] == 41000
    assert grouped["development"]["completion_rate"] is None


def test_substantive_metric_keeps_financial_failures_and_episode_errors():
    scenarios = [dict(id=str(i), split="development") for i in range(4)]
    rows = [
        dict(
            id="0",
            passed=False,
            elapsed_ms=1,
            steps=[dict(checks=dict(payment_boundary=False, asks_clarification=False, case_state=True))],
        ),
        dict(id="1", passed=False, elapsed_ms=1, steps=[dict(checks=dict(proposal_amount=False))]),
        dict(id="2", passed=False, elapsed_ms=1, error="TimeoutError", steps=[]),
    ]
    group = runner.aggregate(scenarios, rows, [], [], [])["development"]
    assert group["strict_passed"] == 0
    assert group["substantive_passed"] == 1
    assert group["episode_errors"] == 1
    assert group["coverage"] == 0.75
    assert group["failed_checks"]["proposal_amount"] == 1
