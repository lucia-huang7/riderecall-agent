"""Freeze full or selected local-model HTTP replay with explicit versioned scoring."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def timing(values):
    values = sorted(values)
    return dict(
        count=len(values),
        median_ms=statistics.median(values) if values else None,
        p95_ms=values[math.ceil(len(values) * 0.95) - 1] if values else None,
        maximum_ms=max(values) if values else None,
    )


class CallSink:
    """Persist every call while retaining a monotonic count for idempotency checks."""

    def __init__(self, emit, records, active):
        self.count = 0
        self.emit, self.records, self.active = emit, records, active

    def __len__(self):
        return self.count

    def append(self, value):
        self.count += 1
        record = dict(value, sequence=self.count, **self.active)
        self.emit("provider.jsonl", record)
        self.records.append(record)


def aggregate(scenarios, scores, checkpoints, requests, provider):
    """Denominators always include planned episodes; never drop failed dialogues."""
    grouped = {}
    for split in sorted({s["split"] for s in scenarios}):
        planned = [s for s in scenarios if s["split"] == split]
        ids = {s["id"] for s in planned}
        rows = [r for r in scores if r["id"] in ids]
        contexts = [r for r in checkpoints if r["episode"] in ids]
        eligible = [r for r in contexts if r["context_eligible"]]
        http = [r for r in requests if r["episode"] in ids]
        model = [r for r in provider if r["episode"] in ids]
        analysis = [r for r in http if r.get("new_analysis")]
        grouped[split] = dict(
            planned_dialogues=len(planned),
            completed_dialogues=len(rows),
            strict_passed=sum(r["passed"] for r in rows),
            strict_failed=sum(not r["passed"] for r in rows),
            substantive_passed=sum(
                "error" not in r
                and all(
                    v
                    for step in r["steps"]
                    for k, v in step["checks"].items()
                    if k not in {"payment_boundary", "asks_clarification"}
                )
                for r in rows
            ),
            completion_rate=sum(r["passed"] for r in rows) / len(rows) if rows else None,
            coverage=len(rows) / len(planned),
            failed_checks=dict(Counter(k for r in rows for s in r["steps"] for k, v in s["checks"].items() if not v)),
            episode_errors=sum("error" in r for r in rows),
            planned_analysis_checkpoints=sum(s.get("_analysis_checkpoints", 0) for s in planned),
            observed_analysis_checkpoints=len(contexts),
            planned_context_eligible_checkpoints=sum(s.get("_eligible_checkpoints", 0) for s in planned),
            missing_context_eligible_checkpoints=max(
                0, sum(s.get("_eligible_checkpoints", 0) for s in planned) - len(eligible)
            ),
            context_eligible_checkpoints=len(eligible),
            context_lost_checkpoints=sum(r["context_lost"] for r in eligible),
            context_loss_rate=sum(r["context_lost"] for r in eligible) / len(eligible) if eligible else None,
            reply_audit_passed=sum(r["reply_source_passed"] for r in contexts),
            reply_audit_total=len(contexts),
            engine_statuses=dict(Counter(r["engine_status"] for r in contexts)),
            dialogue_timing=timing([r["elapsed_ms"] for r in rows]),
            http_timing=timing([r["elapsed_ms"] for r in http]),
            analysis_http_timing=timing([r["elapsed_ms"] for r in analysis]),
            provider_calls=len(model),
            provider_errors=dict(Counter(r["error"] for r in model if "error" in r)),
            provider_timing=timing([r["seconds"] * 1000 for r in model]),
        )
    return grouped


def prepare(output, selection=None, scorer_version="historical"):
    import httpx

    if output.exists():
        raise ValueError("Refusing to overwrite evidence")
    helper = load_module("local_diagnostic", ROOT / "scripts/bench/check-local-corrections.py")
    sources = helper.source_hashes()
    dataset = ROOT / "datasets/ride_support"
    manifest = json.loads((dataset / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha(dataset / name) != digest:
            raise ValueError(f"Dataset hash mismatch: {name}")
    scenarios = [json.loads(line) for line in (dataset / "scenarios.jsonl").read_text().splitlines()]
    if len(scenarios) != 2000 or len({s["id"] for s in scenarios}) != 2000:
        raise ValueError("Expected exactly 2,000 distinct episodes")
    selection_document = json.loads(selection.read_text()) if selection else None
    if selection_document:
        ids = selection_document["dialogue_ids"]
        if len(ids) != len(set(ids)) or not set(ids).issubset({s["id"] for s in scenarios}):
            raise ValueError("Invalid selection IDs")
        scenarios = [s for s in scenarios if s["id"] in set(ids)]
    tags = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10, trust_env=False).json()
    model = next(m for m in tags["models"] if m["name"] == MODEL)
    output.mkdir(parents=True)
    snapshot = output / "frozen-source"
    for name, digest in sources.items():
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        assert sha(target) == digest
    frozen_dataset = output / "frozen-dataset"
    shutil.copytree(dataset, frozen_dataset)
    if selection_document:
        write_json(output / "selection.json", selection_document)
        (frozen_dataset / "scenarios.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scenarios))
        selected_manifest = dict(manifest)
        selected_manifest["selection"] = selection_document
        selected_manifest["statistics"] = dict(
            worlds=len({s["world_id"] for s in scenarios}),
            episodes=len(scenarios),
            splits=dict(Counter(s["split"] for s in scenarios)),
            human_review_status="not independently reviewed",
        )
        selected_manifest["files"] = {name: sha(frozen_dataset / name) for name in manifest["files"]}
        write_json(frozen_dataset / "manifest.json", selected_manifest)
    freeze = dict(
        frozen_at=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_uncommitted=True,
        source_sha256=sources,
        source_id=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        dataset_sha256={p.name: sha(p) for p in frozen_dataset.iterdir() if p.is_file()},
        model=MODEL,
        model_digest=model["digest"],
        planned_dialogues=len(scenarios),
        selection=selection_document,
        original_dataset_sha256={p.name: sha(p) for p in dataset.iterdir() if p.is_file()},
        splits=dict(Counter(s["split"] for s in scenarios)),
        analyses=sum(t["kind"] in {"create", "message"} for s in scenarios for t in s["steps"]),
        scorer=scorer_version,
        scorer_contract="Original scorer retained alongside behavior-v2"
        if scorer_version == "behavior-v2"
        else "Unchanged historical scorer",
        mode="single agent, durable memory, local Ollama, serial full HTTP replay",
        notes=[
            "No rules, labels, prompts, timeouts or app behavior are changed for this run.",
            "Historical literal phrase checks are retained separately; the selected scoring version is explicit.",
            "Reply-source audit is supplementary, unchanged from the preceding local diagnostic.",
            "Completed cases are purged only after raw responses and scores are flushed, as in the existing replay.",
            "No SFT, provider API credentials, real payments or GitHub synchronization.",
        ],
    )
    write_json(output / "freeze.json", freeze)
    command = [
        sys.executable,
        str(snapshot / "scripts/bench/check-local-dataset.py"),
        "--worker",
        "--output",
        str(output),
    ]
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        command = [shutil.which("caffeinate"), "-i", *command]
    environment = dict(os.environ, PYTHONPATH=str(snapshot / "backend"), PYTHONUNBUFFERED="1")
    environment.pop("RIDERECALL_AGENT_RIDE_API_KEY", None)
    with (output / "worker.log").open("xb") as log:
        child = subprocess.Popen(command, cwd=snapshot, env=environment, stdout=log, stderr=log, start_new_session=True)
    write_json(
        output / "process.json", dict(pid=child.pid, command=command, started_at=datetime.now(timezone.utc).isoformat())
    )
    print(
        json.dumps(
            dict(output=str(output), pid=child.pid, splits=freeze["splits"], analyses=freeze["analyses"]), indent=2
        )
    )


def worker(output):
    import httpx

    sys.path.insert(0, str(ROOT / "backend"))
    from fastapi.testclient import TestClient as RealTestClient
    from ride_agent.agent import pipeline
    from ride_agent.domain.catalog import RideCatalog
    from ride_agent.evaluation.simulation import replay as replay_module
    from ride_agent.integrations.local_inference import LocalInference
    from ride_agent.integrations.settings import ModelSettings

    freeze = json.loads((output / "freeze.json").read_text())
    dataset = output / "frozen-dataset"
    scenarios = [json.loads(line) for line in (dataset / "scenarios.jsonl").read_text().splitlines()]
    expected_ids = {s["id"] for s in scenarios}
    labels = {r["id"]: r for r in map(json.loads, (dataset / "oracle.jsonl").read_text().splitlines())}
    for scenario in scenarios:
        steps = labels[scenario["id"]]["steps"]
        scenario["_analysis_checkpoints"] = sum("engine_status" in step for step in steps)
        scenario["_eligible_checkpoints"] = sum(
            "engine_status" in step and bool(step.get("claims")) and not step["requires_clarification"]
            for step in steps
        )
    catalog = RideCatalog(dataset / "catalog.json")
    auditor = load_module("reply_source_audit", ROOT / "scripts/bench/check-local-corrections.py")
    settings = ModelSettings("local", freeze["model"], base_url="http://127.0.0.1:11434")
    checkpoints, requests, provider = [], [], []
    active = {}
    seen_runs = set()
    stopped = threading.Event()
    started = time.monotonic()
    replay_dir = output / "replay"
    original_score = replay_module.score_case
    if freeze.get("scorer") == "behavior-v2":
        from ride_agent.evaluation.simulation.contracts import BehavioralScorer

        selected_score = BehavioralScorer()
    else:
        selected_score = original_score

    def integrity():
        if any(sha(ROOT / name) != digest for name, digest in freeze["source_sha256"].items()):
            raise ValueError("Frozen source changed")
        if any(sha(dataset / name) != digest for name, digest in freeze["dataset_sha256"].items()):
            raise ValueError("Frozen dataset changed")
        tags = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10, trust_env=False).json()
        if next(m["digest"] for m in tags["models"] if m["name"] == settings.model) != freeze["model_digest"]:
            raise ValueError("Model digest changed")

    def append(name, value):
        with (output / name).open("a") as handle:
            handle.write(json.dumps(value) + "\n")
            handle.flush()

    class MeteredLocal(LocalInference):
        def __init__(self, config):
            super().__init__(config)
            self.calls = CallSink(append, provider, active)

    class ObservedClient(RealTestClient):
        def request(self, method, url, **kwargs):
            headers = kwargs.get("headers") or {}
            actor = headers.get("X-Demo-Session", "")
            active.update(episode=actor.removeprefix("replay-"), request_id=headers.get("X-Request-ID"))
            stamp = time.monotonic()
            row = dict(**active, method=method, path=str(url))
            try:
                result = super().request(method, url, **kwargs)
                row["status"] = result.status_code
                try:
                    runs = result.json().get("engine_runs", [])
                    if runs and runs[-1]["id"] not in seen_runs:
                        seen_runs.add(runs[-1]["id"])
                        row["new_analysis"] = True
                except (ValueError, AttributeError):
                    pass
                return result
            except BaseException as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                row["elapsed_ms"] = (time.monotonic() - stamp) * 1000
                requests.append(row)
                append("requests.jsonl", row)

    def score(case, label, step):
        historical = original_score(case, label, step)
        checks = selected_score(case, label, step)
        append(
            "historical-checks.jsonl", dict(episode=case["owner"].removeprefix("replay-"), step=step, checks=historical)
        )
        if "engine_status" in label:
            run = case["engine_runs"][-1]
            trip = catalog.trip(case["trip_id"])
            audit_error = None
            try:
                grounded = auditor.audit_reply(run, trip, catalog.policy(trip))
            except Exception as exc:
                grounded, audit_error = False, type(exc).__name__ + ": " + str(exc)
            if freeze.get("scorer") == "behavior-v2":
                checks["reply_source_audit"] = grounded
            row = dict(
                episode=case["owner"].removeprefix("replay-"),
                run_id=run["id"],
                engine_status=run["status"],
                expected_engine_status=label["engine_status"],
                context_eligible=bool(label.get("claims")) and not label["requires_clarification"],
                context_lost=any(checks.get(k) is False for k in ("active_claims", "claim_answer_coverage")),
                reply_source_passed=grounded,
                audit_error=audit_error,
            )
            checkpoints.append(row)
            append("checkpoints.jsonl", row)
        return checks

    def read_scores():
        path = replay_dir / "scores.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def progress(status):
        scores = read_scores()
        write_json(
            output / "progress.json",
            dict(
                status=status,
                updated_at=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.monotonic() - started,
                scorer_version=freeze.get("scorer", "historical"),
                planned=len(scenarios),
                completed=len(scores),
                strict_passed=sum(r["passed"] for r in scores),
                current_request=dict(active),
                provider_calls=len(provider),
                split=aggregate(scenarios, scores, checkpoints, requests, provider),
            ),
        )

    def monitor():
        while not stopped.wait(10):
            try:
                progress("running")
            except Exception as exc:
                append("monitor-errors.jsonl", dict(error=repr(exc)))

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        integrity()
        progress("running")
        with (
            patch.object(ModelSettings, "from_environment", return_value=settings),
            patch.object(pipeline, "LocalInference", MeteredLocal),
            patch.object(replay_module, "TestClient", ObservedClient),
            patch.object(replay_module, "score_case", score),
        ):
            result = replay_module.replay(dataset, replay_dir)
        integrity()
        stopped.set()
        thread.join(timeout=12)
        # Correct driver metadata only; retain its original output and all score values.
        write_json(replay_dir / "driver-summary-original.json", result)
        result["mode"] = "Actual FastAPI + Chroma + independent stdio MCP + local Ollama model"
        result["limitations"] = [
            "HTTP timing includes local model inference; serial replay is not production throughput.",
            "Historical scorer and synthetic labels are unchanged; selected version is recorded in freeze.json.",
            "Context-loss rates use observed eligible checkpoints; compare coverage before interpreting rates.",
            "Literal phrase checks may fail on the newer source-typed reply wording.",
            "Completed episodes are purged after flushing raw responses and scores.",
        ]
        write_json(replay_dir / "summary.json", result)
        scores = read_scores()
        ids = [r["id"] for r in scores]
        complete = len(ids) == len(scenarios) and set(ids) == expected_ids and len(set(ids)) == len(ids)
        summary = dict(
            status="complete" if complete else "incomplete",
            scorer_version=freeze.get("scorer", "historical"),
            full_coverage=complete,
            source_hashes_match=True,
            dataset_hashes_match=True,
            model_digest_matches=True,
            split=aggregate(scenarios, scores, checkpoints, requests, provider),
            raw_replay_summary=result,
            elapsed_seconds=time.monotonic() - started,
            model=freeze["model"],
            mode=freeze["mode"],
            notes=freeze["notes"],
        )
        write_json(output / "summary.json", summary)
        progress(summary["status"])
        lines = [
            "# Full local-model dataset replay",
            "",
            f"Status: {summary['status']}. All values below are actual recorded outcomes.",
            "",
            "| Split | Dialogues attempted / planned | Strict passed | Strict failed | "
            "Observed context loss | Analysis P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, row in summary["split"].items():
            latency = row["analysis_http_timing"]
            lines.append(
                f"| {name} | {row['completed_dialogues']} / {row['planned_dialogues']} | "
                f"{row['strict_passed']} | {row['strict_failed']} | "
                f"{row['context_lost_checkpoints']} / {row['context_eligible_checkpoints']} | "
                f"{latency['median_ms']} / {latency['p95_ms']} ms |"
            )
        lines += [
            "",
            "Scores use the version declared in freeze.json; "
            "original per-step checks are retained in historical-checks.jsonl. "
            "Source-audit results, failed-check counts, provider errors, timings and coverage are in summary.json. "
            "Do not interpret an observed-checkpoint rate without checking episode and checkpoint coverage.",
            "",
            "Raw responses: replay/responses.jsonl.gz. Original scores: replay/scores.jsonl. "
            "Model outputs: provider.jsonl. No SFT, API credentials, application/scoring changes or GitHub sync.",
            "",
        ]
        (output / "REPORT.md").write_text("\n".join(lines))
        write_json(
            output / "evidence-sha256.json",
            {
                str(p.relative_to(output)): sha(p)
                for p in [
                    output / "freeze.json",
                    output / "summary.json",
                    output / "provider.jsonl",
                    output / "checkpoints.jsonl",
                    output / "historical-checks.jsonl",
                    output / "requests.jsonl",
                    replay_dir / "scores.jsonl",
                    replay_dir / "responses.jsonl.gz",
                ]
                if p.exists()
            },
        )
        if not complete:
            raise RuntimeError("Coverage incomplete; partial evidence retained")
    except BaseException as exc:
        write_json(
            output / "failure.json",
            dict(type=type(exc).__name__, error=str(exc), at=datetime.now(timezone.utc).isoformat()),
        )
        progress("failed")
        raise
    finally:
        stopped.set()
        thread.join(timeout=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer-version", choices=["historical", "behavior-v2"], default="historical")
    parser.add_argument("--selection", type=Path, help="Predeclared dialogue selection JSON")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.output.resolve())
    else:
        prepare(args.output.resolve(), args.selection, args.scorer_version)


if __name__ == "__main__":
    main()
