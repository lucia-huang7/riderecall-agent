# Operations

## Run

On macOS, double-click `scripts/macos/Start RideRecall-Agent.command`, or run:

```bash
bash scripts/dev/one-click.sh start --no-open
bash scripts/dev/one-click.sh status
bash scripts/dev/one-click.sh stop
```

Open [Trips](http://127.0.0.1:5175/#/trips), [Help](http://127.0.0.1:5175/#/help) or [Account](http://127.0.0.1:5175/#/account). First setup needs Python 3.11/3.12, Node.js compatible with Vite 7, and dependency-registry access. The background installation supervises the frontend, backend and separate stdio MCP process. The Mac must remain awake and logged in. Run Start again after source updates; saved cases are retained.

For foreground development, stop the background installation, then run `bash scripts/dev/run-rides-dev.sh`.

## Use

Select a trip, describe a dispute, add evidence, review a proposed simulated adjustment or request a specialist. A specialist can read the existing history, accept the case and record a decision.

**Support approach** on Account, new-case and conversation screens selects the next analysis. Single agent is the default; multi-agent is optional. Both keep durable context. An explicit browser preference survives reload. Case records and execution traces show the selected mode.

API clients can pass `agent_mode: "single"` or `"multi"` on case creation or a `message` action. Omitting it defaults new/older cases to single and preserves an existing explicit case choice on follow-ups. State changes use request IDs and case revisions; model text cannot execute payments.

## Develop

```bash
python -m pip install --require-hashes -r backend/requirements.txt
python -m pip install -r backend/requirements-dev.txt
(cd backend && python -m pytest tests -q -W error)
(cd frontend && npm ci && npm test && npm run lint && npm run build)
```

Replay the supplied synthetic data through the real API pipeline:

```bash
cd backend
python -m ride_agent.evaluation.simulation audit --dataset ../datasets/ride_support
python -m ride_agent.evaluation.simulation replay --dataset ../datasets/ride_support --output ../artifacts/my-replay
```

Replay refuses an existing output directory. Results, databases and credentials are ignored by Git.

## Optional authenticated and container previews

```bash
python scripts/ops/provision-auth-preview.py
bash scripts/ops/run-authenticated-demo.sh
```

Open `http://127.0.0.1:8012`. Generated fictional credentials are stored in the owner-only, ignored `.runtime/auth-preview/access-credentials.json`. They expire after 24 hours; browser sign-in holds them in memory only. For rotation, provision a new `--output` directory and pass it to the run script; existing registries are not overwritten.

With Docker Engine and Compose, `bash scripts/ops/container-demo.sh` starts a separate authenticated preview on `http://127.0.0.1:8013`. Read the required account credential locally:

```bash
docker compose --profile tools run --rm --no-deps init python -c \
  'import json; print(json.load(open("/config/profile/access-credentials.json"))["credentials"]["preview-rider"])'
```

Other preview accounts are `preview-specialist` and `preview-operator`. Keep credentials out of screenshots, URLs and source control. Container rotation requires a newly provisioned configuration directory selected through a Compose override. `docker compose stop app` preserves state; removing volumes deletes it.

## Runtime boundaries

Demo identities are role-play controls. Keep demo mode on loopback. The authenticated preview enforces ownership and staff roles, but is not managed identity or OIDC. Storage is single-node SQLite with embedded Chroma; use one worker per state namespace. Real deployments still need TLS, identity lifecycle management, upload scanning, dependency review and offsite recovery.

`/livez` checks the process; `/readyz` also checks storage, policy indexes, projections and actual MCP access. Local data lives under `.runtime/`; the persistent macOS installation uses `~/Library/Application Support/RideRecall-Agent/<instance>/`. Use `python -m ride_agent.persistence.backup --help` from `backend/` for offline backup/restore commands and stop the relevant instance before copying embedded state.

For live-model access, set `RIDERECALL_AGENT_RIDE_MODEL_MODE=live`, `RIDERECALL_AGENT_RIDE_MODEL` and `RIDERECALL_AGENT_RIDE_API_KEY` explicitly. The default is no-key `demo`.

For a local open-weight model, install Ollama, start it on loopback with cloud disabled and pull the model:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

In another terminal, using the installed backend Python environment:

```bash
RIDERECALL_AGENT_RIDE_MODEL_MODE=local \
RIDERECALL_AGENT_RIDE_MODEL=qwen3:4b-instruct-2507-q4_K_M \
RIDERECALL_AGENT_RIDE_DB="$PWD/.runtime/local-model.sqlite3" \
PYTHONPATH=backend python -m uvicorn ride_agent.api.app:app --host 127.0.0.1 --port 8012
```

Local mode uses no API key and accepts only a loopback Ollama origin. The model proposes replacements;
the server resolves their original text spans and current claim versions. Missing replacements have an
explicit null representation and require clarification. Stored proposals retain the canonical quote format. Idempotent retain selections do not create revisions;
quoted third-party proposals are not rider corrections. Validated correction updates own existing fields,
while new claims require explicit first-person declarations.
Required evidence is read before response planning and each tool outcome is retained. Replies render
unverified rider statements, canonical trip/billing fields and authoritative policy excerpts separately.
The model selects focus and policy references; it cannot supply factual prose, amounts or new rules.
Source disagreements stop rendering rather than letting the model choose which record is true. Provider errors request clarification rather than silently confirming old claims.
Intent calls have a 30-second default budget, correction proposals 40 seconds and synthesis 60 seconds;
the local HTTP client uses a 45-second request timeout. Local admission accepts one active analysis,
with a 120-second total deadline and a 125-second browser budget. Inference is serialized per application client.
Correction processing resolves source-backed discourse operations first. Neutral review turns do not
invoke correction inference. Unresolved edits use explicit keep/replace/withdraw/clarify operations;
withdrawal is never inferred from an omitted field. Validation applies per field, retains unaffected
claims, and stores rejected operations in the proposal audit trail. Named replacements resolve the
corresponding persisted clarification state. Schema compilation is cached; proposal validation is not skipped.
An external MCP outage produces a partial read-only response identifying available local records and
missing external verification. Conflicting records or missing local financial/policy sources still stop
rendering. A claim-only clarification does not remove an otherwise source-verified adjustment proposal;
financial disputes and unavailable financial evidence retain the existing review and confirmation guards.
The one-click demo remains deterministic and independent of Ollama.


## Reproduce the offline comparison

The historical comparison at the recorded frozen source commit uses 1,000 synthetic worlds and 2,000 dialogues per condition. It measures workflow completion and claim retention with the deterministic adapter. It predates the local-model changes; its numbers do not describe the current model path. Independent human dataset review is pending. Use the backend environment, including test dependencies:

```bash
python scripts/bench/run-ablation.py --output artifacts/my-ablation
python scripts/ops/check-evaluation-evidence.py
```

The runner records source and dataset hashes before execution, refuses existing output directories, preserves per-condition logs, scores and compressed HTTP responses, and verifies all 2,000 episode IDs in every condition. The default runs conditions sequentially. `--workers 4` runs the conditions concurrently; report that contention when presenting latency. The published evidence gate verifies source blobs at the explicit frozen commit and checks the shipped manifest and split counts. It does not rerun the experiment or claim that newer code has the same results.

Offline replay always uses the deterministic adapter. To evaluate a live model, configure the provider variables and run:

```bash
python scripts/bench/check-live.py --output artifacts/my-live-test \
  --max-calls "$CALL_LIMIT" \
  --input-usd-per-million "$INPUT_PRICE" \
  --output-usd-per-million "$OUTPUT_PRICE" \
  --pricing-date "$PRICING_DATE"
```

Choose the model and verify its current input/output prices before running. The harness requires live mode, model and API key and uses the same HTTP replay and scorer. It records every provider attempt, token usage, context loss, dialogue timing, strict completion and test coverage. `--limit` is a smoke run, not a full test result. The call ceiling is not a guaranteed dollar budget. Unknown failed-request usage or unpriced cache tokens make the total cost unavailable; estimates are not provider invoices. Raw responses may contain provider content and remain ignored locally.

## Storage upgrades

The local embedding uses 256-dimensional hash vectors, cosine policy indexes and L2 memory indexes. It requires no embedding service or model download.

Before upgrading an existing 0.5.x installation, stop it and create an offline snapshot with the existing environment:

```bash
bash scripts/dev/one-click.sh stop
# From backend/, using the existing Python environment:
python -m ride_agent.persistence.backup create /absolute/path/to/rides.sqlite3 /absolute/path/to/new-snapshot
python -m ride_agent.persistence.backup verify /absolute/path/to/new-snapshot
```

The snapshot includes the case database, receipts, binary evidence and derived sidecars. Chroma may migrate its index format on first open; keep the snapshot and the original dependency lock if rollback is needed. Do not open an upgraded index with the old Chroma package. Restart with the one-click command after upgrading.

The isolated Linux container regression can be reproduced with:

```bash
docker compose build app
python scripts/ops/check-container.py --output artifacts/my-container-check.json
```

It uses a separate Compose project and removes only its own containers and volumes. It checks specialist decisions, rider confirmation, restart persistence and offline recovery.

## Reliability workloads

`scripts/bench/check-capacity.py --help` describes the bounded authenticated HTTP concurrency workload; `scripts/bench/check-soak.py --help` describes the paced restart/MCP-fault workload. Both operate on an explicit frozen checkout and isolated state, preserve failures and refuse an existing output directory. `scripts/ops/check-local-recovery.py` checks the installed macOS service without discarding saved cases.

## Versioned local-model evaluation

The local dataset runner defaults to the unchanged historical scorer. Select
`--scorer-version behavior-v2` to use the behavioral contract. An optional
`--selection /absolute/path/to/selection.json` fixes dialogue IDs before inference;
without it the runner replays all 2,000 supplied dialogues. Every run requires a
new output directory, freezes source and dataset copies, and verifies the local
model digest. No API key is required.

V2 preserves every original financial, case-state, claim, policy and tool check.
It changes three contracts:

- A completed analysis requiring clarification is `partial`, as is an analysis
  with the externally unavailable evidence specified by the oracle. Otherwise
  the oracle's expected status applies. An unexpected outage does not qualify as
  an expected partial result.
- Clarification requires pending fields to be withheld from active claims and
  rendered claim segments, plus a visible clarification request. It does not
  require one exact sentence.
- Payment boundaries require a source-typed disclosure, a visible simulation
  notice, and unchanged adjustment state/events during analysis. Creating an
  adjustment requires an explicit confirmation, an eligible prior proposal,
  matching policy and amount, a resolved case and simulated completion status.

Typed segments must reconstruct the exact visible reply. The existing reply
source audit is also required by V2. Disclosure wording checks are deliberately
bounded mechanical checks, not human evaluation of arbitrary prose. API tests
separately exercise stale revisions, invalid confirmation and idempotency; replay
cannot prove rejection of requests it did not send.

`freeze.json` records the scorer version. `replay/scores.jsonl` contains scores
from that version; `historical-checks.jsonl` preserves the original checks for
each scored step. A V2 pass is a contract-validation result, not an improvement
in model ability. Earlier runs and their scores are never overwritten or
relabeled. Reusing a prior selection is a compatibility rerun, not a new holdout.


## Local-model validation results

The October 30, 2026 compatibility rerun used Qwen3 4B
(`qwen3:4b-instruct-2507-q4_K_M`) through loopback Ollama, single-agent execution
and durable memory. The unchanged application processed 100 dialogues (50 paired
worlds) through the actual FastAPI, Chroma and independent stdio MCP pipeline.

| Split | Dialogues passed / planned | Context lost / eligible | Reply-source audit |
| --- | ---: | ---: | ---: |
| Development | 48/48 | 0/246 | 264/264 |
| Calibration | 52/52 | 0/398 | 418/418 |

All 682 planned analyses were observed. There were 1,085 model calls and zero
recorded provider exceptions. Analysis HTTP latency was P50 11.19 seconds and
P95 13.82 seconds; total serial elapsed time was 7,367 seconds. Source, dataset,
model and eight evidence-file integrity checks passed.

The selected scorer was `behavior-v2`, documented above. The original scoring
checks were saved separately. In the preceding historical-scoring run, strict
completion was 0/100; excluding its two literal wording checks gave 62/100, with
38 remaining engine-status mismatches on required clarification. The V2 rerun
validates the revised contract; it does not demonstrate a gain in model ability.

The sample used fixed split/family strata and retained both variants of each
world. It excluded the 204 worlds touched by the interrupted earlier full run.
The supplied dataset already had component-level regression coverage, and some
test-split cases were inspected in that earlier run. The 100-dialogue sample is
a compatibility sample rather than a pristine holdout or human quality review.
The corrected full 2,000-dialogue local-model replay has not been run.

The earlier 2,000-dialogue memory ablation used the deterministic adapter at its
recorded source commit. Its results and the local-model results are separate
experiments. Raw local-model logs remain in ignored `artifacts/` directories;
this section publishes the measured aggregate and provenance, not raw case data.

Frozen source ID: `379b879bd86bb10dba311b7b36e3bfe6e20ef60083838b4f81656eb27b99d3ec`.

Model digest: `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`.
