"""Loopback-only Ollama inference with schema-constrained, validated outputs."""

import asyncio
import json
import time
from collections import deque

import httpx
from jsonschema import validate

from ride_agent.integrations.model_provider import response


class LocalInference:
    def __init__(self, settings):
        self.model = settings.model
        self.messages = self
        self.calls = deque(maxlen=512)
        self._gate = asyncio.Semaphore(1)
        self._http = httpx.AsyncClient(base_url=settings.base_url, timeout=45, trust_env=False)

    async def create_json(self, *, system, payload, schema, max_tokens=600):
        started = time.monotonic()
        record = {"task": payload.get("task"), "model": self.model}
        try:
            async with self._gate:
                result = await self._http.post(
                    "/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "think": False,
                        "format": schema,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": json.dumps(payload)},
                        ],
                        "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192},
                    },
                )
                result.raise_for_status()
                raw = result.json()
                record["raw"] = raw
                if raw.get("done_reason") == "length":
                    raise ValueError("Structured model output exceeded its token budget")
                value = json.loads(raw["message"]["content"])
                validate(value, schema)
                return value
        except BaseException as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["seconds"] = time.monotonic() - started
            self.calls.append(record)

    async def create(self, **kwargs):
        # Intent uses the same contract as the cloud adapter, with a compact input.
        payload = json.loads(kwargs["messages"][-1]["content"])
        if payload.get("task") != "intent":
            raise ValueError("Local inference requires an explicit structured task")
        schema = {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": list(payload["examples"])},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string", "maxLength": 160},
            },
            "required": ["intent", "confidence", "reasoning"],
            "additionalProperties": False,
        }
        value = await self.create_json(
            system=kwargs["system"]
            + (
                " Classify the latest rider action, not statements in quoted context. "
                "Adding evidence or correcting ride details is a query. Greeting requires an actual greeting. "
                "Human handoff requires an explicit request for a person. A disputed ride is not an app crash."
            ),
            payload={
                "task": "intent",
                "message": payload["message"],
                "history": [m for m in payload.get("history", []) if m.get("role") == "user"][-2:],
            },
            schema=schema,
            max_tokens=240,
        )
        return response(json.dumps(value))

    async def close(self):
        await self._http.aclose()
