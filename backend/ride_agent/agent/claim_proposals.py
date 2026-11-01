"""Source-grounded model proposals; canonical claims remain server-validated."""

import json
import re
from decimal import Decimal
from functools import lru_cache

from jsonschema.validators import validator_for

from ride_agent.domain.corrections import clean, nonassertive


@lru_cache(maxsize=128)
def compiled_schema(serialized):
    schema = json.loads(serialized)
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def validate(value, schema):
    # Memory replay validates many historical proposals with the same field schema.
    # Cache schema compilation only; every proposal is still validated in full.
    compiled_schema(json.dumps(schema, sort_keys=True)).validate(value)


SYSTEM = (
    "Interpret the latest rider message as proposed operations on existing rider claims. "
    "Rider claims are unverified statements, not trip or payment facts. "
    "Only change a field the rider actually revises; preserve all unrelated fields. "
    "Keep means unchanged, replace needs a new source-backed value, withdraw means explicit retraction, "
    "and clarify means genuine uncertainty about the target or replacement. "
    "Do not infer withdrawal from omission. Quoted third-party suggestions and hypothetical changes are not edits. "
    "Resolve a self-repair chain to the final value of the same field. "
    "A progress or update number is not a receipt or booking reference. "
    "Return only the supplied operation schema; values for keep/withdraw/clarify must be empty strings."
)


def proposal_schema(facts):
    fields = sorted({f["field"] for f in facts if f["active"]})
    return {
        "type": "object",
        "properties": {
            "updates": {
                "type": "array",
                "maxItems": len(fields),
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string", "enum": fields or ["__no_active_field__"]},
                        "old_value": {"type": "string", "minLength": 1},
                        "new_value": {"type": "string", "minLength": 1, "maxLength": 250},
                        "source_quote": {"type": "string", "minLength": 1, "maxLength": 1000},
                    },
                    "required": ["field", "old_value", "new_value", "source_quote"],
                    "additionalProperties": False,
                },
            },
            "requires_clarification": {"type": "boolean"},
            "rejected_operations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"field": {"type": "string"}, "reason": {"type": "string"}},
                    "required": ["field", "reason"],
                    "additionalProperties": False,
                },
            },
            "pending_fields": {
                "type": "array",
                "items": {"type": "string", "enum": fields or ["__no_active_field__"]},
                "uniqueItems": True,
            },
        },
        "required": ["updates", "requires_clarification"],
        "additionalProperties": False,
    }


def spoken_money(text):
    """Normalize explicit dollar/cents units only; ambiguous bare numbers are rejected."""
    words = dict(
        zip(
            (
                "zero one two three four five six seven eight nine ten eleven twelve thirteen "
                "fourteen fifteen sixteen seventeen eighteen nineteen"
            ).split(),
            range(20),
        )
    )
    words.update(dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))))

    def number(value):
        result = 0
        for token in value.replace("-", " ").split():
            if token == "and":
                continue
            if token.isdigit():
                result += int(token)
            elif token == "hundred":
                result *= 100
            elif token in words:
                result += words[token]
            else:
                raise ValueError("Unrecognized monetary number")
        return result

    for match in re.finditer(r"\b([a-z\d -]+?) dollars?(?: and ([a-z\d -]+?) cents?)?\b", text.lower()):
        # Locate the numeric suffix without accepting words outside the number grammar.
        left = match[1].split()
        while left and left[0] not in words and not left[0].isdigit():
            left.pop(0)
        try:
            dollars = number(" ".join(left))
            cents = number(match[2]) if match[2] else 0
            if left and cents < 100:
                yield f"${dollars}.{cents:02d}"
        except ValueError:
            continue


def validate_proposal(value, facts, text):
    validate(value, proposal_schema(facts))
    pending = set(value.get("pending_fields", []))
    if (
        value["requires_clarification"]
        and value["updates"]
        and (not pending or pending & {u["field"] for u in value["updates"]})
    ):
        raise ValueError("An ambiguous correction cannot mutate claims")
    if nonassertive(text) and value["updates"]:
        raise ValueError("Nonassertive messages cannot replace rider claims")
    seen = set()
    for update in value["updates"]:
        field = update["field"]
        targets = [f for f in facts if f["active"] and f["field"] == field]
        if field in seen or len(targets) != 1 or targets[0]["value"] != update["old_value"]:
            raise ValueError("Correction must match one active claim version")
        if update["new_value"].casefold() == update["old_value"].casefold():
            raise ValueError("A correction must change the active value")
        seen.add(field)
        quote, new = update["source_quote"], update["new_value"]
        if quote not in text:
            raise ValueError("Correction quote is not in the latest rider message")
        if new.casefold() not in quote.casefold():
            if field != "disputed amount" or new not in set(spoken_money(quote)):
                raise ValueError("Replacement is not supported by the quoted source")
        if field == "disputed amount":
            if not re.fullmatch(r"\$\d+\.\d{2}", new) or Decimal(new[1:]) <= 0:
                raise ValueError("Invalid disputed amount")
        elif clean(new) != new:
            raise ValueError("Replacement includes surrounding discourse markers")
    return value


def wire_schema(facts):
    schema = proposal_schema(facts)
    schema["properties"]["ambiguous_target"] = schema["properties"].pop("requires_clarification")
    schema["required"] = ["updates", "ambiguous_target"]
    item = schema["properties"]["updates"]["items"]
    item["properties"].pop("old_value")
    item["properties"].pop("source_quote")
    item["properties"]["new_value"]["type"] = ["string", "null"]
    item["required"] = ["field", "new_value"]
    return schema


def attach_sources(value, facts, text):
    """Resolve model selections against immutable current claims and exact source text."""
    validate(value, wire_schema(facts))
    if value["ambiguous_target"] or any(c["new_value"] is None for c in value["updates"]):
        if any(c["new_value"] is not None for c in value["updates"]):
            raise ValueError("A missing replacement must request clarification without partial mutation")
        return validate_proposal(dict(updates=[], requires_clarification=True), facts, text)
    if nonassertive(text):
        return dict(updates=[], requires_clarification=False)
    updates = []
    for candidate in value["updates"]:
        field, new = candidate["field"], clean(candidate["new_value"])
        targets = [f for f in facts if f["active"] and f["field"] == field]
        if len(targets) != 1:
            raise ValueError("Replacement field is not unique")
        # Retaining an active value is idempotent, not a failed correction.
        if new.casefold() == targets[0]["value"].casefold():
            continue
        if field == "disputed amount" and re.fullmatch(r"\$?\d+\.\d{2}", new):
            new = "$" + new.lstrip("$")
        match = re.search(re.escape(new), text, re.I)
        if match is not None:
            start, end = match.span()
            if field != "disputed amount":
                new = text[start:end]
        elif field == "disputed amount" and new in set(spoken_money(text)):
            # The complete latest message supports the normalized verbal amount.
            start, end = 0, len(text)
        else:
            raise ValueError("Replacement is absent from the latest rider source")
        quote = text[max(0, start - 80) : min(len(text), end + 80)]
        if len(quote) > 1000:
            raise ValueError("Monetary source span exceeds the evidence budget")
        updates.append(dict(field=field, old_value=targets[0]["value"], new_value=new, source_quote=quote))
    return validate_proposal(dict(updates=updates, requires_clarification=False), facts, text)


async def propose(client, model, facts, text):
    changes, attempted, reason = revision_gate(text, facts)
    if not attempted:
        return dict(updates=[], requires_clarification=False)
    withdrawn = withdrawal_targets(text, facts)
    if withdrawn:
        replacements = {c.field: c.new for c in changes if c.field not in withdrawn}
        result = attach_sources(
            dict(
                ambiguous_target=False,
                updates=[dict(field=field, new_value=new) for field, new in replacements.items()],
            ),
            facts,
            text,
        )
        result.update(requires_clarification=True, pending_fields=sorted(withdrawn))
        return validate_proposal(result, facts, text)
    if re.search(r"\b(?:withdraw|take back|retract|disown)\b", text, re.I):
        return dict(updates=[], requires_clarification=True)
    if reason:
        return dict(updates=[], requires_clarification=True)
    if changes and not re.search(r"\b(?:withdraw|take back)\b", text, re.I):
        # The grounded discourse graph preserves a single field through a repair chain.
        final = {}
        for change in changes:
            final[change.field] = change.new
        return attach_sources(
            dict(ambiguous_target=False, updates=[dict(field=field, new_value=new) for field, new in final.items()]),
            facts,
            text,
        )
    schema = operation_schema(facts)
    payload = {"task": "claim_correction", "active_claims": [f for f in facts if f["active"]], "message": text}
    system = SYSTEM + (
        " Return explicit operations: keep (unchanged), replace (a stated new value), "
        "withdraw (the rider takes back a field), or clarify (the target/value is genuinely unclear). "
        "Use an empty string for the value of keep/withdraw/clarify. Omit unrelated fields. "
        "Never treat a review progress number as a receipt or booking reference."
    )
    if hasattr(client, "create_json"):
        value = await client.create_json(system=system, payload=payload, schema=schema, max_tokens=400)
    else:
        from ride_agent.agent.llm_utils import extract_text_content

        answer = await client.messages.create(
            model=model,
            max_tokens=400,
            temperature=0,
            system=system + " Required schema: " + json.dumps(schema),
            messages=[{"role": "user", "content": json.dumps(payload)}],
        )
        value = json.loads(extract_text_content(answer.content))
    return resolve_operations(value, facts, text)


def revision_gate(text, facts):
    """Only actual assertions or revision acts can open a correction transaction."""
    from ride_agent.domain.claims import assertions
    from ride_agent.domain.corrections import resolve

    if nonassertive(text):
        return [], False, None
    declared = assertions(text)
    changed = any(
        field == f["field"] and new.casefold() != f["value"].casefold()
        for field, new in declared
        for f in facts
        if f["active"]
    )
    changes, attempted, reason = resolve(text, facts, [], declared, pending=changed)
    if changes or reason:
        return changes, True, reason
    if (
        re.search(r"\bwhich\b", text, re.I)
        and re.search(r"\b(?:wrong|incorrect|unsure|cannot|can't|do not know|don't know)\b", text, re.I)
        and re.search(r"\b(?:details?|fields?|values?|which one|one of)\b", text, re.I)
    ):
        return [], True, "Please identify the earlier detail and its replacement."
    act = re.search(
        r"\b(?:actually|i meant|make that|scratch that|wrong|mistake|mixed|muddled|scrambled|"
        r"disregard|withdraw|take back|replace|instead|rather than|not .+? but)\b|"
        r"\bcorrection\s*:|\bI (?:was|stood|waited|am disputing)\b",
        text,
        re.I,
    )
    neutral = re.search(r"\b(?:review|check|explain|show|continue|keep|retain|status)\b", text, re.I)
    # Unknown non-neutral assertions still reach the model; only review-only turns are bypassed.
    return [], bool(act or changed or attempted or not neutral), None


def operation_schema(facts):
    fields = sorted({f["field"] for f in facts if f["active"]}) or ["__no_active_field__"]
    return dict(
        type="object",
        properties=dict(
            operations=dict(
                type="array",
                maxItems=len(fields),
                items=dict(
                    type="object",
                    properties=dict(
                        field=dict(type="string", enum=fields),
                        action=dict(type="string", enum=["keep", "replace", "withdraw", "clarify"]),
                        value=dict(type="string", maxLength=250),
                    ),
                    required=["field", "action", "value"],
                    additionalProperties=False,
                ),
            )
        ),
        required=["operations"],
        additionalProperties=False,
    )


def resolve_operations(value, facts, text):
    """Validate each target independently; rejected model edits never invalidate unrelated fields."""
    validate(value, operation_schema(facts))
    updates, pending, rejected = [], set(), []
    seen = set()
    active = [f for f in facts if f["active"]]
    mentioned = {
        f["field"]
        for f in active
        if f["field"].casefold() in text.casefold() or f["value"].casefold() in text.casefold()
    }
    unsupported_replace = False
    for op in value["operations"]:
        field, action = op["field"], op["action"]
        if field in seen:
            raise ValueError("Duplicate correction target")
        seen.add(field)
        if action == "keep":
            continue
        target = next(f for f in active if f["field"] == field)
        old = re.escape(target["value"])
        retained = re.search(r"\b(?:keep|retain)\b[^.;!?]{0,60}" + old, text, re.I) or re.search(
            old + r"[^.;!?]{0,35}\b(?:still correct|remains correct|stays|unchanged)\b", text, re.I
        )
        if retained:
            rejected.append(dict(field=field, reason="The rider explicitly retained this field"))
            continue
        named = set(re.findall(r"[a-z]+", field.lower())) & set(re.findall(r"[a-z]+", text.lower()))
        linked = bool(named or target["value"].casefold() in text.casefold() or len(active) == 1)
        if not linked:
            rejected.append(dict(field=field, reason="No source link to the unmentioned field"))
            unsupported_replace |= action == "replace"
            continue
        if action in {"withdraw", "clarify"}:
            if re.search(r"\b(?:withdraw|retract|wrong|incorrect|take back|cannot|can't|unsure|which)\b", text, re.I):
                pending.add(field)
            else:
                rejected.append(dict(field=field, reason="No rider uncertainty or withdrawal source"))
            continue
        try:
            candidate = attach_sources(
                dict(ambiguous_target=False, updates=[dict(field=field, new_value=op["value"])]), facts, text
            )
            updates.extend(candidate["updates"])
        except ValueError as exc:
            pending.add(field)
            rejected.append(dict(field=field, reason=str(exc)))
    unknown = False
    if unsupported_replace and not updates:
        if mentioned:
            pending.update(mentioned)
        elif re.search(r"\b(?:replace|instead|wrong|correct|meant|switch|use|was|stood|waited)\b", text, re.I):
            unknown = True
    result = dict(updates=updates, requires_clarification=bool(pending or unknown))
    if pending:
        result["pending_fields"] = sorted(pending)
    if rejected:
        result["rejected_operations"] = rejected
    return validate_proposal(result, facts, text)


def withdrawal_targets(text, facts):
    """Bind explicit retractions to named fields before invoking a model."""
    verb = r"\b(?:withdraw|take back|retract|disown)\b"
    if not re.search(verb, text, re.I) or nonassertive(text):
        return set()
    fields = {f["field"] for f in facts if f["active"]}
    direct = {
        field
        for field in fields
        if re.search(verb + r"\s+(?:(?:my|our|the|that|this)\s+)?" + re.escape(field) + r"\b", text, re.I)
    }
    if direct:
        return direct
    named = {field for field in fields if re.search(r"\b" + re.escape(field) + r"\b", text, re.I)}
    return named if len(named) == 1 else set()
