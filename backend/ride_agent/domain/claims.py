"""Source-backed rider assertions; summaries are never the sole source of facts.

This conservative English extractor recognizes explicit field declarations and
currency claims. It does not infer facts from assistant text or verify rider claims.
Original case messages remain the lossless audit log. Unparsed corrections require
clarification instead of silently replacing unrelated assertions.
"""

import re

from ride_agent.domain.corrections import Revision, clean, nonassertive, resolve, tokens

CORRECTION = re.compile(
    "\\b(?:correction|corrected|actually|instead|superseded|replace|updated|current)\\b",
    re.I,
)
DECLARATION = re.compile(
    (
        "\\b(?:my|our)\\s+(?P<field>[a-z][a-z "
        "-]{0,65}?)\\s+(?:is|was|are|were|equals)\\s+(?P<value>.+?)(?=["
        ".!?](?:\\s|$)|[;\\n]|$)"
    ),
    re.I,
)
LABEL = re.compile(
    ("(?:^|[.!?]\\s+|\\n)(?P<field>[a-z][a-z -]{1,55}):\\s*(?P<value>.+?)(?=[.!?](?:\\s|$)|[;\\n]|$)"),
    re.I,
)
NARRATIVE = re.compile(
    (
        "\\b(?:the|my|our)\\s+(?P<field>[a-z][a-z "
        "-]{0,55}?)\\s+(?:said|read|showed|says|reads|shows)\\s+(?P<val"
        "ue>.+?)(?=[.!?](?:\\s|$)|[;\\n]|$)"
    ),
    re.I,
)
MONEY = re.compile("\\$\\d+(?:\\.\\d{1,2})?")


def field_name(value):
    return " ".join(
        (
            w
            for w in value.lower().split()
            if w
            not in {
                "my",
                "our",
                "the",
                "current",
                "corrected",
                "original",
                "initial",
                "initially",
                "new",
                "previous",
            }
        )
    )


def assertion_prefix_allowed(text, start):
    boundary = max(text.rfind(mark, 0, start) for mark in (".", "!", "?", ";", "\n"))
    prefix = text[boundary + 1 : start]
    # A request to fabricate or repeat a statement is not the rider asserting it.
    return not re.search(r"\b(?:say|pretend|imagine|invent|write|claim|assume|tell)\b", prefix, re.I)


def assertions(text):
    found = []
    for expression in (DECLARATION, LABEL, NARRATIVE):
        for match in expression.finditer(text):
            if not assertion_prefix_allowed(text, match.start()):
                continue
            field = field_name(match["field"])
            if field in {"correction", "note", "update"}:
                continue
            value = re.split(",?\\s+and\\s+(?:my|our)\\s+", match["value"], maxsplit=1, flags=re.I)[0].strip()
            if field and value and (not re.match("(?:not\\b|never\\b|wrong\\b)", value, re.I)):
                found.append((field, clean(value)))
    if re.search("\\b(?:disput\\w*|refund|amount)\\b", text, re.I):
        found.extend(
            ("disputed amount", match[0])
            for match in MONEY.finditer(text)
            if assertion_prefix_allowed(text, match.start())
        )
    return list(dict.fromkeys(found))


class ClaimLedger:
    def __init__(self, messages, model_proposals=None):
        proposals = {p["source"]: p for p in (model_proposals or [])}
        self.events = []
        self.facts = []
        self.clarification = False
        self.pending_fields = set()
        self.explicit_pending_fields = set()
        self.pending_unknown = False
        self.corrections = {}
        self.revisions = []
        self.clarification_reason = None
        for index, message in enumerate(messages):
            if message.get("role") not in ("rider", "user"):
                continue
            text = message["content"].replace("’", "'")
            excluded = nonassertive(text)
            self.events.append(dict(source=index, text=text, excluded=excluded))
            if excluded:
                continue
            fields = assertions(text)
            changes, attempted, reason = resolve(text, self.facts, self.events, fields, pending=self.clarification)
            if index in proposals:
                from ride_agent.agent.claim_proposals import validate_proposal

                entry = proposals[index]
                try:
                    value = validate_proposal(entry["value"], self.facts, text)
                    if value["requires_clarification"]:
                        self.clarification = True
                        named = value.get("pending_fields")
                        if named:
                            self.explicit_pending_fields.update(named)
                        else:
                            self.pending_unknown = True
                        self.pending_fields.update(named or [f["field"] for f in self.facts if f["active"]])
                        self.clarification_reason = (
                            entry.get("error") or "Please identify the corrected detail and replacement."
                        )
                        if not value["updates"]:
                            continue
                    changes = [
                        Revision(u["field"], u["old_value"], u["new_value"], "source_grounded_model")
                        for u in value["updates"]
                    ]
                    attempted, reason = bool(changes), None
                    # Validated updates own existing fields. New claims require explicit
                    # first-person declarations; arbitrary colon clauses are not fields.
                    declared = assertions(
                        ". ".join(m[0] for m in DECLARATION.finditer(text) if assertion_prefix_allowed(text, m.start()))
                    )
                    fields = [
                        (field, new)
                        for field, new in declared
                        if not any(tokens(field) & tokens(f["field"]) for f in self.facts if f["active"])
                    ]
                except Exception as exc:
                    self.clarification = True
                    self.pending_unknown = True
                    self.pending_fields.update(f["field"] for f in self.facts if f["active"])
                    self.clarification_reason = "The correction proposal could not be verified: " + type(exc).__name__
                    continue

            if reason:
                self.clarification = True
                self.pending_unknown = True
                self.pending_fields.update(f["field"] for f in self.facts if f["active"])
                self.clarification_reason = reason
                continue
            for change in changes:
                self.corrections[change.field] = index
                for fact in self.facts:
                    if (
                        fact["active"]
                        and fact["field"] == change.field
                        and (fact["value"].casefold() == change.old.casefold())
                    ):
                        fact["active"] = False
                if not any(
                    (
                        f["active"] and f["field"] == change.field and (f["value"].casefold() == change.new.casefold())
                        for f in self.facts
                    )
                ):
                    self.facts.append(
                        dict(
                            field=change.field,
                            value=change.new,
                            source=index,
                            active=True,
                        )
                    )
                self.revisions.append(
                    dict(
                        field=change.field,
                        old=change.old,
                        new=change.new,
                        source=index,
                        operator=change.operator,
                    )
                )
            for field, value in fields:
                if attempted:
                    self.corrections[field] = index
                if any((tokens(field) <= tokens(c.field) or tokens(c.field) <= tokens(field) for c in changes)):
                    continue
                if not any((f["active"] and f["field"] == field and (f["value"] == value) for f in self.facts)):
                    self.facts.append(dict(field=field, value=value, source=index, active=True))
            if changes or (attempted and fields):
                if self.pending_unknown:
                    self.pending_fields = self.explicit_pending_fields.copy()
                    self.pending_unknown = False
                self.explicit_pending_fields.difference_update(c.field for c in changes)
                self.pending_fields.difference_update(c.field for c in changes)
                self.clarification = bool(self.pending_fields)
                if not self.clarification:
                    self.clarification_reason = None

    def context(self, query, budget=12000):
        active = [dict(f) for f in self.facts if f["active"] and f["field"] not in self.pending_fields]
        inactive = {f["value"] for f in self.facts if not f["active"]}
        active_values = {f["value"] for f in active}
        withdrawn = inactive - active_values

        def redact(text):
            for value in sorted(withdrawn, key=len, reverse=True):
                text = re.sub(
                    "(?<!\\w)" + re.escape(value) + "(?!\\w)",
                    "[withdrawn rider claim]",
                    text,
                    flags=re.I,
                )
            return text

        terms = set(re.findall("[a-z]+", query.lower()))
        snippets = []
        seen = set()
        for event in self.events:
            if event.get("excluded"):
                continue
            for sentence in re.split("(?<=[.!?])\\s+|\\n", event["text"]):
                lowered = sentence.lower()
                if any(
                    (
                        event["source"] < source and re.search("\\b" + re.escape(field) + "\\b", lowered)
                        for field, source in self.corrections.items()
                    )
                ):
                    continue
                sentence = redact(sentence).strip()
                if sentence and sentence not in seen:
                    seen.add(sentence)
                    overlap = len(terms.intersection(re.findall("[a-z]+", sentence.lower())))
                    snippets.append((overlap, event["source"], sentence))
        snippets.sort(key=lambda item: (item[0], item[1]), reverse=True)
        lines = [f"{f['field']}: {redact(f['value'])} [rider message {f['source']}]" for f in active]
        used = sum((len(line) + 1 for line in lines))
        overflow = used > budget
        if overflow:
            lines = []
        for _, source, sentence in snippets[:8]:
            line = f"{sentence} [rider message {source}]"
            if used + len(line) + 1 <= budget:
                lines.append(line)
                used += len(line) + 1
        return dict(
            active_claims=[] if overflow else active,
            pending_fields=sorted(self.pending_fields),
            account="\n".join(lines)
            if not self.clarification
            else "\n".join(f"{f['field']}: {f['value']} [rider message {f['source']}]" for f in active),
            requires_clarification=self.clarification or overflow,
            context_overflow=overflow,
            source="Original rider messages; not verified trip or payment facts",
            withdrawn_count=len(withdrawn),
            clarification_reason=self.clarification_reason,
            revision_count=len(self.revisions),
            schema_version=2,
        )
