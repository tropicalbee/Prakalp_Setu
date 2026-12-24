"""Bounded tool loop for a question about several schemes: the model reads, the code decides."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Awaitable, Callable, Mapping, Sequence

import anyio
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

from amounts import _MARKED_RUPEE_AMOUNT_PATTERN, figures_in_text, rupee_value
from api_contracts import (
    LOCALE_NAMES,
    MAX_COMPARED_SCHEMES,
    SupportedLocale,
    agent_status,
    locale_instruction,
)
from before_you_apply import (
    MAX_SECTION_CHUNKS,
    SECTIONS,
    _section_text,
    _sentences,
    build_before_you_apply,
)
from eligibility import (
    EligibilityAssessment,
    ProfileFact,
    assess_eligibility,
    extract_profile_facts,
    profile_question,
)
from grounding import (
    QUESTION_MARKS,
    SENTENCE_BREAK,
    claims_eligibility,
    combining_claims,
    unsupported_figures,
    urls,
    written_in_locale,
)
from message_rules import latest_human_message, message_text
from privacy import redact_sensitive_text
from prompts import AGENT_SYSTEM_PROMPT
from scheme_ingestion import plain_scheme_text


MAX_MODEL_CALLS = 6
MAX_TOOL_RUNS = 8
# Leaves the fixed path time to answer inside the 90 second chat deadline.
AGENT_TIMEOUT_SECONDS = 40.0
MAX_SEARCH_SCHEMES = 5
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 500
MAX_QUERY_CHARS = 300
MAX_SUMMARY_CHARS = 200
MAX_BENEFITS_CHARS = 1_500
MAX_AMOUNT_CHARS = 160
MAX_CRITERIA_PER_GROUP = 6
# The same number of chunks the fixed path reads for its rules.
RULE_CHUNKS_PER_SECTION = 12

# Latin words an answer in another script may carry besides scheme names.
_MONEY_WORDS = ("rs", "inr", "lakh", "lakhs", "crore")
# A record sentence that lets another scheme or benefit be held as well.
_ALLOWS_ANOTHER = re.compile(
    r"\bin addition to (?:[\w-]+ ){0,3}?(?:any|other)\b[^.]{0,40}?"
    r"(?:insurance|scheme|scholarship|pension|compensation|subsid|assistance|benefit|cover)|"
    r"\bcan also (?:avail|apply|get|receive|join|take)\w*[^.]{0,60}?\b(?:other|another)\b|"
    r"\bno (?:bar|restriction)\b[^.]{0,60}?\b(?:other|another)\b",
    re.I,
)

# A payment on a death or an injury is not what the scheme gives, unless the answer speaks of it.
_MISFORTUNE = re.compile(
    r"death|dies\b|died|deceased|disab|accident|मृत्यु|मौत|दुर्घटना|विकलांग|दिव्यांग|মৃত্যু|দুর্ঘটনা|প্রতিবন্ধ|অক্ষমতা",
    re.I,
)

logger = logging.getLogger("prakalp_setu.agent")


def _tool(name: str, description: str, argument: str) -> dict[str, object]:
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object", "properties": {argument: {"type": "string"}}, "required": [argument],
        },
    }}


TOOLS = [
    _tool("search_schemes", "Find welfare schemes for a need or by name. Use a short English query, one scheme name at a time.", "query"),
    _tool("read_scheme", "Read one scheme's benefits, documents, deadlines and limits.", "scheme_id"),
    _tool("check_eligibility", "Check the person's known facts against one scheme's rules.", "scheme_id"),
]
_ARGUMENTS = {
    tool["function"]["name"]: tool["function"]["parameters"]["required"][0] for tool in TOOLS
}


@dataclass(frozen=True)
class AgentAnswer:
    text: str
    comparison: dict[str, object] | None
    evidence: list[dict[str, object]]
    profile_facts: list[dict[str, object]]
    missing_fact: str | None
    missing_expected: object
    query: str
    tool_runs: int


class _Turn:
    """What the tools of one message have returned."""

    def __init__(
        self,
        search_service: Any,
        facts: Sequence[ProfileFact],
        declined: frozenset[str],
        locale: SupportedLocale,
        emit: Callable[[dict[str, str]], None],
    ) -> None:
        self.search_service = search_service
        self.facts = facts
        self.declined = declined
        self.locale = locale
        self.emit = emit
        self.names: dict[str, str] = {}
        self.read: list[str] = []
        self.texts: list[str] = []
        self.allows = self.forbids = False

    def sections(self, scheme_id: str, sections: Sequence[str], per_section: int) -> list[dict[str, object]]:
        items = self.search_service.scheme_evidence(scheme_id, sections=sections, per_section=per_section)
        return [item.to_dict() for item in items]

    def assess(self, scheme_id: str) -> EligibilityAssessment:
        bundle = [
            *self.sections(scheme_id, ("eligibility", "exclusions"), RULE_CHUNKS_PER_SECTION),
            *self.sections(scheme_id, ("benefits",), 3),
        ] or self.sections(scheme_id, ("overview",), 1)
        return assess_eligibility(bundle, self.facts, locale=self.locale, declined_facts=self.declined)

    def card(self, scheme_id: str) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
        sections = self.sections(scheme_id, SECTIONS, MAX_SECTION_CHUNKS)
        documents = sections[0].get("required_documents", ()) if sections else ()
        return build_before_you_apply(sections, documents), sections

    def status(self, step: str, scheme_id: str | None = None) -> None:
        self.emit({
            "stage": "searching" if step == "search" else "checking",
            "message": agent_status(self.locale, step, self.names.get(scheme_id or "", "")),
        })

    async def run(self, name: str, arguments: object) -> dict[str, object]:
        argument = _ARGUMENTS.get(name)
        if argument is None:
            return {"error": "unknown tool"}
        if not isinstance(arguments, Mapping) or set(arguments) != {argument}:
            return {"error": f"arguments must be a JSON object with only {argument}"}
        value = arguments[argument]
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_QUERY_CHARS:
            return {"error": f"{argument} must be a short non-empty string"}
        if name == "search_schemes":
            self.status("search")
            return await anyio.to_thread.run_sync(self.search, redact_sensitive_text(value.strip()).text)
        if value not in self.names:
            return {"error": "unknown scheme_id; use search_schemes first"}
        self.status("read" if name == "read_scheme" else "check", value)
        result = await anyio.to_thread.run_sync(self.read_scheme if name == "read_scheme" else self.check, value)
        if value not in self.read:
            self.read.append(value)
        return result

    def search(self, query: str) -> dict[str, object]:
        response = self.search_service.search(query, limit=MAX_SEARCH_SCHEMES * 3)
        found = []
        for scheme_id, name in list(dict.fromkeys(
            (item.scheme_id, item.scheme_name) for item in response.evidence
        ))[:MAX_SEARCH_SCHEMES]:
            self.names[scheme_id] = name
            overview = plain_scheme_text(_section_text(self.sections(scheme_id, ("overview",), 1), "overview"))
            summary = " ".join(overview.split())[:MAX_SUMMARY_CHARS]
            self.texts.extend((name, summary))
            found.append({"scheme_id": scheme_id, "name": name, "summary": summary})
        return {"schemes": found}

    def read_scheme(self, scheme_id: str) -> dict[str, object]:
        card, sections = self.card(scheme_id)
        card = card or {}
        benefits = plain_scheme_text(_section_text(sections, "benefits"))[:MAX_BENEFITS_CHARS]
        documents = list(card.get("documents", []))
        limits = {
            group: [item["quote"] for item in card.get(group, [])]
            for group in ("cannot_apply", "cannot_combine", "deadlines")
        }
        self.texts.extend((self.names[scheme_id], benefits, *documents))
        self.texts.extend(quote for quotes in limits.values() for quote in quotes)
        allowed = next(
            (
                line for name in SECTIONS for line in _sentences(_section_text(sections, name))
                if _ALLOWS_ANOTHER.search(line)
            ),
            None,
        )
        if limits["cannot_combine"]:
            self.forbids = True
            combining = "restricted: see cannot_combine"
        elif allowed:
            self.allows = True
            combining = f"allowed: {allowed[:MAX_AMOUNT_CHARS * 2]}"
            self.texts.append(combining)
        else:
            combining = "not mentioned in this record"
        return {
            "name": self.names[scheme_id], "benefits": benefits, "documents": documents,
            "combining": combining, **limits,
        }

    def check(self, scheme_id: str) -> dict[str, object]:
        assessment = self.assess(scheme_id)
        grouped = {
            key: [item.explanation[:MAX_AMOUNT_CHARS * 2] for item in assessment.criteria if item.status == status]
            [:MAX_CRITERIA_PER_GROUP]
            for key, status in (("met", "met"), ("unmet", "not_met"), ("missing", "unknown"))
        }
        self.texts.extend(line for lines in grouped.values() for line in lines)
        return {"name": self.names[scheme_id], "level": assessment.level, **grouped}

    def compared(self, scheme_id: str, answer: str) -> tuple[dict[str, object], EligibilityAssessment]:
        card, sections = self.card(scheme_id)
        assessment = self.assess(scheme_id)
        # Only a condition the code can check is a reason; otherwise the person must read the rules.
        # A met rule explains a good level, never an unknown one.
        explaining = ("not_met", "unknown", "met") if assessment.level in ("likely", "possible") else ("not_met", "unknown")
        reason = next(
            (
                item.explanation
                for status in explaining
                for item in assessment.criteria if item.status == status and item.fact_key
            ),
            None,
        )
        amount = _stated_amount(_sentences(_section_text(sections, "benefits")), answer)
        warnings = card.get("cannot_combine", []) if card else []
        return {
            "scheme_id": scheme_id,
            "scheme_name": self.names[scheme_id],
            "level": assessment.level,
            "reason": reason,
            "amount": amount,
            "warning": warnings[0]["quote"] if warnings else None,
            "before_you_apply": card,
            "myscheme_url": card.get("myscheme_url") if card else None,
        }, assessment

    def combining_problem(self, text: str) -> str | None:
        claims = combining_claims(text)
        if ("yes" in claims and not self.allows) or ("no" in claims and not self.forbids):
            return (
                "No record supports that answer about combining. Say the records do not say whether "
                "they can be taken together, and to confirm with the office."
            )
        return None

    def rejection(self, text: str) -> str | None:
        """Why a draft cannot be shown, as an instruction for the one correction."""

        trusted = "\n".join(self.texts)
        # Their age or income may be repeated; other words of the question are not evidence.
        own = [str(fact.value) for fact in self.facts if fact.status == "user_asserted"]
        names = list(self.names.values())
        words = frozenset(re.findall(r"[a-z]+", " ".join(names).casefold())).union(_MONEY_WORDS)
        if not text or not written_in_locale(text, self.locale, names, words):
            rule, correction = "language", f"Write the whole answer in {LOCALE_NAMES[self.locale]}."
        elif unsupported_figures(text, [*self.texts, *own]):
            rule, correction = "figures", "Use only figures exactly as the tool results write them."
        elif urls(text) - urls(trusted):
            rule, correction = "address", "Remove every web address that no tool result contains."
        elif claims_eligibility(text):
            rule, correction = "eligibility", "Do not say whether the person is eligible, qualifies or will get anything."
        elif correction := self.combining_problem(text):
            rule = "combining"
        else:
            return None
        logger.warning("Agent draft was rejected rule=%s", rule)
        return correction


def _stated_amount(lines: Sequence[str], answer: str) -> str | None:
    """The shortest benefit line with a rupee figure the approved answer also states."""

    # The full stop of "Rs." would part a figure from what it is paid for.
    sentences = SENTENCE_BREAK.split(re.sub(r"\b(Rs|INR)\.", r"\1 ", answer, flags=re.I))
    stated = [(figures_in_text(part), bool(_MISFORTUNE.search(part))) for part in sentences]
    found = []
    for line in lines:
        figures = {
            rupee_value(*[group for group in (*match.groups(), "") if group is not None][:2])
            for match in _MARKED_RUPEE_AMOUNT_PATTERN.finditer(line)
        }
        misfortune = bool(_MISFORTUNE.search(line))
        if len(line) <= MAX_AMOUNT_CHARS and any(
            figures & said and (about_it or not misfortune) for said, about_it in stated
        ):
            found.append(line)
    return min(found, key=len, default=None)


def _without_questions(text: str) -> str:
    """The code asks the one follow-up, so it knows which fact the next message answers."""

    sentences = text.split("\n")
    while sentences and sentences[-1].rstrip().endswith(tuple(QUESTION_MARKS)):
        last = sentences.pop().rstrip()[:-1]
        cut = max(last.rfind(mark) for mark in ".!?।？")
        if cut >= 0:
            sentences.append(last[:cut + 1])
    return "\n".join(sentences).strip()


def _request(messages: Sequence[AnyMessage], facts: Sequence[ProfileFact], locale: SupportedLocale) -> list[AnyMessage]:
    history = [
        type(message)(content=message_text(message)[:MAX_HISTORY_CHARS])
        for message in messages[-MAX_HISTORY_MESSAGES:-1]
        if message_text(message)
    ]
    known = {fact.key: fact.value for fact in facts if fact.status == "user_asserted"}
    return [
        SystemMessage(content=(
            f"{AGENT_SYSTEM_PROMPT}\n{locale_instruction(locale)}\n"
            f"Facts the person stated: {json.dumps(known, ensure_ascii=False)}"
        )),
        *history,
        HumanMessage(content=latest_human_message(messages)),
    ]


async def _loop(
    invoke: Callable[[Sequence[AnyMessage], list[dict[str, object]]], Awaitable[AnyMessage]],
    turn: _Turn,
    prompt: list[AnyMessage],
) -> tuple[str, int] | None:
    runs = 0
    corrected = False
    for _ in range(MAX_MODEL_CALLS):
        reply = await invoke(prompt, TOOLS)
        calls = [
            *getattr(reply, "tool_calls", []),
            # Unreadable arguments are replayed as empty, so every provider accepts the history.
            *({**call, "args": None} for call in getattr(reply, "invalid_tool_calls", [])),
        ]
        if calls:
            runs += len(calls)
            if runs > MAX_TOOL_RUNS:
                logger.warning("Agent stopped at the tool limit")
                return None
            calls = [
                {"name": call.get("name") or "unknown", "args": call["args"], "id": call.get("id") or f"call_{runs}_{index}"}
                for index, call in enumerate(calls)
            ]
            prompt.append(AIMessage(
                content=message_text(reply),
                tool_calls=[{**call, "args": call["args"] or {}} for call in calls],
                additional_kwargs={
                    key: value for key, value in reply.additional_kwargs.items() if key == "extra_content"
                },
            ))
            for call in calls:
                result = await turn.run(call["name"], call["args"])
                if "error" in result:
                    logger.warning("Agent made an invalid tool call")
                prompt.append(ToolMessage(
                    content=json.dumps(result, ensure_ascii=False), tool_call_id=call["id"],
                ))
            continue
        if not turn.read:
            logger.warning("Agent answered without reading a scheme")
            return None
        text = message_text(reply).strip()
        problem = turn.rejection(text)
        if problem is None:
            return text, runs
        if corrected:
            return None
        corrected = True
        prompt.extend((AIMessage(content=text or "-"), HumanMessage(content=problem)))
    logger.warning("Agent stopped at the model call limit")
    return None


async def run_agent(
    invoke: Callable[[Sequence[AnyMessage], list[dict[str, object]]], Awaitable[AnyMessage]],
    search_service: Any,
    *,
    messages: Sequence[AnyMessage],
    profile_facts: Sequence[Mapping[str, object]],
    declined_facts: Sequence[str],
    locale: SupportedLocale,
    run_id: str,
    emit: Callable[[dict[str, str]], None],
) -> AgentAnswer | None:
    """The answer to one complex question, or None to leave it to the fixed path."""

    if not hasattr(search_service, "scheme_evidence"):
        return None
    try:
        facts = extract_profile_facts(
            [latest_human_message(messages)], run_id=run_id, existing_facts=profile_facts,
        )
        turn = _Turn(search_service, facts, frozenset(declined_facts), locale, emit)
        with anyio.fail_after(AGENT_TIMEOUT_SECONDS):
            written = await _loop(invoke, turn, _request(messages, facts, locale))
        if written is None:
            return None
        text, runs = written
        compared = await anyio.to_thread.run_sync(
            partial(lambda ids: [turn.compared(item, text) for item in ids], turn.read[:MAX_COMPARED_SCHEMES])
        )
        evidence = await anyio.to_thread.run_sync(lambda: [
            item for scheme_id in turn.read[:MAX_COMPARED_SCHEMES]
            for item in turn.sections(scheme_id, ("eligibility", "benefits"), 1)
        ])
    except Exception as error:
        # Only the type: the text of a model or tool error may hold what the person wrote.
        logger.warning("Agent failed error_type=%s", type(error).__name__)
        return None
    missing = next(
        (item for _, item in compared if item.missing_fact and item.level != "unlikely"), None,
    )
    query = turn.names[turn.read[0]]
    if missing is not None:
        text = f"{_without_questions(text)} {profile_question(locale, missing.missing_fact)}".strip()
        query = missing.scheme_name or query
    return AgentAnswer(
        text=text,
        comparison={"schemes": [item for item, _ in compared]} if len(compared) > 1 else None,
        evidence=evidence,
        profile_facts=[fact.to_dict() for fact in facts],
        missing_fact=missing.missing_fact if missing else None,
        missing_expected=missing.missing_expected if missing else None,
        query=query,
        tool_runs=runs,
    )
