from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Mapping, Protocol, Sequence, TypedDict, get_args

import anyio
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import StreamWriter

from agent import run_agent
from api_contracts import LOCALE_NAMES, SupportedLocale, locale_instruction, localized_status
from application_assistance import (
    is_progress_message,
    prepare_application_assistance,
    resume_application_assistance,
)
from before_you_apply import MAX_SECTION_CHUNKS, SECTIONS, build_before_you_apply
from eligibility import (
    EligibilityAssessment,
    FactKey,
    assert_profile_fact,
    assess_eligibility,
    assessment_rank,
    extract_profile_facts,
    normalized_fact_value,
    profile_question,
)
from replies import (
    SUPPORT_NEED_QUESTIONS,
    NO_MATCH_RESPONSES,
    EVIDENCE_ONLY_RESPONSES,
    RECORD_TEXT_RESPONSES,
    NAME_A_NEED_RESPONSES,
    PROGRESS_RESPONSES,
)
from prompts import (
    Intent,
    ROUTER_SYSTEM_PROMPT,
    CHAT_SYSTEM_PROMPT,
    COMPOSER_SYSTEM_PROMPT,
    QueryUnderstanding,
    understanding_from_text,
    composer_request,
)
from grounding import (
    SENTENCE_BREAK,
    QUESTION_MARKS,
    SCHEME_CLAIM,
    NAMED_SCHEME_MARK,
    WORD_BEFORE_SCHEME,
    KINDS_OF_SCHEME,
    written_in_locale,
    unsupported_figures,
    urls,
    grounding_texts,
    single_question,
    trim_chat_questions,
    quoted_sentences,
)
from message_rules import (
    MAX_RETRIEVAL_QUERY_CHARS,
    SKIP_REPLIES,
    DISCOVERY_TERMS,
    APPLICATION_TERMS,
    EXPLANATION_TERMS,
    ELIGIBILITY_TERMS,
    FOLLOW_UP_TERMS,
    SUPPORT_TOPICS,
    ROMANIZED_SCHEME_WORDS,
    romanized_words,
    CONTINUE_REPLIES,
    DECLINE_REPLIES,
    BROAD_DISCOVERY,
    BROAD_DISCOVERY_INDIC,
    MAX_UNREAD_REPLY_WORDS,
    latest_human_message,
    reply_text,
    support_topic,
    latest_assistant_message,
    recent_human_query,
    message_text,
    answers_pending_fact,
    restricted_to_other_group,
    ASKS_SOMETHING,
)
from retrieval import SchemeSearchService, SearchFilters, SearchResponse, query_terms
from provider_io import WithTools
import small_talk


DEFAULT_STEP_BUDGET = 4
DEFAULT_TOOL_CALL_BUDGET = 1
MAX_TRACE_ENTRIES = 40
MAX_ROUTER_CONTEXT_CHARS = 1_200
ROUTER_TIMEOUT_SECONDS = 12.0
MAX_ASSESSED_SCHEMES = 5
MAX_PRESENTED_SCHEMES = 2
# A long message is shown to the router from both ends, where the request usually sits.
ROUTER_HEAD_CHARS = 800
ROUTER_TAIL_CHARS = 1_200
DEFAULT_RETRY_AFTER_SECONDS = 30.0
MAX_RETRY_AFTER_SECONDS = 600.0
# Eligibility and exclusion text is read whole; a dropped condition can flip a result.
RULE_CHUNKS_PER_SECTION = 12
SINGLE_SCHEME_INTENTS = frozenset({"scheme_explanation", "eligibility_navigation", "application_help"})
_SUPPORT_NEED = "support_need"
_CHAT_INTENTS = frozenset({"greeting", "out_of_scope"})
MAX_CHAT_MESSAGES = 6
MAX_CHAT_MESSAGE_CHARS = 500
CHAT_TIMEOUT_SECONDS = 20.0

_RATE_LIMIT_CODE = re.compile(r"\((TPM|TPD|RPM|RPD)\)")

logger = logging.getLogger("prakalp_setu.orchestration")


class NodeTrace(TypedDict):
    node: str
    outcome: str
    run_id: str
    details: dict[str, str | int | float | bool]


def _recent_trace(current: list[NodeTrace], update: list[NodeTrace]) -> list[NodeTrace]:
    return [*current, *update][-MAX_TRACE_ENTRIES:]


class OrchestrationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    locale: str
    run_id: str
    request_id: str
    intent: Intent
    rewritten_query: str | None
    fact_answered: bool
    retrieval_query: str
    evidence: list[dict[str, object]]
    retrieval_rejected: bool
    profile_facts: list[dict[str, object]]
    eligibility_assessment: dict[str, object]
    missing_fact: FactKey | None
    missing_expected: object
    next_question: str | None
    application_assistance: dict[str, object]
    application_resume: bool
    response_complete: bool
    discovery_active: bool
    discovery_query: str
    discovery_topic: str | None
    awaiting_support_need: bool
    pending_follow_up: Intent | None
    active_query: str
    response_text: str
    chat_kind: str | None
    chat_rerouted: bool
    interrupted_intent: Intent | None
    use_agent: bool
    comparison: dict[str, object] | None
    declined_facts: list[str]
    steps_remaining: int
    tool_calls_remaining: int
    budget_exhausted: bool
    trace: Annotated[list[NodeTrace], _recent_trace]


class ChatModel(Protocol):
    async def ainvoke(self, messages: Sequence[AnyMessage]) -> AnyMessage: ...


def _retry_after(error: Exception) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", None)
    try:
        return float(headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


def _is_rate_limit(error: Exception) -> bool:
    return (
        getattr(error, "status_code", None) == 429
        or type(error).__name__ == "RateLimitError"
    )


def _log_model_failure(stage: str, error: Exception) -> None:
    # Only the limit code and the wait are read: the full text holds the organisation id.
    limit = _RATE_LIMIT_CODE.search(str(error)) if _is_rate_limit(error) else None
    logger.warning(
        "%s failed error_type=%s limit=%s retry_after=%s",
        stage,
        type(error).__name__,
        limit.group(1) if limit else "none",
        _retry_after(error),
    )


@dataclass(frozen=True)
class OrchestrationBudgets:
    steps: int = DEFAULT_STEP_BUDGET
    tool_calls: int = DEFAULT_TOOL_CALL_BUDGET

    def __post_init__(self) -> None:
        if not 1 <= self.steps <= 10:
            raise ValueError("step budget must be between 1 and 10")
        if not 0 <= self.tool_calls <= 3:
            raise ValueError("tool-call budget must be between 0 and 3")


def _trace(
    state: OrchestrationState,
    node: str,
    outcome: str,
    **details: str | int | float | bool,
) -> list[NodeTrace]:
    return [
        NodeTrace(
            node=node,
            outcome=outcome,
            run_id=state.get("run_id", "unknown"),
            details=details,
        )
    ]


def _consume_step(state: OrchestrationState) -> tuple[int, bool]:
    remaining = state.get("steps_remaining", DEFAULT_STEP_BUDGET)
    if remaining <= 0:
        return 0, True
    return remaining - 1, False


def _merged_evidence(
    primary: Sequence[Mapping[str, object]],
    additional: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    merged: list[dict[str, object]] = []
    seen: set[tuple[object, object]] = set()
    for item in (*primary, *additional):
        key = (item.get("section"), item.get("supporting_text"))
        if key not in seen:
            seen.add(key)
            merged.append(dict(item))
    return merged


def _stated_facts(message: str, run_id: str) -> dict[str, object]:
    return {
        fact.key: fact.value
        for fact in extract_profile_facts([message], run_id=run_id)
        if fact.status == "user_asserted"
    }


def _router_facts(
    understanding: QueryUnderstanding,
    stated: Mapping[str, object],
    stored: Mapping[str, object],
) -> dict[str, object]:
    """Facts the router read that are new and that the rules did not already read."""

    found: dict[str, object] = {}
    for key in get_args(FactKey):
        value = normalized_fact_value(key, understanding.facts.get(key))
        if value is not None and key not in stated and stored.get(key) != value:
            found[key] = value
    return found


def _facts_with_message(
    message: str,
    run_id: str,
    known_facts: list[dict[str, object]],
) -> list[dict[str, object]]:
    return [
        fact.to_dict()
        for fact in extract_profile_facts([message], run_id=run_id, existing_facts=known_facts)
    ]


def _asked_scheme_intent(understanding: QueryUnderstanding | None, terms: set[str]) -> Intent:
    """Intent for a question about a named scheme asked while intake is open."""

    if understanding is not None and understanding.intent in {
        "application_help", "eligibility_navigation",
    }:
        return understanding.intent
    if understanding is None and terms.intersection(APPLICATION_TERMS):
        return "application_help"
    if understanding is None and terms.intersection(ELIGIBILITY_TERMS):
        return "eligibility_navigation"
    return "scheme_explanation"


def _follow_up_intent(
    pending_follow_up: Intent | None,
    reply: str,
    discovery_active: bool,
    legacy_follow_up: bool,
    messages: Sequence[AnyMessage],
    topic: str | None,
) -> tuple[Intent, bool, str | None]:
    """Intent, discovery flag and topic for a short yes or no to an open offer."""

    intent = pending_follow_up or "scheme_discovery"
    if reply in DECLINE_REPLIES:
        intent = "scheme_discovery"
        topic = None
        discovery_active = True
    elif intent in {"scheme_discovery", "eligibility_navigation"}:
        # Resume intake for general eligibility requests from older checkpoints too.
        discovery_active = discovery_active or legacy_follow_up and any(
            BROAD_DISCOVERY.search(message_text(message))
            for message in messages[:-1]
            if getattr(message, "type", None) == "human"
        )
        if discovery_active:
            intent = "scheme_discovery"
    return intent, discovery_active, topic


def _keyword_intent(
    state: OrchestrationState,
    latest_message: str,
    terms: set[str],
    topic: str | None,
    named_scheme: bool,
    broad_request: bool,
    application_resume: bool,
) -> tuple[Intent, bool, bool]:
    """Word rules for when no model reading applies: intent, discovery flag, ask-again flag."""

    discovery_active = state.get("discovery_active", False)
    retry_question = False
    generic_eligibility = not topic and terms <= {
        "eligible", "eligibility", "qualify", "qualification", "government", "welfare",
    }
    asked = state.get("missing_fact") is not None or bool(state.get("awaiting_support_need"))
    is_question = any(mark in latest_message for mark in QUESTION_MARKS)
    if terms.intersection(APPLICATION_TERMS) or application_resume:
        intent = "application_help"
        discovery_active = False
    elif terms.intersection(ELIGIBILITY_TERMS):
        topic_search = bool(topic) and not named_scheme and not terms.intersection(
            EXPLANATION_TERMS | {"this", "that"}
        )
        intent = (
            "scheme_discovery"
            if broad_request or generic_eligibility or topic_search
            else "eligibility_navigation"
        )
        discovery_active = intent == "scheme_discovery"
    elif broad_request:
        intent = "scheme_discovery"
        discovery_active = True
    elif named_scheme:
        intent = "scheme_explanation"
        discovery_active = False
    elif terms.intersection(DISCOVERY_TERMS) or (
        # "Explain" or "meaning" alone is about schemes only after one was looked up.
        state.get("active_query") and terms.intersection(EXPLANATION_TERMS)
    ):
        intent = (
            "scheme_explanation"
            if terms.intersection(EXPLANATION_TERMS) and not broad_request
            else "scheme_discovery"
        )
        discovery_active = intent == "scheme_discovery"
    elif topic or ROMANIZED_SCHEME_WORDS.intersection(romanized_words(latest_message)):
        intent = "scheme_discovery"
        discovery_active = True
    elif (
        len(state.get("messages", [])) > 1 and state.get("active_query") and terms.intersection(FOLLOW_UP_TERMS)
    ):
        intent = "scheme_explanation"
        discovery_active = False
    elif asked and not is_question and (
        len(latest_message.split()) <= MAX_UNREAD_REPLY_WORDS
    ):
        intent = "scheme_discovery" if discovery_active else "eligibility_navigation"
        retry_question = True
    else:
        intent = "out_of_scope"
    return intent, discovery_active, retry_question


class BoundedOrchestrator:
    """Typed, read-only workflow with one allowlisted retrieval capability."""

    tool_allowlist = ("scheme_search",)

    def __init__(
        self,
        model: ChatModel,
        search_service: SchemeSearchService,
        *,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        budgets: OrchestrationBudgets = OrchestrationBudgets(),
        router_model: ChatModel | None = None,
        fallback_model: ChatModel | None = None,
        router_fallback_model: ChatModel | None = None,
        agent_enabled: bool = True,
    ) -> None:
        self._model = model
        self._router_model = router_model
        self._fallback_model = fallback_model
        self._router_fallback_model = router_fallback_model
        self._skip_until: dict[str, float] = {}
        self._search_service = search_service
        self._agent_enabled = agent_enabled
        self._budgets = budgets
        self.graph = self._build_graph(checkpointer)

    def initial_state(
        self,
        *,
        message: str,
        locale: SupportedLocale,
        run_id: str,
        request_id: str | None = None,
    ) -> OrchestrationState:
        stable_request_id = request_id or run_id
        return OrchestrationState(
            messages=[HumanMessage(content=message, id=f"user:{stable_request_id}")],
            locale=locale.value,
            run_id=run_id,
            request_id=stable_request_id,
            steps_remaining=self._budgets.steps,
            tool_calls_remaining=self._budgets.tool_calls,
            budget_exhausted=False,
            evidence=[],
            retrieval_rejected=False,
            rewritten_query=None,
            fact_answered=False,
            response_complete=False,
            chat_kind=None,
            chat_rerouted=False,
            use_agent=False,
            comparison=None,
            trace=[],
        )

    def _named_scheme(self, message: str) -> bool:
        match_name = getattr(self._search_service, "scheme_name_match", None)
        if not match_name or not message:
            return False
        # "Thanks, tell me about PM Kisan": the polite opening would dilute the name.
        opening, *rest = re.split(r"(?<=[,.!।])\s+", message, maxsplit=1)
        if rest and small_talk.classify(opening):
            message = rest[0]
        parts = [message]
        if len(message) > MAX_RETRIEVAL_QUERY_CHARS:
            parts = [part for part in SENTENCE_BREAK.split(message) if part]
        return any(match_name(part[:MAX_RETRIEVAL_QUERY_CHARS]) for part in parts)

    def _compares_named_schemes(self, message: str) -> bool:
        named = getattr(self._search_service, "named_schemes", None)
        if not named or not ASKS_SOMETHING.search(message):
            return False
        return len(named(message[:MAX_RETRIEVAL_QUERY_CHARS])) > 1

    def _asks_broadly(self, message: str) -> bool:
        english = BROAD_DISCOVERY.search(message)
        if english and english.group().isascii():
            return True
        if not (english or BROAD_DISCOVERY_INDIC.search(unicodedata.normalize("NFKC", message))):
            return False
        # "Kanyashree Prakalpa ... কী কী সুবিধা" asks what one scheme gives, not which schemes exist.
        in_full = getattr(self._search_service, "names_scheme_in_full", None)
        return not (in_full and in_full(message[:MAX_RETRIEVAL_QUERY_CHARS]))

    def _search_text(self, message: str) -> str:
        """The part of a long message that says what is being asked."""

        if len(message) <= MAX_RETRIEVAL_QUERY_CHARS:
            return message
        picked = [
            part
            for part in SENTENCE_BREAK.split(message)
            if part and (any(mark in part for mark in QUESTION_MARKS) or self._named_scheme(part))
        ]
        return (" ".join(picked) or message)[-MAX_RETRIEVAL_QUERY_CHARS:]

    def _scheme_sections(
        self,
        scheme_id: str,
        sections: Sequence[str],
        per_section: int | None = None,
    ) -> list[dict[str, object]]:
        load_sections = getattr(self._search_service, "scheme_evidence", None)
        if load_sections is None:
            return []
        options = {"per_section": per_section} if per_section else {}
        return [item.to_dict() for item in load_sections(scheme_id, sections=sections, **options)]

    def before_you_apply(self, state: Mapping[str, object]) -> dict[str, object] | None:
        """The record's own warnings for an answer about one scheme; never sent to the model."""

        evidence = state.get("evidence")
        if state.get("comparison"):
            return None
        if state.get("intent") not in SINGLE_SCHEME_INTENTS or not evidence:
            return None
        return build_before_you_apply(
            self._scheme_sections(str(evidence[0].get("scheme_id", "")), SECTIONS, MAX_SECTION_CHUNKS),
            evidence[0].get("required_documents") or (),
        )

    async def _invoke(
        self,
        role: str,
        primary: ChatModel,
        fallback: ChatModel | None,
        messages: Sequence[AnyMessage],
        *,
        timeout: float | None = None,
    ) -> AnyMessage:
        """Call the primary model, then the backup model once if one is configured."""

        if fallback is None:
            with anyio.fail_after(timeout):
                return await primary.ainvoke(messages)
        if time.monotonic() >= self._skip_until.get(role, 0.0):
            try:
                with anyio.fail_after(timeout):
                    return await primary.ainvoke(messages)
            except Exception as error:
                _log_model_failure(f"Primary {role} model", error)
                if _is_rate_limit(error):
                    wait = _retry_after(error)
                    if wait is None or not wait >= 0:
                        wait = DEFAULT_RETRY_AFTER_SECONDS
                    self._skip_until[role] = time.monotonic() + min(wait, MAX_RETRY_AFTER_SECONDS)
        with anyio.fail_after(timeout):
            return await fallback.ainvoke(messages)

    async def _understand(
        self,
        messages: Sequence[AnyMessage],
        latest_message: str,
        pending_fact: FactKey | None,
    ) -> QueryUnderstanding | None:
        """Ask the model for intent and an English query; deterministic rules remain the fallback."""

        if self._router_model is None:
            return None
        context = [
            f"{getattr(message, 'type', 'message')}: {message_text(message)}"
            for message in messages[-5:-1]
        ]
        payload = json.dumps(
            {
                "recent_conversation": "\n".join(context)[-MAX_ROUTER_CONTEXT_CHARS:],
                "pending_fact": pending_fact,
                "message": (
                    latest_message
                    if len(latest_message) <= ROUTER_HEAD_CHARS + ROUTER_TAIL_CHARS
                    else f"{latest_message[:ROUTER_HEAD_CHARS]} ... {latest_message[-ROUTER_TAIL_CHARS:]}"
                ),
            },
            ensure_ascii=False,
        )
        try:
            response = await self._invoke(
                "router",
                self._router_model,
                self._router_fallback_model,
                [
                    SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                    HumanMessage(content=payload),
                ],
                timeout=ROUTER_TIMEOUT_SECONDS,
            )
        except Exception as error:
            _log_model_failure("Query understanding", error)
            return None
        understanding = understanding_from_text(message_text(response))
        if understanding is None:
            logger.warning("Query understanding returned an invalid payload")
        return understanding

    def _build_graph(
        self,
        checkpointer: BaseCheckpointSaver[Any] | None,
    ):
        builder = StateGraph(OrchestrationState)
        builder.add_node("route", self._route)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("assess", self._assess)
        builder.add_node("ask", self._ask)
        builder.add_node("application", self._application)
        builder.add_node("compose", self._compose)
        builder.add_node("fallback", self._fallback)
        builder.add_node("converse", self._converse)
        builder.add_node("agent", self._agent)
        builder.add_conditional_edges(
            "converse", self._after_converse, {"retrieve": "retrieve", "finish": END},
        )
        builder.add_edge(START, "route")
        builder.add_conditional_edges(
            "agent",
            self._after_agent,
            {
                "finish": END,
                "ask": "ask",
                "retrieve": "retrieve",
                "application": "application",
                "converse": "converse",
                "fallback": "fallback",
            },
        )
        builder.add_conditional_edges(
            "route",
            lambda state: "agent" if state.get("use_agent") else self._after_route(state),
            {
                "agent": "agent",
                "ask": "ask",
                "retrieve": "retrieve",
                "application": "application",
                "converse": "converse",
                "fallback": "fallback",
            },
        )
        builder.add_conditional_edges(
            "retrieve",
            self._after_retrieve,
            {
                "assess": "assess",
                "application": "application",
                "compose": "compose",
                "fallback": "fallback",
            },
        )
        builder.add_conditional_edges(
            "assess",
            self._after_assess,
            {"ask": "ask", "compose": "compose", "fallback": "fallback"},
        )
        builder.add_edge("ask", END)
        builder.add_conditional_edges(
            "application",
            self._after_application,
            {"compose": "compose", "finish": END},
        )
        builder.add_edge("compose", END)
        builder.add_edge("fallback", END)
        return builder.compile(checkpointer=checkpointer)

    async def _route(self, state: OrchestrationState) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        if exhausted:
            return OrchestrationState(
                steps_remaining=remaining,
                budget_exhausted=True,
                intent="out_of_scope",
                trace=_trace(state, "route", "step_budget_exhausted"),
            )

        messages = state.get("messages", [])
        latest_message = latest_human_message(messages)
        terms = set(query_terms(latest_message))
        has_application = isinstance(state.get("application_assistance"), dict)
        application_resume = has_application and is_progress_message(latest_message)
        reply = reply_text(latest_message).replace("\u2019", "'")
        previous_intent = state.get("intent")
        if previous_intent in _CHAT_INTENTS:
            previous_intent = state.get("interrupted_intent")
        legacy_follow_up = "pending_follow_up" not in state
        pending_follow_up = state.get("pending_follow_up")
        # Older checkpoints do not have an explicit continuation field.
        if pending_follow_up is None and "?" in latest_assistant_message(messages):
            if previous_intent in {"eligibility_navigation", "scheme_discovery", "scheme_explanation", "application_help"}:
                pending_follow_up = previous_intent
        pending_fact = state.get("missing_fact")
        awaiting_need = bool(state.get("awaiting_support_need"))
        asked = pending_fact is not None or awaiting_need
        short_reply = reply in CONTINUE_REPLIES | DECLINE_REPLIES or (asked and reply in SKIP_REPLIES)
        answers_fact = answers_pending_fact(latest_message, pending_fact)
        # "Pension" after "what help do you need?" is the answer, though a scheme name has the word.
        in_full = getattr(self._search_service, "names_scheme_in_full", None)
        answers_need = bool(
            awaiting_need
            and len(latest_message.split()) <= 3
            and support_topic(latest_message)
            and not (in_full and in_full(latest_message))
        )
        named_scheme = not (short_reply or answers_need) and self._named_scheme(latest_message)
        broad_request = self._asks_broadly(latest_message)
        is_question = any(mark in latest_message for mark in QUESTION_MARKS)
        # A scheme asked about during intake is a question, even if it mentions the asked detail.
        asks_scheme = (
            asked
            and named_scheme
            and not broad_request
            and not (answers_fact and not is_question and len(latest_message.split()) <= 4)
        )
        if asks_scheme:
            answers_fact = False
        # A plain yes or no to a yes-or-no question is an answer, not a refusal.
        skipped = asked and not answers_fact and reply in SKIP_REPLIES
        kind = small_talk.classify(latest_message)
        # "ok", "no" or a detail is the answer while a question or an offer is open.
        if kind != "crisis" and (
            answers_fact or skipped or application_resume or (short_reply and (asked or pending_follow_up))
        ):
            kind = None
        understanding = None
        if not (kind or answers_fact or short_reply or application_resume):
            understanding = await self._understand(messages, latest_message, pending_fact)

        run_id = state.get("run_id", "unknown")
        known_facts = list(state.get("profile_facts", []))
        stored = {fact.get("key"): fact.get("value") for fact in known_facts}
        stated = {} if short_reply or asks_scheme else _stated_facts(latest_message, run_id)
        # The newest statement wins over a stored one: "Sorry, I live in Kerala".
        updates = {key: value for key, value in stated.items() if key in stored and stored[key] != value}
        corrected = bool(updates)
        if understanding is not None:
            updates.update(_router_facts(understanding, stated, stored))
            if (
                understanding.intent in {"scheme_explanation", "application_help", "eligibility_navigation"}
                and asked
                and not answers_need
                and self._named_scheme(understanding.english_query)
            ):
                asks_scheme = True
            if pending_fact is not None and understanding.intent not in {
                "scheme_explanation", "application_help", "eligibility_navigation",
            }:
                fact_value = normalized_fact_value(pending_fact, understanding.pending_fact_value)
                if fact_value is not None:
                    updates[pending_fact] = fact_value
                    answers_fact = True
        for key, value in updates.items():
            known_facts = [
                fact.to_dict()
                for fact in assert_profile_fact(known_facts, key, value, run_id=run_id)
            ]
        if (
            corrected
            and not answers_fact
            and not named_scheme
            and not is_question
            and previous_intent in {"scheme_discovery", "eligibility_navigation"}
        ):
            answers_fact = True
        topic = (understanding.support_topic if understanding else None) or support_topic(latest_message)
        discovery_active = state.get("discovery_active", False)
        retry_question = False

        # The router may name wordings the lists miss, but never over a visible request.
        if kind is None and understanding is not None and (
            understanding.small_talk == "crisis"
            or (
                understanding.small_talk
                and understanding.intent in _CHAT_INTENTS
                and not (answers_fact or named_scheme or broad_request or stated or topic)
            )
        ):
            kind = understanding.small_talk

        if kind is not None:
            intent: Intent = "greeting" if kind in {"greeting", "thanks", "goodbye"} else "out_of_scope"
        elif asks_scheme:
            intent = _asked_scheme_intent(understanding, terms)
            discovery_active = False
        elif answers_fact or skipped:
            intent = "scheme_discovery" if discovery_active else "eligibility_navigation"
        elif short_reply and pending_fact is not None:
            intent = "scheme_discovery" if discovery_active else "eligibility_navigation"
            retry_question = True
        elif short_reply and (state.get("awaiting_support_need") or pending_follow_up):
            intent, discovery_active, topic = _follow_up_intent(
                pending_follow_up, reply, discovery_active, legacy_follow_up, messages, topic,
            )
        elif discovery_active and topic and state.get("awaiting_support_need"):
            intent = "scheme_discovery"
        elif understanding is not None:
            intent = understanding.intent
            # "Which scholarships fit me?" needs intake. Only a named scheme can be assessed now.
            if (
                intent == "eligibility_navigation"
                and hasattr(self._search_service, "scheme_name_match")
                and not named_scheme
                and not self._named_scheme(understanding.english_query)
            ):
                intent = "scheme_discovery"
            discovery_active = intent == "scheme_discovery"
        else:
            intent, discovery_active, retry_question = _keyword_intent(
                state, latest_message, terms, topic, named_scheme, broad_request, application_resume,
            )
        if intent in _CHAT_INTENTS:
            # Conversation leaves the open question, the offer and the search context as they are.
            chat = OrchestrationState(
                intent=intent,
                chat_kind=kind,
                interrupted_intent=previous_intent,
                application_resume=False,
                next_question=None,
                rewritten_query=None,
                steps_remaining=remaining,
                budget_exhausted=False,
                trace=_trace(
                    state, "route", intent,
                    searchable_terms=len(terms), model_routed=understanding is not None,
                ),
            )
            if updates:
                chat["profile_facts"] = known_facts
            elif stated:
                chat["profile_facts"] = _facts_with_message(latest_message, run_id, known_facts)
            return chat
        declined = list(state.get("declined_facts", []))
        if skipped:
            declined.append(pending_fact if pending_fact is not None else _SUPPORT_NEED)
        volunteered = set(stated) | set(updates) | ({_SUPPORT_NEED} if topic else set())
        declined = list(dict.fromkeys(item for item in declined if item not in volunteered))
        update = OrchestrationState(
            intent=intent,
            declined_facts=declined,
            application_resume=application_resume,
            discovery_active=discovery_active or intent == "scheme_discovery",
            awaiting_support_need=False,
            pending_follow_up=None,
            next_question=None,
            rewritten_query=understanding.english_query or None if understanding else None,
            fact_answered=answers_fact or skipped,
            use_agent=bool(
                self._agent_enabled
                and not (answers_fact or skipped or short_reply or answers_need or application_resume)
                and (
                    (understanding is not None and understanding.complex)
                    or self._compares_named_schemes(latest_message)
                )
            ),
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(
                state,
                "route",
                intent,
                searchable_terms=len(terms),
                model_routed=understanding is not None,
            ),
        )
        if asks_scheme:
            # The open question must not turn words in this one into its answer.
            update["missing_fact"] = None
            update["missing_expected"] = None
            update["eligibility_assessment"] = {}
        if updates:
            update["profile_facts"] = known_facts
        elif stated and intent != "scheme_discovery":
            update["profile_facts"] = _facts_with_message(latest_message, run_id, known_facts)
        if retry_question and pending_fact is not None:
            update["next_question"] = profile_question(SupportedLocale(state["locale"]), pending_fact)
        elif intent == "scheme_discovery":
            continuing = answers_fact or short_reply or skipped or awaiting_need
            discovery_topic = topic or (state.get("discovery_topic") if continuing else None)
            if reply in DECLINE_REPLIES and not skipped:
                discovery_topic = None
            self._plan_intake(state, update, latest_message, known_facts, discovery_topic, continuing)
        elif intent != "eligibility_navigation":
            update["missing_fact"] = None
            update["missing_expected"] = None
            update["eligibility_assessment"] = {}
        return update

    def _plan_intake(
        self,
        state: OrchestrationState,
        update: OrchestrationState,
        latest_message: str,
        known_facts: list[dict[str, object]],
        discovery_topic: str | None,
        continuing: bool,
    ) -> None:
        """Store what discovery has learned and pick the next intake question."""

        facts = extract_profile_facts(
            [latest_message],
            run_id=state.get("run_id", "unknown"),
            existing_facts=known_facts,
            pending_fact=state.get("missing_fact"),
        )
        update["profile_facts"] = [fact.to_dict() for fact in facts]
        known = {fact.key: fact.value for fact in facts if fact.status == "user_asserted"}
        update["discovery_topic"] = discovery_topic
        update["discovery_query"] = (
            state.get("discovery_query", "")
            if continuing
            else update["rewritten_query"] or self._search_text(latest_message)
        )
        update["eligibility_assessment"] = {}
        update["missing_fact"] = None
        update["missing_expected"] = None
        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        if not known.get("state") and "state" not in update["declined_facts"]:
            update["missing_fact"] = "state"
            update["next_question"] = profile_question(locale, "state")
        elif not discovery_topic and _SUPPORT_NEED not in update["declined_facts"]:
            update["awaiting_support_need"] = True
            update["next_question"] = SUPPORT_NEED_QUESTIONS[locale]
        elif not discovery_topic and not known:
            update["next_question"] = NAME_A_NEED_RESPONSES[locale]
        elif "age_years" not in known and "age_years" not in update["declined_facts"]:
            update["missing_fact"] = "age_years"
            update["next_question"] = profile_question(locale, "age_years")

    @staticmethod
    def _after_route(state: OrchestrationState) -> str:
        if state.get("budget_exhausted"):
            return "fallback"
        if state.get("intent") in _CHAT_INTENTS:
            return "converse"
        if state.get("intent") == "application_help" and state.get(
            "application_resume"
        ):
            return "application"
        if state.get("next_question"):
            return "ask"
        return "retrieve"

    async def _agent(self, state: OrchestrationState, writer: StreamWriter) -> OrchestrationState:
        """Let the model read several schemes; any failure leaves the turn to the fixed path."""

        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))

        async def invoke(messages: Sequence[AnyMessage], tools: list[dict[str, object]]) -> AnyMessage:
            return await self._invoke(
                "answer",
                WithTools(self._model, tools),
                WithTools(self._fallback_model, tools) if self._fallback_model else None,
                messages,
            )

        answer = await run_agent(
            invoke,
            self._search_service,
            messages=state.get("messages", []),
            profile_facts=state.get("profile_facts", []),
            declined_facts=state.get("declined_facts", []),
            locale=locale,
            run_id=state.get("run_id", "unknown"),
            emit=writer,
        )
        if answer is None:
            # The same words the run opened with, so the person sees nothing unusual.
            writer({"message": localized_status(locale)})
            return OrchestrationState(use_agent=False, trace=_trace(state, "agent", "fell_back"))
        return OrchestrationState(
            messages=[AIMessage(content=answer.text, id=f"assistant:{state['request_id']}")],
            response_text=answer.text,
            response_complete=True,
            # One of the single-scheme results would contradict or repeat the comparison.
            intent="scheme_explanation",
            comparison=answer.comparison,
            evidence=answer.evidence,
            eligibility_assessment={},
            profile_facts=answer.profile_facts,
            missing_fact=answer.missing_fact,
            missing_expected=answer.missing_expected,
            next_question=None,
            awaiting_support_need=False,
            pending_follow_up=None,
            discovery_active=False,
            active_query=answer.query,
            retrieval_query=answer.query,
            trace=_trace(state, "agent", "answered", tool_runs=answer.tool_runs),
        )

    def _after_agent(self, state: OrchestrationState) -> str:
        return "finish" if state.get("response_complete") else self._after_route(state)

    def _states_scheme_fact(self, reply: str) -> bool:
        if SCHEME_CLAIM.search(reply) or NAMED_SCHEME_MARK.search(reply):
            return True
        if any(word.casefold() not in KINDS_OF_SCHEME for word in WORD_BEFORE_SCHEME.findall(reply)):
            return True
        return any(
            self._named_scheme(sentence) for sentence in SENTENCE_BREAK.split(reply) if sentence
        )

    def _asks_for_help(self, message: str) -> bool:
        return bool(
            support_topic(message)
            or set(query_terms(message)) & (DISCOVERY_TERMS | {"scheme"})
            or self._named_scheme(message)
        )

    async def _converse(self, state: OrchestrationState) -> OrchestrationState:
        """Talk like an assistant; the hand-written reply stands in whenever that is not safe."""

        remaining, exhausted = _consume_step(state)
        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        intent = state.get("intent")
        kind = state.get("chat_kind") or ("greeting" if intent == "greeting" else "off_topic")
        messages = state.get("messages", [])
        text = ""
        # A risk to life always gets the checked wording and helpline numbers.
        if kind != "crisis" and not exhausted:
            history = [
                type(message)(content=message_text(message)[:MAX_CHAT_MESSAGE_CHARS])
                for message in messages[-MAX_CHAT_MESSAGES:]
                if message_text(message)
            ]
            try:
                response = await self._invoke(
                    "answer",
                    self._model,
                    self._fallback_model,
                    [
                        SystemMessage(content=f"{CHAT_SYSTEM_PROMPT}\n{locale_instruction(locale)}"),
                        *history,
                    ],
                    timeout=CHAT_TIMEOUT_SECONDS,
                )
                text = message_text(response)
            except Exception as error:
                _log_model_failure("Conversation", error)
            if text and not written_in_locale(text, locale):
                logger.warning("Conversation reply was in the wrong language")
                text = ""
            if text and self._states_scheme_fact(text):
                logger.warning("Conversation reply stated a scheme fact without evidence")
                text = ""
                if self._asks_for_help(latest_human_message(messages)):
                    return OrchestrationState(
                        intent="scheme_explanation",
                        chat_rerouted=True,
                        discovery_active=False,
                        steps_remaining=remaining,
                        trace=_trace(state, "converse", "rerouted_to_search"),
                    )
        source = "model" if text else "fixed"
        text = text or small_talk.reply(kind, locale)
        question = None
        if kind != "crisis" and state.get("missing_fact"):
            question = profile_question(locale, state["missing_fact"])
        elif kind != "crisis" and state.get("awaiting_support_need"):
            question = SUPPORT_NEED_QUESTIONS[locale]
        text = trim_chat_questions(text, before_question=bool(question))
        if question:
            text = " ".join(filter(None, (text, question)))
        return OrchestrationState(
            messages=[AIMessage(content=text, id=f"assistant:{state['request_id']}")],
            response_text=text,
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(state, "converse", str(intent), source=source),
        )

    @staticmethod
    def _after_converse(state: OrchestrationState) -> str:
        return "retrieve" if state.get("chat_rerouted") else "finish"

    async def _retrieve(self, state: OrchestrationState, writer: StreamWriter) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        tool_calls_remaining = state.get(
            "tool_calls_remaining",
            DEFAULT_TOOL_CALL_BUDGET,
        )
        if exhausted or tool_calls_remaining <= 0:
            return OrchestrationState(
                steps_remaining=remaining,
                tool_calls_remaining=max(tool_calls_remaining, 0),
                budget_exhausted=True,
                evidence=[],
                retrieval_rejected=True,
                trace=_trace(state, "retrieve", "budget_exhausted"),
            )

        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        writer({"stage": "searching", "message": localized_status(locale, "searching")})
        latest_message = latest_human_message(state.get("messages", []))
        known = {
            fact.get("key"): fact.get("value")
            for fact in state.get("profile_facts", [])
            if fact.get("status") == "user_asserted"
        }
        filters = None
        topic = state.get("discovery_topic") if state.get("discovery_active") else None
        query_anchor = state.get("active_query") or state.get("retrieval_query")
        without_need = (
            state.get("intent") == "scheme_discovery"
            and _SUPPORT_NEED in state.get("declined_facts", [])
        )
        if topic or without_need:
            audiences = [
                word
                for key, word in (
                    ("is_student", "student"), ("is_farmer", "farmer"),
                    ("is_woman", "woman"), ("has_disability", "disability"),
                )
                if without_need and known.get(key) is True
            ]
            query = " ".join(str(part) for part in (
                state.get("discovery_query", ""), topic, *audiences, known.get("state", ""),
            ) if part)[-MAX_RETRIEVAL_QUERY_CHARS:]
            states = (known["state"],) if isinstance(known.get("state"), str) else ()
            if topic or states:
                filters = SearchFilters(
                    states=states,
                    topic_terms=tuple(sorted(SUPPORT_TOPICS[topic])) if topic else (),
                )
        elif query_anchor and (
            reply_text(latest_message) in CONTINUE_REPLIES
            or state.get("fact_answered")
            or answers_pending_fact(latest_message, state.get("missing_fact"))
        ):
            query = query_anchor
        elif state.get("rewritten_query"):
            query = str(state["rewritten_query"])
        elif query_anchor and set(query_terms(latest_message)) & {"this", "that", "more", "else"}:
            query = f"{query_anchor} {latest_message}"[-MAX_RETRIEVAL_QUERY_CHARS:]
        elif reply_text(latest_message) in CONTINUE_REPLIES:
            query = recent_human_query(state.get("messages", []))
        else:
            query = self._search_text(latest_message)
        response: SearchResponse = await anyio.to_thread.run_sync(
            partial(self._search_service.search, query, **({"filters": filters} if filters else {}))
        )
        evidence = [item.to_dict() for item in response.evidence]
        if topic:
            matching_ids = {
                item.scheme_id
                for item in response.evidence
                if SUPPORT_TOPICS[topic].intersection(query_terms(
                    " ".join((item.scheme_name, *item.categories))
                ))
            }
            evidence = [item for item in evidence if item.get("scheme_id") in matching_ids]
        return OrchestrationState(
            retrieval_query=query,
            active_query=query,
            evidence=evidence,
            retrieval_rejected=response.rejected or not evidence,
            steps_remaining=remaining,
            tool_calls_remaining=tool_calls_remaining - 1,
            budget_exhausted=False,
            trace=_trace(
                state,
                "retrieve",
                "rejected" if response.rejected or not evidence else "evidence_found",
                evidence_count=len(evidence),
                vector_degraded=response.vector_degraded,
            ),
        )

    @staticmethod
    def _after_retrieve(state: OrchestrationState) -> str:
        if state.get("budget_exhausted") or state.get("retrieval_rejected"):
            return "fallback"
        if not state.get("evidence"):
            return "fallback"
        if state.get("intent") in {"eligibility_navigation", "scheme_discovery"}:
            return "assess"
        if state.get("intent") == "application_help":
            return "application"
        return "compose"

    async def _assess(self, state: OrchestrationState) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        if exhausted:
            return OrchestrationState(
                steps_remaining=remaining,
                budget_exhausted=True,
                trace=_trace(state, "assess", "step_budget_exhausted"),
            )

        pending_fact = state.get("missing_fact")
        facts = extract_profile_facts(
            [latest_human_message(state.get("messages", []))],
            run_id=state.get("run_id", "unknown"),
            existing_facts=state.get("profile_facts", []),
            pending_fact=pending_fact,
        )
        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        evidence = state.get("evidence", [])
        scheme_ids = list(dict.fromkeys(str(item.get("scheme_id", "")) for item in evidence))
        if state.get("intent") == "eligibility_navigation":
            scheme_ids = scheme_ids[:1]
        else:
            scheme_ids = scheme_ids[:MAX_ASSESSED_SCHEMES]

        declined = frozenset(state.get("declined_facts", [])) - {_SUPPORT_NEED}
        assessed: list[tuple[EligibilityAssessment, list[dict[str, object]]]] = []
        for scheme_id in scheme_ids:
            retrieved = [item for item in evidence if item.get("scheme_id") == scheme_id]
            # Rules are read from the whole section, not only the chunks that ranked.
            bundle = _merged_evidence(
                retrieved,
                [
                    *self._scheme_sections(
                        scheme_id, ("eligibility", "exclusions"), RULE_CHUNKS_PER_SECTION,
                    ),
                    *self._scheme_sections(scheme_id, ("benefits",)),
                ],
            )
            assessed.append((
                assess_eligibility(bundle, facts, locale=locale, declined_facts=declined),
                bundle,
            ))
        other_group = self._other_group_schemes(state, assessed) if (
            state.get("intent") == "scheme_discovery"
        ) else set()
        assessed.sort(key=lambda entry: (entry[0].scheme_id in other_group, assessment_rank(entry[0])))
        assessment, _ = assessed[0]
        viable = [entry for entry in assessed if entry[0].level != "unlikely"]
        presented = (viable or assessed[:1])[:MAX_PRESENTED_SCHEMES]
        payload = assessment.to_dict()
        payload["alternatives"] = [
            {
                "scheme_id": entry[0].scheme_id,
                "scheme_name": entry[0].scheme_name,
                "level": entry[0].level,
            }
            for entry in assessed[1:]
        ]
        return OrchestrationState(
            profile_facts=[fact.to_dict() for fact in facts],
            eligibility_assessment=payload,
            evidence=[item for entry in presented for item in entry[1]],
            missing_fact=assessment.missing_fact,
            missing_expected=assessment.missing_expected,
            next_question=assessment.next_question,
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(
                state,
                "assess",
                assessment.level,
                criteria_count=len(assessment.criteria),
                schemes_assessed=len(assessed),
                question_selected=assessment.next_question is not None,
            ),
        )

    def _other_group_schemes(
        self,
        state: OrchestrationState,
        assessed: Sequence[tuple[EligibilityAssessment, list[dict[str, object]]]],
    ) -> set[str | None]:
        """Schemes for one group the person never mentioned; they are listed after the open ones."""

        messages = state.get("messages", [])
        said = " ".join((
            *(message_text(item) for item in messages if getattr(item, "type", None) == "human"),
            str(state.get("discovery_query", "")),
        ))
        match_name = getattr(self._search_service, "scheme_name_match", None)
        latest = latest_human_message(messages)[:MAX_RETRIEVAL_QUERY_CHARS]
        named = match_name(latest) if match_name else None
        return {
            assessment.scheme_id
            for assessment, bundle in assessed
            if (named is None or assessment.scheme_id != named.scheme_id)
            and restricted_to_other_group(
                assessment.scheme_name or "",
                "\n".join(
                    str(item.get("supporting_text", ""))
                    for item in bundle if item.get("section") == "eligibility"
                ),
                said,
            )
        }

    @staticmethod
    def _after_assess(state: OrchestrationState) -> str:
        if state.get("budget_exhausted"):
            return "fallback"
        if state.get("next_question"):
            return "ask"
        return "compose"

    async def _ask(self, state: OrchestrationState) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        question = state.get("next_question")
        if exhausted or not question:
            return await self._fallback(
                OrchestrationState(
                    **{
                        **state,
                        "steps_remaining": remaining,
                        "budget_exhausted": exhausted,
                    }
                )
            )
        return OrchestrationState(
            messages=[AIMessage(content=question, id=f"assistant:{state['request_id']}")],
            response_text=question,
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(
                state,
                "ask",
                "one_missing_fact",
                fact_key=str(state.get("missing_fact", "unknown")),
            ),
        )

    @staticmethod
    def _after_application(state: OrchestrationState) -> str:
        return "finish" if state.get("response_complete") else "compose"

    async def _application(self, state: OrchestrationState) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        if exhausted:
            return OrchestrationState(
                steps_remaining=remaining,
                budget_exhausted=True,
                trace=_trace(state, "application", "step_budget_exhausted"),
            )
        existing_assistance = state.get("application_assistance", {})
        existing_checklist = (
            existing_assistance.get("checklist")
            if isinstance(existing_assistance, dict)
            else None
        )
        resuming = bool(state.get("application_resume")) and isinstance(existing_checklist, dict)
        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        if resuming:
            result = resume_application_assistance(
                existing_checklist,
                latest_human_message(state.get("messages", [])),
                locale=locale,
            )
        elif not state.get("evidence"):
            return OrchestrationState(
                steps_remaining=remaining,
                budget_exhausted=False,
                retrieval_rejected=True,
                trace=_trace(state, "application", "missing_evidence"),
            )
        else:
            evidence = state.get("evidence", [])
            # Steps and document advice must come from the whole scheme record.
            evidence = _merged_evidence(
                evidence,
                self._scheme_sections(
                    str(evidence[0].get("scheme_id", "")),
                    ("application", "faqs"),
                ),
            )
            result = prepare_application_assistance(
                evidence,
                latest_human_message(state.get("messages", [])),
                existing=(existing_checklist if isinstance(existing_checklist, dict) else None),
                eligibility=(
                    state.get("eligibility_assessment")
                    if isinstance(state.get("eligibility_assessment"), dict)
                    else None
                ),
                locale=locale,
            )
        payload = result.to_dict()
        update = OrchestrationState()
        if resuming and result.progress_updated and not result.action_blocked:
            # A tick on a checklist has one correct reply, so it needs no model call.
            response_text = PROGRESS_RESPONSES[locale].format(
                done=result.checklist.completed_count,
                total=result.checklist.total_completable,
            )
            update = OrchestrationState(
                messages=[AIMessage(content=response_text, id=f"assistant:{state['request_id']}")],
                response_text=response_text,
                response_complete=True,
            )
        return OrchestrationState(
            **update,
            application_assistance=payload,
            evidence=evidence if not resuming else state.get("evidence", []),
            missing_fact=None,
            missing_expected=None,
            next_question=None,
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(
                state,
                "application",
                "action_blocked" if result.action_blocked else "checklist_ready",
                completed_count=result.checklist.completed_count,
                total_completable=result.checklist.total_completable,
                progress_updated=result.progress_updated,
            ),
        )

    async def _compose(self, state: OrchestrationState) -> OrchestrationState:
        remaining, exhausted = _consume_step(state)
        if exhausted:
            return await self._fallback(
                OrchestrationState(
                    **{
                        **state,
                        "steps_remaining": remaining,
                        "budget_exhausted": True,
                    }
                )
            )

        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        if state.get("chat_rerouted"):
            # The turn's one writer call is spent, so the record is shown as it is.
            return self._evidence_only(state, remaining, "chat_rejected")
        request = composer_request(state)
        prompt_messages: list[AnyMessage] = []
        response_text = ""
        try:
            prompt_messages = [
                SystemMessage(
                    content=f"{COMPOSER_SYSTEM_PROMPT}\n{locale_instruction(locale)}"
                ),
                HumanMessage(content=request),
            ]
            response_text = await self._written_answer(prompt_messages, locale, state.get("evidence", []))
        except Exception as error:
            # The evidence is still useful to the citizen when the model is unavailable.
            # A draft that was waiting on its correction must not survive this failure.
            _log_model_failure("Composer", error)
            response_text = ""
        if not response_text:
            return self._evidence_only(state, remaining, "model_unavailable")
        texts = grounding_texts(state)
        unsupported = unsupported_figures(response_text, texts)
        if unsupported:
            logger.warning("Composer output failed grounding figures=%d", len(unsupported))
            return self._evidence_only(state, remaining, "unsupported_figures")
        unknown_urls = urls(response_text) - urls("\n".join(texts))
        if unknown_urls:
            logger.warning("Composer output failed grounding urls=%d", len(unknown_urls))
            return self._evidence_only(state, remaining, "unsupported_url")
        response_text = single_question(response_text)
        return OrchestrationState(
            messages=[AIMessage(content=response_text, id=f"assistant:{state['request_id']}")],
            response_text=response_text,
            pending_follow_up=(
                state.get("intent") if any(mark in response_text for mark in QUESTION_MARKS) else None
            ),
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(state, "compose", "response_created"),
        )

    async def _written_answer(
        self,
        prompt_messages: Sequence[AnyMessage],
        locale: SupportedLocale,
        evidence: Sequence[Mapping[str, object]],
    ) -> str:
        """The writer's reply in the person's language, or "" if it will not use it."""

        response = await self._invoke(
            "answer", self._model, self._fallback_model, prompt_messages,
        )
        response_text = message_text(response)
        scheme_names = list(dict.fromkeys(
            str(item.get("scheme_name", "")) for item in evidence
        ))
        if response_text and not written_in_locale(response_text, locale, scheme_names):
            # Models sometimes drift to English. One correction is the whole budget.
            response = await self._invoke(
                "answer",
                self._model,
                self._fallback_model,
                [
                    *prompt_messages,
                    AIMessage(content=response_text),
                    HumanMessage(
                        content=f"Rewrite your answer entirely in {LOCALE_NAMES[locale]}."
                    ),
                ],
            )
            response_text = message_text(response)
            if not written_in_locale(response_text, locale, scheme_names):
                logger.warning("Composer output stayed in the wrong language")
                response_text = ""
        return response_text

    def _evidence_only(
        self,
        state: OrchestrationState,
        remaining: int,
        reason: str,
    ) -> OrchestrationState:
        """Show the retrieved sources when a generated summary cannot be trusted."""

        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        evidence = state.get("evidence", [])
        if evidence:
            scheme = str(evidence[0].get("scheme_name", ""))
        else:
            assistance = state.get("application_assistance", {})
            checklist = assistance.get("checklist", {}) if isinstance(assistance, dict) else {}
            scheme = str(checklist.get("scheme_name", "")) if isinstance(checklist, dict) else ""
        quote = self._extract(state, evidence) if scheme and evidence else ""
        if quote:
            response_text = f"{RECORD_TEXT_RESPONSES[locale].format(scheme=scheme)}\n\n{quote}"
        elif scheme:
            response_text = EVIDENCE_ONLY_RESPONSES[locale].format(scheme=scheme)
        else:
            response_text = NO_MATCH_RESPONSES[locale]
        return OrchestrationState(
            messages=[AIMessage(content=response_text, id=f"assistant:{state['request_id']}")],
            response_text=response_text,
            pending_follow_up=None,
            steps_remaining=remaining,
            budget_exhausted=False,
            trace=_trace(state, "compose", reason),
        )

    def _extract(
        self,
        state: OrchestrationState,
        evidence: Sequence[Mapping[str, object]],
    ) -> str:
        """Quote the section of the first scheme that fits the question."""

        terms = set(query_terms(" ".join((
            latest_human_message(state.get("messages", [])),
            str(state.get("rewritten_query") or ""),
        ))))
        if state.get("intent") == "application_help" or terms & {"apply", "application"}:
            wanted = "application"
        elif state.get("intent") == "eligibility_navigation" or terms & ELIGIBILITY_TERMS:
            wanted = "eligibility"
        elif terms & {"benefit"}:
            wanted = "benefits"
        else:
            wanted = "overview"
        scheme_id = str(evidence[0].get("scheme_id", ""))
        items = [
            *self._scheme_sections(scheme_id, tuple(dict.fromkeys((wanted, "overview")))),
            *(item for item in evidence if str(item.get("scheme_id", "")) == scheme_id),
        ]
        # Out of their heading, exclusions read as benefits and FAQs read as questions to the user.
        items = [item for item in items if item.get("section") not in {"exclusions", "faqs"}]
        items.sort(key=lambda item: (item.get("section") != wanted, item.get("section") != "overview"))
        for item in items:
            quote = quoted_sentences(str(item.get("supporting_text", "")))
            if quote:
                return quote
        return ""

    async def _fallback(self, state: OrchestrationState) -> OrchestrationState:
        remaining, _ = _consume_step(state)
        locale = SupportedLocale(state.get("locale", SupportedLocale.ENGLISH.value))
        if state.get("intent") == "greeting":
            response_text = small_talk.reply("greeting", locale)
            outcome = "greeting"
        elif state.get("intent") == "out_of_scope" and not state.get(
            "retrieval_rejected"
        ):
            response_text = small_talk.reply("off_topic", locale)
            outcome = "out_of_scope"
        else:
            response_text = NO_MATCH_RESPONSES[locale]
            outcome = "no_reliable_evidence"
        return OrchestrationState(
            messages=[AIMessage(content=response_text, id=f"assistant:{state['request_id']}")],
            response_text=response_text,
            evidence=[],
            eligibility_assessment={},
            pending_follow_up=None,
            steps_remaining=max(remaining, 0),
            trace=_trace(state, "fallback", outcome),
        )
