"""Groq clients, the provider chain and its fallbacks."""

from dataclasses import dataclass
from functools import partial

from langchain_groq import ChatGroq

from provider_io import (
    ANSWER_ATTEMPT_SECONDS,
    ANSWER_FIRST_ATTEMPT_SECONDS,
    ROUTER_ATTEMPT_SECONDS,
    ProviderIOSettings,
    chain_models,
    http_model,
)

ANSWER_MAX_TOKENS = 900
ROUTER_MAX_TOKENS = 400


@dataclass(frozen=True)
class ModelClients:
    llm: object
    router_llm: object
    fallback_options: dict[str, object]
    writer_model_name: str
    router_model_name: str
    writer_fallback: str | None
    router_fallback: str | None


def groq_client(
    provider_io_settings: ProviderIOSettings, model: str, *, max_tokens: int, max_retries: int = 1,
) -> ChatGroq:
    # Reasoning models spend tokens on hidden thinking, which counts against rate limits.
    options = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    return ChatGroq(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        timeout=provider_io_settings.model_timeout_seconds,
        max_retries=max_retries,
        **options,
    )


def fallback_for(provider_io_settings: ProviderIOSettings, primary: str) -> str | None:
    fallback = provider_io_settings.groq_fallback_model
    return fallback if fallback and fallback != primary else None


def router_client(provider_io_settings: ProviderIOSettings, model: str, *, max_retries: int = 1):
    return groq_client(
        provider_io_settings, model, max_tokens=ROUTER_MAX_TOKENS, max_retries=max_retries,
    ).bind(response_format={"type": "json_object"})


def model_chain(
    provider_io_settings: ProviderIOSettings,
    active_providers: tuple[str, ...],
    provider_rests: dict,
    *,
    router: bool,
):
    """The configured providers in order, as one model."""

    groq_only = active_providers == ("groq",)
    entries = []
    model_ids = {}
    for provider in active_providers:
        model, router_model = provider_io_settings.models_for(provider)
        name = router_model if router else model
        model_ids[provider] = name
        if provider != "groq":
            entries.append((provider, http_model(
                provider_io_settings, provider, name,
                max_tokens=ROUTER_MAX_TOKENS if router else ANSWER_MAX_TOKENS,
                json_mode=router,
            )))
            continue
        fallback = fallback_for(provider_io_settings, name)
        # A model with something after it does not retry, so the switch is immediate.
        retries = 0 if fallback or not groq_only else 1
        build = (
            partial(router_client, provider_io_settings) if router
            else partial(groq_client, provider_io_settings, max_tokens=ANSWER_MAX_TOKENS)
        )
        entries.append(("groq", build(name, max_retries=retries)))
        # With Groq alone the orchestrator calls the backup, as it always has.
        if fallback and not groq_only:
            entries.append(("groq-fallback", build(fallback, max_retries=0)))
            model_ids["groq-fallback"] = fallback
    model_timeout = provider_io_settings.model_timeout_seconds
    return chain_models(
        entries,
        attempt_timeout=(
            ROUTER_ATTEMPT_SECONDS if router else min(ANSWER_FIRST_ATTEMPT_SECONDS, model_timeout)
        ),
        # The router's last attempt has whatever the orchestrator's own limit leaves.
        last_timeout=None if router else min(ANSWER_ATTEMPT_SECONDS, model_timeout),
        rests=provider_rests,
        model_ids=model_ids,
    )


def build_model_clients(provider_io_settings: ProviderIOSettings) -> ModelClients:
    active_providers = provider_io_settings.active_providers()
    groq_only = active_providers == ("groq",)
    # Shared by both chains, so one hang does not cost time twice in a turn.
    provider_rests: dict = {}

    writer_model_name, router_model_name = provider_io_settings.models_for(active_providers[0])
    writer_fallback = router_fallback = None
    if "groq" in active_providers:
        writer_fallback = fallback_for(provider_io_settings, provider_io_settings.groq_model)
        router_fallback = fallback_for(provider_io_settings, provider_io_settings.groq_router_model)

    llm = model_chain(provider_io_settings, active_providers, provider_rests, router=False)
    router_llm = model_chain(provider_io_settings, active_providers, provider_rests, router=True)

    fallback_options: dict[str, object] = {}
    if groq_only and writer_fallback:
        fallback_options["fallback_model"] = groq_client(
            provider_io_settings, writer_fallback, max_tokens=ANSWER_MAX_TOKENS,
        )
    if groq_only and router_fallback:
        fallback_options["router_fallback_model"] = router_client(provider_io_settings, router_fallback)

    return ModelClients(
        llm=llm,
        router_llm=router_llm,
        fallback_options=fallback_options,
        writer_model_name=writer_model_name,
        router_model_name=router_model_name,
        writer_fallback=writer_fallback,
        router_fallback=router_fallback,
    )
