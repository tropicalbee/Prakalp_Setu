import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Annotated, Sequence

import anyio
import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from dotenv import load_dotenv

# Rate Limiting (SlowAPI)
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi.responses import StreamingResponse, JSONResponse

# Database & Tools
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

# The AI Brain & Agent Framework
from langchain_groq import ChatGroq
from conversation_state import (
    ConversationAuthorizationError,
    ConversationBusyError,
    ConversationStore,
    IdempotencyConflictError,
    SqliteCheckpointSaver,
    SqliteDatabase,
    run_periodically,
)
from application_assistance import set_item_completed
from provider_io import (
    ANSWER_ATTEMPT_SECONDS,
    ANSWER_FIRST_ATTEMPT_SECONDS,
    ROUTER_ATTEMPT_SECONDS,
    ProviderIOSettings,
    chain_models,
    http_model,
    ProviderInputError,
    SpeechProviderError,
    SpeechTranscriptionClient,
    read_validated_audio,
)
from api_contracts import (
    AnonymousSessionRequest,
    application_result,
    ChatRequest,
    StorageConsent,
    StatusStage,
    SupportedLocale,
    encode_sse,
    eligibility_result,
    final_response_text,
    localized_error,
    localized_status,
    retrieval_sources,
)
from orchestration import BoundedOrchestrator
from privacy import PrivacySettings, redact_sensitive_text
from retrieval import (
    Reranker,
    SchemeSearchService,
    VectorCandidate,
)
from scheme_ingestion import (
    build_chunks,
    embedding_is_multilingual,
    embedding_options,
    index_version,
    load_runtime_index_config,
    load_schemes,
    select_runtime_index_path,
)
from session_security import (
    SessionAuthenticationError,
    SessionIdentity,
    SecurityHeadersMiddleware,
    SessionSigner,
    configured_cors_origins,
    resume_cookie_samesite,
    resume_origin_allowed,
)

# 1. Setup Environment and API
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("prakalp_setu")
production_mode = os.getenv("APP_ENV", "").strip().lower() in {"prod", "production"}
provider_io_settings = ProviderIOSettings.from_environment()
privacy_settings = PrivacySettings.from_environment()
project_root = Path(__file__).resolve().parent
conversation_database_path = Path(os.getenv("CONVERSATION_DB_PATH", "data/prakalp_setu.sqlite3"))
if not conversation_database_path.is_absolute():
    conversation_database_path = project_root / conversation_database_path
state_database = SqliteDatabase.from_path(conversation_database_path)
session_signer = SessionSigner.from_environment(
    development_key_factory=state_database.session_signing_key,
)
RESUME_COOKIE_SAMESITE = resume_cookie_samesite()
PURGE_INTERVAL_SECONDS = 15 * 60


@asynccontextmanager
async def lifespan(application: FastAPI):
    async with httpx.AsyncClient(follow_redirects=False) as provider_http_client:
        application.state.provider_http_client = provider_http_client
        purge_task = asyncio.create_task(
            run_periodically(purge_expired_conversations, PURGE_INTERVAL_SECONDS)
        )
        try:
            yield
        finally:
            purge_task.cancel()
            with suppress(asyncio.CancelledError):
                await purge_task
            state_database.close()


app = FastAPI(
    lifespan=lifespan,
    docs_url=None if production_mode else "/docs",
    redoc_url=None if production_mode else "/redoc",
    openapi_url=None if production_mode else "/openapi.json",
)


def rate_limit_key(request: Request) -> str:
    """Limit each session, so people behind one network do not share a quota."""

    try:
        identity = session_signer.authenticate_header(request.headers.get("Authorization"))
    except SessionAuthenticationError:
        return get_remote_address(request)
    return f"session:{identity.owner_id}"


# A one-question-at-a-time intake takes several quick replies, so a chat limit
# must allow a normal conversation while still stopping automated abuse.
CHAT_RATE_LIMIT = os.getenv("CHAT_RATE_LIMIT", "30/minute")
TRANSCRIBE_RATE_LIMIT = os.getenv("TRANSCRIBE_RATE_LIMIT", "10/minute")
SESSION_CREATE_RATE_LIMIT = os.getenv("SESSION_CREATE_RATE_LIMIT", "60/minute")
RATE_LIMIT_RETRY_SECONDS = 60

# 2. Setup Rate Limiter
limiter = Limiter(
    key_func=rate_limit_key,
    storage_uri=os.getenv("RATE_LIMIT_STORAGE_URI", "memory://"),
)
app.state.limiter = limiter

# Custom Rate Limit Error Message
@app.exception_handler(RateLimitExceeded)
async def custom_rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many requests.", "retry_after": RATE_LIMIT_RETRY_SECONDS},
        headers={"Retry-After": str(RATE_LIMIT_RETRY_SECONDS)},
    )

MULTIPART_OVERHEAD_BYTES = 64 * 1024


# FastAPI reads the whole form before an endpoint runs, so the size check belongs here.
# It sits inside the CORS layer, so the browser can read the rejection.
@app.middleware("http")
async def reject_oversized_audio(request: Request, call_next):
    declared_length = request.headers.get("Content-Length", "")
    if request.url.path == "/transcribe" and declared_length.isdigit() and (
        int(declared_length) > provider_io_settings.audio_max_bytes + MULTIPART_OVERHEAD_BYTES
    ):
        return JSONResponse(status_code=413, content={"detail": "Audio upload is too large."})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=list(configured_cors_origins()),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["Retry-After"],
)
# Added last so it is outermost and also covers CORS preflights and rejections.
app.add_middleware(SecurityHeadersMiddleware, production=production_mode)

logger.info("Booting Prakalp Setu with streaming and rate limiting")

async def purge_expired_conversations() -> None:
    await conversation_store.apurge_expired()


# 4. Connect the Scheme Index
conversation_store = ConversationStore(
    state_database,
    run_lease_seconds=provider_io_settings.chat_run_timeout_seconds + 30,
)
checkpoint_saver = SqliteCheckpointSaver(state_database)
legacy_index_path = project_root / "scheme_db"
scheme_records, scheme_validation = load_schemes(project_root / "ultimate_schemes.json")
dataset_index_version = index_version(
    scheme_records,
    scheme_id_aliases=scheme_validation.scheme_id_aliases,
)
configured_index_path = select_runtime_index_path(
    os.getenv("SCHEME_DB_PATH"),
    project_root=project_root,
    expected_version=dataset_index_version,
    legacy_index_path=legacy_index_path,
)
index_config = load_runtime_index_config(
    configured_index_path,
    legacy_index_path=legacy_index_path,
)
embeddings = HuggingFaceEmbeddings(**embedding_options(index_config.embedding_model))
vectorstore = Chroma(
    collection_name=index_config.collection_name,
    persist_directory=str(index_config.index_path),
    embedding_function=embeddings,
    create_collection_if_not_exists=False,
)
if (
    index_config.expected_document_count is not None
    and vectorstore._collection.count() != index_config.expected_document_count
):
    raise RuntimeError("scheme index document count does not match its manifest")
# The legacy index stores no scheme identity, so its hits can never be cited.
vector_search_enabled = index_config.expected_document_count is not None
active_index_name = index_config.index_path.name
logger.info(
    "Scheme index selected index=%s hybrid=%s",
    active_index_name,
    vector_search_enabled,
)
if not vector_search_enabled:
    logger.warning(
        "Vector search is off: index %s has no manifest. Build %s with rebuild_db.py --build.",
        active_index_name,
        dataset_index_version,
    )


def vector_search(query: str, limit: int) -> tuple[VectorCandidate, ...]:
    matches = vectorstore.similarity_search_with_relevance_scores(query, k=limit)
    return tuple(
        VectorCandidate(
            page_content=document.page_content,
            metadata=document.metadata,
            relevance_score=float(score),
        )
        for document, score in matches
    )


def load_reranker(model_name: str) -> Reranker | None:
    """Search keeps working without the reranker, so a missing model only logs a warning."""

    if not model_name:
        return None
    try:
        cross_encoder = CrossEncoder(model_name, local_files_only=True)
    except Exception:
        logger.warning("Reranker is off: model %s could not be loaded.", model_name)
        return None

    def rerank(query: str, passages: Sequence[str]) -> Sequence[float]:
        return cross_encoder.predict(
            [(query, passage) for passage in passages],
            show_progress_bar=False,
        )

    return rerank


reranker_model = os.getenv("RERANKER_MODEL", "").strip()
reranker = load_reranker(reranker_model)
search_chunks = build_chunks(
    scheme_records,
    scheme_id_aliases=scheme_validation.alias_map,
)
scheme_search_service = SchemeSearchService(
    search_chunks,
    vector_search=vector_search if vector_search_enabled else None,
    reranker=reranker,
    multilingual_vectors=embedding_is_multilingual(index_config.embedding_model),
)


def groq_client(model: str, *, max_tokens: int, max_retries: int = 1) -> ChatGroq:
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


def fallback_for(primary: str) -> str | None:
    fallback = provider_io_settings.groq_fallback_model
    return fallback if fallback and fallback != primary else None


def router_client(model: str, *, max_retries: int = 1):
    return groq_client(model, max_tokens=ROUTER_MAX_TOKENS, max_retries=max_retries).bind(
        response_format={"type": "json_object"}
    )


ANSWER_MAX_TOKENS = 900
ROUTER_MAX_TOKENS = 400
active_providers = provider_io_settings.active_providers()
groq_only = active_providers == ("groq",)


# Shared by both chains, so one hang does not cost time twice in a turn.
provider_rests: dict = {}


def model_chain(*, router: bool):
    """The configured providers in order, as one model."""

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
        fallback = fallback_for(name)
        # A model with something after it does not retry, so the switch is immediate.
        retries = 0 if fallback or not groq_only else 1
        build = router_client if router else partial(groq_client, max_tokens=ANSWER_MAX_TOKENS)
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


writer_model_name, router_model_name = provider_io_settings.models_for(active_providers[0])
writer_fallback = router_fallback = None
if "groq" in active_providers:
    writer_fallback = fallback_for(provider_io_settings.groq_model)
    router_fallback = fallback_for(provider_io_settings.groq_router_model)

llm = model_chain(router=False)
router_llm = model_chain(router=True)

fallback_options: dict[str, object] = {}
if groq_only and writer_fallback:
    fallback_options["fallback_model"] = groq_client(writer_fallback, max_tokens=ANSWER_MAX_TOKENS)
if groq_only and router_fallback:
    fallback_options["router_fallback_model"] = router_client(router_fallback)


orchestrator = BoundedOrchestrator(
    llm,
    scheme_search_service,
    checkpointer=checkpoint_saver,
    router_model=router_llm,
    **fallback_options,
)

class ChecklistItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1, max_length=64)
    completed: bool
    locale: SupportedLocale


class AnonymousSessionResponse(BaseModel):
    conversation_id: str
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    storage_consent: StorageConsent
    data_expires_at: datetime


def require_session(request: Request) -> SessionIdentity:
    try:
        return session_signer.authenticate_header(request.headers.get("Authorization"))
    except SessionAuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Valid session credentials are required.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


SessionDependency = Annotated[SessionIdentity, Depends(require_session)]


@app.get("/health")
async def health() -> dict[str, object]:
    """Report readiness without exposing configuration values."""

    return {
        "status": "ok",
        "index": active_index_name,
        "hybrid_search": vector_search_enabled,
        "reranker": reranker_model if reranker is not None else None,
        "documents": len(search_chunks),
        "answer_model": writer_model_name,
        "router_model": router_model_name,
        "fallback_model": writer_fallback or router_fallback,
        "providers": provider_io_settings.describe_providers(),
    }


async def authorize_conversation(
    identity: SessionIdentity,
    conversation_id: str,
) -> None:
    try:
        session_signer.authorize_conversation(identity, conversation_id)
        await conversation_store.aauthorize(conversation_id, identity.owner_id)
    except (SessionAuthenticationError, ConversationAuthorizationError) as exc:
        raise HTTPException(
            status_code=403,
            detail="This session cannot access the requested conversation.",
        ) from exc


@app.post("/sessions/anonymous", response_model=AnonymousSessionResponse, status_code=201)
@limiter.limit(SESSION_CREATE_RATE_LIMIT, key_func=get_remote_address)
async def create_anonymous_session(
    body: AnonymousSessionRequest,
    request: Request,
    response: Response,
) -> AnonymousSessionResponse:
    issued_session = session_signer.issue()
    now = datetime.now(timezone.utc).timestamp()
    if body.storage_consent == StorageConsent.PERSISTENT:
        retention_days = (
            body.retention_days
            or privacy_settings.default_persistent_retention_days
        )
        if retention_days > privacy_settings.max_retention_days:
            raise HTTPException(
                status_code=422,
                detail="Requested retention exceeds the configured maximum.",
            )
        data_expires_at = now + retention_days * 86400
    else:
        retention_days = None
        data_expires_at = now + privacy_settings.session_retention_hours * 3600
    await conversation_store.aregister_conversation(
        issued_session.identity.conversation_id,
        issued_session.identity.owner_id,
        body.storage_consent.value,
        retention_days,
        data_expires_at,
    )
    response.headers["Cache-Control"] = "no-store"
    resume_session = session_signer.issue_resume(
        issued_session.identity, expires_at=data_expires_at,
    )
    response.set_cookie(
        key="prakalp_resume",
        value=resume_session.token,
        httponly=True,
        secure=(
            request.url.scheme == "https"
            or production_mode
            or RESUME_COOKIE_SAMESITE == "none"
        ),
        samesite=RESUME_COOKIE_SAMESITE,
        path=f"/sessions/{issued_session.identity.conversation_id}/resume",
        max_age=int(data_expires_at - now) if body.storage_consent == StorageConsent.PERSISTENT else None,
    )
    return AnonymousSessionResponse(
        conversation_id=issued_session.identity.conversation_id,
        access_token=issued_session.token,
        expires_at=datetime.fromtimestamp(
            issued_session.identity.expires_at,
            tz=timezone.utc,
        ),
        storage_consent=body.storage_consent,
        data_expires_at=datetime.fromtimestamp(data_expires_at, tz=timezone.utc),
    )


def resume_rate_limit_key(request: Request) -> str:
    return f"resume:{request.path_params['conversation_id']}"


@app.post("/sessions/{conversation_id}/resume", response_model=AnonymousSessionResponse)
@limiter.limit("30/minute", key_func=resume_rate_limit_key)
# Checked first (innermost), so invented ids cannot grow the per-conversation keys.
@limiter.limit("300/minute", key_func=get_remote_address)
async def resume_anonymous_session(
    conversation_id: str, request: Request, response: Response,
) -> AnonymousSessionResponse:
    origin = request.headers.get("Origin")
    if not resume_origin_allowed(origin, configured_cors_origins(), RESUME_COOKIE_SAMESITE):
        raise HTTPException(status_code=403, detail="This origin cannot resume sessions.")
    try:
        identity = session_signer.verify_resume(request.cookies.get("prakalp_resume", ""))
        await authorize_conversation(identity, conversation_id)
    except SessionAuthenticationError as exc:
        raise HTTPException(status_code=401, detail="The saved session cannot be resumed.") from exc
    privacy = await conversation_store.aget_privacy(conversation_id, identity.owner_id)
    issued_session = session_signer.renew(identity, not_after=privacy.expires_at)
    response.headers["Cache-Control"] = "no-store"
    return AnonymousSessionResponse(
        conversation_id=conversation_id,
        access_token=issued_session.token,
        expires_at=datetime.fromtimestamp(issued_session.identity.expires_at, tz=timezone.utc),
        storage_consent=StorageConsent(privacy.storage_mode),
        data_expires_at=datetime.fromtimestamp(privacy.expires_at, tz=timezone.utc),
    )


@app.get("/conversations/{conversation_id}")
@limiter.limit("30/minute")
async def restore_conversation(
    conversation_id: str, request: Request, identity: SessionDependency,
):
    del request
    await authorize_conversation(identity, conversation_id)
    turns = await conversation_store.alist_turns(conversation_id, identity.owner_id, limit=100)
    return JSONResponse(
        content={
            "conversation_id": conversation_id,
            "turns": [
                {
                    "request_id": turn.request_id,
                    "locale": turn.locale,
                    "user_message": turn.user_message,
                    "assistant_message": turn.assistant_message,
                    "status": turn.status,
                    "sources": list(turn.sources),
                    "result": turn.result,
                }
                for turn in turns
            ],
        },
        headers={"Cache-Control": "no-store"},
    )

# Each graph node that takes noticeable time announces itself to the client.
_NODE_STATUS_STAGES: dict[str, StatusStage] = {
    "route": "searching",
    "retrieve": "checking",
    "assess": "writing",
    "application": "writing",
}


# 9. The Chat Endpoint. Events are typed SSE. Answer text is sent once it has passed
# the grounding check, so a rejected draft is never shown or saved.
@app.post("/chat")
@limiter.limit(CHAT_RATE_LIMIT)
async def chat_endpoint(
    body: ChatRequest,
    request: Request,
    identity: SessionDependency,
):
    del request
    await authorize_conversation(identity, body.conversation_id)
    redaction = redact_sensitive_text(body.message)
    safe_message = redaction.text
    privacy = await conversation_store.aget_privacy(
        identity.conversation_id,
        identity.owner_id,
    )
    config = {"configurable": {"thread_id": identity.conversation_id}}
    run_id = uuid.uuid4().hex
    try:
        turn_start = await conversation_store.astart_turn(
            conversation_id=identity.conversation_id,
            owner_id=identity.owner_id,
            request_id=body.request_id,
            run_id=run_id,
            locale=body.locale.value,
            user_message=safe_message,
        )
    except (ConversationBusyError, IdempotencyConflictError) as exc:
        raise HTTPException(
            status_code=409,
            detail="This conversation already has an active or conflicting request.",
        ) from exc

    async def stream_generator():
        if turn_start.cached:
            cached_message = turn_start.turn.assistant_message
            if not cached_message:
                yield encode_sse(
                    "error",
                    {
                        "code": "cached_response_invalid",
                        "message": localized_error(body.locale),
                        "retryable": True,
                    },
                )
            else:
                yield encode_sse("token", {"text": cached_message})
                yield encode_sse(
                    "sources",
                    {"items": list(turn_start.turn.sources)},
                )
                cached_result = {
                    "locale": body.locale.value,
                    "message": cached_message,
                    "storage_consent": privacy.storage_mode,
                    **turn_start.turn.result,
                }
                yield encode_sse("result", cached_result)
            yield encode_sse(
                "done",
                {"run_id": turn_start.turn.run_id, "persistence": "cached"},
            )
            return

        yield encode_sse(
            "status",
            {
                "run_id": run_id,
                "message": localized_status(body.locale),
            },
        )
        turn_finished = False
        started_at = time.monotonic()
        try:
            result: dict[str, object] = {}
            with anyio.fail_after(provider_io_settings.chat_run_timeout_seconds):
                async for mode, chunk in orchestrator.graph.astream(
                    orchestrator.initial_state(
                        message=safe_message,
                        locale=body.locale,
                        run_id=run_id,
                        request_id=body.request_id,
                    ),
                    config=config,
                    stream_mode=["updates", "values"],
                ):
                    if mode == "values":
                        result = chunk
                        continue
                    for node in chunk:
                        stage = _NODE_STATUS_STAGES.get(node)
                        if stage is not None:
                            yield encode_sse(
                                "status",
                                {
                                    "run_id": run_id,
                                    "stage": stage,
                                    "message": localized_status(body.locale, stage),
                                },
                            )
            full_ai_response = final_response_text(result)
            if not full_ai_response:
                raise RuntimeError("agent returned no user-visible response")

            sources = retrieval_sources(result)
            structured_result: dict[str, object] = {}
            if result.get("intent") in {"eligibility_navigation", "scheme_discovery"}:
                eligibility = eligibility_result(result)
                if eligibility is not None:
                    structured_result["eligibility"] = eligibility
            if result.get("intent") == "application_help":
                application = application_result(result)
                if application is not None:
                    structured_result["application"] = application
            await conversation_store.acomplete_turn(
                conversation_id=identity.conversation_id,
                owner_id=identity.owner_id,
                request_id=body.request_id,
                run_id=run_id,
                assistant_message=full_ai_response,
                sources=sources,
                result=structured_result,
            )
            turn_finished = True
            logger.info(
                "Chat run finished run_id=%s intent=%s nodes=%s evidence=%d elapsed_ms=%d",
                run_id,
                result.get("intent"),
                ",".join(str(item.get("node")) for item in result.get("trace", [])[-6:]),
                len(sources),
                (time.monotonic() - started_at) * 1000,
            )
            yield encode_sse("token", {"text": full_ai_response})
            yield encode_sse("sources", {"items": list(sources)})
            yield encode_sse(
                "result",
                {
                    "locale": body.locale.value,
                    "message": full_ai_response,
                    "storage_consent": privacy.storage_mode,
                    "redacted_categories": list(redaction.redacted_categories),
                    **structured_result,
                },
            )
            yield encode_sse("done", {"run_id": run_id, "persistence": "saved"})
        except TimeoutError:
            logger.warning("Chat run exceeded its configured deadline")
            yield encode_sse(
                "error",
                {
                    "code": "request_timeout",
                    "message": localized_error(body.locale),
                    "retryable": True,
                },
            )
            yield encode_sse(
                "done",
                {"run_id": run_id, "persistence": "not_attempted"},
            )
        except Exception as error:
            logger.warning(
                "Chat run failed run_id=%s error_type=%s",
                run_id,
                type(error).__name__,
            )
            yield encode_sse(
                "error",
                {
                    "code": "request_failed",
                    "message": localized_error(body.locale),
                    "retryable": True,
                },
            )
            yield encode_sse(
                "done",
                {"run_id": run_id, "persistence": "not_attempted"},
            )
        finally:
            if not turn_finished:
                with anyio.CancelScope(shield=True):
                    await conversation_store.afail_turn(
                        conversation_id=identity.conversation_id,
                        request_id=body.request_id,
                        run_id=run_id,
                    )

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/conversations/{conversation_id}/checklist")
@limiter.limit(CHAT_RATE_LIMIT)
async def update_checklist_item(
    conversation_id: str,
    body: ChecklistItemRequest,
    request: Request,
    identity: SessionDependency,
):
    del request
    await authorize_conversation(identity, conversation_id)
    run_id = uuid.uuid4().hex
    try:
        await conversation_store.aacquire_run(conversation_id, run_id)
    except ConversationAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail="This session cannot access the requested conversation.",
        ) from exc
    except ConversationBusyError as exc:
        raise HTTPException(
            status_code=409,
            detail="This conversation already has an active request.",
        ) from exc
    try:
        config = {"configurable": {"thread_id": conversation_id}}
        snapshot = await orchestrator.graph.aget_state(config)
        assistance = snapshot.values.get("application_assistance")
        checklist = assistance.get("checklist") if isinstance(assistance, dict) else None
        if not isinstance(checklist, dict):
            raise HTTPException(status_code=404, detail="This conversation has no checklist.")
        try:
            result = set_item_completed(
                checklist, body.item_id, body.completed, locale=body.locale,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail="This checklist item cannot be changed.",
            ) from exc
        payload = result.to_dict()
        # "compose" leads to END, so the update leaves no graph step pending.
        await orchestrator.graph.aupdate_state(
            config, {"application_assistance": payload}, as_node="compose",
        )
        await conversation_store.aupdate_application(conversation_id, payload)
    finally:
        with anyio.CancelScope(shield=True):
            await conversation_store.arelease_run(conversation_id, run_id)
    return JSONResponse(content={"application": payload}, headers={"Cache-Control": "no-store"})


@app.get("/conversations/{conversation_id}/export")
@limiter.limit("5/minute")
async def export_conversation(
    conversation_id: str,
    request: Request,
    identity: SessionDependency,
):
    del request
    await authorize_conversation(identity, conversation_id)
    privacy = await conversation_store.aget_privacy(
        conversation_id,
        identity.owner_id,
    )
    turns = await conversation_store.alist_turns(
        conversation_id,
        identity.owner_id,
    )
    return JSONResponse(
        content={
            "conversation_id": conversation_id,
            "storage_consent": privacy.storage_mode,
            "retention_days": privacy.retention_days,
            "data_expires_at": datetime.fromtimestamp(
                privacy.expires_at,
                tz=timezone.utc,
            ).isoformat(),
            "turns": [
                {
                    "sequence": turn.sequence,
                    "request_id": turn.request_id,
                    "locale": turn.locale,
                    "user_message": turn.user_message,
                    "assistant_message": turn.assistant_message,
                    "sources": list(turn.sources),
                    "result": turn.result,
                    "status": turn.status,
                }
                for turn in turns
            ],
        },
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": (
                f'attachment; filename="prakalp-setu-{conversation_id}.json"'
            ),
        },
    )


@app.delete("/conversations/{conversation_id}", status_code=204)
@limiter.limit("5/minute")
async def delete_conversation(
    conversation_id: str,
    request: Request,
    identity: SessionDependency,
) -> Response:
    del request
    await authorize_conversation(identity, conversation_id)
    await conversation_store.adelete_conversation(
        conversation_id,
        identity.owner_id,
    )
    return Response(status_code=204)

# 10. The Sarvam Voice Transcription Endpoint
@app.post("/transcribe")
@limiter.limit(TRANSCRIBE_RATE_LIMIT)
async def transcribe_audio(
    request: Request,
    identity: SessionDependency,
    file: UploadFile = File(...),
    language_code: SupportedLocale = Form(SupportedLocale.ENGLISH),
):
    try:
        await conversation_store.aauthorize(
            identity.conversation_id,
            identity.owner_id,
        )
    except ConversationAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail="This session cannot access transcription.",
        ) from exc
    try:
        audio = await read_validated_audio(
            file,
            max_bytes=provider_io_settings.audio_max_bytes,
        )
        speech_client = SpeechTranscriptionClient(
            request.app.state.provider_http_client,
            api_key=os.getenv("SARVAM_API_KEY"),
            timeout_seconds=provider_io_settings.speech_timeout_seconds,
        )
        transcript = await speech_client.transcribe(
            audio,
            language_code=language_code.value,
        )
        return {"transcript": transcript}
    except (ProviderInputError, SpeechProviderError) as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.user_message,
        ) from exc
    finally:
        await file.close()
