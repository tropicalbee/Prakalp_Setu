import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import anyio
import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Rate Limiting (SlowAPI)
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi.responses import StreamingResponse, JSONResponse

# Database & Tools
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# The AI Brain & Agent Framework
from langchain_groq import ChatGroq
from conversation_state import (
    ConversationAuthorizationError,
    ConversationBusyError,
    ConversationStore,
    IdempotencyConflictError,
    SqliteCheckpointSaver,
    SqliteDatabase,
)
from provider_io import (
    ProviderIOSettings,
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
    SchemeSearchService,
    VectorCandidate,
)
from scheme_ingestion import build_chunks, load_runtime_index_config, load_schemes
from session_security import (
    SessionAuthenticationError,
    SessionIdentity,
    SessionSigner,
    configured_cors_origins,
)

# Firebase integration
import firebase_admin
from firebase_admin import credentials, firestore

# 1. Setup Environment and API
load_dotenv()
logger = logging.getLogger("prakalp_setu")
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


@asynccontextmanager
async def lifespan(application: FastAPI):
    async with httpx.AsyncClient(follow_redirects=False) as provider_http_client:
        application.state.provider_http_client = provider_http_client
        yield


app = FastAPI(lifespan=lifespan)

# 2. Setup Rate Limiter (Limits by user's IP address)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

# Custom Rate Limit Error Message
@app.exception_handler(RateLimitExceeded)
async def custom_rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"error": "You are sending messages too fast. Please wait a minute before trying again."}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(configured_cors_origins()),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

logger.info("Booting Prakalp Setu with streaming and rate limiting")

# 3. Initialize Firebase (Ensure firebase_key.json is in this exact folder)
db = None
try:
    cred = credentials.Certificate("prakalp-setu-firebase-adminsdk-fbsvc-ce8a4eaf5b.json")
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    logger.info("Firebase connection initialized")
except Exception:
    logger.warning("Firebase connection is unavailable")

# Function to save chats to Firebase
def save_chat_to_firebase(
    identity: SessionIdentity,
    user_message: str,
    ai_message: str,
) -> bool:
    if db is None:
        return False
    try:
        chat_ref = db.collection("chats").document(identity.conversation_id)
        chat_ref.set({
            "owner_id": identity.owner_id,
            "messages": firestore.ArrayUnion([
                {"role": "user", "content": user_message},
                {"role": "bot", "content": ai_message}
            ])
        }, merge=True, timeout=provider_io_settings.firestore_timeout_seconds)
        return True
    except Exception:
        logger.warning("Chat persistence failed")
        return False

# 4. Connect the Vector Database
conversation_store = ConversationStore(
    state_database,
    run_lease_seconds=provider_io_settings.chat_run_timeout_seconds + 30,
)
checkpoint_saver = SqliteCheckpointSaver(state_database)
legacy_index_path = project_root / "scheme_db"
configured_index_path = Path(os.getenv("SCHEME_DB_PATH", str(legacy_index_path)))
if not configured_index_path.is_absolute():
    configured_index_path = project_root / configured_index_path
index_config = load_runtime_index_config(
    configured_index_path,
    legacy_index_path=legacy_index_path,
)
embeddings = HuggingFaceEmbeddings(
    model_name=index_config.embedding_model,
    model_kwargs={"local_files_only": True},
)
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


scheme_records, scheme_validation = load_schemes(project_root / "ultimate_schemes.json")
search_chunks = build_chunks(
    scheme_records,
    scheme_id_aliases=scheme_validation.alias_map,
)
scheme_search_service = SchemeSearchService(
    search_chunks,
    vector_search=vector_search,
)


llm = ChatGroq(
    model=provider_io_settings.groq_model,
    temperature=0,
    timeout=provider_io_settings.model_timeout_seconds,
    max_retries=1,
)


orchestrator = BoundedOrchestrator(
    llm,
    scheme_search_service,
    checkpointer=checkpoint_saver,
)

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
@limiter.limit("10/minute")
async def create_anonymous_session(
    body: AnonymousSessionRequest,
    request: Request,
    response: Response,
) -> AnonymousSessionResponse:
    await conversation_store.apurge_expired()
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
        secure=request.url.scheme == "https" or os.getenv("APP_ENV", "").lower() in {"prod", "production"},
        samesite="lax",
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


@app.post("/sessions/{conversation_id}/resume", response_model=AnonymousSessionResponse)
@limiter.limit("30/minute")
async def resume_anonymous_session(
    conversation_id: str, request: Request, response: Response,
) -> AnonymousSessionResponse:
    origin = request.headers.get("Origin")
    if origin and origin not in configured_cors_origins():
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

# 9. The STREAMING Chat Endpoint (Rate limited to 5 requests per minute)
@app.post("/chat")
@limiter.limit("5/minute")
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
        try:
            with anyio.fail_after(provider_io_settings.chat_run_timeout_seconds):
                result = await orchestrator.graph.ainvoke(
                    orchestrator.initial_state(
                        message=safe_message,
                        locale=body.locale,
                        run_id=run_id,
                        request_id=body.request_id,
                    ),
                    config=config,
                )
            full_ai_response = final_response_text(result)
            if not full_ai_response:
                raise RuntimeError("agent returned no user-visible response")

            sources = retrieval_sources(result)
            structured_result: dict[str, object] = {}
            if result.get("intent") == "eligibility_navigation":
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
            mirrored = False
            if privacy.storage_mode == StorageConsent.PERSISTENT.value:
                mirrored = await anyio.to_thread.run_sync(
                    save_chat_to_firebase,
                    identity,
                    safe_message,
                    full_ai_response,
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
            yield encode_sse(
                "done",
                {
                    "run_id": run_id,
                    "persistence": "saved",
                    "firestore_mirror": (
                        "saved"
                        if mirrored
                        else "unavailable"
                        if privacy.storage_mode == StorageConsent.PERSISTENT.value
                        else "not_requested"
                    ),
                },
            )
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

# 10. The Sarvam Voice Transcription Endpoint (Rate limited to 5 requests per minute)
@app.post("/transcribe")
@limiter.limit("5/minute")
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
