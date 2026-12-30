"""Internal HTTP entry point for Module 2."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.ai import (
    AIServiceError,
    check_llm_health,
    close_http_client,
    get_public_llm_config,
    init_http_client,
    save_runtime_llm_config,
)
from app.diagnosis import clear_diagnosis_cache, diagnose
from app.rag import RagUnavailableError, rag_service
from app.routers import rag
from app.schemas import DiagnoseRequest, DiagnoseResponse, ErrorDetails, ErrorResponse, RequestId
from app.security import require_internal_token

logger = logging.getLogger(__name__)


class UTF8JSONResponse(JSONResponse):
    def init_headers(self, headers=None):
        super().init_headers(headers)
        self.headers["content-type"] = "application/json; charset=utf-8"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_http_client()
    try:
        await asyncio.to_thread(rag_service.initialize)
    except RagUnavailableError:
        logger.error("rag_startup_degraded failure_type=%s", rag_service.failure_code)
    try:
        yield
    finally:
        await close_http_client()


app = FastAPI(
    title="Module 3 — AI & RAG Engine",
    version="0.2.0",
    default_response_class=UTF8JSONResponse,
    lifespan=lifespan,
)
request_id_adapter = TypeAdapter(RequestId)
SUPPORTED_LANGUAGES = {
    "python",
    "java",
    "cpp",
    "javascript",
    "typescript",
    "tsx",
    "go",
    "csharp",
    "rust",
    "plaintext",
}
LANGUAGE_ALIASES = {
    "py": "python",
    "c": "cpp",
    "c++": "cpp",
    "js": "javascript",
    "javascriptreact": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "typescriptreact": "tsx",
    "golang": "go",
    "cs": "csharp",
    "c#": "csharp",
    "rs": "rust",
}


def _normalize_language(raw_language: str | None) -> str:
    normalized = (raw_language or "plaintext").strip().lower()
    normalized = LANGUAGE_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_LANGUAGES:
        raise AIServiceError(
            "Ngôn ngữ chưa được hỗ trợ. Hỗ trợ: Python, Java, C++, JavaScript, TypeScript/TSX, Go, C#, Rust.",
            status_code=422,
            error_code="UNSUPPORTED_LANGUAGE",
        )
    return normalized


@app.get("/internal/v1/health")
async def health():
    rag_status = rag_service.status
    try:
        llm_provider, llm_model, llm_status = await check_llm_health()
    except AIServiceError:
        llm_provider, llm_model, llm_status = "unknown", "", "unavailable"
    status = "ok" if llm_status == "up" and rag_status == "ready" else "degraded"
    return {
        "status": status,
        "service": "module3-ai-rag-engine",
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_status": llm_status,
        "ollama_status": llm_status,
        "rag_status": rag_status,
    }


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    request_id = None
    candidates = [request.headers.get("X-Request-Id")]
    if isinstance(error.body, dict):
        candidates.append(error.body.get("request_id"))
    for candidate in candidates:
        try:
            request_id = request_id_adapter.validate_python(candidate)
            break
        except ValidationError:
            continue

    issue = error.errors()[0]
    field = ".".join(map(str, issue["loc"][1:])) or "request"
    response = ErrorResponse(
        request_id=request_id,
        error=ErrorDetails(code="INVALID_PAYLOAD", message=f"Dữ liệu không hợp lệ tại {field}."),
    )
    return UTF8JSONResponse(status_code=400, content=response.model_dump())


@app.exception_handler(AIServiceError)
async def ai_service_error(request: Request, error: AIServiceError):
    request_id = None
    try:
        request_id = request_id_adapter.validate_python(request.headers.get("X-Request-Id"))
    except ValidationError:
        pass
    logger.warning(
        "ai_service_error request_id=%s status=%s error_code=%s",
        request_id,
        error.status_code,
        error.error_code,
    )
    response = ErrorResponse(
        request_id=request_id,
        error=ErrorDetails(code=error.error_code, message=str(error)),
    )
    return UTF8JSONResponse(status_code=error.status_code, content=response.model_dump())


@app.post(
    "/internal/v1/ai/diagnose",
    response_model=DiagnoseResponse,
    responses={status: {"model": ErrorResponse} for status in (400, 401, 422, 502, 503, 504)},
)
async def diagnose_code(
    payload: DiagnoseRequest,
    _auth: None = Depends(require_internal_token),
):
    payload.language = _normalize_language(payload.language)
    return await diagnose(payload)


def _format_sse_event(event_name: str, data: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/internal/v1/ai/diagnose/stream")
async def diagnose_code_stream(
    payload: DiagnoseRequest,
    _auth: None = Depends(require_internal_token),
):
    payload.language = _normalize_language(payload.language)
    queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

    async def on_stage(stage: str, meta: dict) -> None:
        await queue.put(("stage", {"stage": stage, **meta}))

    async def producer() -> None:
        try:
            result = await diagnose(payload, on_stage=on_stage)
            await queue.put(("complete", result.model_dump(mode="json")))
        except AIServiceError as error:
            await queue.put(
                (
                    "error",
                    ErrorResponse(
                        request_id=payload.request_id,
                        error=ErrorDetails(code=error.error_code, message=str(error)),
                    ).model_dump(mode="json"),
                )
            )
        finally:
            await queue.put(None)

    async def event_stream():
        task = asyncio.create_task(producer())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, data = item
                yield _format_sse_event(event_name, data)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class LlmFallbackItem(BaseModel):
    provider: str = Field(min_length=1, max_length=40)
    base_url: str = Field(min_length=1, max_length=500)
    model: str = Field(min_length=1, max_length=150)
    api_key: str | None = Field(default=None, max_length=500)
    allow_remote: bool = False


class LlmConfigUpdateRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=40)
    base_url: str = Field(min_length=1, max_length=500)
    model: str = Field(min_length=1, max_length=150)
    api_key: str | None = Field(default=None, max_length=500)
    allow_remote: bool = False
    fallbacks: list[LlmFallbackItem] | None = None


@app.get("/internal/v1/llm/config")
async def get_llm_config(_auth: None = Depends(require_internal_token)):
    return get_public_llm_config()


@app.put("/internal/v1/llm/config")
async def update_llm_config(
    payload: LlmConfigUpdateRequest,
    _auth: None = Depends(require_internal_token),
):
    cfg = save_runtime_llm_config(
        provider=payload.provider,
        base_url=payload.base_url,
        model=payload.model,
        api_key=payload.api_key,
        allow_remote=payload.allow_remote,
        fallbacks=[item.model_dump() for item in payload.fallbacks] if payload.fallbacks is not None else None,
    )
    clear_diagnosis_cache()
    provider, model, llm_status = await check_llm_health(cfg)
    return {
        **get_public_llm_config(),
        "llm_provider": provider,
        "llm_model": model,
        "llm_status": llm_status,
    }


app.include_router(rag.router)
