import httpx
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.config import settings
from app.exceptions import AppException
from app.security import verify_optional_access_token

router = APIRouter(
    prefix="/api/v1/llm",
    tags=["LLM Configuration"],
    dependencies=[Depends(verify_optional_access_token)],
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


def _internal_headers() -> dict[str, str]:
    token = settings.module3_internal_token.strip()
    if not token:
        raise AppException(503, "AI_SERVICE_UNAVAILABLE", "Chưa cấu hình MODULE3_INTERNAL_TOKEN.")
    return {"Authorization": f"Bearer {token}"}


@router.get("/config")
async def get_llm_config() -> dict:
    if settings.mock_ai_mode:
        return {
            "provider": "mock",
            "base_url": "",
            "model": "mock-mentor",
            "has_api_key": False,
            "api_key_preview": "",
            "allow_remote": False,
        }
    url = f"{settings.ai_engine_url.rstrip('/')}/internal/v1/llm/config"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=_internal_headers())
        if resp.status_code >= 400:
            raise AppException(502, "AI_INVALID_RESPONSE", "Không đọc được cấu hình mô hình từ AI Engine.")
        return resp.json()
    except AppException:
        raise
    except httpx.HTTPError:
        raise AppException(503, "AI_SERVICE_UNAVAILABLE", "Không kết nối được tới AI Engine.") from None


@router.put("/config")
async def update_llm_config(payload: LlmConfigUpdateRequest) -> dict:
    if settings.mock_ai_mode:
        return {
            "provider": payload.provider,
            "base_url": payload.base_url,
            "model": payload.model,
            "has_api_key": bool(payload.api_key),
            "api_key_preview": "",
            "allow_remote": payload.allow_remote,
            "llm_status": "up",
        }
    url = f"{settings.ai_engine_url.rstrip('/')}/internal/v1/llm/config"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.put(
                url,
                json=payload.model_dump(),
                headers=_internal_headers(),
            )
        if resp.status_code >= 400:
            detail = "Cấu hình mô hình AI không hợp lệ."
            try:
                err_obj = resp.json().get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    detail = str(err_obj["message"])
            except ValueError:
                pass
            raise AppException(400, "AI_CONFIGURATION_INVALID", detail)
        return resp.json()
    except AppException:
        raise
    except httpx.HTTPError:
        raise AppException(503, "AI_SERVICE_UNAVAILABLE", "Không kết nối được tới AI Engine.") from None
