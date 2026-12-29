"""LLM provider adapter (local Ollama + Cloud/GPU OpenAI-compatible) for structured debugging guidance."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import re
import time
from ipaddress import ip_address
from pathlib import Path
from typing import AsyncIterator, Callable, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.env_cache import load_env_config
from app.schemas import RootCauseAnalysis, SuggestedFileFix

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
OVERRIDE_ENV_FILE = Path(
    (Path("/data") if Path("/data").exists() else Path(__file__).resolve().parents[1] / ".data")
    / "llm_override.env"
)
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_TIMEOUT_SECONDS = 22
MAX_TIMEOUT_SECONDS = 180
DEFAULT_OLLAMA_NUM_CTX = 4096
MAX_ATTEMPTS = 3
SUPPORTED_PROVIDERS = {"ollama", "openai_compatible"}
logger = logging.getLogger(__name__)
_shared_http_client: httpx.AsyncClient | None = None


def init_http_client() -> httpx.AsyncClient:
    global _shared_http_client
    if _shared_http_client is None or _shared_http_client.is_closed:
        _shared_http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
    return _shared_http_client


async def close_http_client() -> None:
    global _shared_http_client
    client = _shared_http_client
    _shared_http_client = None
    if client is not None and not client.is_closed:
        await client.aclose()


@asynccontextmanager
async def _acquire_http_client(timeout: float) -> AsyncIterator[tuple[httpx.AsyncClient, bool]]:
    if _shared_http_client is not None and not _shared_http_client.is_closed:
        yield _shared_http_client, True
        return
    async with httpx.AsyncClient(timeout=timeout) as client:
        yield client, False


def _retry_delay_seconds(
    attempt: int,
    *,
    response: httpx.Response | None = None,
    remaining_timeout: float | None = None,
) -> float:
    delay = min(4.0, 0.5 * (2**attempt))
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                parsed = float(retry_after.strip())
                if parsed > 0:
                    delay = min(10.0, parsed)
            except ValueError:
                pass
    if remaining_timeout is not None:
        max_wait = max(0.05, remaining_timeout - 0.5)
        delay = min(delay, max_wait)
    return max(0.05, delay)


class AIServiceError(RuntimeError):
    status_code = 502
    error_code = "AI_ENGINE_UNAVAILABLE"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        self.status_code = status_code or type(self).status_code
        self.error_code = error_code or type(self).error_code
        super().__init__(message)


class AIRequestTimeout(AIServiceError):
    status_code = 504
    error_code = "LLM_TIMEOUT"


class HintDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[str]
    reference_ids: list[str] = Field(default_factory=list)
    root_cause_analysis: RootCauseAnalysis | None = None


class FixDraft(HintDraft):
    suggested_code: str | None
    suggested_fixes: list[SuggestedFileFix] = Field(default_factory=list)


@dataclass(frozen=True)
class LLMConfig:
    provider: Literal["ollama", "openai_compatible"]
    base_url: str
    model: str
    timeout: float
    api_key: str = ""
    allow_remote: bool = False


def _parse_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _is_loopback_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or parsed.port is None
            or parsed.path not in ("", "/")
        ):
            return False
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return False
        if parsed.hostname.lower() == "localhost":
            return True
        return ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def _is_local_ollama_url(value: str) -> bool:
    if _is_loopback_url(value):
        return True
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or parsed.port is None
            or parsed.path not in ("", "/")
        ):
            return False
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return False
        return parsed.hostname.lower() == "host.docker.internal"
    except ValueError:
        return False


def _is_valid_http_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return False
        _ = parsed.port
        return True
    except ValueError:
        return False


def _load_override_values() -> dict[str, str]:
    if not OVERRIDE_ENV_FILE.exists():
        return {}
    from dotenv import dotenv_values

    raw = dotenv_values(OVERRIDE_ENV_FILE, interpolate=False)
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _mask_secret(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def get_public_llm_config() -> dict:
    cfg = _read_config()
    return {
        "provider": cfg.provider,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "has_api_key": bool(cfg.api_key),
        "api_key_preview": _mask_secret(cfg.api_key),
        "allow_remote": cfg.allow_remote,
    }


def save_runtime_llm_config(
    *,
    provider: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
    allow_remote: bool = False,
) -> LLMConfig:
    existing = _load_override_values()
    try:
        current_cfg = _read_config()
        fallback_key = current_cfg.api_key
    except AIServiceError:
        fallback_key = existing.get("LLM_API_KEY", "")

    resolved_provider = provider.strip().lower()
    if resolved_provider == "openai":
        resolved_provider = "openai_compatible"
    resolved_base_url = base_url.strip()
    resolved_model = model.strip()
    resolved_key = fallback_key if api_key is None else api_key.strip()

    candidate_lines = [
        f"LLM_PROVIDER={resolved_provider}",
        f"ALLOW_REMOTE_OLLAMA={'true' if allow_remote else 'false'}",
    ]
    if resolved_provider == "ollama":
        candidate_lines.extend(
            [
                f"OLLAMA_BASE_URL={resolved_base_url}",
                f"OLLAMA_MODEL={resolved_model}",
                f"LLM_BASE_URL=",
                f"LLM_MODEL=",
                f"LLM_API_KEY={resolved_key}",
            ]
        )
    else:
        candidate_lines.extend(
            [
                f"LLM_BASE_URL={resolved_base_url}",
                f"LLM_MODEL={resolved_model}",
                f"LLM_API_KEY={resolved_key}",
            ]
        )

    OVERRIDE_ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    previous_content = OVERRIDE_ENV_FILE.read_text(encoding="utf-8") if OVERRIDE_ENV_FILE.exists() else None
    OVERRIDE_ENV_FILE.write_text("\n".join(candidate_lines) + "\n", encoding="utf-8")
    try:
        return _read_config()
    except AIServiceError:
        if previous_content is None:
            OVERRIDE_ENV_FILE.unlink(missing_ok=True)
        else:
            OVERRIDE_ENV_FILE.write_text(previous_content, encoding="utf-8")
        raise


def _read_config() -> LLMConfig:
    config = {**load_env_config(ENV_FILE), **_load_override_values()}
    raw_provider = (config.get("LLM_PROVIDER") or "ollama").strip().lower()
    provider_aliases = {"openai": "openai_compatible"}
    provider = provider_aliases.get(raw_provider, raw_provider)
    if provider not in SUPPORTED_PROVIDERS:
        raise AIServiceError(
            f"LLM_PROVIDER '{raw_provider}' không được hỗ trợ (dùng 'ollama' hoặc 'openai_compatible').",
            error_code="AI_CONFIGURATION_INVALID",
        )

    allow_remote = _parse_bool(config.get("ALLOW_REMOTE_OLLAMA") or config.get("LLM_ALLOW_REMOTE"))
    api_key = (config.get("LLM_API_KEY") or config.get("OPENAI_API_KEY") or "").strip()

    try:
        timeout = float(config.get("AI_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
    except (TypeError, ValueError):
        timeout = 0
    if not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise AIServiceError(
            f"AI_TIMEOUT_SECONDS phải lớn hơn 0 và tối đa {MAX_TIMEOUT_SECONDS}.",
            error_code="AI_CONFIGURATION_INVALID",
        )

    if provider == "ollama":
        base_url = (config.get("OLLAMA_BASE_URL") or config.get("LLM_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        model = (config.get("OLLAMA_MODEL") or config.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL
        if not model or any(char.isspace() for char in model):
            raise AIServiceError("OLLAMA_MODEL không hợp lệ.", error_code="AI_CONFIGURATION_INVALID")
        if allow_remote:
            if not _is_valid_http_url(base_url):
                raise AIServiceError("OLLAMA_BASE_URL phải là URL http:// hoặc https:// hợp lệ.")
        elif not _is_local_ollama_url(base_url):
            raise AIServiceError(
                "OLLAMA_BASE_URL phải trỏ đến Ollama trên máy này "
                "(hoặc bật ALLOW_REMOTE_OLLAMA=true / LLM_PROVIDER=openai_compatible để dùng GPU Server/Cloud LLM)."
            )
        return LLMConfig(
            provider="ollama",
            base_url=base_url.rstrip("/"),
            model=model,
            timeout=timeout,
            api_key=api_key,
            allow_remote=allow_remote,
        )

    base_url = (
        config.get("LLM_BASE_URL")
        or config.get("OPENAI_BASE_URL")
        or config.get("OLLAMA_BASE_URL")
        or ""
    ).strip()
    model = (config.get("LLM_MODEL") or config.get("OLLAMA_MODEL") or "").strip() or DEFAULT_MODEL
    if not base_url or not _is_valid_http_url(base_url):
        raise AIServiceError(
            "LLM_BASE_URL phải là URL http:// hoặc https:// hợp lệ khi dùng LLM_PROVIDER=openai_compatible.",
            error_code="AI_CONFIGURATION_INVALID",
        )
    if not model or any(char.isspace() for char in model):
        raise AIServiceError("LLM_MODEL không hợp lệ.", error_code="AI_CONFIGURATION_INVALID")
    return LLMConfig(
        provider="openai_compatible",
        base_url=base_url.rstrip("/"),
        model=model,
        timeout=timeout,
        api_key=api_key,
        allow_remote=True,
    )


def configured_timeout() -> float:
    return _read_config().timeout


def configured_ollama() -> tuple[str, str]:
    cfg = _read_config()
    return cfg.base_url, cfg.model


def configured_llm() -> LLMConfig:
    return _read_config()


def _provider_label(cfg: LLMConfig) -> str:
    return "Ollama" if cfg.provider == "ollama" else "Cloud/GPU LLM Provider"


def _openai_chat_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    return trimmed if trimmed.endswith("/chat/completions") else f"{trimmed}/chat/completions"


def _openai_models_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed[: -len("/chat/completions")] + "/models"
    return f"{trimmed}/models"


def _extract_json_content(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _build_auth_headers(cfg: LLMConfig) -> dict[str, str]:
    if not cfg.api_key:
        return {}
    return {"Authorization": f"Bearer {cfg.api_key}"}


async def check_llm_health(cfg: LLMConfig | None = None) -> tuple[str, str, str]:
    """Probe the configured LLM endpoint and return (provider, model, llm_status)."""
    resolved = cfg or _read_config()
    headers = _build_auth_headers(resolved)
    req_kwargs = {"headers": headers} if headers else {}

    try:
        async with _acquire_http_client(6.0) as (client, is_shared):
            if is_shared:
                req_kwargs["timeout"] = 6.0
            if resolved.provider == "ollama":
                response = await client.get(f"{resolved.base_url}/api/tags", **req_kwargs)
                response.raise_for_status()
                body = response.json()
                model_tags = body.get("models", []) if isinstance(body, dict) else []
                ready = any(
                    item.get("name") == resolved.model or item.get("model") == resolved.model
                    for item in model_tags
                    if isinstance(item, dict)
                )
                return resolved.provider, resolved.model, ("up" if ready else "model_missing")

            models_url = _openai_models_url(resolved.base_url)
            response = await client.get(models_url, **req_kwargs)
            if response.status_code in (401, 403):
                return resolved.provider, resolved.model, "auth_error"
            response.raise_for_status()
            body = response.json()
            entries = body.get("data", []) if isinstance(body, dict) else []
            if not entries:
                return resolved.provider, resolved.model, "up"
            ready = any(
                isinstance(item, dict)
                and (
                    item.get("id") == resolved.model
                    or str(item.get("id", "")).endswith(f"/{resolved.model}")
                )
                for item in entries
            )
            return resolved.provider, resolved.model, ("up" if ready else "model_missing")
    except httpx.HTTPStatusError as error:
        if error.response.status_code in (401, 403):
            return resolved.provider, resolved.model, "auth_error"
        return resolved.provider, resolved.model, "unavailable"
    except (httpx.HTTPError, ValueError, TypeError):
        return resolved.provider, resolved.model, "unavailable"


async def request_guidance(
    input_data: str,
    instructions: str,
    *,
    step_count: int,
    allow_code: bool,
    output_validator: Callable[[HintDraft], list[str]] | None = None,
    timeout_seconds: float | None = None,
    num_predict: int = 900,
    available_reference_ids: list[str] | None = None,
) -> HintDraft:
    cfg = _read_config()
    timeout = cfg.timeout
    if timeout_seconds is not None:
        timeout = min(timeout, timeout_seconds)
    if timeout <= 0:
        raise AIRequestTimeout("Ngân sách thời gian xử lý AI đã hết.")

    draft_schema = FixDraft if allow_code else HintDraft
    response_schema = draft_schema.model_json_schema()
    response_schema["additionalProperties"] = False
    response_schema["properties"]["steps"].update(minItems=step_count, maxItems=step_count)
    required_fields = list(response_schema.get("required") or [])
    if "reference_ids" not in required_fields:
        required_fields.append("reference_ids")
    response_schema["required"] = required_fields
    if available_reference_ids is not None:
        ref_prop = response_schema["properties"]["reference_ids"]
        if available_reference_ids:
            ref_prop["items"] = {"type": "string", "enum": available_reference_ids}
            ref_prop["description"] = "List of matching reference IDs (e.g. REF-1) from retrieved chunks."
        else:
            ref_prop["maxItems"] = 0

    provider_name = _provider_label(cfg)
    base_instructions = instructions
    if cfg.provider == "openai_compatible":
        schema_keys = '"steps", "reference_ids", "root_cause_analysis"' + (
            ', "suggested_code", "suggested_fixes"' if allow_code else ""
        )
        base_instructions = (
            f"{instructions}\n"
            f"BẮT BUỘC trả về JSON hợp lệ duy nhất khớp chính xác các khóa ({schema_keys}); "
            f"mảng steps có đúng {step_count} phần tử chuỗi không rỗng; "
            f"root_cause_analysis chứa crash_site, root_cause, data_flow_trace, fix_location (hoặc null nếu thiếu căn cứ)."
        )

    base_messages = [
        {"role": "system", "content": base_instructions},
        {"role": "user", "content": input_data},
    ]

    if cfg.provider == "ollama":
        endpoint = f"{cfg.base_url}/api/chat"
        raw_ctx = (load_env_config(ENV_FILE).get("OLLAMA_NUM_CTX") or "").strip()
        try:
            num_ctx = max(2048, min(16384, int(raw_ctx))) if raw_ctx else DEFAULT_OLLAMA_NUM_CTX
        except ValueError:
            num_ctx = DEFAULT_OLLAMA_NUM_CTX
        payload: dict = {
            "model": cfg.model,
            "messages": list(base_messages),
            "format": response_schema,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.1, "num_predict": num_predict, "num_ctx": num_ctx},
        }
    else:
        endpoint = _openai_chat_url(cfg.base_url)
        payload = {
            "model": cfg.model,
            "messages": list(base_messages),
            "temperature": 0.1,
            "max_tokens": max(num_predict, 1024),
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "mentor_guidance",
                    "strict": True,
                    "schema": response_schema,
                },
            },
        }

    headers = _build_auth_headers(cfg)
    response_format_mode = "json_schema"
    deadline = time.monotonic() + timeout

    try:
        async with asyncio.timeout(timeout):
            async with _acquire_http_client(timeout) as (client, is_shared):
                for attempt in range(MAX_ATTEMPTS):
                    temp = 0.1 if attempt == 0 else (0.25 + 0.15 * attempt)
                    if cfg.provider == "ollama":
                        payload["options"]["temperature"] = temp
                    else:
                        payload["temperature"] = temp
                        if response_format_mode == "json_object":
                            payload["response_format"] = {"type": "json_object"}
                        elif response_format_mode == "none":
                            payload.pop("response_format", None)

                    failed_response: httpx.Response | None = None
                    try:
                        post_kwargs: dict = {"json": payload}
                        if headers:
                            post_kwargs["headers"] = headers
                        if is_shared:
                            post_kwargs["timeout"] = max(0.5, deadline - time.monotonic())
                        response = await client.post(endpoint, **post_kwargs)

                        # Fallback: json_schema -> json_object -> plain text JSON for strict/limited gateways
                        if (
                            cfg.provider == "openai_compatible"
                            and response.status_code in (400, 422)
                            and response_format_mode == "json_schema"
                        ):
                            response_format_mode = "json_object"
                            payload["response_format"] = {"type": "json_object"}
                            retry_kwargs: dict = {"json": payload}
                            if headers:
                                retry_kwargs["headers"] = headers
                            if is_shared:
                                retry_kwargs["timeout"] = max(0.5, deadline - time.monotonic())
                            response = await client.post(endpoint, **retry_kwargs)

                        if (
                            cfg.provider == "openai_compatible"
                            and response.status_code in (400, 422)
                            and response_format_mode == "json_object"
                        ):
                            response_format_mode = "none"
                            payload.pop("response_format", None)
                            retry_kwargs2: dict = {"json": payload}
                            if headers:
                                retry_kwargs2["headers"] = headers
                            if is_shared:
                                retry_kwargs2["timeout"] = max(0.5, deadline - time.monotonic())
                            response = await client.post(endpoint, **retry_kwargs2)

                        response.raise_for_status()
                        data = response.json()
                        if cfg.provider == "ollama":
                            content = data.get("message", {}).get("content")
                        else:
                            choices = data.get("choices") or []
                            content = (
                                choices[0].get("message", {}).get("content")
                                if choices and isinstance(choices[0], dict)
                                else None
                            )
                        if not isinstance(content, str) or not content.strip():
                            raise ValueError(f"{provider_name} returned empty content")

                        normalized_content = _extract_json_content(content)
                        draft = draft_schema.model_validate_json(normalized_content)
                        if len(draft.steps) != step_count or not all(step.strip() for step in draft.steps):
                            raise ValueError(f"{provider_name} returned an incomplete set of steps")

                        violations = output_validator(draft) if output_validator else []
                        if violations:
                            logger.warning(
                                "llm_output_guard_rejected provider=%s attempt=%s violations=%s",
                                cfg.provider,
                                attempt + 1,
                                "|".join(violations),
                            )
                            if attempt == MAX_ATTEMPTS - 1:
                                raise AIServiceError(
                                    f"{provider_name} tiếp tục vi phạm quy tắc nội dung sau hai lần tạo lại.",
                                    error_code="GUARDRAIL_VIOLATION",
                                )
                            if allow_code:
                                retry_note = (
                                    "\n\nYÊU CẦU TẠO LẠI: Phản hồi trước vi phạm các quy tắc sau. "
                                    "Viết lại toàn bộ JSON, giữ đúng schema và loại bỏ mọi vi phạm. "
                                    "Ở Level 3, đặt toàn bộ mã nguồn đã sửa trong suggested_code dưới dạng code thuần túy hợp lệ cú pháp "
                                    "(không bọc ``` và không thêm số dòng):\n- "
                                )
                                user_correction = (
                                    "Phản hồi trên vi phạm quy tắc: "
                                    + "; ".join(violations)
                                    + ". Hãy sửa lại JSON, đặc biệt suggested_code phải là code thuần túy hợp lệ cú pháp và không có ``` hay số dòng."
                                )
                            else:
                                retry_note = (
                                    "\n\nYÊU CẦU TẠO LẠI: Phản hồi trước vi phạm các quy tắc sau. "
                                    "Viết lại toàn bộ JSON, giữ đúng schema và loại bỏ mọi vi phạm. "
                                    "TUYỆT ĐỐI KHÔNG dùng ``` hay ~~~ hay code block dưới mọi hình thức. "
                                    "Ở Level 1, bỏ biểu thức/đoạn code và không nêu nguyên nhân cụ thể. "
                                    "Ở Level 2, chỉ giữ tối đa một biểu thức ngắn chép nguyên văn từ source hoặc bỏ toàn bộ dấu backtick (`); bỏ mọi biểu thức mới. "
                                    "Hãy diễn đạt hoàn toàn bằng văn xuôi tiếng Việt:\n- "
                                )
                                bad_ticks = re.findall(r"`[^`\r\n]+`", " ".join(draft.steps))
                                bad_hint = (
                                    f" Cụ thể, hãy xóa bỏ hoàn toàn các cụm trong dấu backtick này và viết thành chữ thường: {', '.join(dict.fromkeys(bad_ticks))}."
                                    if bad_ticks
                                    else ""
                                )
                                user_correction = (
                                    "Phản hồi JSON vừa rồi vi phạm: "
                                    + "; ".join(violations)
                                    + "."
                                    + bad_hint
                                    + " Hãy viết lại toàn bộ JSON CHỈ BẰNG VĂN XUÔI TIẾNG VIỆT, không chứa bất kỳ dấu backtick (`) hay code nào."
                                )
                            payload["messages"] = [
                                {"role": "system", "content": base_instructions + retry_note + "\n- ".join(violations)},
                                {"role": "user", "content": input_data},
                                {"role": "assistant", "content": content},
                                {"role": "user", "content": user_correction},
                            ]
                            continue
                        return draft
                    except httpx.HTTPStatusError as error:
                        failed_response = error.response
                        status_code = error.response.status_code
                        if status_code in (401, 403):
                            raise AIServiceError(
                                f"Xác thực với {provider_name} thất bại (kiểm tra LLM_API_KEY).",
                                status_code=503,
                                error_code="AI_CONFIGURATION_INVALID",
                            ) from None
                        if status_code == 404:
                            hint = (
                                f"Không tìm thấy model '{cfg.model}' tại {provider_name}. Hãy kiểm tra tên model hoặc tải model."
                                if cfg.provider == "ollama"
                                else f"Không tìm thấy endpoint hoặc model '{cfg.model}' tại {provider_name}."
                            )
                            raise AIServiceError(hint) from None
                        if status_code not in (408, 429, 500, 502, 503, 504):
                            raise AIServiceError(f"{provider_name} từ chối yêu cầu chẩn đoán.") from None
                        if attempt == MAX_ATTEMPTS - 1:
                            raise AIServiceError(f"{provider_name} đang bận hoặc quá tải (HTTP {status_code}).") from None
                    except (ValueError, ValidationError):
                        if attempt == MAX_ATTEMPTS - 1:
                            raise AIServiceError(f"{provider_name} trả về nội dung không đúng cấu trúc yêu cầu.") from None

                    delay = _retry_delay_seconds(
                        attempt,
                        response=failed_response,
                        remaining_timeout=deadline - time.monotonic(),
                    )
                    await asyncio.sleep(delay)
    except (TimeoutError, httpx.TimeoutException):
        raise AIRequestTimeout(f"{provider_name} vượt quá ngân sách thời gian xử lý.") from None
    except AIServiceError:
        raise
    except httpx.HTTPError:
        location = "Ollama cục bộ" if cfg.provider == "ollama" and not cfg.allow_remote else provider_name
        raise AIServiceError(f"Không thể kết nối tới {location}.") from None

    raise AIServiceError(f"{provider_name} không trả về hướng dẫn hợp lệ.")
