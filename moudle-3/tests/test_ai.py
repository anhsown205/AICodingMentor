import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from app.ai import (
    AIServiceError,
    FixDraft,
    HintDraft,
    MultiLevelDraft,
    _acquire_http_client,
    _is_loopback_url,
    _retry_delay_seconds,
    check_llm_health,
    close_http_client,
    init_http_client,
    request_guidance,
    request_multilevel_guidance,
)
from app.env_cache import clear_env_cache, load_env_config


class FakeResponse:
    def __init__(self, content: str, *, status_code: int = 200, json_data: dict | None = None):
        self.content = content
        self.status_code = status_code
        self._json_data = json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            req = httpx.Request("POST", "https://example.invalid/mock")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("mock error", request=req, response=resp)
        return None

    def json(self):
        if self._json_data is not None:
            return self._json_data
        return {"message": {"content": self.content}}


class RequestGuidanceTests(unittest.IsolatedAsyncioTestCase):
    def test_accepts_local_ollama_on_an_alternate_loopback_port(self):
        self.assertTrue(_is_loopback_url("http://127.0.0.1:11435"))
        self.assertFalse(_is_loopback_url("http://127.0.0.1"))

    async def test_sends_schema_constrained_request_to_local_ollama(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = FakeResponse(json.dumps({"steps": ["Kiểm tra đầu vào"]}))

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
                "OLLAMA_MODEL": "qwen2.5-coder:3b",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Hướng dẫn kiểm tra",
                step_count=1,
                allow_code=False,
            )

        self.assertIsInstance(result, HintDraft)
        client.post.assert_awaited_once()
        args, kwargs = client.post.await_args
        self.assertEqual(args[0], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(kwargs["json"]["model"], "qwen2.5-coder:3b")
        self.assertFalse(kwargs["json"]["stream"])
        self.assertEqual(kwargs["json"]["format"]["properties"]["steps"]["minItems"], 1)

    async def test_accepts_fix_schema_only_when_code_is_allowed(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = FakeResponse(
            json.dumps({"steps": ["Sửa điều kiện"], "suggested_code": "if valid:"})
        )

        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://localhost:11434", "AI_TIMEOUT_SECONDS": "22"},
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Cho phép bản sửa tối thiểu",
                step_count=1,
                allow_code=True,
            )

        self.assertIsInstance(result, FixDraft)
        self.assertEqual(result.suggested_code, "if valid:")

    async def test_rejects_non_local_ollama_url_before_sending_source(self):
        client = AsyncMock()
        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "https://example.com:11434", "AI_TIMEOUT_SECONDS": "22"},
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            with self.assertRaises(AIServiceError):
                await request_guidance(
                    '{"private_code":"do not send"}',
                    "instructions",
                    step_count=1,
                    allow_code=False,
                )

        client.post.assert_not_awaited()

    async def test_retries_malformed_model_output_once_and_accepts_valid_retry(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = [
            FakeResponse('{"steps": []}'),
            FakeResponse(json.dumps({"steps": ["Kiểm tra"]})),
        ]

        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "AI_TIMEOUT_SECONDS": "22"},
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "instructions",
                step_count=1,
                allow_code=False,
            )

        self.assertEqual(result.steps, ["Kiểm tra"])
        self.assertEqual(client.post.await_count, 2)

    async def test_retry_for_lower_level_guardrail_includes_level_specific_guidance(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = [
            FakeResponse(json.dumps({"steps": ["Kiểm tra `index + 1`"]})),
            FakeResponse(json.dumps({"steps": ["Hãy đối chiếu giới hạn vòng lặp."]})),
        ]

        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "AI_TIMEOUT_SECONDS": "22"},
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Chỉ trả lời bằng lời thường.",
                step_count=1,
                allow_code=False,
                output_validator=lambda draft: (
                    ["Level 1–2 không được chứa inline code."]
                    if "`" in draft.steps[0]
                    else []
                ),
            )

        self.assertEqual(result.steps, ["Hãy đối chiếu giới hạn vòng lặp."])
        retry_instructions = client.post.await_args_list[1].kwargs["json"]["messages"][0]["content"]
        self.assertIn("chỉ giữ tối đa một biểu thức ngắn", retry_instructions)

    async def test_repeated_guardrail_violation_returns_guardrail_violation_error_code(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = FakeResponse(json.dumps({"steps": ["Kiểm tra `index + 1`"]}))

        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://host.docker.internal:11435", "AI_TIMEOUT_SECONDS": "22"},
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            with self.assertRaises(AIServiceError) as ctx:
                await request_guidance(
                    '{"message":"test"}',
                    "Chỉ trả lời bằng lời thường.",
                    step_count=1,
                    allow_code=False,
                    output_validator=lambda _draft: ["Level 1 không được tiết lộ biểu thức."],
                )

        self.assertEqual(ctx.exception.error_code, "GUARDRAIL_VIOLATION")
        self.assertEqual(client.post.await_count, 3)

    async def test_sends_structured_request_to_openai_compatible_cloud_llm(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        fenced_json = "```json\n" + json.dumps({"steps": ["Kiểm tra biến chỉ số"], "reference_ids": []}) + "\n```"
        client.post.return_value = FakeResponse(
            "",
            json_data={"choices": [{"message": {"content": fenced_json}}]},
        )

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://api.groq.com/openai/v1/",
                "LLM_MODEL": "qwen-2.5-coder-32b",
                "LLM_API_KEY": "secret-cloud-key",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Chỉ giải thích bằng lời thường.",
                step_count=1,
                allow_code=False,
                available_reference_ids=[],
            )

        self.assertIsInstance(result, HintDraft)
        self.assertEqual(result.steps, ["Kiểm tra biến chỉ số"])
        args, kwargs = client.post.await_args
        self.assertEqual(args[0], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret-cloud-key")
        self.assertEqual(kwargs["json"]["model"], "qwen-2.5-coder-32b")
        self.assertEqual(kwargs["json"]["response_format"]["type"], "json_schema")

    async def test_openai_compatible_falls_back_to_json_object_when_json_schema_rejected(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = [
            FakeResponse("", status_code=400, json_data={"error": "json_schema unsupported"}),
            FakeResponse(
                "",
                json_data={"choices": [{"message": {"content": json.dumps({"steps": ["Kiểm tra log"], "suggested_code": "x = 1"})}}]},
            ),
        ]

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://gpu.example.com/v1",
                "LLM_MODEL": "qwen2.5-coder:7b",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Sửa tối thiểu.",
                step_count=1,
                allow_code=True,
            )

        self.assertIsInstance(result, FixDraft)
        self.assertEqual(result.suggested_code, "x = 1")
        self.assertEqual(client.post.await_args_list[1].kwargs["json"]["response_format"], {"type": "json_object"})

    async def test_remote_ollama_allowed_only_when_explicitly_enabled(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = FakeResponse(json.dumps({"steps": ["Kiểm tra giới hạn"]}))

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_BASE_URL": "https://gpu-ollama.example.com:11434",
                "ALLOW_REMOTE_OLLAMA": "true",
                "LLM_API_KEY": "gpu-token",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "instructions",
                step_count=1,
                allow_code=False,
            )

        self.assertEqual(result.steps, ["Kiểm tra giới hạn"])
        args, kwargs = client.post.await_args
        self.assertEqual(args[0], "https://gpu-ollama.example.com:11434/api/chat")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer gpu-token")

    async def test_openai_compatible_health_probe_checks_models_and_auth(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.get.side_effect = [
            FakeResponse("", json_data={"data": [{"id": "qwen-2.5-coder-32b"}]}),
            FakeResponse("", status_code=401, json_data={}),
        ]

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://api.groq.com/openai/v1",
                "LLM_MODEL": "qwen-2.5-coder-32b",
                "LLM_API_KEY": "valid-key",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            provider, model, status_ok = await check_llm_health()
            _, _, status_auth = await check_llm_health()

        self.assertEqual((provider, model, status_ok), ("openai_compatible", "qwen-2.5-coder-32b", "up"))
        self.assertEqual(status_auth, "auth_error")

    def test_retry_delay_uses_exponential_backoff_and_respects_retry_after(self):
        import httpx

        self.assertAlmostEqual(_retry_delay_seconds(0), 0.5)
        self.assertAlmostEqual(_retry_delay_seconds(1), 1.0)
        self.assertAlmostEqual(_retry_delay_seconds(2), 2.0)

        req = httpx.Request("POST", "https://example.invalid")
        resp = httpx.Response(429, headers={"Retry-After": "3"}, request=req)
        self.assertAlmostEqual(_retry_delay_seconds(0, response=resp, remaining_timeout=10.0), 3.0)
        self.assertAlmostEqual(_retry_delay_seconds(0, response=resp, remaining_timeout=2.0), 1.5)

    async def test_shared_http_client_is_reused_when_initialized(self):
        shared = init_http_client()
        try:
            async with _acquire_http_client(5.0) as (client_a, is_shared_a):
                async with _acquire_http_client(5.0) as (client_b, is_shared_b):
                    self.assertTrue(is_shared_a)
                    self.assertTrue(is_shared_b)
                    self.assertIs(client_a, shared)
                    self.assertIs(client_b, shared)
        finally:
            await close_http_client()
        self.assertTrue(shared.is_closed)

    def test_env_cache_avoids_rereading_unchanged_file_and_respects_os_environ(self):
        import tempfile
        from pathlib import Path

        clear_env_cache()
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("SAMPLE_KEY=from_file\n", encoding="utf-8")
            with patch("app.env_cache.dotenv_values", return_value={"SAMPLE_KEY": "from_file"}) as mocked:
                first = load_env_config(env_path)
                second = load_env_config(env_path)
                with patch.dict(os.environ, {"SAMPLE_KEY": "from_env"}, clear=False):
                    overridden = load_env_config(env_path)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(first["SAMPLE_KEY"], "from_file")
            self.assertEqual(second["SAMPLE_KEY"], "from_file")
            self.assertEqual(overridden["SAMPLE_KEY"], "from_env")

    async def test_request_guidance_falls_back_to_alternate_groq_model_on_429(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = [
            FakeResponse("", status_code=429),
            FakeResponse(
                "",
                json_data={"choices": [{"message": {"content": json.dumps({"steps": ["Đã chuyển model dự phòng"], "reference_ids": []})}}]},
            ),
        ]

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://api.groq.com/openai/v1",
                "LLM_MODEL": "qwen/qwen3.8-27b",
                "LLM_API_KEY": "gsk-test-key",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_guidance(
                '{"message":"test"}',
                "Hướng dẫn ngắn gọn.",
                step_count=1,
                allow_code=False,
                available_reference_ids=[],
            )

        self.assertEqual(result.steps, ["Đã chuyển model dự phòng"])
        self.assertEqual(client.post.await_count, 2)
        first_model = client.post.await_args_list[0].kwargs["json"]["model"]
        second_model = client.post.await_args_list[1].kwargs["json"]["model"]
        self.assertEqual(first_model, "qwen/qwen3.8-27b")
        self.assertNotEqual(second_model, first_model)

    async def test_request_multilevel_guidance_returns_all_three_levels_in_one_call(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        bundle_json = json.dumps(
            {
                "level_1_steps": ["Gợi ý 1", "Gợi ý 2"],
                "level_2_steps": ["Giải thích 1", "Giải thích 2", "Giải thích 3"],
                "level_3_steps": ["Dấu hiệu", "Nguyên nhân", "Hướng sửa", "Kiểm chứng"],
                "reference_ids": [],
                "root_cause_analysis": None,
                "suggested_code": "return 0.1",
                "suggested_fixes": [],
            }
        )
        client.post.return_value = FakeResponse(
            "",
            json_data={"choices": [{"message": {"content": bundle_json}}]},
        )

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
                "LLM_MODEL": "gemini-3.5-flash-lite",
                "LLM_API_KEY": "AIza-test",
                "AI_TIMEOUT_SECONDS": "22",
            },
            clear=False,
        ), patch("app.ai.httpx.AsyncClient", return_value=client):
            result = await request_multilevel_guidance(
                '{"message":"test"}',
                "Sinh 3 cấp độ.",
                level_step_counts=(2, 3, 4),
                available_reference_ids=[],
            )

        self.assertIsInstance(result, MultiLevelDraft)
        self.assertEqual(len(result.level_1_steps), 2)
        self.assertEqual(len(result.level_2_steps), 3)
        self.assertEqual(len(result.level_3_steps), 4)
        self.assertEqual(result.suggested_code, "return 0.1")
        client.post.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
