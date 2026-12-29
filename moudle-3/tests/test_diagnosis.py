import asyncio
import unittest

from app.ai import AIRequestTimeout
from app.diagnosis import (
    _confidence_report,
    _estimate_num_predict,
    _filter_reference_ids,
    _format_timeout_message,
    _processing_deadline,
    _resolve_reference_ids,
    _validation_report,
)
from app.guardrails import validate_guidance
from app.schemas import DiagnoseRequest


class ReferenceValidationTests(unittest.TestCase):
    def test_discards_unretrieved_reference_ids_and_counts_them(self):
        valid_ids, unknown_count = _filter_reference_ids(
            ["retrieved-a", "invented", "retrieved-a"],
            {"retrieved-a", "retrieved-b"},
        )

        self.assertEqual(valid_ids, ["retrieved-a", "retrieved-a"])
        self.assertEqual(unknown_count, 1)

    def test_resolves_short_reference_aliases_to_chunk_ids(self):
        resolved = _resolve_reference_ids(
            ["REF-1", "ref-2", "3", "unknown"],
            {"REF-1": "hash-a", "REF-2": "hash-b", "REF-3": "hash-c"},
        )

        self.assertEqual(resolved, ["hash-a", "hash-b", "hash-c", "unknown"])


class ProcessingDeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_is_reported_as_ai_timeout(self):
        with self.assertRaises(AIRequestTimeout) as ctx:
            async with _processing_deadline(0.001):
                await asyncio.sleep(0.01)
        self.assertIn("0.001 giây", str(ctx.exception))

    def test_timeout_message_reflects_configured_seconds(self):
        self.assertEqual(_format_timeout_message(90.0), "AI Engine vượt ngân sách xử lý 90 giây.")
        self.assertEqual(_format_timeout_message(22.5), "AI Engine vượt ngân sách xử lý 22.5 giây.")

    def test_level_three_num_predict_scales_with_source_length(self):
        self.assertEqual(_estimate_num_predict("Level 1", "x = 1"), 400)
        self.assertEqual(_estimate_num_predict("Level 2", "x = 1"), 600)
        self.assertEqual(_estimate_num_predict("Level 3", "x = 1"), 1600)
        self.assertGreater(_estimate_num_predict("Level 3", "a = 1\n" * 600), 1600)
        self.assertEqual(_estimate_num_predict("Level 3", "a = 1\n" * 5000), 4096)

    def test_guardrails_block_unfenced_and_indented_code_in_lower_levels(self):
        prose = validate_guidance(
            level="Level 1",
            answer="Hãy kiểm tra điều kiện dừng của vòng lặp và đối chiếu với độ dài danh sách.",
            suggested_code=None,
            source_code="for i in range(len(arr) + 1):\n    print(arr[i])",
        )
        raw_def = validate_guidance(
            level="Level 2",
            answer="Bạn có thể sửa như sau:\nfor i in range(len(arr)):\n    print(arr[i])",
            suggested_code=None,
            source_code="for i in range(len(arr) + 1):\n    print(arr[i])",
        )
        indented = validate_guidance(
            level="Level 1",
            answer="Gợi ý:\n    return total * 0.9;",
            suggested_code=None,
            source_code="return total",
        )
        self.assertEqual(prose, [])
        self.assertTrue(raw_def)
        self.assertTrue(indented)

    def test_execution_trace_upgrades_confidence_and_runtime_validation(self):
        request = DiagnoseRequest(
            request_id="550e8400-e29b-41d4-a716-446655440000",
            session_id="550e8400-e29b-41d4-a716-446655440001",
            hint_level="Level 2",
            message="Kiểm tra lỗi logic",
            code_snippet="def calc(x):\n    return x * 2",
            language="python",
            execution_trace={"exit_code": 1, "stderr": "AssertionError"},
        )
        static = {"supported": True, "syntax_valid": True, "symbols": [{"name": "calc"}]}
        confidence = _confidence_report(request, static)
        validation = _validation_report(
            static,
            rag_status="ready",
            reference_count=1,
            suggested_status="skipped",
            has_execution_trace=True,
            warnings=[],
        )
        runtime_check = next(c for c in validation.checks if c.name == "runtime_execution")
        self.assertEqual(confidence.level, "HIGH")
        self.assertEqual(runtime_check.status, "passed")


if __name__ == "__main__":
    unittest.main()
