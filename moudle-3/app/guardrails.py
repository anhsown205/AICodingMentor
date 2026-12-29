import re

from app.schemas import HintLevel

FENCED_BLOCK = re.compile(r"(?ms)^[ \t]*(`{3,}|~{3,})[^\r\n]*\r?\n(.*?)\r?\n[ \t]*\1[ \t]*$")
INLINE_CODE = re.compile(r"`([^`\r\n]+)`")
CODE_LIKE = re.compile(r"(?:[=+\-*/<>!&|()\[\]{};:]|^\s*(?:return|if|for|while|def|class|const|let|var|import|from)\b)")
IDENTIFIER = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
INDENTED_CODE_LINE = re.compile(
    r"^(?: {4,}|\t)(?:(?:def|class|if|elif|else|for|while|return|const|let|var|import|from|public|private|protected|try|catch)\b.*|.*(?:==|!=|<=|>=|=>|->|\+=|-=|;|\{[ \t]*$|\}[ \t]*$))"
)
RAW_CODE_STATEMENT_LINE = re.compile(
    r"^[ \t]*(?:"
    r"(?:async\s+)?def\s+[A-Za-z_][A-Za-z0-9_]*\s*\("
    r"|class\s+[A-Za-z_][A-Za-z0-9_]*\s*[:({]"
    r"|function\s+[A-Za-z_$][A-Za-z0-9_$]*\s*\("
    r"|(?:for|while|if|elif)\s*\([^)\r\n]*\)\s*\{"
    r"|for\s+[A-Za-z_][A-Za-z0-9_,\s]*\s+in\s+.+:"
    r"|(?:if|elif|while)\s+[^:\r\n]+:\s*$"
    r"|(?:const|let|var)\s+[A-Za-z_$][A-Za-z0-9_$]*\s*="
    r"|(?:public|private|protected)\s+(?:static\s+)?[A-Za-z0-9_<>\[\]]+\s+[A-Za-z_][A-Za-z0-9_]*\s*\("
    r"|#include\s*[<\"][^>\r\n]+[>\"]"
    r"|return\s+[^\r\n]+;\s*$"
    r"|(?:print|console\.log|System\.out\.println)\s*\([^)\r\n]*\)\s*;?\s*$"
    r"|[A-Za-z_$][A-Za-z0-9_$.\[\]]*\s*(?:=|\+=|-=|\*=|/=)\s*[^\r\n]+;\s*$"
    r")"
)


def _normalize_code(value: str) -> str:
    return " ".join(value.split())


def validate_guidance(
    *,
    level: HintLevel,
    answer: str,
    suggested_code: str | None,
    source_code: str | None,
    require_solution: bool = False,
) -> list[str]:
    violations: list[str] = []
    if level != "Level 3" and suggested_code is not None:
        violations.append("suggested_code phải null ở Level 1 và Level 2.")

    if level == "Level 3":
        if require_solution and not suggested_code:
            violations.append("Cần trả bản sửa vì lỗi đã được xác định trong source.")
        return violations

    if FENCED_BLOCK.search(answer) or "~~~" in answer:
        violations.append("Level 1–2 không được chứa code block.")

    for line in answer.splitlines():
        if INDENTED_CODE_LINE.search(line) or RAW_CODE_STATEMENT_LINE.search(line):
            violations.append("Level 1–2 không được chứa đoạn mã hoặc câu lệnh code trực tiếp.")
            break

    source_lines = [_normalize_code(line) for line in (source_code or "").splitlines() if line.strip()]
    cited_source_lines: set[str] = set()
    for match in INLINE_CODE.finditer(answer):
        snippet = match.group(1).strip()
        if not snippet or IDENTIFIER.fullmatch(snippet) or not CODE_LIKE.search(snippet):
            continue
        if level == "Level 1":
            violations.append("Level 1 không được tiết lộ biểu thức hoặc đoạn code.")
            continue
        normalized = _normalize_code(snippet)
        source_line = next((line for line in source_lines if normalized in line), None)
        if source_line:
            cited_source_lines.add(source_line)
        else:
            violations.append("Level 2 chỉ được trích biểu thức có nguyên văn trong source.")
    if len(cited_source_lines) > 1:
        violations.append("Level 2 chỉ được trích tối đa một dòng mã nguồn.")

    return list(dict.fromkeys(violations))
