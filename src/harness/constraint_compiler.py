import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from harness.lane_scheduler import LanePriority
from harness.upstream import IgnisClient
from harness.workspace import RunWorkspace

HardConstraintKind = Literal[
    "word_limit",
    "min_words",
    "char_limit",
    "regex_must_match",
    "regex_forbidden",
    "no_bullets",
    "required_headings",
    "json_valid",
    "json_schema",
    "exact_lines",
]


class HardConstraint(BaseModel):
    id: str
    kind: HardConstraintKind
    description: str
    params: dict[str, Any] = Field(default_factory=dict)


class SoftConstraint(BaseModel):
    id: str
    rule: str


class ConstraintContract(BaseModel):
    hard_constraints: list[HardConstraint] = Field(default_factory=list)
    soft_constraints: list[SoftConstraint] = Field(default_factory=list)
    requires_citations: bool = False
    requires_science_script: bool = False


_EMIT_CONTRACT_TOOL = {
    "type": "function",
    "function": {
        "name": "emit_contract",
        "description": (
            "Extract verifiable hard constraints and semantic soft constraints from the user prompt."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hard_constraints": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "kind": {
                                "type": "string",
                                "enum": [
                                    "word_limit",
                                    "min_words",
                                    "char_limit",
                                    "regex_must_match",
                                    "regex_forbidden",
                                    "no_bullets",
                                    "required_headings",
                                    "json_valid",
                                    "json_schema",
                                    "exact_lines",
                                ],
                            },
                            "description": {"type": "string"},
                            "params": {"type": "object"},
                        },
                        "required": ["id", "kind", "description"],
                    },
                },
                "soft_constraints": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "rule": {"type": "string"},
                        },
                        "required": ["id", "rule"],
                    },
                },
                "requires_citations": {"type": "boolean"},
                "requires_science_script": {"type": "boolean"},
            },
            "required": [
                "hard_constraints",
                "soft_constraints",
                "requires_citations",
                "requires_science_script",
            ],
        },
    },
}

_COMPILER_SYSTEM_PROMPT = """You are a strict Constraint Compiler.
Analyze the user prompt and call emit_contract ONLY with explicit, testable constraints actually stated in the prompt.
Rules:
- Put ONLY explicit, strictly required mechanically checkable rules in hard_constraints using exact params:
  * word_limit: {"max_words": <int>}
  * min_words: {"min_words": <int>}
  * char_limit: {"max_chars": <int>}
  * regex_must_match: {"pattern": "<regex>", "min_count": <optional int>, "max_count": <optional int>}
    (Use min_count when a pattern/word/all-caps/placeholder must appear at least N times;
     for LaTeX \boxed{...}, use "\\boxed\\{" so nested braces work cleanly.)
  * regex_forbidden: {"pattern": "<regex>"}
  * no_bullets: {} (ONLY when user explicitly forbids bullets/lists)
  * required_headings: {"headings": ["Heading 1", ...]}
  * json_valid: {}
  * exact_lines: {"count": <int>}
- Put tone, analytical depth, rigor, or semantic requirements in soft_constraints.
- NEVER add a hard constraint (especially no_bullets) unless the user prompt explicitly requires or forbids it.
- If the prompt includes a conditional fallback (e.g., "if X does not exist, state it cannot be verified"), combine the primary request and its fallback into ONE single conditional soft_constraint rather than separate unconditional rules.
- Set requires_citations=true if the user asks for paper/source citations.
- Set requires_science_script=true if the user asks for math derivation, dimensional/unit analysis, or numerical verification.
Do not invent constraints the user did not ask for."""


class ConstraintCompiler:
    """Compiles prose prompts into contract.json + runnable check_constraints.py via forced tool_choice."""

    def __init__(self, upstream: IgnisClient) -> None:
        self._upstream = upstream

    async def compile(
        self,
        user_prompt: str,
        *,
        client_response_format: dict[str, Any] | None = None,
        requires_citations_hint: bool = False,
        requires_science_hint: bool = False,
    ) -> ConstraintContract:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _COMPILER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        contract: ConstraintContract | None = None
        last_error = ""
        for attempt in range(2):
            if attempt == 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Previous emit_contract arguments failed schema validation: {last_error}. "
                            "Call emit_contract again with valid JSON matching the schema."
                        ),
                    }
                )
            res = await self._upstream.complete_chat(
                {
                    "messages": messages,
                    "enable_thinking": False,
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "tools": [_EMIT_CONTRACT_TOOL],
                    "tool_choice": {"type": "function", "function": {"name": "emit_contract"}},
                },
                priority=LanePriority.INTERACTIVE,
                preserve_thinking=False,
            )
            raw_args = ""
            if res.tool_calls:
                raw_args = res.tool_calls[0].get("function", {}).get("arguments", "")
            elif res.content:
                raw_args = res.content
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                contract = ConstraintContract.model_validate(parsed)
                break
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                last_error = str(exc)[:300]

        if contract is None:
            contract = ConstraintContract(
                soft_constraints=[
                    SoftConstraint(
                        id="S1",
                        rule="Fully and accurately satisfy all explicit requirements in the user prompt.",
                    )
                ],
                requires_citations=requires_citations_hint,
                requires_science_script=requires_science_hint,
            )

        if requires_citations_hint:
            contract.requires_citations = True
        if requires_science_hint:
            contract.requires_science_script = True

        # Capture client-supplied response_format json_schema (stripped from Ignis upstream) as a hard check
        if isinstance(client_response_format, dict):
            rf_type = client_response_format.get("type")
            if rf_type == "json_object":
                contract.hard_constraints.append(
                    HardConstraint(
                        id=f"H{len(contract.hard_constraints) + 1}",
                        kind="json_valid",
                        description="Output must be valid JSON object (from response_format)",
                    )
                )
            elif rf_type == "json_schema":
                schema = (client_response_format.get("json_schema") or {}).get("schema") or {}
                contract.hard_constraints.append(
                    HardConstraint(
                        id=f"H{len(contract.hard_constraints) + 1}",
                        kind="json_schema",
                        description="Output must be valid JSON matching client response_format schema",
                        params={"schema": schema},
                    )
                )

        return contract


def generate_check_constraints_script(contract: ConstraintContract) -> str:
    """Emit deterministic self-contained Python assertion script for /artifact.md."""
    contract_json = json.dumps(contract.model_dump(), ensure_ascii=False)
    return f"""import json
import re
import sys
from pathlib import Path

CONTRACT = json.loads({contract_json!r})
ARTIFACT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/artifact.md")
TEXT = ARTIFACT_PATH.read_text(encoding="utf-8") if ARTIFACT_PATH.is_file() else ""
FAILURES = []


def check_json_schema_basic(data, schema, path="$"):
    expected_type = schema.get("type")
    type_map = {{
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }}
    if expected_type in type_map:
        if expected_type == "integer" and isinstance(data, bool):
            return [f"{{path}}: expected integer, got bool"]
        if not isinstance(data, type_map[expected_type]):
            return [f"{{path}}: expected {{expected_type}}, got {{type(data).__name__}}"]
    errs = []
    if isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                errs.append(f"{{path}}: missing required key '{{req}}'")
        props = schema.get("properties", {{}})
        for k, v in data.items():
            if k in props:
                errs.extend(check_json_schema_basic(v, props[k], f"{{path}}.{{k}}"))
            elif schema.get("additionalProperties") is False:
                errs.append(f"{{path}}: unexpected key '{{k}}'")
    elif isinstance(data, list) and "items" in schema:
        for i, item in enumerate(data):
            errs.extend(check_json_schema_basic(item, schema["items"], f"{{path}}[{{i}}]"))
    return errs


for hc in CONTRACT.get("hard_constraints", []):
    hid = hc["id"]
    kind = hc["kind"]
    params = hc.get("params") or {{}}
    desc = hc.get("description", kind)

    if kind == "word_limit":
        max_w = int(params.get("max_words", 0))
        words = len(re.findall(r"\\b\\w+\\b", TEXT))
        if max_w > 0 and words > max_w:
            FAILURES.append(f"{{hid}} ({{desc}}): word count {{words}} exceeds limit {{max_w}}")

    elif kind == "min_words":
        min_w = int(params.get("min_words", 0))
        words = len(re.findall(r"\\b\\w+\\b", TEXT))
        if words < min_w:
            FAILURES.append(f"{{hid}} ({{desc}}): word count {{words}} below minimum {{min_w}}")

    elif kind == "char_limit":
        max_c = int(params.get("max_chars", 0))
        if max_c > 0 and len(TEXT) > max_c:
            FAILURES.append(f"{{hid}} ({{desc}}): char length {{len(TEXT)}} exceeds limit {{max_c}}")

    elif kind == "no_bullets":
        bullet_lines = [
            i + 1
            for i, ln in enumerate(TEXT.splitlines())
            if re.match(r"^\\s*(?:[-*•]|\\d+\\.)\\s+", ln)
        ]
        if bullet_lines:
            FAILURES.append(f"{{hid}} ({{desc}}): bullet/list lines found at {{bullet_lines[:5]}}")

    elif kind == "regex_must_match":
        pat = params.get("pattern", "")
        if pat:
            try:
                matches = list(re.finditer(pat, TEXT, re.M))
            except re.error:
                matches = None
            if matches is not None:
                min_cnt = params.get("min_count")
                max_cnt = params.get("max_count")
                if min_cnt is None and max_cnt is None:
                    min_cnt = 1
                if min_cnt is not None and len(matches) < int(min_cnt):
                    FAILURES.append(
                        f"{{hid}} ({{desc}}): pattern {{pat!r}} matched {{len(matches)}} times, need >= {{int(min_cnt)}}"
                    )
                if max_cnt is not None and len(matches) > int(max_cnt):
                    FAILURES.append(
                        f"{{hid}} ({{desc}}): pattern {{pat!r}} matched {{len(matches)}} times, need <= {{int(max_cnt)}}"
                    )

    elif kind == "regex_forbidden":
        pat = params.get("pattern", "")
        if pat:
            # Respect case when pattern explicitly targets letter-case ranges like [A-Z] or [a-z].
            has_case_class = bool(re.search(r"\\[(?:A-Z|a-z)", pat))
            flags = re.M if (params.get("case_sensitive") or has_case_class) else (re.M | re.I)
            try:
                if re.search(pat, TEXT, flags):
                    FAILURES.append(f"{{hid}} ({{desc}}): forbidden pattern {{pat!r}} matched")
            except re.error:
                pass

    elif kind == "required_headings":
        for heading in params.get("headings") or []:
            if heading.lower() not in TEXT.lower():
                FAILURES.append(f"{{hid}} ({{desc}}): missing required heading {{heading!r}}")

    elif kind == "exact_lines":
        expected = int(params.get("count", 0))
        non_empty = [ln for ln in TEXT.splitlines() if ln.strip()]
        if expected > 0 and len(non_empty) != expected:
            FAILURES.append(f"{{hid}} ({{desc}}): expected {{expected}} non-empty lines, got {{len(non_empty)}}")

    elif kind in ("json_valid", "json_schema"):
        raw = TEXT.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\\n|\\n```$", "", raw).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            FAILURES.append(f"{{hid}} ({{desc}}): invalid JSON ({{exc}})")
        else:
            if kind == "json_schema" and params.get("schema"):
                for err in check_json_schema_basic(obj, params["schema"]):
                    FAILURES.append(f"{{hid}} ({{desc}}): {{err}}")

if FAILURES:
    for f in FAILURES:
        print("FAIL:", f, file=sys.stderr)
    sys.exit(1)

print(f"PASS: {{len(CONTRACT.get('hard_constraints', []))}} hard constraints verified.")
"""


def write_contract_and_checks(ws: RunWorkspace, contract: ConstraintContract) -> None:
    ws.write_json(ws.contract_path, contract.model_dump())
    script = generate_check_constraints_script(contract)
    (ws.tests_dir / "check_constraints.py").write_text(script, encoding="utf-8")
