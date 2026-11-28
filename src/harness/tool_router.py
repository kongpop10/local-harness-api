from dataclasses import dataclass
from typing import Any

from harness.decisions import DecisionEngine, NoulQ

MAX_ACTIVE_TOOLS = 6


@dataclass(frozen=True, slots=True)
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]
    mandatory: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def build_default_tools() -> list[ToolDef]:
    """Core meta-toolset (<=6 tools) covering sandbox, workspace, retrieval, and stop-hook."""
    return [
        ToolDef(
            name="run_python",
            description=(
                "Run isolated Python code inside bwrap sandbox with sympy, pint, numpy, scipy, "
                "and pytest (no network). Use to verify math, units, simulations, or write "
                "tests/verify_science.py."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code to execute"},
                    "filename": {
                        "type": "string",
                        "description": "Relative path in workspace/ or tests/ (e.g. tests/verify_science.py)",
                        "default": "run_snippet.py",
                    },
                },
                "required": ["code"],
            },
        ),
        ToolDef(
            name="workspace_fs",
            description="Read or write files inside the per-run workspace/ or tests/ directory.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read", "write", "list"]},
                    "path": {"type": "string", "default": "."},
                    "content": {"type": "string"},
                },
                "required": ["action"],
            },
        ),
        ToolDef(
            name="search_academic",
            description=(
                "Search arXiv, Crossref, and Semantic Scholar for primary papers and compact "
                "relevant findings into evidence_store.json."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
        ),
        ToolDef(
            name="fetch_document",
            description=(
                "Fetch a URL or PDF (or read an allowlisted local PDF/text file), extract text "
                "(with vision fallback for dense equations/tables), and store cited excerpts in "
                "evidence_store.json."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "HTTP(S) URL or local file path"},
                    "query": {"type": "string", "description": "Focus query for relevance filtering"},
                },
                "required": ["source"],
            },
        ),
        ToolDef(
            name="submit_artifact",
            description=(
                "Submit the final verified answer artifact. Triggers Gate 1 deterministic checks "
                "and Gate 2 verification before releasing output to the user."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Complete final answer text"},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Evidence IDs (e.g. E1, E2) cited in the artifact",
                    },
                    "verification_scripts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verification scripts created (e.g. tests/verify_science.py)",
                    },
                },
                "required": ["content"],
            },
            mandatory=True,
        ),
    ]


class ToolRouter:
    """Registry that enforces the <=6 active tools per turn cap via DecisionEngine pruning."""

    def __init__(self, tools: list[ToolDef] | None = None) -> None:
        self._tools: dict[str, ToolDef] = {t.name: t for t in (tools or build_default_tools())}

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool

    @property
    def all_tools(self) -> list[ToolDef]:
        return list(self._tools.values())

    async def select_tools(
        self,
        task_state: str,
        decision_engine: DecisionEngine,
        *,
        task_id: str | None = None,
        max_tools: int = MAX_ACTIVE_TOOLS,
        allowed_names: set[str] | None = None,
    ) -> list[ToolDef]:
        pool = [
            t
            for t in self._tools.values()
            if allowed_names is None or t.name in allowed_names or t.mandatory
        ]
        if len(pool) <= max_tools:
            return pool

        mandatory = [t for t in pool if t.mandatory]
        optional = [t for t in pool if not t.mandatory]
        budget = max(0, max_tools - len(mandatory))
        if budget == 0:
            return mandatory[:max_tools]

        # Single batched DecisionEngine noul filter over candidate tools
        questions = {
            f"tool_{t.name}": NoulQ(
                instructions=(
                    f"Is tool '{t.name}' ({t.description[:180]}) directly needed for this task?"
                )
            )
            for t in optional
        }
        res = await decision_engine.decide(
            task_state,
            questions,
            task_id=task_id,
            stage="tool_prune",
            escalate_dead_band=False,
        )
        ranked = sorted(
            optional,
            key=lambda t: res.answers[f"tool_{t.name}"].noul or 0.0,
            reverse=True,
        )
        chosen = [
            t for t in ranked if (res.answers[f"tool_{t.name}"].noul or 0.0) >= 0.35
        ][:budget]
        return [*chosen, *mandatory][:max_tools]
