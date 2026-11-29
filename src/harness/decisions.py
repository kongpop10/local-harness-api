import hashlib
import json
import re
import time
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

import aiosqlite
import httpx
from pydantic import BaseModel, Field

from harness.config import Settings
from harness.lane_scheduler import LanePriority, LaneScheduler, UpstreamBusyError


class ChoiceQ(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str] = Field(min_length=2, max_length=255)


class ScoreQ(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str] = Field(min_length=2, max_length=10)


class NoulQ(BaseModel):
    type: Literal["noul"] = "noul"
    instructions: str


QuestionSpec = ChoiceQ | ScoreQ | NoulQ


class DecisionBand(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    ESCALATE = "ESCALATE"


class QuestionAnswer(BaseModel):
    id: str
    type: Literal["choice", "score", "noul", "error"]
    band: DecisionBand
    backend: str
    choice: str | None = None
    score: float | None = None
    noul: float | None = None
    confidence: float | None = None
    certainty: float = 0.0
    probabilities: dict[str, float] | None = None
    legend: dict[str, str] | None = None
    error_code: str | None = None
    error_message: str | None = None


class DecisionBatchResult(BaseModel):
    answers: dict[str, QuestionAnswer]
    backend: str
    route_reason: str
    latency_ms: float
    escalated_ids: list[str] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)


class DecisionEngine(Protocol):
    async def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        *,
        task_id: str | None = None,
        stage: str = "generic",
        privacy_local_only: bool = False,
        escalate_dead_band: bool = True,
    ) -> DecisionBatchResult: ...


def evaluate_band(
    q_id: str,
    raw: dict[str, Any],
    *,
    backend: str,
    noul_pass: float = 0.85,
    noul_fail: float = 0.30,
    choice_conf: float = 0.80,
) -> QuestionAnswer:
    """Convert raw System One answer into typed QuestionAnswer with 3-band verdict."""
    q_type = str(raw.get("type") or "error")
    if q_type == "error":
        return QuestionAnswer(
            id=q_id,
            type="error",
            band=DecisionBand.ESCALATE,
            backend=backend,
            certainty=0.0,
            error_code=str(raw.get("code") or "unknown_error"),
            error_message=str(raw.get("message") or ""),
        )

    if q_type == "noul":
        p = float(raw["noul"])
        certainty = max(p, 1.0 - p)
        if p >= noul_pass:
            band = DecisionBand.PASS
        elif p <= noul_fail:
            band = DecisionBand.FAIL
        else:
            band = DecisionBand.ESCALATE
        return QuestionAnswer(
            id=q_id,
            type="noul",
            band=band,
            backend=backend,
            noul=p,
            certainty=certainty,
        )

    if q_type == "choice":
        probs = raw.get("probabilities")
        conf = raw.get("confidence")
        if conf is None and isinstance(probs, dict) and probs:
            conf = max(float(v) for v in probs.values())
        conf_f = float(conf) if conf is not None else 0.0
        band = DecisionBand.PASS if conf_f >= choice_conf else DecisionBand.ESCALATE
        return QuestionAnswer(
            id=q_id,
            type="choice",
            band=band,
            backend=backend,
            choice=str(raw.get("choice")),
            confidence=conf_f,
            certainty=conf_f,
            probabilities={str(k): float(v) for k, v in probs.items()} if probs else None,
        )

    if q_type == "score":
        probs = raw.get("probabilities")
        conf = raw.get("confidence")
        if conf is None and isinstance(probs, dict) and probs:
            conf = max(float(v) for v in probs.values())
        conf_f = float(conf) if conf is not None else 0.0
        band = DecisionBand.PASS if conf_f >= choice_conf else DecisionBand.ESCALATE
        legend = raw.get("legend")
        return QuestionAnswer(
            id=q_id,
            type="score",
            band=band,
            backend=backend,
            score=float(raw["score"]),
            confidence=conf_f,
            certainty=conf_f,
            probabilities={str(k): float(v) for k, v in probs.items()} if probs else None,
            legend={str(k): str(v) for k, v in legend.items()} if legend else None,
        )

    return QuestionAnswer(
        id=q_id,
        type="error",
        band=DecisionBand.ESCALATE,
        backend=backend,
        certainty=0.0,
        error_code="unsupported_type",
        error_message=f"Unexpected answer type: {q_type}",
    )


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    """Minimal .env parser for optional JEV_ENV_FILE without printing or mutating values."""
    path = path.expanduser()
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


def resolve_jev_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith(("/systemone", "/decide")):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/systemone"
    return f"{clean}/v1/systemone"


def resolve_jev_credentials(settings: Settings) -> tuple[str | None, str, str]:
    """Return (token, endpoint_url, model) from Settings with optional JEV_ENV_FILE fallback."""
    token = settings.jev_api_token.get_secret_value() if settings.jev_api_token else ""
    base_url = settings.jev_base_url
    model = settings.jev_model

    file_vals: dict[str, str] = {}
    if settings.jev_env_file is not None and (not token):
        file_vals = _parse_dotenv_file(settings.jev_env_file)

    if not token:
        token = file_vals.get("JEV_API_TOKEN") or file_vals.get("TYPESAFE_API_KEY") or ""
    if file_vals.get("JEV_BASE_URL") and base_url == "https://api.typesafe.ai/v1":
        base_url = file_vals["JEV_BASE_URL"]
    if file_vals.get("JEV_MODEL") and model == "jev-1.14":
        model = file_vals["JEV_MODEL"]

    return (token or None), resolve_jev_endpoint(base_url), model


class DecisionTelemetryStore:
    """Async SQLite WAL store logging decision telemetry for calibration (never logs secrets)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._initialized = False

    async def _ensure_schema(self, db: aiosqlite.Connection) -> None:
        if self._initialized:
            return
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS decision_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                task_id TEXT,
                stage TEXT NOT NULL,
                backend TEXT NOT NULL,
                route_reason TEXT NOT NULL,
                state_sha256 TEXT NOT NULL,
                state_chars INTEGER NOT NULL,
                questions_json TEXT NOT NULL,
                answers_json TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                escalated INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        await db.commit()
        self._initialized = True

    async def record(
        self,
        *,
        task_id: str | None,
        stage: str,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        result: DecisionBatchResult,
    ) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        state_str = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
        digest = hashlib.sha256(state_str.encode("utf-8")).hexdigest()
        q_json = json.dumps({k: v.model_dump() for k, v in questions.items()})
        a_json = json.dumps({k: v.model_dump() for k, v in result.answers.items()})

        async with aiosqlite.connect(self._db_path) as db:
            await self._ensure_schema(db)
            await db.execute(
                """
                INSERT INTO decision_events (
                    ts_utc, task_id, stage, backend, route_reason,
                    state_sha256, state_chars, questions_json, answers_json,
                    latency_ms, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    task_id,
                    stage,
                    result.backend,
                    result.route_reason,
                    digest,
                    len(state_str),
                    q_json,
                    a_json,
                    result.latency_ms,
                    1 if result.escalated_ids else 0,
                ),
            )
            await db.commit()


class IgnisSystemOneBackend:
    """Primary local System One client calling Ignis POST /v1/systemone.

    Model-agnostic: omits 'model' unless pinned in Settings so Ignis routes to whichever model is
    currently loaded on :8080, and sets enable_thinking=False for fast zero-decode readout.
    """

    name = "ignis_systemone"

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._client = client

    async def decide_raw(
        self, state: str | dict[str, Any], questions: dict[str, QuestionSpec]
    ) -> tuple[dict[str, QuestionAnswer], dict[str, Any], float]:
        url = f"{self._settings.upstream_base_url.rstrip('/')}/systemone"
        payload: dict[str, Any] = {
            "state": state,
            "questions": {k: v.model_dump() for k, v in questions.items()},
        }
        if self._settings.upstream_model:
            payload["model"] = self._settings.upstream_model
        if self._settings.decision_disable_thinking:
            payload["enable_thinking"] = False

        t0 = time.perf_counter()
        resp = await self._client.post(url, json=payload, timeout=15.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 503:
            raise UpstreamBusyError("Ignis /v1/systemone returned 503")
        resp.raise_for_status()
        body = resp.json()

        raw_answers = body.get("answers") or {}
        parsed = {
            qid: evaluate_band(
                qid,
                raw_answers.get(qid, {"type": "error", "code": "missing_answer"}),
                backend=self.name,
                noul_pass=self._settings.noul_pass_threshold,
                noul_fail=self._settings.noul_fail_threshold,
                choice_conf=self._settings.choice_confidence_threshold,
            )
            for qid in questions
        }
        return parsed, (body.get("usage") or {}), latency_ms


class JevApiBackend:
    """Overflow and escalation backend calling hosted TypeSafe Jev API."""

    name = "jev_api"

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._client = client
        self._token, self._endpoint, self._model = resolve_jev_credentials(settings)

    @property
    def available(self) -> bool:
        return bool(self._token)

    async def decide_raw(
        self, state: str | dict[str, Any], questions: dict[str, QuestionSpec]
    ) -> tuple[dict[str, QuestionAnswer], dict[str, Any], float]:
        if not self._token:
            raise RuntimeError("JEV_API_TOKEN not configured")

        payload: dict[str, Any] = {
            "model": self._model,
            "state": state,
            "questions": {k: v.model_dump() for k, v in questions.items()},
        }
        t0 = time.perf_counter()
        resp = await self._client.post(
            self._endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {self._token}"},
            timeout=15.0,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        body = resp.json()

        raw_answers = body.get("answers") or {}
        parsed = {
            qid: evaluate_band(
                qid,
                raw_answers.get(qid, {"type": "error", "code": "missing_answer"}),
                backend=self.name,
                noul_pass=self._settings.noul_pass_threshold,
                noul_fail=self._settings.noul_fail_threshold,
                choice_conf=self._settings.choice_confidence_threshold,
            )
            for qid in questions
        }
        return parsed, (body.get("usage") or {}), latency_ms


_UNSUPPORTED_SYSTEMONE_STATUSES = {404, 405, 501}
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


class OpenAIChatDecisionBackend:
    """OpenAI-compatible fallback decision backend for Ollama, llama.cpp, vLLM, and LM Studio.

    Uses a single forced named tool_choice call on /v1/chat/completions (falling back once to
    plain JSON output if the upstream rejects named tool_choice) so non-Ignis servers work out
    of the box without /v1/systemone.
    """

    name = "openai_chat"

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient,
        lane_scheduler: LaneScheduler,
    ) -> None:
        self._settings = settings
        self._client = client
        self._lanes = lane_scheduler

    @staticmethod
    def _build_tool_schema(questions: dict[str, QuestionSpec]) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        for qid, spec in questions.items():
            if isinstance(spec, ChoiceQ):
                properties[qid] = {
                    "type": "object",
                    "description": f"{spec.instructions} Criteria: {json.dumps(spec.criteria)}",
                    "properties": {
                        "choice": {"type": "string", "enum": list(spec.criteria.keys())},
                        "confidence": {"type": "number"},
                    },
                    "required": ["choice", "confidence"],
                }
            elif isinstance(spec, ScoreQ):
                max_idx = max(1, len(spec.criteria) - 1)
                rubric = "; ".join(f"{i}={c}" for i, c in enumerate(spec.criteria))
                properties[qid] = {
                    "type": "object",
                    "description": f"{spec.instructions} Scale 0..{max_idx}: {rubric}",
                    "properties": {
                        "score": {"type": "number"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["score", "confidence"],
                }
            else:
                properties[qid] = {
                    "type": "object",
                    "description": f"{spec.instructions} Return probability in [0.0, 1.0].",
                    "properties": {"noul": {"type": "number"}},
                    "required": ["noul"],
                }
        return {
            "type": "function",
            "function": {
                "name": "emit_decisions",
                "description": "Return calibrated typed answers for every question ID.",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(questions.keys()),
                },
            },
        }

    def _parse_answers(
        self, raw_obj: dict[str, Any], questions: dict[str, QuestionSpec]
    ) -> dict[str, QuestionAnswer]:
        parsed: dict[str, QuestionAnswer] = {}
        for qid, spec in questions.items():
            entry = raw_obj.get(qid)
            if not isinstance(entry, dict):
                raw_ans: dict[str, Any] = {"type": "error", "code": "missing_answer"}
            elif isinstance(spec, ChoiceQ):
                choice = str(entry.get("choice") or "")
                if choice not in spec.criteria:
                    raw_ans = {"type": "error", "code": "invalid_choice"}
                else:
                    raw_ans = {
                        "type": "choice",
                        "choice": choice,
                        "confidence": _clamp(entry.get("confidence"), 0.0, 1.0, 0.5),
                    }
            elif isinstance(spec, ScoreQ):
                max_idx = float(max(1, len(spec.criteria) - 1))
                raw_ans = {
                    "type": "score",
                    "score": _clamp(entry.get("score"), 0.0, max_idx, 1.0),
                    "confidence": _clamp(entry.get("confidence"), 0.0, 1.0, 0.5),
                }
            else:
                p_val = entry.get("noul")
                if p_val is None:
                    p_val = entry.get("probability")
                raw_ans = {"type": "noul", "noul": _clamp(p_val, 0.0, 1.0, 0.5)}

            parsed[qid] = evaluate_band(
                qid,
                raw_ans,
                backend=self.name,
                noul_pass=self._settings.noul_pass_threshold,
                noul_fail=self._settings.noul_fail_threshold,
                choice_conf=self._settings.choice_confidence_threshold,
            )
        return parsed

    async def decide_raw(
        self, state: str | dict[str, Any], questions: dict[str, QuestionSpec]
    ) -> tuple[dict[str, QuestionAnswer], dict[str, Any], float]:
        info = await self._lanes.resolve_upstream_model(self._client)
        model = self._settings.upstream_model or info.model_id or "default"
        state_str = (
            state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
        )
        tool_spec = self._build_tool_schema(questions)
        q_desc = json.dumps({k: v.model_dump() for k, v in questions.items()}, ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a calibrated System-One decision head. Evaluate STATE against each "
                    "question in QUESTIONS and call emit_decisions with calibrated probabilities "
                    "in [0.0, 1.0]. Be concise and do not explain."
                ),
            },
            {
                "role": "user",
                "content": f"STATE:\n{state_str[:12000]}\n\nQUESTIONS:\n{q_desc}",
            },
        ]
        url = f"{self._settings.upstream_base_url.rstrip('/')}/chat/completions"

        async def _post(body: dict[str, Any]) -> httpx.Response:
            async with self._lanes.acquire(LanePriority.INTERACTIVE):
                resp = await self._client.post(url, json=body, timeout=45.0)
            if resp.status_code == 503:
                raise UpstreamBusyError("OpenAI fallback decision endpoint returned 503")
            return resp

        t0 = time.perf_counter()
        tool_body: dict[str, Any] = {
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": messages,
            "tools": [tool_spec],
            "tool_choice": {"type": "function", "function": {"name": "emit_decisions"}},
        }
        resp = await self._lanes.run_with_503_retry(lambda: _post(tool_body), max_wait_sec=30.0)
        if resp.status_code in (400, 422):
            # Fallback once for local servers/models that do not support named tool_choice.
            json_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a calibrated System-One decision head. Return ONLY a raw JSON "
                        "object mapping each question ID to its typed answer "
                        '({"choice": ..., "confidence": 0..1} | {"score": ..., "confidence": 0..1}'
                        ' | {"noul": 0..1}). No prose or markdown.'
                    ),
                },
                messages[1],
            ]
            plain_body: dict[str, Any] = {
                "model": model,
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": json_messages,
            }
            resp = await self._lanes.run_with_503_retry(
                lambda: _post(plain_body), max_wait_sec=30.0
            )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        body = resp.json()

        choices = body.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        raw_obj: dict[str, Any] = {}
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "emit_decisions":
                args = fn.get("arguments")
                if isinstance(args, dict):
                    raw_obj = args
                elif isinstance(args, str):
                    raw_obj = _extract_json_object(args)
                break
        if not raw_obj:
            raw_obj = _extract_json_object(str(msg.get("content") or ""))

        return self._parse_answers(raw_obj, questions), (body.get("usage") or {}), latency_ms


class CascadeDecisionBackend:
    """Ignis /v1/systemone primary with OpenAI chat fallback and Jev overflow/escalation."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient,
        lane_scheduler: LaneScheduler,
        telemetry: DecisionTelemetryStore | None = None,
    ) -> None:
        self._settings = settings
        self._ignis = IgnisSystemOneBackend(settings, client)
        self._openai_chat = OpenAIChatDecisionBackend(settings, client, lane_scheduler)
        self._jev = JevApiBackend(settings, client)
        self._lanes = lane_scheduler
        self._telemetry = telemetry
        self._systemone_supported: bool | None = (
            False if settings.decision_backend == "openai_chat" else None
        )

    @property
    def jev_available(self) -> bool:
        return self._jev.available

    @property
    def systemone_supported(self) -> bool | None:
        return self._systemone_supported

    async def _call_ignis_with_lane_wait(
        self, state: str | dict[str, Any], questions: dict[str, QuestionSpec]
    ) -> tuple[dict[str, QuestionAnswer], dict[str, Any], float]:
        async def _once() -> tuple[dict[str, QuestionAnswer], dict[str, Any], float]:
            async with self._lanes.acquire(LanePriority.INTERACTIVE):
                answers, usage, ms = await self._ignis.decide_raw(state, questions)
            self._systemone_supported = True
            if any(a.error_code == "engine_full" for a in answers.values()):
                raise UpstreamBusyError("Ignis /v1/systemone reported engine_full")
            return answers, usage, ms

        return await self._lanes.run_with_503_retry(_once, max_wait_sec=30.0)

    async def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        *,
        task_id: str | None = None,
        stage: str = "generic",
        privacy_local_only: bool = False,
        escalate_dead_band: bool = True,
    ) -> DecisionBatchResult:
        local_only = (
            privacy_local_only
            or self._settings.privacy_local_only
            or self._settings.decision_backend in ("ignis_only", "openai_chat")
            or not self._jev.available
        )

        # Explicit OpenAI-compatible chat decision backend (Ollama / llama.cpp / vLLM / LM Studio)
        if self._settings.decision_backend == "openai_chat":
            answers, usage, ms = await self._openai_chat.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._openai_chat.name,
                route_reason="primary_openai_chat",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Jev-only mode (unless privacy_local_only explicitly overrides)
        if self._settings.decision_backend == "jev_only" and not privacy_local_only:
            answers, usage, ms = await self._jev.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._jev.name,
                route_reason="primary_jev",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Fast-path overflow when all upstream decode lanes are busy
        if not local_only and self._lanes.lanes_saturated:
            answers, usage, ms = await self._jev.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._jev.name,
                route_reason="lanes_saturated",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Cached non-Ignis upstream (previous /v1/systemone returned 404/405/501)
        if self._systemone_supported is False:
            answers, usage, ms = await self._openai_chat.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._openai_chat.name,
                route_reason="openai_chat_fallback",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Strict local-only path: wait cleanly on LaneScheduler, auto-falling back if no /systemone
        if local_only:
            try:
                answers, usage, ms = await self._call_ignis_with_lane_wait(state, questions)
                backend_used = self._ignis.name
                route_reason = "primary_local_only"
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _UNSUPPORTED_SYSTEMONE_STATUSES:
                    raise
                self._systemone_supported = False
                answers, usage, ms = await self._openai_chat.decide_raw(state, questions)
                backend_used = self._openai_chat.name
                route_reason = "systemone_unsupported_fallback"
            result = DecisionBatchResult(
                answers=answers,
                backend=backend_used,
                route_reason=route_reason,
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Cascade path: try Ignis first; fall back to openai_chat on 404/405/501, or Jev on busy
        t_total = time.perf_counter()
        route_reason = "primary"
        backend_used = self._ignis.name
        escalated_ids: list[str] = []

        try:
            answers, usage, _ = await self._ignis.decide_raw(state, questions)
            self._systemone_supported = True
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in _UNSUPPORTED_SYSTEMONE_STATUSES:
                self._systemone_supported = False
                answers, usage, ms = await self._openai_chat.decide_raw(state, questions)
                result = DecisionBatchResult(
                    answers=answers,
                    backend=self._openai_chat.name,
                    route_reason="systemone_unsupported_fallback",
                    latency_ms=ms,
                    usage=usage,
                )
                await self._log(task_id, stage, state, questions, result)
                return result
            answers, usage, ms = await self._jev.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._jev.name,
                route_reason="engine_full_overflow",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result
        except (UpstreamBusyError, httpx.HTTPError):
            answers, usage, ms = await self._jev.decide_raw(state, questions)
            result = DecisionBatchResult(
                answers=answers,
                backend=self._jev.name,
                route_reason="engine_full_overflow",
                latency_ms=ms,
                usage=usage,
            )
            await self._log(task_id, stage, state, questions, result)
            return result

        # Check for per-question engine_full or errors returned inside HTTP 200
        errored_ids = [qid for qid, ans in answers.items() if ans.type == "error"]
        if errored_ids:
            sub_q = {qid: questions[qid] for qid in errored_ids}
            jev_ans, jev_usage, _ = await self._jev.decide_raw(state, sub_q)
            answers.update(jev_ans)
            usage = {**usage, "jev_overflow_usage": jev_usage}
            route_reason = "engine_full_overflow"
            backend_used = (
                self._jev.name if len(errored_ids) == len(questions) else "cascade_mixed"
            )

        # Dead-band escalation: re-query only uncertain Ignis answers on Jev
        if escalate_dead_band:
            uncertain_ids = [
                qid
                for qid, ans in answers.items()
                if ans.backend == self._ignis.name and ans.band == DecisionBand.ESCALATE
            ]
            if uncertain_ids:
                sub_q = {qid: questions[qid] for qid in uncertain_ids}
                try:
                    jev_ans, jev_usage, _ = await self._jev.decide_raw(state, sub_q)
                    answers.update(jev_ans)
                    escalated_ids = uncertain_ids
                    usage = {**usage, "jev_escalation_usage": jev_usage}
                    route_reason = "dead_band_escalation"
                    backend_used = "cascade_mixed"
                except httpx.HTTPError:
                    # Keep Ignis ESCALATE verdict so Gate 2 can fall back to generative critic
                    pass

        total_ms = (time.perf_counter() - t_total) * 1000.0
        result = DecisionBatchResult(
            answers=answers,
            backend=backend_used,
            route_reason=route_reason,
            latency_ms=total_ms,
            escalated_ids=escalated_ids,
            usage=usage,
        )
        await self._log(task_id, stage, state, questions, result)
        return result

    async def _log(
        self,
        task_id: str | None,
        stage: str,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        result: DecisionBatchResult,
    ) -> None:
        if self._telemetry is None:
            return
        await self._telemetry.record(
            task_id=task_id,
            stage=stage,
            state=state,
            questions=questions,
            result=result,
        )


def build_ingress_triage_questions() -> dict[str, QuestionSpec]:
    """Standard batched ingress triage questions for local:auto."""
    return {
        "pipeline": ChoiceQ(
            instructions="Select the minimum execution pipeline required to answer accurately.",
            criteria={
                "passthrough": (
                    "Casual chat, simple lookup, or quick rewrite with no strict constraints, "
                    "math verification, or external citations needed."
                ),
                "verified": (
                    "Multi-constraint formatting, structured writing, or code/debugging requiring "
                    "deterministic checks or strict verification."
                ),
                "science_grounded": (
                    "Quantitative derivation, dimensional/unit analysis, literature citation, or "
                    "scientific/engineering analysis needing sandbox math and/or source retrieval."
                ),
            },
        ),
        "difficulty": ScoreQ(
            instructions="Rate the reasoning depth required to avoid subtle errors.",
            criteria=[
                "Trivial single-step recall or rewrite",
                "Standard multi-step task",
                "Complex derivation, debugging, or multi-constraint synthesis",
                "Research-grade analysis prone to subtle mathematical or factual errors",
            ],
        ),
        "needs_retrieval": NoulQ(
            instructions=(
                "Answering accurately requires citing specific external literature, recent specs, "
                "or URLs/PDFs not safely recalled from memory."
            )
        ),
        "needs_sandbox": NoulQ(
            instructions=(
                "Answering accurately requires running Python, SymPy, Pint, or shell code to "
                "verify equations, units, or computations."
            )
        ),
        "dense_constraints": NoulQ(
            instructions=(
                "The prompt contains strict formatting, length, structural, schema, or negative "
                "constraints that should be compiled into automated checks."
            )
        ),
    }


def difficulty_to_ignis_controls(score: float) -> dict[str, Any]:
    """Map Decision Plane difficulty score (0..3) to Ignis native thinking/token controls."""
    if score < 0.75:
        return {"reasoning_effort": "low", "thinking_budget": 512, "max_tokens": 1536}
    if score < 1.65:
        return {"reasoning_effort": "medium", "thinking_budget": 1024, "max_tokens": 2560}
    if score < 2.40:
        return {"reasoning_effort": "high", "thinking_budget": 2048, "max_tokens": 4096}
    return {"reasoning_effort": "xhigh", "thinking_budget": 2560, "max_tokens": 5120}
