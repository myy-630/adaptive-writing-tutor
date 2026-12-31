"""Typed, scoped read-only tool execution with one total deadline and attempt traces."""

import asyncio
import hashlib
import inspect
import json
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.core.errors import DomainError

logger = logging.getLogger(__name__)


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolOutput(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    data: Any = None
    error_code: str | None = None
    source_version: str | None = None


@dataclass(frozen=True)
class ToolContext:
    actor: str
    student_id: UUID
    session_id: UUID
    request_id: UUID
    draft_id: UUID
    draft_version: int


@dataclass(frozen=True)
class ReadTool:
    actors: frozenset[str]
    input_schema: type[BaseModel]
    handler: Callable
    output_schema: type[BaseModel] | None = None
    timeout: float = 2.0
    retries: int = 1
    source_version: str = "v038.1"
    allow_degraded: bool = False


def transient(exc: Exception) -> bool:
    if isinstance(exc, DomainError):
        return exc.status_code in {429, 502, 503, 504}
    from httpx import TransportError
    from openai import APIConnectionError
    from sqlalchemy.exc import OperationalError

    if isinstance(
        exc, (TimeoutError, ConnectionError, TransportError, APIConnectionError, OperationalError)
    ):
        return True
    return getattr(exc, "status_code", None) in {429, 502, 503, 504}


class BoundedToolRuntime:
    def __init__(
        self, context: ToolContext, recorder: Callable[[dict], None] | None = None
    ) -> None:
        self.context = context
        self.recorder = recorder
        self.tools: dict[str, ReadTool] = {}
        self.attempts: list[dict] = []

    def register(self, name: str, tool: ReadTool) -> None:
        if name in self.tools or tool.timeout <= 0 or tool.retries < 0:
            raise ValueError("invalid or duplicate tool specification")
        self.tools[name] = tool

    async def invoke(self, name: str, arguments: dict) -> ToolOutput:
        tool = self.tools.get(name)
        if tool is None or self.context.actor not in tool.actors:
            raise DomainError("tool_forbidden", "Tool is not allowed for this role", 403)
        # The context is provided by a trusted node, never accepted from model arguments.
        parsed = tool.input_schema.model_validate(arguments)
        args_hash = hashlib.sha256(
            json.dumps(parsed.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()
        deadline = monotonic() + tool.timeout
        last_error = "tool_unavailable"
        for attempt in range(tool.retries + 1):
            started = monotonic()
            status = "failed"
            result = None
            try:
                async with asyncio.timeout_at(deadline):
                    if inspect.iscoroutinefunction(tool.handler):
                        result = await tool.handler(parsed, self.context)
                    else:
                        result = await asyncio.to_thread(tool.handler, parsed, self.context)
                    if tool.output_schema is not None:
                        result = tool.output_schema.model_validate(result).model_dump(mode="json")
                status = "ok"
                result_status: Literal["ok", "degraded", "unavailable"] = "ok"
                if isinstance(result, dict) and result.get("status") == "unavailable":
                    result_status = "degraded" if tool.allow_degraded else "unavailable"
                    status = result_status
                    last_error = result.get("error_code") or "tool_unavailable"
                return ToolOutput(
                    status=result_status,
                    data=result,
                    source_version=tool.source_version,
                    error_code=last_error if result_status != "ok" else None,
                )
            except Exception as exc:
                last_error = getattr(exc, "code", type(exc).__name__)
                if not transient(exc) or attempt == tool.retries or monotonic() >= deadline:
                    break
                delay = min(0.05 + random.random() * 0.05, max(0, deadline - monotonic()))
                await asyncio.sleep(delay)
            finally:
                trace = {
                    "request_id": str(self.context.request_id),
                    "job_id": str(self.context.request_id),
                    "tool_version": tool.source_version,
                    "session_id": str(self.context.session_id),
                    "draft_id": str(self.context.draft_id),
                    "draft_version": self.context.draft_version,
                    "actor": self.context.actor,
                    "tool_name": name,
                    "schema_version": "v038.1",
                    "args_hash": args_hash,
                    "attempt": attempt + 1,
                    "status": status,
                    "duration_ms": (monotonic() - started) * 1000,
                    "error_code": last_error if status != "ok" else None,
                    "result_count": len(result.get("cases", result.get("materials", [])) or [])
                    if isinstance(result, dict)
                    else None,
                    "result_version": result.get("corpus_version")
                    if isinstance(result, dict)
                    else None,
                    "fallback_used": status != "ok" and tool.allow_degraded,
                }
                if name == "find_feedback_cases" and status == "ok" and isinstance(result, dict):
                    trace["result_case_ids"] = [card["case_id"] for card in result["cases"]]
                self.attempts.append(trace)
                if self.recorder:
                    try:
                        self.recorder(trace)
                    except Exception:
                        logger.exception("tool trace write failed")
        return ToolOutput(
            status="degraded" if tool.allow_degraded else "unavailable", error_code=last_error
        )
