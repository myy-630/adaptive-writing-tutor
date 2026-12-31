"""Application budgets and usage metadata around the existing provider contract."""

import asyncio
import contextvars
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from app.core.errors import DomainError
from app.core.provider import ModelProvider, ResponseT
from app.tutor.schemas import ANALYZER_VERSION


@dataclass(frozen=True)
class ModelCallOptions:
    max_output_tokens: int = 800
    prompt_version: str = ANALYZER_VERSION
    actor: str = "teaching"
    usage_callback: Callable[[dict], None] | None = None


CALL_OPTIONS: contextvars.ContextVar[ModelCallOptions | None] = contextvars.ContextVar(
    "tutor_model_call_options", default=None
)


class TokenCounter:
    """Use the configured model tokenizer; bytes are a conservative fallback ceiling."""

    def __init__(self, tokenizer_path: Path | None = None) -> None:
        self.tokenizer = None
        if tokenizer_path is not None:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.method = "model_tokenizer" if self.tokenizer else "utf8_byte_upper_bound"

    def count(self, text: str) -> int:
        if self.tokenizer:
            return len(self.tokenizer.encode(text).ids)
        return len(text.encode("utf-8"))


class ModelGateway:
    def __init__(
        self,
        provider: ModelProvider,
        *,
        semaphore: asyncio.Semaphore | None = None,
        max_calls: int = 3,
        timeout: float | None = None,
        counter: TokenCounter | None = None,
        recorder: Callable[[dict], None] | None = None,
    ) -> None:
        self.provider = provider
        self.semaphore = semaphore or asyncio.Semaphore(12)
        self.max_calls = max_calls
        self.timeout = (
            timeout if timeout is not None else getattr(provider, "request_timeout_seconds", 30)
        )
        self.counter = counter or TokenCounter()
        self.recorder = recorder
        self.calls = 0
        self.last_validation_errors: list[dict[str, str]] = []

    async def call(
        self,
        *,
        actor: str,
        system: str,
        payload: dict,
        response_type: type[ResponseT],
        output_tokens: int = 800,
    ) -> ResponseT:
        if self.calls >= self.max_calls:
            raise DomainError("model_budget_exhausted", "Model call budget exhausted", 503)
        prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        schema_text = json.dumps(response_type.model_json_schema(), separators=(",", ":"))
        render = getattr(self.provider, "serialized_prompt", None)
        counted = (
            render(system, prompt, response_type)
            if callable(render)
            else system + prompt + schema_text
        )
        input_size = self.counter.count(counted) + 64
        if input_size > 8000:
            raise DomainError("context_over_budget", "Context exceeds the input budget", 422)
        self.calls += 1
        metadata = {
            "actor": actor,
            "prompt_version": ANALYZER_VERSION,
            "input_budget_count": input_size,
            "counted_input_sha256": hashlib.sha256(counted.encode()).hexdigest(),
            "count_method": self.counter.method,
            "input_tokens": None,
            "output_tokens": None,
            "attempt": self.calls,
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "response_schema_sha256": hashlib.sha256(
                json.dumps(response_type.model_json_schema(), sort_keys=True).encode()
            ).hexdigest(),
            "requested_model": getattr(self.provider, "model", None),
            "provider": getattr(self.provider, "provider_name", None),
            "api_mode": getattr(self.provider, "api_mode", None),
            "thinking_control": getattr(self.provider, "thinking_control", None),
            "structured_output_mode": getattr(self.provider, "structured_output_mode", None),
            "temperature": getattr(self.provider, "temperature", 0),
            "reasoning_effort": getattr(self.provider, "reasoning_effort", None),
            "max_output_tokens": output_tokens,
        }
        if hasattr(self.provider, "sampling_parameters"):
            sampler = getattr(self.provider, "sampling_for_actor", None)
            sampling = (
                sampler(actor) if callable(sampler) else dict(self.provider.sampling_parameters)
            )
            metadata["sampling_parameters"] = sampling
            metadata["temperature"] = sampling.get("temperature", metadata["temperature"])
        if self.recorder is not None and hasattr(self.recorder, "reserve"):
            metadata["reservation_id"] = self.recorder.reserve(actor, self.max_calls)

        def capture(usage: dict) -> None:
            metadata.update(usage)

        token = CALL_OPTIONS.set(ModelCallOptions(output_tokens, ANALYZER_VERSION, actor, capture))
        started = perf_counter()
        try:
            async with asyncio.timeout(self.timeout):
                async with self.semaphore:
                    result = await self.provider.generate_structured(
                        system_prompt=system,
                        user_prompt=prompt,
                        response_type=response_type,
                    )
            metadata["status"] = "success"
            return result
        except Exception as exc:
            metadata.update(status="failed", error_code=getattr(exc, "code", type(exc).__name__))
            self.last_validation_errors = getattr(exc, "validation_errors", [])
            if self.last_validation_errors:
                metadata["validation_errors"] = self.last_validation_errors
            raise
        finally:
            CALL_OPTIONS.reset(token)
            metadata["duration_ms"] = (perf_counter() - started) * 1000
            if self.recorder:
                try:
                    self.recorder(metadata)
                except Exception:
                    logging.getLogger(__name__).exception("model usage trace write failed")


class GatewayProvider:
    """Adapt existing Teaching/Evaluator components to the same per-turn budgets."""

    def __init__(self, gateway: ModelGateway, actor: str):
        self.gateway, self.actor = gateway, actor

    async def generate_structured(self, *, system_prompt, user_prompt, response_type):
        try:
            payload = json.loads(user_prompt)
        except ValueError:
            payload = {"input": user_prompt}
        return await self.gateway.call(
            actor=self.actor, system=system_prompt, payload=payload, response_type=response_type
        )
