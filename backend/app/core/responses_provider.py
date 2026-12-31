import json
from typing import Any, Literal

from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, SecretStr, ValidationError

from app.core.chat_provider import ChatCompletionsModelProvider
from app.core.config import Settings
from app.core.errors import DomainError, ProviderUnavailable
from app.core.provider import ResponseT
from app.tutor.model_gateway import CALL_OPTIONS, ModelCallOptions


class ResponsesModelProvider:
    """Structured-output adapter for an OpenAI-compatible Responses endpoint."""

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        structured_output_mode: Literal["json_schema", "json_object"] = "json_schema",
        provider_name: str | None = None,
        client: AsyncOpenAI | Any | None = None,
    ) -> None:
        if api_key is None or not api_key.get_secret_value():
            raise ProviderUnavailable()
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.structured_output_mode = structured_output_mode
        self.provider_name = provider_name
        self.client = client or AsyncOpenAI(
            api_key=api_key.get_secret_value(), base_url=base_url, timeout=30, max_retries=0
        )

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, response_type: type[ResponseT]
    ) -> ResponseT:
        try:
            options = CALL_OPTIONS.get() or ModelCallOptions()
            extra: dict[str, Any] = (
                {"reasoning": {"effort": self.reasoning_effort}}
                if self.reasoning_effort is not None
                else {}
            )
            if self.structured_output_mode == "json_object":
                # Bailian's DeepSeek V4.1 Responses endpoint currently supports JSON Object.
                # Validate the complete object locally; malformed/extra fields never pass.
                schema = json.dumps(response_type.model_json_schema(), separators=(",", ":"))
                system_prompt += "\nReturn one JSON object matching this JSON Schema: " + schema
            arguments = dict(
                model=self.model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                store=False,
                temperature=0,
                max_output_tokens=options.max_output_tokens,
                **extra,
            )
            if self.structured_output_mode == "json_object":
                response = await self.client.responses.create(
                    **arguments, text={"format": {"type": "json_object"}}
                )
            else:
                response = await self.client.responses.parse(**arguments, text_format=response_type)
        except APIError as exc:
            status = getattr(exc, "status_code", None) or 503
            code = "model_rate_limited" if status == 429 else "model_generation_failed"
            if status in {400, 401, 403, 404, 422}:
                code = "model_configuration_invalid"
            raise DomainError(
                code, "Model service could not complete this request", status
            ) from exc
        usage = getattr(response, "usage", None)
        if options.usage_callback and usage is not None:
            options.usage_callback(
                {
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                    "provider_model": getattr(response, "model", self.model),
                    "response_status": getattr(response, "status", None),
                    "reasoning_tokens": getattr(
                        getattr(usage, "output_tokens_details", None), "reasoning_tokens", None
                    ),
                }
            )
        if getattr(response, "status", None) == "incomplete":
            raise DomainError("model_output_incomplete", "Model output was truncated", 502)
        if self.structured_output_mode == "json_object":
            output = getattr(response, "output_text", None)
            if not output:
                raise DomainError(
                    "model_output_missing", "Model returned no structured output", 502
                )
            try:
                return response_type.model_validate_json(output)
            except ValidationError as exc:
                raise DomainError(
                    "model_output_invalid", "Model output did not match schema", 502
                ) from exc
        parsed = response.output_parsed
        if parsed is None:
            raise DomainError("model_output_missing", "Model returned no structured output", 502)
        if not isinstance(parsed, BaseModel):
            raise DomainError("model_output_invalid", "Model output did not match schema", 502)
        return response_type.model_validate(parsed)

    async def aclose(self) -> None:
        await self.client.close()


def configured_responses_provider(
    settings: Settings,
) -> ResponsesModelProvider | ChatCompletionsModelProvider | None:
    if settings.model_provider == "n5k":
        if (
            not settings.n5k_base_url
            or settings.n5k_token is None
            or not settings.n5k_token.get_secret_value().strip()
        ):
            return None
        return ChatCompletionsModelProvider(
            api_key=settings.n5k_token,
            base_url=settings.n5k_base_url,
            model=settings.n5k_model,
            timeout=settings.n5k_timeout_seconds,
            output_format=settings.n5k_output_format,
            grammar_output_tokens=settings.n5k_grammar_output_tokens,
            temperature=settings.n5k_temperature,
            top_p=settings.n5k_top_p,
            presence_penalty=settings.n5k_presence_penalty,
            grammar_temperature=settings.n5k_grammar_temperature,
            grammar_top_p=settings.n5k_grammar_top_p,
            grammar_presence_penalty=settings.n5k_grammar_presence_penalty,
            api_mode=settings.n5k_api_mode,
        )
    if settings.model_provider == "bailian":
        if (
            settings.dashscope_api_key is None
            or not settings.dashscope_api_key.get_secret_value().strip()
            or settings.bailian_base_url is None
        ):
            return None
        return ResponsesModelProvider(
            api_key=settings.dashscope_api_key,
            model=settings.bailian_model,
            base_url=settings.bailian_base_url,
            reasoning_effort=settings.bailian_reasoning_effort,
            structured_output_mode="json_object",
            provider_name="bailian",
        )
    if settings.model_provider == "deepseek":
        if settings.deepseek_api_key is None:
            return None
        return ResponsesModelProvider(
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url="https://api.deepseek.com",
            reasoning_effort=settings.deepseek_reasoning_effort,
            provider_name="deepseek",
        )
    if settings.openai_api_key is None:
        return None
    return ResponsesModelProvider(
        api_key=settings.openai_api_key, model=settings.openai_model, provider_name="openai"
    )
