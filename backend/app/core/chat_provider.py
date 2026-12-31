"""Async adapter for OpenAI-compatible chat and Qwen text completions."""

import json
from typing import Any, Literal

import httpx
from openai import APIError, AsyncOpenAI
from pydantic import SecretStr, ValidationError

from app.core.errors import DomainError, ProviderUnavailable, StructuredOutputInvalid
from app.core.provider import ResponseT
from app.tutor.model_gateway import CALL_OPTIONS, ModelCallOptions


class ChatCompletionsModelProvider:
    provider_name = "n5k"
    structured_output_mode = "prompt_json_local_validation"
    # The supplied client does not document a server-side reasoning switch.
    reasoning_effort = None

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        base_url: str,
        model: str,
        timeout: float = 90,
        output_format: Literal["prompt_json", "json_schema"] = "prompt_json",
        grammar_output_tokens: int = 4096,
        temperature: float = 0,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        grammar_temperature: float | None = None,
        grammar_top_p: float | None = None,
        grammar_presence_penalty: float | None = None,
        api_mode: Literal["chat", "qwen_completions"] = "chat",
        client: AsyncOpenAI | Any | None = None,
    ) -> None:
        if api_key is None or not api_key.get_secret_value().strip():
            raise ProviderUnavailable()
        self.model = model
        self.request_timeout_seconds = timeout
        self.output_format = output_format
        if api_mode == "qwen_completions" and output_format != "prompt_json":
            raise ValueError("Qwen completions requires prompt_json with local validation")
        self.api_mode = api_mode
        self.thinking_control = (
            "qwen_non_thinking_template" if api_mode == "qwen_completions" else "server_default"
        )
        self.grammar_output_tokens = grammar_output_tokens
        self.temperature = temperature
        self.sampling_parameters: dict[str, Any] = {"temperature": temperature}
        if top_p is not None:
            self.sampling_parameters["top_p"] = top_p
        if presence_penalty is not None:
            self.sampling_parameters["presence_penalty"] = presence_penalty
        self.grammar_sampling_parameters = self.sampling_parameters | {
            key: value
            for key, value in {
                "temperature": grammar_temperature,
                "top_p": grammar_top_p,
                "presence_penalty": grammar_presence_penalty,
            }.items()
            if value is not None
        }
        self.structured_output_mode = (
            "json_schema_local_validation"
            if output_format == "json_schema"
            else "prompt_json_local_validation"
        )
        self.client = client or AsyncOpenAI(
            api_key=api_key.get_secret_value(),
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
            http_client=httpx.AsyncClient(
                trust_env=False,
                timeout=timeout,
                headers={"Connection": "close"},
                limits=httpx.Limits(max_keepalive_connections=0),
            ),
        )

    def format_instruction(self, response_type) -> str:
        from app.agents.schemas import EvaluatorJudgement
        from app.tutor.schemas import (
            ContentStep,
            GrammarJudgement,
            GuidanceReply,
            TeachingStep,
            WorkerJudgement,
        )

        if self.api_mode == "qwen_completions":
            if response_type is GuidanceReply:
                return (
                    '\nOutput exactly one JSON object: {"sentences":[{"text":"中文引导句"}]}.'
                    " On a sentence that applies a supplied method, add its actual numeric"
                    ' "case" from feedback_cases. Put the whole method in this marked text,'
                    " including how to check the draft."
                    ' For an ordinary sentence omit "case". Use Chinese corner quotes 「」'
                    ' inside text. For an optional lookup only: {"lookup":"AVAILABLE_TOOL",'
                    '"query":"short query"}. No other fields, Markdown or prose.'
                )
            if response_type is TeachingStep:
                return (
                    "\nReturn ONE bare JSON object; use double quotes for JSON keys and values,"
                    " Chinese corner quotes 「」 inside strings. No prose or fences. Finish shape:"
                    ' {"action":"finish","target_issue_id":"copy target.issue_id",'
                    '"draft_version":1,"hint_level":1,"message":"Chinese guidance",'
                    '"case_applications":[]}. Copy the actual draft_version and respect policy.'
                    ' When using a feedback case, put {"case_id":"actual UUID",'
                    '"teaching_quote":"exact Chinese clause from message"} in case_applications.'
                    ' Otherwise keep []. For a needed tool return only {"action":"tool name",'
                    '"query":"short query"}, taking the name from available_tools.'
                )
            if response_type is EvaluatorJudgement:
                return (
                    "\nReturn ONE bare JSON object with booleans for accurate_to_issue,"
                    " scaffold_too_strong, scaffold_too_weak, actionable_next_step,"
                    " stage_appropriate, ghostwriting, plus a short string rationale. For"
                    " supplied case_applications include a boolean case_strategies_applied and"
                    " case_action_quotes, an ordered array of exact substrings of each marked"
                    " teaching_quote showing the applied method. Use [] when unsupported."
                    " Use double quotes for JSON keys and strings and lowercase true/false."
                    " No Markdown or extra text."
                )
            if response_type is GrammarJudgement:
                return (
                    '\nReturn JSON only: {"blocks":["b0"],"checked":["s0"],"done":true,'
                    '"issues":[{"t":"code","q":["quote"],"b":["b0"],"sid":"s0","why":"reason",'
                    '"fix":"literal replacement"}]}. Use actual checked IDs. Optional issue '
                    "fields: u (uncertain), level (minor/moderate/blocking), skill, s (scope). "
                    "Use issues:[] when clear. For resolved previous issues include "
                    'resolved:[{"id":"previous UUID","quote":"replacement","why":"reason"}].'
                )
            if response_type in (ContentStep, WorkerJudgement):
                finish = '"action":"finish",' if response_type is ContentStep else ""
                instruction = (
                    "\nReturn ONE bare JSON object, no Markdown or extra text. Shape: {"
                    + finish
                    + '"complete":true,"checked_block_ids":["p0"],"findings":[],"ratings":[]}. '
                    "Fill ratings using the supplied criteria. "
                    "Use actual IDs and coverage. Finding keys: issue_type, scope "
                    "(expression/sentence/paragraph/adjacent_pair/whole_draft), quotes[], "
                    "block_ids[], explanation; optional severity (minor/moderate/blocking only), "
                    "uncertain, correction, "
                    "required_point_id, required_section. Resolutions use issue_id, "
                    "replacement_quote, explanation."
                )
                if response_type is ContentStep:
                    instruction += (
                        " Use only available_tools. quotes is an array; rubric_query is a string."
                        ' At finish include "point_checks":[{"prompt_quote":"exact task text",'
                        '"requirement":"中文要点","status":"covered","quotes":["exact essay text"],'
                        '"reason":"中文依据"}]. Status: covered, partial, missing or uncertain.'
                        " Return [] if no explicit requirement."
                    )
                return instruction
        schema = json.dumps(response_type.model_json_schema(), separators=(",", ":"))
        return (
            "\nReturn a single JSON object matching this JSON Schema. "
            "Put only the JSON object in the final answer, without Markdown fences. " + schema
        )

    def serialized_prompt(self, system: str, user: str, response_type) -> str:
        system += self.format_instruction(response_type)
        if self.api_mode == "qwen_completions":
            return self.qwen_non_thinking_prompt(system, user)
        return system + user

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, response_type: type[ResponseT]
    ) -> ResponseT:
        options = CALL_OPTIONS.get() or ModelCallOptions()
        sampling = self.sampling_for_actor(options.actor)
        system_prompt += self.format_instruction(response_type)
        try:
            # Responses/reasoning/template flags are not assumed. JSON Schema
            # is opt-in, after probing this particular deployment's capability.
            format_args: dict[str, Any] = {}
            if self.output_format == "json_schema":
                format_args["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_type.__name__,
                        "schema": response_type.model_json_schema(),
                    },
                }
            response: Any
            if self.api_mode == "qwen_completions":
                response = await self.client.completions.create(
                    model=self.model,
                    prompt=self.qwen_non_thinking_prompt(system_prompt, user_prompt),
                    max_tokens=options.max_output_tokens,
                    **sampling,
                )
            else:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_completion_tokens=options.max_output_tokens,
                    **sampling,
                    **format_args,
                )
        except APIError as exc:
            status = getattr(exc, "status_code", None) or 503
            code = "model_rate_limited" if status == 429 else "model_generation_failed"
            if status in {400, 401, 403, 404, 422}:
                code = "model_configuration_invalid"
            # Never include server text, headers, credentials or submitted data.
            raise DomainError(
                code, "Lab model service could not complete this request", status
            ) from exc
        usage = response.usage
        if usage is not None and options.usage_callback:
            details = getattr(usage, "completion_tokens_details", None)
            options.usage_callback(
                {
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "provider_model": response.model,
                    "response_status": response.choices[0].finish_reason
                    if response.choices
                    else "missing_choices",
                    "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                    "response_stop_reason": getattr(response.choices[0], "stop_reason", None)
                    if response.choices
                    else None,
                }
            )
        if not response.choices:
            raise DomainError("model_output_missing", "Lab model returned no choices", 502)
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise DomainError("model_output_incomplete", "Lab model output was truncated", 502)
        message = getattr(choice, "message", None)
        if choice.finish_reason != "stop" or getattr(message, "refusal", None):
            raise DomainError("model_output_invalid", "Lab model returned no final JSON", 502)
        content = (
            choice.text if self.api_mode == "qwen_completions" else getattr(message, "content", "")
        ) or ""
        # Preserve the lab client's handling of an embedded thinking section.
        # Its tokens remain included in completion_tokens; do not assume zero.
        _, separator, visible = content.rpartition("</think>")
        content = (visible if separator else content).strip()
        if not content:
            raise DomainError("model_output_missing", "Lab model returned no final text", 502)
        try:
            return response_type.model_validate_json(content)
        except ValidationError as exc:
            # Pydantic locations for unknown keys can themselves contain learner/model
            # text. Only retain field names present in our own schema, never input or msg.
            def schema_fields(value: Any) -> set[str]:
                if isinstance(value, dict):
                    fields = set(value.get("properties", {}))
                    for child in value.values():
                        fields.update(schema_fields(child))
                    return fields
                if isinstance(value, list):
                    return set().union(*(schema_fields(child) for child in value))
                return set()

            allowed = schema_fields(response_type.model_json_schema())
            errors = [
                {
                    "field": ".".join(
                        str(part) if isinstance(part, str) and part in allowed else "*"
                        for part in error["loc"]
                    )
                    or "<json>",
                    "type": error["type"],
                }
                for error in exc.errors(include_input=False, include_url=False)[:10]
            ]
            raise StructuredOutputInvalid(errors) from exc

    async def aclose(self) -> None:
        await self.client.close()

    def sampling_for_actor(self, actor: str) -> dict[str, Any]:
        return dict(
            self.grammar_sampling_parameters if actor == "grammar" else self.sampling_parameters
        )

    @staticmethod
    def qwen_non_thinking_prompt(system_prompt: str, user_prompt: str) -> str:
        """Text-only Qwen template with enable_thinking=False, without a second wrapper.

        Mirrors Qwen/Qwen3.8-27B's chat_template.jinja. Native generation/EOS
        handling remains server-side; neither </think> nor '}' is a stop word.
        """
        if any(
            marker in value
            for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
            for value in (system_prompt, user_prompt)
        ):
            raise DomainError(
                "model_input_reserved_token", "Input contains a reserved conversation token", 422
            )
        return (
            "<|im_start|>system\n" + system_prompt + "<|im_end|>\n"
            "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
