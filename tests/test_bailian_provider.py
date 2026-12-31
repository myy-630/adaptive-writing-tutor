import asyncio
import json

import httpx
import pytest
from app.agents.schemas import TeachingText
from app.core.config import Settings
from app.core.errors import DomainError
from app.core.responses_provider import ResponsesModelProvider, configured_responses_provider
from app.tutor.model_gateway import CALL_OPTIONS, ModelCallOptions
from openai import AsyncOpenAI
from pydantic import SecretStr, ValidationError


def config(**kwargs):
    return Settings(
        _env_file=None,
        database_url="postgresql+psycopg://localhost/test",
        model_provider="bailian",
        **kwargs,
    )


@pytest.mark.parametrize(
    "base",
    [
        "https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/responses",
    ],
)
def test_bailian_accepts_documented_endpoints_and_selects_default_model(base):
    settings = config(dashscope_api_key=SecretStr("test-only-secret"), bailian_base_url=base)
    provider = configured_responses_provider(settings)
    assert provider.model == "deepseek-v4.1-flash"
    assert provider.provider_name == "bailian" and provider.structured_output_mode == "json_object"
    assert provider.reasoning_effort == "none"
    assert str(provider.client.base_url).endswith("/compatible-mode/v1/")
    assert "test-only-secret" not in repr(settings)
    asyncio.run(provider.aclose())


@pytest.mark.parametrize(
    "base",
    [
        "http://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://api.deepseek.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com.other.invalid/compatible-mode/v1",
        "https://dashscope.aliyuncs.com/compatible-mode/v1?key=secret",
        "https://coding.dashscope.aliyuncs.com/v1",
        "https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/invalid-path",
    ],
)
def test_bailian_rejects_other_providers_and_non_api_routes(base):
    with pytest.raises(ValidationError):
        config(bailian_base_url=base)


def test_missing_bailian_fields_never_fall_back_to_existing_deepseek_key():
    assert configured_responses_provider(config(deepseek_api_key=SecretStr("unused"))) is None
    assert (
        configured_responses_provider(
            config(dashscope_api_key=SecretStr("test-only"), deepseek_api_key=SecretStr("unused"))
        )
        is None
    )


@pytest.mark.parametrize(
    "output,status,error",
    [
        ('{"text":"Check the verb.","used_resource_ids":[]}', "completed", None),
        ('{"unknown":true}', "completed", "model_output_invalid"),
        ("not JSON", "completed", "model_output_invalid"),
        ('{"text":', "incomplete", "model_output_incomplete"),
    ],
)
def test_bailian_json_object_wire_contract_validates_and_records_usage(output, status, error):
    sent, usage = {}, []

    def handler(request):
        sent["url"], sent["body"] = str(request.url), json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "resp_local",
                "object": "response",
                "created_at": 1,
                "model": "deepseek-v4.1-flash-1017",
                "status": status,
                "incomplete_details": {"reason": "max_output_tokens"}
                if status == "incomplete"
                else None,
                "output": [
                    {
                        "id": "msg_local",
                        "type": "message",
                        "role": "assistant",
                        "status": status,
                        "content": [{"type": "output_text", "text": output, "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 123,
                    "output_tokens": 17,
                    "total_tokens": 140,
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    async def run():
        client = AsyncOpenAI(
            api_key="test-only",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        provider = ResponsesModelProvider(
            api_key=SecretStr("test-only"),
            model="deepseek-v4.1-flash-1017",
            client=client,
            structured_output_mode="json_object",
            reasoning_effort="none",
            provider_name="bailian",
        )
        token = CALL_OPTIONS.set(
            ModelCallOptions(max_output_tokens=200, usage_callback=usage.append)
        )
        try:
            return await provider.generate_structured(
                system_prompt="Return feedback.",
                user_prompt="Synthetic text.",
                response_type=TeachingText,
            )
        finally:
            CALL_OPTIONS.reset(token)
            await provider.aclose()

    if error:
        with pytest.raises(DomainError) as raised:
            asyncio.run(run())
        assert raised.value.code == error
    else:
        assert asyncio.run(run()).text == "Check the verb."
    assert sent["url"] == "https://dashscope.aliyuncs.com/compatible-mode/v1/responses"
    body = sent["body"]
    assert body["text"]["format"] == {"type": "json_object"}
    assert body["reasoning"] == {"effort": "none"} and body["store"] is False
    assert body["max_output_tokens"] == 200
    assert "JSON Schema" in body["input"][0]["content"]
    assert usage[0]["input_tokens"] == 123 and usage[0]["output_tokens"] == 17
    assert usage[0]["reasoning_tokens"] == 0
