"""Tests for the LiteLLM provider."""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from amplifier_module_provider_litellm.provider import (
    LiteLLMProvider,
    _from_litellm_response,
    _to_litellm_messages,
    _to_litellm_tools,
)


# ---------------------------------------------------------------------------
# Provider basics
# ---------------------------------------------------------------------------


class TestProviderInit:
    def test_defaults(self):
        p = LiteLLMProvider()
        assert p.name == "litellm"
        assert p.default_model == "anthropic/claude-sonnet-5-6"
        assert p._timeout is None
        assert p._drop_params is True
        assert p.coordinator is None

    def test_custom_config(self):
        p = LiteLLMProvider(
            {"model": "openai/gpt-4o", "timeout": 60, "drop_params": False}
        )
        assert p.default_model == "openai/gpt-4o"
        assert p._timeout == 60.0
        assert p._drop_params is False

    def test_coordinator_passed(self):
        coord = MagicMock()
        p = LiteLLMProvider(coordinator=coord)
        assert p.coordinator is coord

    def test_retry_config_uses_initial_delay(self):
        """RetryConfig must use initial_delay (not min_delay)."""
        p = LiteLLMProvider({"min_retry_delay": 2.0})
        assert p._retry_config.initial_delay == 2.0

    def test_retry_config_jitter_is_bool(self):
        """Provider passes bool jitter; RetryConfig stores it as float internally."""
        # Default jitter=True → RetryConfig stores as positive float
        p = LiteLLMProvider()
        assert p._retry_config.jitter > 0.0
        # Explicit jitter=False → RetryConfig stores as 0.0
        p2 = LiteLLMProvider({"retry_jitter": False})
        assert p2._retry_config.jitter == 0.0

    def test_retry_config_max_retries_default_is_3(self):
        """LiteLLM provider must default to max_retries=3."""
        p = LiteLLMProvider()
        assert p._retry_config.max_retries == 3

    def test_retry_config_no_jitter_compat_code(self):
        """No bool/float jitter compat code should remain in __init__."""
        import inspect

        source = inspect.getsource(LiteLLMProvider.__init__)
        assert "jitter_val" not in source
        assert "isinstance(jitter_val" not in source


class TestProviderInfo:
    def test_get_info(self):
        p = LiteLLMProvider()
        info = p.get_info()
        assert info.id == "litellm"
        assert "tools" in info.capabilities
        assert "streaming" in info.capabilities  # streaming implemented
        assert info.credential_env_vars == []
        assert len(info.config_fields) >= 1
        assert info.defaults["model"] == "anthropic/claude-sonnet-5-6"
        assert info.defaults["timeout"] is None
        model_field = next(f for f in info.config_fields if f.id == "default_model")
        assert model_field.default == "anthropic/claude-sonnet-5-6"


class TestListModels:
    @pytest.mark.asyncio
    async def test_env_keys_do_not_establish_inventory(self):
        from amplifier_core.llm_errors import ProviderUnavailableError
        controlled_env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
        }
        controlled_env["ANTHROPIC_API_KEY"] = "test"
        controlled_env["OPENAI_API_KEY"] = "test"
        with patch.dict(os.environ, controlled_env, clear=True):
            p = LiteLLMProvider()
            with pytest.raises(ProviderUnavailableError):
                await p.list_models()
            assert p.get_model_list_info()["source"] == "unsupported"

    @pytest.mark.asyncio
    async def test_always_includes_default_model(self):
        with patch.dict(os.environ, {}, clear=False):
            p = LiteLLMProvider({"model": "ollama/llama3.2"})
            models = await p.list_models()
            ids = [m.id for m in models]
            assert "ollama/llama3.2" in ids


# ---------------------------------------------------------------------------
# Message serialization
# ---------------------------------------------------------------------------


class TestToLiteLLMMessages:
    def test_simple_user_message(self):
        request = MagicMock()
        msg = MagicMock()
        msg.role = "user"
        msg.content = "Hello"
        msg.tool_call_id = None
        msg.tool_calls = None
        request.messages = [msg]

        result = _to_litellm_messages(request)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_tool_message(self):
        request = MagicMock()
        msg = MagicMock()
        msg.role = "tool"
        msg.content = "result"
        msg.tool_call_id = "tc_123"
        request.messages = [msg]

        result = _to_litellm_messages(request)
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "tc_123"

    def test_assistant_with_tool_calls(self):
        request = MagicMock()
        msg = MagicMock()
        msg.role = "assistant"
        msg.content = ""
        msg.tool_call_id = None

        tc = MagicMock()
        tc.id = "tc_1"
        tc.name = "search"
        tc.tool = "search"
        tc.arguments = {"query": "test"}
        msg.tool_calls = [tc]
        request.messages = [msg]

        result = _to_litellm_messages(request)
        assert "tool_calls" in result[0]
        assert result[0]["tool_calls"][0]["function"]["name"] == "search"

    def test_assistant_with_pydantic_content_blocks(self):
        """Content blocks stored as Pydantic objects must be serialized to dicts.

        Regression test: the loop module stores assistant message content as
        TextBlock/ToolCallBlock Pydantic models. Without serialization, litellm
        crashes with "'TextBlock' object has no attribute 'get'".
        """
        from amplifier_core.message_models import TextBlock

        request = MagicMock()
        msg = MagicMock()
        msg.role = "assistant"
        msg.content = [TextBlock(text="Hello world")]
        msg.tool_call_id = None
        msg.tool_calls = None
        request.messages = [msg]

        result = _to_litellm_messages(request)
        content = result[0]["content"]
        assert isinstance(content, list)
        assert isinstance(content[0], dict)
        assert content[0]["text"] == "Hello world"


class TestToLiteLLMTools:
    def test_converts_tools(self):
        request = MagicMock()
        tool = MagicMock()
        tool.name = "web_search"
        tool.description = "Search the web"
        tool.parameters = {"type": "object", "properties": {"q": {"type": "string"}}}
        tool.input_schema = None
        request.tools = [tool]

        result = _to_litellm_tools(request)
        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "web_search"

    def test_no_tools(self):
        request = MagicMock()
        request.tools = None
        assert _to_litellm_tools(request) is None


# ---------------------------------------------------------------------------
# Response deserialization
# ---------------------------------------------------------------------------


class TestFromLiteLLMResponse:
    def test_text_response(self):
        response = MagicMock()
        choice = MagicMock()
        choice.message.content = "Hello world"
        choice.message.tool_calls = None
        choice.finish_reason = "stop"
        response.choices = [choice]
        response.usage.prompt_tokens = 10
        response.usage.completion_tokens = 5
        response.usage.total_tokens = 15
        response.usage.prompt_tokens_details = None
        response.model = "anthropic/claude-opus-4-6"

        result = _from_litellm_response(response)
        assert result.content[0].text == "Hello world"
        assert result.metadata["model"] == "anthropic/claude-opus-4-6"
        assert result.finish_reason == "stop"
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 5

    def test_tool_call_response(self):
        response = MagicMock()
        choice = MagicMock()
        choice.message.content = ""
        tc = MagicMock()
        tc.id = "call_123"
        tc.function.name = "web_search"
        tc.function.arguments = '{"query": "test"}'
        choice.message.tool_calls = [tc]
        choice.finish_reason = "tool_calls"
        response.choices = [choice]
        response.usage.prompt_tokens = 20
        response.usage.completion_tokens = 10
        response.usage.total_tokens = 30
        response.usage.prompt_tokens_details = None
        response.model = "openai/gpt-4o"

        result = _from_litellm_response(response)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "web_search"
        assert result.tool_calls[0].arguments == {"query": "test"}

    def test_empty_response(self):
        response = MagicMock()
        response.choices = []
        response.usage = None
        response.model = ""

        result = _from_litellm_response(response)
        assert result.content == []


# ---------------------------------------------------------------------------
# Complete (mocked litellm call)
# ---------------------------------------------------------------------------


class TestComplete:
    @pytest.mark.asyncio
    async def test_complete_calls_litellm(self):
        provider = LiteLLMProvider({"model": "openai/gpt-4o"})

        mock_response = MagicMock()
        choice = MagicMock()
        choice.message.content = "4"
        choice.message.tool_calls = None
        choice.finish_reason = "stop"
        mock_response.choices = [choice]
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 1
        mock_response.usage.total_tokens = 11
        mock_response.usage.prompt_tokens_details = None
        mock_response.model = "openai/gpt-4o"

        request = MagicMock()
        request.model = "openai/gpt-4o"
        request.messages = []
        request.tools = None
        request.max_output_tokens = 100
        request.temperature = 0.0
        request.metadata = {"stream": False}  # force non-streaming path

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            mock_litellm.acompletion = AsyncMock(return_value=mock_response)
            # Patch error classes to exist on the mock
            mock_litellm.AuthenticationError = Exception
            mock_litellm.RateLimitError = Exception
            mock_litellm.ContextWindowExceededError = Exception
            mock_litellm.ContentPolicyViolationError = Exception
            mock_litellm.BadRequestError = Exception
            mock_litellm.ServiceUnavailableError = Exception
            mock_litellm.Timeout = Exception
            result = await provider.complete(request)

            mock_litellm.acompletion.assert_called_once()
            call_kwargs = mock_litellm.acompletion.call_args[1]
            assert call_kwargs["model"] == "openai/gpt-4o"
            assert call_kwargs["max_tokens"] == 100
            assert call_kwargs["temperature"] == 0.0
            assert result.content[0].text == "4"


# ---------------------------------------------------------------------------
# Parse tool calls
# ---------------------------------------------------------------------------


class TestParseToolCalls:
    def test_filters_none_arguments(self):
        provider = LiteLLMProvider()
        response = MagicMock()
        tc_good = MagicMock()
        tc_good.name = "search"
        tc_good.arguments = {"q": "test"}
        tc_bad = MagicMock()
        tc_bad.name = "broken"
        tc_bad.arguments = None
        response.tool_calls = [tc_good, tc_bad]

        result = provider.parse_tool_calls(response)
        assert len(result) == 1
        assert result[0].name == "search"

    def test_empty_tool_calls(self):
        provider = LiteLLMProvider()
        response = MagicMock()
        response.tool_calls = []
        assert provider.parse_tool_calls(response) == []

    def test_none_tool_calls(self):
        provider = LiteLLMProvider()
        response = MagicMock()
        response.tool_calls = None
        assert provider.parse_tool_calls(response) == []


# ---------------------------------------------------------------------------
# Error message uses json.dumps(e.body) instead of str(e)
# ---------------------------------------------------------------------------


class _FakeError(Exception):
    """Exception with a .body attribute, mimicking litellm error structure."""

    def __init__(self, message, body=None):
        super().__init__(message)
        self.body = body


def _make_provider_and_request():
    """Helper: build a LiteLLMProvider and a minimal ChatRequest mock."""
    provider = LiteLLMProvider({"model": "openai/gpt-4o"})
    request = MagicMock()
    request.model = "openai/gpt-4o"
    request.messages = []
    request.tools = None
    request.max_output_tokens = 100
    request.temperature = 0.0
    request.metadata = {"stream": False}  # force non-streaming path in these tests
    return provider, request


def _patch_litellm_error_classes(mock_litellm):
    """Assign all litellm error classes so the except chain works.

    Every class is set to a unique type that will never match, so the
    caller can then override the one it actually wants to trigger.
    """

    class _Never(Exception):
        pass

    mock_litellm.AuthenticationError = _Never
    mock_litellm.PermissionDeniedError = _Never
    mock_litellm.RateLimitError = _Never
    mock_litellm.ContextWindowExceededError = _Never
    mock_litellm.ContentPolicyViolationError = _Never
    mock_litellm.BadRequestError = _Never
    mock_litellm.ServiceUnavailableError = _Never
    mock_litellm.NotFoundError = _Never
    mock_litellm.APIConnectionError = _Never
    mock_litellm.Timeout = _Never
    return mock_litellm


class TestErrorMessageUsesJsonBody:
    """Verify that all 7 targeted except blocks use json.dumps(e.body)."""

    @pytest.mark.asyncio
    async def test_auth_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "invalid api key", "type": "auth_error", "code": 401}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            AuthErr = type("AuthenticationError", (_FakeError,), {})
            mock_litellm.AuthenticationError = AuthErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=AuthErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import (
                AuthenticationError as KernelAuthenticationError,
            )

            with pytest.raises(KernelAuthenticationError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_rate_limit_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "rate limited", "type": "rate_limit", "code": 429}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            RateErr = type("RateLimitError", (_FakeError,), {})
            mock_litellm.RateLimitError = RateErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=RateErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError

            with pytest.raises(KernelRateLimitError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_context_window_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "context window exceeded", "code": 400}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            CtxErr = type("ContextWindowExceededError", (_FakeError,), {})
            mock_litellm.ContextWindowExceededError = CtxErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=CtxErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import (
                ContextLengthError as KernelContextLengthError,
            )

            with pytest.raises(KernelContextLengthError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_content_policy_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "content policy violation", "code": 400}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            PolicyErr = type("ContentPolicyViolationError", (_FakeError,), {})
            mock_litellm.ContentPolicyViolationError = PolicyErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=PolicyErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import (
                ContentFilterError as KernelContentFilterError,
            )

            with pytest.raises(KernelContentFilterError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_bad_request_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "bad request", "code": 400}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            BadReqErr = type("BadRequestError", (_FakeError,), {})
            mock_litellm.BadRequestError = BadReqErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=BadReqErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import (
                InvalidRequestError as KernelInvalidRequestError,
            )

            with pytest.raises(KernelInvalidRequestError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_service_unavailable_error_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "service unavailable", "code": 503}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeError,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_generic_exception_uses_json_body(self):
        provider, request = _make_provider_and_request()
        body = {"message": "unexpected error", "code": 500}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            exc = _FakeError("str repr", body=body)
            mock_litellm.acompletion = AsyncMock(side_effect=exc)

            from amplifier_core.llm_errors import LLMError as KernelLLMError

            with pytest.raises(KernelLLMError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_auth_error_falls_back_to_str_when_no_body(self):
        """When e.body is None, falls back to str(e)."""
        provider, request = _make_provider_and_request()

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            AuthErr = type("AuthenticationError", (_FakeError,), {})
            mock_litellm.AuthenticationError = AuthErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=AuthErr("fallback string msg", body=None)
            )

            from amplifier_core.llm_errors import (
                AuthenticationError as KernelAuthenticationError,
            )

            with pytest.raises(KernelAuthenticationError) as exc_info:
                await provider.complete(request)

            assert "fallback string msg" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_generic_exception_falls_back_to_str_when_no_body_attr(self):
        """When e has no .body attribute at all, falls back to str(e)."""
        provider, request = _make_provider_and_request()

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            mock_litellm.acompletion = AsyncMock(
                side_effect=RuntimeError("plain error")
            )

            from amplifier_core.llm_errors import LLMError as KernelLLMError

            with pytest.raises(KernelLLMError) as exc_info:
                await provider.complete(request)

            assert "plain error" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Fake helpers for retry-after extraction tests
# ---------------------------------------------------------------------------


class _FakeResponse:
    """Mimics an httpx.Response with status_code and headers."""

    def __init__(self, status_code=200, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class _FakeErrorWithResponse(_FakeError):
    """Exception with .response.headers, mimicking litellm exceptions backed by httpx."""

    def __init__(self, message, body=None, status_code=None, response=None):
        super().__init__(message, body=body)
        self.status_code = status_code
        self.response = response


# ---------------------------------------------------------------------------
# Retry-After extraction from response headers
# ---------------------------------------------------------------------------


def _make_no_retry_provider_and_request():
    """Helper: build a LiteLLMProvider with retries disabled and a minimal ChatRequest mock."""
    provider = LiteLLMProvider({"model": "openai/gpt-4o", "max_retries": 0})
    request = MagicMock()
    request.model = "openai/gpt-4o"
    request.messages = []
    request.tools = None
    request.max_output_tokens = 100
    request.temperature = 0.0
    request.metadata = {"stream": False}  # force non-streaming path in these tests
    return provider, request


class TestRetryAfterExtraction:
    """Verify retry_after is extracted from litellm exception response headers."""

    @pytest.mark.asyncio
    async def test_rate_limit_with_retry_after_header(self):
        """RateLimitError with Retry-After header -> retry_after == 30.0."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=429, headers={"retry-after": "30"})
        body = {"message": "rate limited"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            RateErr = type("RateLimitError", (_FakeErrorWithResponse,), {})
            mock_litellm.RateLimitError = RateErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=RateErr(
                    "rate limited", body=body, status_code=429, response=resp
                )
            )

            from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError

            with pytest.raises(KernelRateLimitError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after == 30.0

    @pytest.mark.asyncio
    async def test_rate_limit_without_retry_after_header(self):
        """RateLimitError without header -> retry_after is None."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=429, headers={})
        body = {"message": "rate limited"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            RateErr = type("RateLimitError", (_FakeErrorWithResponse,), {})
            mock_litellm.RateLimitError = RateErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=RateErr(
                    "rate limited", body=body, status_code=429, response=resp
                )
            )

            from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError

            with pytest.raises(KernelRateLimitError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after is None

    @pytest.mark.asyncio
    async def test_rate_limit_no_response_attribute(self):
        """RateLimitError with no .response attribute -> retry_after is None (no crash)."""
        provider, request = _make_no_retry_provider_and_request()
        body = {"message": "rate limited"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            # Use _FakeError which has no .response attribute
            RateErr = type("RateLimitError", (_FakeError,), {})
            mock_litellm.RateLimitError = RateErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=RateErr("rate limited", body=body)
            )

            from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError

            with pytest.raises(KernelRateLimitError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after is None

    @pytest.mark.asyncio
    async def test_service_unavailable_with_retry_after_header(self):
        """ServiceUnavailableError with Retry-After header -> retry_after == 60.0."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=503, headers={"retry-after": "60"})
        body = {"message": "service unavailable"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "service unavailable",
                    body=body,
                    status_code=503,
                    response=resp,
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after == 60.0

    @pytest.mark.asyncio
    async def test_service_unavailable_without_retry_after_header(self):
        """ServiceUnavailableError without header -> retry_after is None."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=503, headers={})
        body = {"message": "service unavailable"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "service unavailable",
                    body=body,
                    status_code=503,
                    response=resp,
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after is None

    @pytest.mark.asyncio
    async def test_rate_limit_with_non_numeric_retry_after_header(self):
        """RateLimitError with non-numeric Retry-After header -> retry_after is None."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=429, headers={"retry-after": "not-a-number"})
        body = {"message": "rate limited"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            RateErr = type("RateLimitError", (_FakeErrorWithResponse,), {})
            mock_litellm.RateLimitError = RateErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=RateErr(
                    "rate limited", body=body, status_code=429, response=resp
                )
            )

            from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError

            with pytest.raises(KernelRateLimitError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retry_after is None


# ---------------------------------------------------------------------------
# Overloaded (529) delay multiplier
# ---------------------------------------------------------------------------


class TestOverloadedDelayMultiplier:
    """Verify delay_multiplier is applied for overloaded (529) errors routed through ServiceUnavailableError."""

    @pytest.mark.asyncio
    async def test_status_529_gets_overloaded_delay_multiplier(self):
        """Status 529 -> delay_multiplier == 10.0 and status_code == 529."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=529, headers={})
        body = {"message": "overloaded"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "overloaded", body=body, status_code=529, response=resp
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.delay_multiplier == 10.0
            assert exc_info.value.status_code == 529

    @pytest.mark.asyncio
    async def test_overloaded_in_message_with_status_503(self):
        """'overloaded' in message with status 503 -> delay_multiplier == 10.0."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=503, headers={})
        body = {"message": "API is overloaded"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "API is overloaded", body=body, status_code=503, response=resp
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.delay_multiplier == 10.0

    @pytest.mark.asyncio
    async def test_genuine_503_no_overloaded_multiplier(self):
        """Genuine 503 (not overloaded) -> delay_multiplier == 1.0."""
        provider, request = _make_no_retry_provider_and_request()
        resp = _FakeResponse(status_code=503, headers={})
        body = {"message": "service unavailable"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "service unavailable",
                    body=body,
                    status_code=503,
                    response=resp,
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.delay_multiplier == 1.0

    @pytest.mark.asyncio
    async def test_custom_overloaded_delay_multiplier_config(self):
        """Custom overloaded_delay_multiplier config of 5.0 -> delay_multiplier == 5.0."""
        provider = LiteLLMProvider(
            {
                "model": "openai/gpt-4o",
                "overloaded_delay_multiplier": 5.0,
                "max_retries": 0,
            }
        )
        request = MagicMock()
        request.model = "openai/gpt-4o"
        request.messages = []
        request.tools = None
        request.max_output_tokens = 100
        request.temperature = 0.0
        request.metadata = {"stream": False}  # force non-streaming path

        resp = _FakeResponse(status_code=529, headers={})
        body = {"message": "overloaded"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            SvcErr = type("ServiceUnavailableError", (_FakeErrorWithResponse,), {})
            mock_litellm.ServiceUnavailableError = SvcErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=SvcErr(
                    "overloaded", body=body, status_code=529, response=resp
                )
            )

            from amplifier_core.llm_errors import (
                ProviderUnavailableError as KernelProviderUnavailableError,
            )

            with pytest.raises(KernelProviderUnavailableError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.delay_multiplier == 5.0


# ---------------------------------------------------------------------------
# Missing error mappings: NotFoundError and APIConnectionError
# ---------------------------------------------------------------------------


class TestMissingErrorMappings:
    """Verify NotFoundError -> KernelNotFoundError and APIConnectionError -> KernelNetworkError."""

    @pytest.mark.asyncio
    async def test_not_found_error_maps_to_kernel_not_found(self):
        """litellm.NotFoundError -> KernelNotFoundError with retryable=False, status_code=404."""
        provider, request = _make_no_retry_provider_and_request()

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            NotFoundErr = type("NotFoundError", (_FakeError,), {})
            mock_litellm.NotFoundError = NotFoundErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=NotFoundErr("model not found", body=None)
            )

            from amplifier_core.llm_errors import NotFoundError as KernelNotFoundError

            with pytest.raises(KernelNotFoundError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retryable is False
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_not_found_error_retryable_must_be_false(self):
        """NotFoundError must NOT fall through to the generic Exception handler (which sets retryable=True)."""
        provider, request = _make_no_retry_provider_and_request()

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            NotFoundErr = type("NotFoundError", (_FakeError,), {})
            mock_litellm.NotFoundError = NotFoundErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=NotFoundErr("model not found", body=None)
            )

            from amplifier_core.llm_errors import NotFoundError as KernelNotFoundError

            with pytest.raises(KernelNotFoundError) as exc_info:
                await provider.complete(request)

            # Must be False, not True (generic handler sets retryable=True)
            assert exc_info.value.retryable is False

    @pytest.mark.asyncio
    async def test_api_connection_error_maps_to_kernel_network_error(self):
        """litellm.APIConnectionError -> KernelNetworkError with retryable=True."""
        provider, request = _make_no_retry_provider_and_request()

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            ConnErr = type("APIConnectionError", (_FakeError,), {})
            mock_litellm.APIConnectionError = ConnErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=ConnErr("connection refused", body=None)
            )

            from amplifier_core.llm_errors import NetworkError as KernelNetworkError

            with pytest.raises(KernelNetworkError) as exc_info:
                await provider.complete(request)

            assert exc_info.value.retryable is True

    @pytest.mark.asyncio
    async def test_api_connection_error_with_body_uses_json_dumps(self):
        """APIConnectionError with .body uses json.dumps(body) in message."""
        provider, request = _make_no_retry_provider_and_request()
        body = {"message": "connection reset", "code": "ECONNRESET"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            ConnErr = type("APIConnectionError", (_FakeError,), {})
            mock_litellm.APIConnectionError = ConnErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=ConnErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import NetworkError as KernelNetworkError

            with pytest.raises(KernelNetworkError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_not_found_error_with_body_uses_json_dumps(self):
        """NotFoundError with .body uses json.dumps(body) in message."""
        provider, request = _make_no_retry_provider_and_request()
        body = {"message": "model not found", "type": "not_found"}

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            _patch_litellm_error_classes(mock_litellm)
            NotFoundErr = type("NotFoundError", (_FakeError,), {})
            mock_litellm.NotFoundError = NotFoundErr
            mock_litellm.acompletion = AsyncMock(
                side_effect=NotFoundErr("str repr", body=body)
            )

            from amplifier_core.llm_errors import NotFoundError as KernelNotFoundError

            with pytest.raises(KernelNotFoundError) as exc_info:
                await provider.complete(request)

            assert json.dumps(body) in str(exc_info.value)


# ---------------------------------------------------------------------------
# Thinking/reasoning extraction (Phase 1)
# ---------------------------------------------------------------------------


def _make_mock_litellm_response(
    content="Hello",
    reasoning_content=None,
    tool_calls_list=None,
    prompt_tokens=10,
    completion_tokens=5,
):
    """Helper: build a mock litellm response with optional reasoning_content."""
    response = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = tool_calls_list
    choice.finish_reason = "stop"
    # Set reasoning_content as an attribute (litellm normalizes this)
    if reasoning_content is not None:
        choice.message.reasoning_content = reasoning_content
    else:
        # Simulate missing attribute (default for most responses)
        del choice.message.reasoning_content
    response.choices = [choice]
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    response.usage.total_tokens = prompt_tokens + completion_tokens
    response.usage.prompt_tokens_details = None
    response.model = "openai/o3"
    return response


class TestThinkingExtraction:
    """Verify thinking/reasoning content is extracted from litellm responses."""

    def test_response_with_reasoning_content(self):
        """reasoning_content -> ThinkingBlock first, TextBlock second."""
        from amplifier_core.message_models import ThinkingBlock

        response = _make_mock_litellm_response(
            content="The answer is 42.",
            reasoning_content="Let me think step by step...",
        )
        result = _from_litellm_response(response)

        assert len(result.content) == 2
        assert isinstance(result.content[0], ThinkingBlock)
        assert result.content[0].thinking == "Let me think step by step..."
        assert result.content[0].visibility == "internal"
        assert result.content[1].text == "The answer is 42."

    def test_response_without_reasoning_content(self):
        """No reasoning_content -> backward compatible, only TextBlock."""
        from amplifier_core.message_models import ThinkingBlock

        response = _make_mock_litellm_response(content="Hello world")
        result = _from_litellm_response(response)

        assert len(result.content) == 1
        assert not isinstance(result.content[0], ThinkingBlock)
        assert result.content[0].text == "Hello world"

    def test_response_with_empty_reasoning_content(self):
        """Empty string reasoning_content -> no ThinkingBlock."""
        from amplifier_core.message_models import ThinkingBlock

        response = _make_mock_litellm_response(content="Hello", reasoning_content="")
        result = _from_litellm_response(response)

        assert len(result.content) == 1
        assert not isinstance(result.content[0], ThinkingBlock)

    def test_response_with_whitespace_only_reasoning_content(self):
        """Whitespace-only reasoning_content -> no ThinkingBlock."""
        from amplifier_core.message_models import ThinkingBlock

        response = _make_mock_litellm_response(
            content="Hello", reasoning_content="   \n  "
        )
        result = _from_litellm_response(response)

        assert len(result.content) == 1
        assert not isinstance(result.content[0], ThinkingBlock)

    def test_reasoning_content_with_tool_calls(self):
        """reasoning_content + tool_calls -> ThinkingBlock + tool calls both preserved."""
        from amplifier_core.message_models import ThinkingBlock

        tc = MagicMock()
        tc.id = "call_abc"
        tc.function.name = "web_search"
        tc.function.arguments = '{"query": "test"}'

        response = _make_mock_litellm_response(
            content="",
            reasoning_content="I need to search for this.",
            tool_calls_list=[tc],
        )
        result = _from_litellm_response(response)

        # ThinkingBlock should be present
        thinking_blocks = [b for b in result.content if isinstance(b, ThinkingBlock)]
        assert len(thinking_blocks) == 1
        assert thinking_blocks[0].thinking == "I need to search for this."

        # Tool calls should also be present
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "web_search"

    @pytest.mark.asyncio
    async def test_reasoning_effort_passed_to_litellm(self):
        """reasoning_effort on request -> passed through to litellm kwargs."""
        provider = LiteLLMProvider({"model": "openai/o3"})

        mock_response = _make_mock_litellm_response()
        request = MagicMock()
        request.model = "openai/o3"
        request.messages = []
        request.tools = None
        request.max_output_tokens = 100
        request.temperature = 0.0
        request.metadata = {"stream": False}  # force non-streaming path
        request.reasoning_effort = "high"

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            mock_litellm.acompletion = AsyncMock(return_value=mock_response)
            _patch_litellm_error_classes(mock_litellm)
            await provider.complete(request)

            call_kwargs = mock_litellm.acompletion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "high"

    @pytest.mark.asyncio
    async def test_reasoning_effort_not_passed_when_absent(self):
        """No reasoning_effort on request -> not in litellm kwargs."""
        provider = LiteLLMProvider({"model": "openai/gpt-4o"})

        mock_response = _make_mock_litellm_response()
        request = MagicMock()
        request.model = "openai/gpt-4o"
        request.messages = []
        request.tools = None
        request.max_output_tokens = 100
        request.temperature = 0.5
        request.metadata = {"stream": False}  # force non-streaming path
        # Ensure reasoning_effort attribute is missing
        del request.reasoning_effort

        with patch(
            "amplifier_module_provider_litellm.provider.litellm"
        ) as mock_litellm:
            mock_litellm.acompletion = AsyncMock(return_value=mock_response)
            _patch_litellm_error_classes(mock_litellm)
            await provider.complete(request)

            call_kwargs = mock_litellm.acompletion.call_args[1]
            assert "reasoning_effort" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop_params", [False, True])
async def test_astra_real_sdk_mock_transport(
    monkeypatch, effort, streaming, drop_params
):
    """Exercise real LiteLLM/SDK mapping, even with a stale model catalog.

    The operator declares capabilities for this exact route. The provider must
    preserve them, not register public API capabilities globally or silently
    clamp the request to an older model's output limit.
    """
    import httpx
    import litellm
    from openai import AsyncOpenAI
    from amplifier_core.message_models import ChatRequest, Message

    monkeypatch.setattr(litellm, "model_cost", {})
    captured = []

    def handle(request):
        assert str(request.url) == "https://fixture.invalid/v1/chat/completions"
        body = json.loads(request.content)
        captured.append(body)
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
        response = {
            "id": "chatcmpl-astra-fixture",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6.3-astra",
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        if body.get("stream"):
            response["object"] = "chat.completion.chunk"
            response["choices"] = [{
                "index": 0,
                "delta": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, json=response)

    declared_info = {
        "reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]
    }
    async with AsyncOpenAI(
        api_key="fixture-not-a-secret",
        base_url="https://fixture.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        max_retries=0,
    ) as client:
        provider = LiteLLMProvider({
            "default_model": "openai/gpt-6.3-astra",
            "use_streaming": streaming,
            "max_retries": 0,
            "drop_params": drop_params,
            "extra_request_params": {
                "client": client,
                "model_info": declared_info,
                "service_tier": "priority",
                # Supported only with no reasoning on some other GPT models.
                **({"top_p": 0.8} if drop_params else {}),
            },
        })
        request = ChatRequest(
            messages=[Message(role="user", content="test")],
            max_output_tokens=128000,
            reasoning_effort=effort,
            temperature=0.7 if drop_params else None,
        )
        original = request.model_dump()
        result = await provider.complete(request)
        assert request.model_dump() == original

    assert result.content[0].text == "ok"
    assert len(captured) == 1
    body = captured[0]
    assert body["model"] == "gpt-6.3-astra"
    assert body["reasoning_effort"] == effort
    assert body["max_completion_tokens"] == 128000
    assert body["service_tier"] == "priority"
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "top_p" not in body
    assert "model_info" not in body
    assert body.get("stream", False) is streaming
    if streaming:
        assert body["stream_options"] == {"include_usage": True}
    assert not litellm.model_cost
    assert declared_info == {
        "reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]
    }


def _claude_5_6_sse_body(wire_model: str) -> str:
    """Build an Anthropic SSE stream with an empty keepalive thinking_delta and summary."""
    start = json.dumps({
        "type": "message_start",
        "message": {
            "id": "msg_56_fixture", "type": "message", "role": "assistant",
            "model": wire_model, "content": [], "stop_reason": None,
            "usage": {"input_tokens": 10, "output_tokens": 0},
        },
    })
    events = [
        ("message_start", start),
        ("content_block_start", '{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}'),
        ("content_block_delta", '{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}'),
        ("content_block_delta", '{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"reasoning summary"}}'),
        ("content_block_delta", '{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_fixture"}}'),
        ("content_block_stop", '{"type":"content_block_stop","index":0}'),
        ("content_block_start", '{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}'),
        ("content_block_delta", '{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"ok"}}'),
        ("content_block_stop", '{"type":"content_block_stop","index":1}'),
        ("message_delta", '{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}'),
        ("message_stop", '{"type":"message_stop"}'),
    ]
    return "".join(f"event: {name}\ndata: {data}\n\n" for name, data in events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    ["anthropic/claude-opus-5-6", "anthropic/claude-sonnet-5-6"],
)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop_params", [False, True])
async def test_claude_5_6_real_sdk_mock_transport(
    monkeypatch, model, effort, streaming, drop_params
):
    """Exercise real LiteLLM Anthropic mapping for Claude 5.6 with an empty model catalog."""
    import httpx
    import litellm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from amplifier_core.message_models import ChatRequest, Message, TextBlock, ThinkingBlock

    monkeypatch.setattr(litellm, "model_cost", {})
    wire_model = model.split("/", 1)[1]
    captured = []

    async def handle(request):
        assert str(request.url) == "https://fixture.invalid/v1/messages"
        body = json.loads(request.content)
        captured.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                text=_claude_5_6_sse_body(wire_model),
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "msg_56_fixture", "type": "message", "role": "assistant",
                "model": wire_model,
                "content": [
                    {"type": "thinking", "thinking": "reasoning summary", "signature": "sig_fixture"},
                    {"type": "text", "text": "ok"},
                ],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
        )

    client = AsyncHTTPHandler()
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        provider = LiteLLMProvider({
            "default_model": model,
            "api_key": "fixture-not-a-secret",
            "api_base": "https://fixture.invalid",
            "use_streaming": streaming,
            "max_retries": 0,
            "drop_params": drop_params,
            "extra_request_params": {"client": client},
        })
        request = ChatRequest(
            messages=[Message(role="user", content="test")],
            max_output_tokens=128000,
            reasoning_effort=effort,
        )
        original = request.model_dump()
        result = await provider.complete(request)
        assert request.model_dump() == original
    finally:
        await client.client.aclose()

    thinking_blocks = [b for b in result.content if isinstance(b, ThinkingBlock)]
    text_blocks = [b for b in result.content if isinstance(b, TextBlock)]
    assert [b.thinking for b in thinking_blocks] == ["reasoning summary"]
    assert [b.text for b in text_blocks] == ["ok"]

    assert len(captured) == 1
    body = captured[0]
    assert body["model"] == wire_model
    assert body["max_tokens"] == 128000
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": effort}
    assert "temperature" not in body
    assert "top_p" not in body
    assert body.get("stream", False) is streaming
    assert not litellm.model_cost


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    ["anthropic/claude-opus-5-6", "anthropic/claude-sonnet-5-6"],
)
async def test_claude_5_6_catalog_workaround_extra_request_params(monkeypatch, model):
    """Verify drop_params=False + extra_request_params escape hatch for unrecognized 5.6."""
    import httpx
    import litellm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from amplifier_core.message_models import ChatRequest, Message

    monkeypatch.setattr(litellm, "model_cost", {})
    wire_model = model.split("/", 1)[1]
    captured_bodies = []
    captured_headers = []

    async def handle(request):
        assert str(request.url) == "https://fixture.invalid/v1/messages"
        captured_bodies.append(json.loads(request.content))
        captured_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "msg_56_workaround",
                "type": "message",
                "role": "assistant",
                "model": wire_model,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    thinking_override = {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    output_config_override = {"effort": "xhigh"}

    client = AsyncHTTPHandler()
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        provider = LiteLLMProvider({
            "default_model": model,
            "api_key": "fixture-not-a-secret",
            "api_base": "https://fixture.invalid",
            "use_streaming": False,
            "max_retries": 0,
            "drop_params": False,
            "extra_request_params": {
                "client": client,
                "thinking": thinking_override,
                "output_config": output_config_override,
            },
        })
        request = ChatRequest(
            messages=[Message(role="user", content="test")],
            max_output_tokens=128000,
        )
        result = await provider.complete(request)
    finally:
        await client.client.aclose()

    assert result.content[0].text == "ok"
    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert body["model"] == wire_model
    assert body["max_tokens"] == 128000
    assert body["thinking"] == thinking_override
    assert body["output_config"] == output_config_override
    assert "thinking-binding-controls-2026-08-01" in captured_headers[0].get(
        "anthropic-beta", ""
    )
    assert not litellm.model_cost
