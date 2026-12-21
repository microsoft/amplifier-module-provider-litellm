"""LiteLLM provider for Amplifier — routes LLM calls through litellm.

litellm reads API keys from standard environment variables:
    ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, XAI_API_KEY,
    GROQ_API_KEY, OPENROUTER_API_KEY, OLLAMA_API_BASE, etc.

Model names follow litellm conventions:
    anthropic/claude-sonnet-5-6, openai/gpt-4o, gemini/gemini-2.0-flash,
    ollama/llama3.2, openrouter/meta-llama/llama-3-70b, etc.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import time
import uuid
from importlib.metadata import version
from collections.abc import Mapping
from typing import Any

import litellm
import httpx
from amplifier_core.utils import redact_secrets
from amplifier_core import ConfigField, ModelInfo, ModuleCoordinator, ProviderInfo
from amplifier_core.llm_errors import (
    AccessDeniedError as KernelAccessDeniedError,
    AuthenticationError as KernelAuthenticationError,
    ContentFilterError as KernelContentFilterError,
    ContextLengthError as KernelContextLengthError,
    InvalidRequestError as KernelInvalidRequestError,
    LLMError as KernelLLMError,
    LLMTimeoutError as KernelLLMTimeoutError,
    NetworkError as KernelNetworkError,
    NotFoundError as KernelNotFoundError,
    ProviderUnavailableError as KernelProviderUnavailableError,
    RateLimitError as KernelRateLimitError,
)
from amplifier_core.message_models import (
    ChatRequest,
    ChatResponse,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    Usage,
)
from amplifier_core.utils.retry import RetryConfig, retry_with_backoff
from ._model_listing import ModelFilters, listing_info
from ._images import (
    block_dict,
    contains_image,
    content_parts,
    diagnostic_copy,
    tool_content,
)

logger = logging.getLogger(__name__)

# Suppress litellm's verbose logging by default
litellm.suppress_debug_info = True

_DEFAULT_TIMEOUT = 300.0

# Config keys this provider actively reads. `priority` is read by the
# orchestrator's provider-selection logic (attribute-then-config), and
# `extra_request_params` is app-cli-reserved -- both stay allow-listed so
# users are never told to delete live settings. `model` is a read-alias for
# `default_model` (kept for backwards compatibility, not the canonical key).
_KNOWN_CONFIG_KEYS = frozenset(
    {
        "default_model",
        "model",
        "timeout",
        "drop_params",
        "raw_debug",
        "raw",
        "overloaded_delay_multiplier",
        "api_base",
        "api_key",
        "max_retries",
        "min_retry_delay",
        "max_retry_delay",
        "retry_jitter",
        "use_streaming",
        "instance_id",
        "priority",
        "extra_request_params",
        "model_filters",
        "model_list",
    }
)

# Targeted messages for keys that used to do something (or were documented
# but never wired) and now have a known migration path.
_INERT_CONFIG_KEY_MESSAGES = {
    "debug": (
        "Config key 'debug' is never wired to anything -- use 'raw_debug' "
        "instead for raw request-payload capture on the 'llm:request' event."
    ),
}


def _warn_unknown_config_keys(config: dict[str, Any]) -> None:
    """Warn (never fail) about config keys this provider doesn't recognize.

    Ghost keys with a known migration path get a targeted message from
    _INERT_CONFIG_KEY_MESSAGES; anything else gets a difflib did-you-mean
    suggestion against the known key set.
    """
    for key in config:
        if key in _KNOWN_CONFIG_KEYS:
            continue
        if key in _INERT_CONFIG_KEY_MESSAGES:
            logger.warning("[PROVIDER] %s", _INERT_CONFIG_KEY_MESSAGES[key])
            continue
        suggestions = difflib.get_close_matches(key, _KNOWN_CONFIG_KEYS, n=1)
        hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ""
        logger.warning("[PROVIDER] Unknown config key '%s' is ignored.%s", key, hint)


def _coerce_bool(value: Any, *, key: str, default: bool) -> bool:
    """Coerce a config value to bool, tolerating string forms from wizards.

    Config wizards commonly persist booleans as the strings "true"/"false".
    ``bool("false")`` evaluates to ``True`` in Python, silently inverting the
    user's intent -- this parses the string content instead of relying on
    Python truthiness.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False
        logger.warning(
            "[PROVIDER] Config key '%s' has unrecognized boolean value %r; "
            "defaulting to %s.",
            key,
            value,
            default,
        )
        return default
    logger.warning(
        "[PROVIDER] Config key '%s' has unexpected type %s for a boolean "
        "value (%r); coercing with bool().",
        key,
        type(value).__name__,
        value,
    )
    return bool(value)


def _coerce_float(value: Any, *, key: str, default: float) -> float:
    """Coerce a config value to float, warning and defaulting on failure."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Config key '%s' has invalid float value %r; "
            "defaulting to %s.",
            key,
            value,
            default,
        )
        return default


def _coerce_int(value: Any, *, key: str, default: int) -> int:
    """Coerce a config value to int, warning and defaulting on failure."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Config key '%s' has invalid integer value %r; "
            "defaulting to %s.",
            key,
            value,
            default,
        )
        return default


def _extract_retry_after(exc: Exception) -> float | None:
    """Extract retry-after seconds from a litellm exception's httpx response headers.

    Returns the parsed float value, or None if unavailable or unparseable.
    """
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return float(raw)
    except (ValueError, TypeError):
        return None


class LiteLLMProvider:
    """Amplifier provider that delegates LLM calls to litellm.

    litellm handles provider detection, API key resolution, and request
    formatting automatically based on the model name prefix.

    For local/self-hosted endpoints (llama-server, vLLM, TGI, LocalAI, etc.),
    set ``api_base`` in the config to point at your server and use the
    ``openai/`` model prefix.  An ``api_key`` can also be provided (defaults
    to the relevant environment variable, or ``"not-needed"`` when
    ``api_base`` is set and no key is configured).
    """

    name = "litellm"
    api_label = "LiteLLM"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        coordinator: ModuleCoordinator | None = None,
    ) -> None:
        self.config = config or {}
        self._model_filters = ModelFilters.parse(self.config.get("model_filters", {}))
        self._configured_models: tuple[str, ...] | None = None
        if "model_list" in self.config:
            entries = self.config["model_list"]
            if not isinstance(entries, (list, tuple)):
                raise ValueError("model_list must be a list of exact IDs or router model_name entries")
            names = [
                entry.get("model_name") if isinstance(entry, Mapping) else entry
                for entry in entries
            ]
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("model_list entries require nonblank string IDs/model_name")
            self._configured_models = tuple(names)
        else:
            # Preserve explicit manual selections as configured, not verified inventory.
            explicit = self.config.get("default_model") or self.config.get("model")
            if explicit is not None:
                if not isinstance(explicit, str) or not explicit.strip():
                    raise ValueError("configured model must be a nonblank string")
                self._configured_models = (explicit,)
        self.coordinator = coordinator
        _warn_unknown_config_keys(self.config)
        self.default_model: str = (
            self.config.get("default_model")
            or self.config.get("model")
            or "anthropic/claude-sonnet-5-6"
        )
        # None removes the model-work deadline; keep explicit limits opt-in.
        # Do not pass bare None to LiteLLM: older versions substitute their own
        # implicit timeout. An HTTPX policy preserves an unbounded read instead.
        self._timeout: float | None = (
            _coerce_float(
                self.config["timeout"], key="timeout", default=_DEFAULT_TIMEOUT
            )
            if self.config.get("timeout") is not None
            else None
        )
        self._drop_params: bool = _coerce_bool(
            self.config.get("drop_params"), key="drop_params", default=True
        )
        # NOTE: 'debug' is intentionally not read here -- it was never wired
        # to anything (see _INERT_CONFIG_KEY_MESSAGES). Use raw_debug.
        self._raw_debug: bool = _coerce_bool(
            self.config.get("raw", self.config.get("raw_debug")),
            key="raw",
            default=False,
        )
        self._overloaded_delay_multiplier: float = _coerce_float(
            self.config.get("overloaded_delay_multiplier"),
            key="overloaded_delay_multiplier",
            default=10.0,
        )

        # Optional explicit base URL and API key for local/self-hosted endpoints.
        # When api_base is set, litellm routes to that URL instead of the
        # provider's default.  api_key defaults to "not-needed" for local
        # servers that don't require authentication.
        self._api_base: str | None = self.config.get(
            "api_base", os.environ.get("LITELLM_API_BASE")
        )
        self._api_key: str | None = self.config.get("api_key") or (
            "not-needed" if self._api_base else None
        )

        # Retry configuration — delegates to shared retry_with_backoff from
        # amplifier-core. This is a CLIENT-SIDE retry policy, separate from
        # litellm's own internal `num_retries` (not used by this provider) --
        # the two do not compose or share configuration.
        self._retry_config = RetryConfig(
            max_retries=_coerce_int(
                self.config.get("max_retries"), key="max_retries", default=3
            ),
            initial_delay=_coerce_float(
                self.config.get("min_retry_delay"), key="min_retry_delay", default=1.0
            ),
            max_delay=_coerce_float(
                self.config.get("max_retry_delay"), key="max_retry_delay", default=60.0
            ),
            jitter=_coerce_bool(
                self.config.get("retry_jitter"), key="retry_jitter", default=True
            ),
        )

        # Streaming flag: emit token-level streaming events when True
        self.use_streaming: bool = _coerce_bool(
            self.config.get("use_streaming"), key="use_streaming", default=True
        )

        # Arbitrary litellm-native kwargs merged in last (after every other
        # kwarg is computed, right before the streaming-vs-non-streaming
        # split) -- litellm's entire **kwargs surface (e.g. `top_p`, `seed`,
        # `frequency_penalty`) is otherwise unreachable through this provider.
        _extra_raw = self.config.get("extra_request_params")
        if _extra_raw is not None and not isinstance(_extra_raw, dict):
            logger.warning(
                "[PROVIDER] Config key 'extra_request_params' must be a "
                "dict; got %s. Ignoring.",
                type(_extra_raw).__name__,
            )
            _extra_raw = None
        self.extra_request_params: dict[str, Any] = _extra_raw or {}

        # Track tool call IDs that have been repaired with synthetic results.
        # This prevents infinite loops when the same missing tool results are
        # detected repeatedly across LLM iterations (since synthetic results
        # are injected into request.messages but not persisted to message store).
        self._repaired_tool_ids: set[str] = set()

    def get_info(self) -> ProviderInfo:
        """Return provider metadata."""
        return ProviderInfo(
            id="litellm",
            display_name="LiteLLM (Multi-Provider)",
            credential_env_vars=[],  # litellm reads env vars per-provider automatically
            capabilities=["tools", "streaming"],
            defaults={
                "model": self.default_model,
                "max_tokens": 8192,
                "temperature": 0.7,
                "timeout": self._timeout,
            },
            config_fields=[
                ConfigField(
                    id="api_key",
                    display_name="API Key",
                    field_type="secret",
                    prompt="API key (defaults to provider env var, or 'not-needed' for local servers)",
                    required=False,
                    default="",
                ),
                ConfigField(
                    id="api_base",
                    display_name="API Base URL",
                    field_type="text",
                    prompt="Base URL for self-hosted endpoints (e.g. http://localhost:8080). Leave empty for cloud providers.",
                    required=False,
                    default="",
                ),
                ConfigField(
                    id="default_model",
                    display_name="Default Model",
                    field_type="text",
                    prompt="Default model (e.g. anthropic/claude-sonnet-5-6, openai/gpt-4o, gemini/gemini-2.5-flash)",
                    required=False,
                    default="anthropic/claude-sonnet-5-6",
                ),
            ],
        )

    def get_model_list_info(self) -> dict[str, Any]:
        return listing_info(
            "configured" if self._configured_models is not None else "unsupported",
            self._model_filters,
        )

    async def list_models(
        self, *, filters: Mapping[str, object] | None = None
    ) -> list[ModelInfo]:
        """Return configured catalog entries, never inventory inferred from API keys.

        This adapter calls litellm.acompletion, not an owned Router. api_base may
        target any backend, so it is not proof of a proxy models endpoint either.
        model_list is a manual snapshot, not a new routing configuration.
        """
        policy = self._model_filters if filters is None else ModelFilters.parse(filters)
        if self._configured_models is None:
            raise KernelProviderUnavailableError(
                "LiteLLM inventory is unavailable. Configure model_list from your "
                "router/proxy or enter an exact default_model. API keys do not establish inventory.",
                provider=self.name, retryable=False,
            )
        return [
            ModelInfo(id=mid, display_name=mid, context_window=0, max_output_tokens=0)
            for mid in policy.select(list(self._configured_models))
        ]

    # ------------------------------------------------------------------
    # Tool sequence repair
    # ------------------------------------------------------------------

    def _find_missing_tool_results(
        self,
        messages: list[Message],
    ) -> list[tuple[int, str, str]]:
        """Find tool calls without matching tool result messages.

        Scans conversation for assistant tool calls and validates each has
        a corresponding tool result message. Returns missing pairs WITH their
        source message index so they can be inserted in the correct position.

        Handles tool calls that appear as:
        - ``msg.tool_calls`` (OpenAI-style, via getattr for safety)
        - Content blocks with ``type == "tool_call"`` (orchestrator format)

        Excludes tool call IDs that have already been repaired with synthetic
        results to prevent infinite detection loops.

        Returns:
            List of ``(msg_index, call_id, tool_name)`` tuples for unpaired calls.
            ``msg_index`` is the index of the assistant message containing the call.
        """
        tool_calls: dict[str, tuple[int, str]] = {}  # {call_id: (msg_index, name)}
        tool_results: set[str] = set()  # {call_id}

        for idx, msg in enumerate(messages):
            if msg.role == "assistant":
                # Path 1: tool_calls attribute (OpenAI-style, may be absent on
                # deserialized Message objects)
                tcs = getattr(msg, "tool_calls", None)
                if tcs:
                    for tc in tcs:
                        if isinstance(tc, dict):
                            tc_id = tc.get("id", "")
                            tc_name = tc.get("name") or tc.get("tool", "")
                        else:
                            tc_id = getattr(tc, "id", "") or ""
                            tc_name = (
                                getattr(tc, "name", None)
                                or getattr(tc, "tool", "")
                                or ""
                            )
                        if tc_id:
                            tool_calls[tc_id] = (idx, tc_name)

                # Path 2: content blocks with type == "tool_call"
                # (orchestrator may store tool calls inside content list)
                if isinstance(msg.content, list):
                    for block in msg.content:
                        if (
                            hasattr(block, "type")
                            and getattr(block, "type", None) == "tool_call"
                        ):
                            blk_id = getattr(block, "id", "") or ""
                            blk_name = getattr(block, "name", "") or ""
                            if blk_id:
                                tool_calls[blk_id] = (idx, blk_name)
                        elif (
                            isinstance(block, dict) and block.get("type") == "tool_call"
                        ):
                            blk_id = block.get("id", "")
                            blk_name = block.get("name", "")
                            if blk_id:
                                tool_calls[blk_id] = (idx, blk_name)

            elif msg.role == "tool":
                tc_id = getattr(msg, "tool_call_id", None) or ""
                if tc_id:
                    tool_results.add(tc_id)

            # Core also represents results as typed blocks in a message.
            if isinstance(msg.content, list):
                for block in msg.content:
                    data = block_dict(block)
                    if isinstance(data, dict) and data.get("type") == "tool_result":
                        tc_id = data.get("tool_call_id")
                        if tc_id:
                            tool_results.add(tc_id)

        # Exclude IDs that have already been repaired to prevent infinite loops
        return [
            (msg_idx, call_id, name)
            for call_id, (msg_idx, name) in tool_calls.items()
            if call_id not in tool_results and call_id not in self._repaired_tool_ids
        ]

    def _create_synthetic_result(self, tool_call_id: str) -> Message:
        """Create a synthetic error result for a missing tool response.

        This is a BACKUP safety net for when tool results go missing AFTER
        execution — typically due to context compaction or message store bugs.
        """
        return Message(
            role="tool",
            content=(
                "[SYSTEM ERROR: Tool result lost during context management. "
                "The tool was called but its result is no longer available. "
                "This is an infrastructure issue, not a user error.]"
            ),
            tool_call_id=tool_call_id,
        )

    async def complete(self, request: ChatRequest, **kwargs: Any) -> ChatResponse:
        """Send a completion request through litellm with retry and error translation."""

        # ------------------------------------------------------------------
        # VALIDATE AND REPAIR: check for missing tool results (safety net)
        # ------------------------------------------------------------------
        missing = self._find_missing_tool_results(request.messages)

        if missing:
            logger.warning(
                "[PROVIDER] litellm: Detected %d missing tool result(s). "
                "Injecting synthetic errors. This indicates a bug in context management. "
                "Tool IDs: %s",
                len(missing),
                [call_id for _, call_id, _ in missing],
            )

            # Group missing results by source assistant message index.
            # We insert synthetic results IMMEDIATELY after each assistant
            # message that contains tool calls (not at the end of the list).
            from collections import defaultdict

            by_msg_idx: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for msg_idx, call_id, tool_name in missing:
                by_msg_idx[msg_idx].append((call_id, tool_name))

            # Insert in reverse order of message index so earlier insertions
            # don't shift later indices.
            for msg_idx in sorted(by_msg_idx.keys(), reverse=True):
                synthetics: list[Message] = []
                for call_id, tool_name in by_msg_idx[msg_idx]:
                    synthetics.append(self._create_synthetic_result(call_id))
                    # Track this ID so we don't detect it again in future iterations
                    self._repaired_tool_ids.add(call_id)

                # Insert all synthetic results immediately after the assistant message
                insert_pos = msg_idx + 1
                for i, synthetic in enumerate(synthetics):
                    request.messages.insert(insert_pos + i, synthetic)

            # Emit observability event
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "provider:tool_sequence_repaired",
                    {
                        "provider": self.name,
                        "repair_count": len(missing),
                        "repairs": [
                            {"tool_call_id": call_id, "tool_name": tool_name}
                            for _, call_id, tool_name in missing
                        ],
                    },
                )

        request_options = kwargs.pop("request_options", None)
        if request_options is not None:
            from collections.abc import Mapping

            if not isinstance(request_options, Mapping):
                raise ValueError("request_options must be a mapping or None")
            kwargs = {**request_options, **kwargs}
        model = request.model or kwargs.get("model", self.default_model)
        timeout = kwargs.get("timeout", self._timeout)

        # Build litellm params
        messages: list[dict[str, Any]] = []
        tools = _to_litellm_tools(request) if request.tools else None

        litellm_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "timeout": (
                timeout
                if timeout is not None
                else httpx.Timeout(None, connect=5.0, pool=5.0)
            ),
            "drop_params": self._drop_params,
        }

        if self._api_base:
            litellm_kwargs["api_base"] = self._api_base
        if self._api_key:
            litellm_kwargs["api_key"] = self._api_key

        if tools:
            litellm_kwargs["tools"] = tools

        if request.max_output_tokens:
            litellm_kwargs["max_tokens"] = request.max_output_tokens

        if request.temperature is not None:
            litellm_kwargs["temperature"] = request.temperature

        # Pass through reasoning_effort for thinking/reasoning models
        reasoning_effort = getattr(request, "reasoning_effort", None)
        if reasoning_effort:
            litellm_kwargs["reasoning_effort"] = reasoning_effort

        # Pass through response_format for structured output (e.g. JSON mode)
        if hasattr(request, "response_format") and request.response_format:
            litellm_kwargs["response_format"] = request.response_format

        # Arbitrary litellm-native kwargs merged in LAST, right before the
        # streaming-vs-non-streaming split -- an escape hatch for any
        # litellm.acompletion() kwarg this provider doesn't expose a
        # dedicated field for (e.g. top_p, seed, frequency_penalty). Can
        # override any computed default above it.
        if self.extra_request_params:
            litellm_kwargs.update(self.extra_request_params)

        # Escape-hatch routing overrides must participate in image admission.
        # Do not translate for one backend and then send to another.
        if "messages" not in self.extra_request_params:
            messages = _to_litellm_messages(
                request,
                model=litellm_kwargs["model"],
                custom_llm_provider=litellm_kwargs.get("custom_llm_provider"),
            )
            litellm_kwargs["messages"] = messages
        image_request = contains_image(request.messages) or contains_image(
            litellm_kwargs.get("messages", [])
        )

        def error_message(exc: Exception) -> str:
            # SDK/server errors can echo the whole submitted request, including
            # bare base64. Do not put that body into exceptions, logs or events.
            if image_request:
                return f"{type(exc).__name__}: image request failed (payload omitted)"
            body = getattr(exc, "body", None)
            return (
                json.dumps(body, default=str)
                if body is not None
                else (str(exc) or f"{type(exc).__name__}: (no message)")
            )

        # Per-request streaming override (identity check, not truthiness)
        _meta = getattr(request, "metadata", None)
        _use_streaming = self.use_streaming
        if isinstance(_meta, dict) and _meta.get("stream") is False:
            _use_streaming = False

        # Emit llm:request event
        if self.coordinator and hasattr(self.coordinator, "hooks"):
            request_event: dict[str, Any] = {
                "provider": "litellm",
                "model": model,
                "message_count": len(messages),
                "tool_count": len(tools or []),
            }
            if self._raw_debug:
                try:
                    # Include litellm kwargs (redacted) for debugging
                    debug_kwargs = {
                        k: v for k, v in litellm_kwargs.items() if k not in ("api_key",)
                    }
                    request_event["raw"] = redact_secrets(diagnostic_copy(debug_kwargs))
                    raw_str = json.dumps(request_event["raw"], default=str)
                    if len(raw_str) > 16384:
                        raw_str = raw_str[:16384] + "...[truncated]"
                    request_event["raw_request"] = raw_str
                except Exception:
                    pass  # Don't let debug mode break the provider
            await self.coordinator.hooks.emit("llm:request", request_event)

        logger.info(
            "litellm complete: model=%s, messages=%d, tools=%d",
            model,
            len(messages),
            len(tools or []),
        )

        start_time = time.time()

        async def _do_complete():
            """Single attempt with error translation."""
            try:
                return await litellm.acompletion(**litellm_kwargs)
            except litellm.AuthenticationError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelAuthenticationError(
                    msg,
                    provider="litellm",
                    status_code=401,
                ) from e
            except getattr(litellm, "PermissionDeniedError", ()) as e:
                body = getattr(e, "body", None)
                status = getattr(e, "status_code", 403) or 403
                msg = error_message(e)
                # CDN/proxy 403: body is None (no JSON parsed from HTML challenge)
                if status == 403 and body is None:
                    logger.warning(
                        "[PROVIDER] Cloudflare challenge detected (HTTP 403 "
                        "with no body). Treating as transient — will retry."
                    )
                    raise KernelProviderUnavailableError(
                        msg,
                        provider="litellm",
                        status_code=status,
                        retryable=True,
                    ) from e
                raise KernelAccessDeniedError(
                    msg,
                    provider="litellm",
                    status_code=status,
                ) from e
            except litellm.RateLimitError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelRateLimitError(
                    msg,
                    provider="litellm",
                    status_code=429,
                    retryable=True,
                    retry_after=_extract_retry_after(e),
                ) from e
            except litellm.ContextWindowExceededError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelContextLengthError(
                    msg,
                    provider="litellm",
                    status_code=400,
                ) from e
            except litellm.ContentPolicyViolationError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelContentFilterError(
                    msg,
                    provider="litellm",
                    status_code=400,
                ) from e
            except litellm.BadRequestError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelInvalidRequestError(
                    msg,
                    provider="litellm",
                    status_code=400,
                ) from e
            except litellm.ServiceUnavailableError as e:
                # Anthropic 529 "Overloaded" routes through litellm as
                # ServiceUnavailableError. Detect overloaded condition to
                # apply a longer backoff via delay_multiplier.
                body = getattr(e, "body", None)
                msg = error_message(e)
                status = getattr(e, "status_code", 503) or 503
                is_overloaded = status == 529 or "overloaded" in str(e).lower()
                multiplier = self._overloaded_delay_multiplier if is_overloaded else 1.0
                raise KernelProviderUnavailableError(
                    msg,
                    provider="litellm",
                    status_code=status,
                    retryable=True,
                    retry_after=_extract_retry_after(e),
                    delay_multiplier=multiplier,
                ) from e
            except litellm.NotFoundError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelNotFoundError(
                    msg,
                    provider="litellm",
                    status_code=404,
                ) from e
            except litellm.APIConnectionError as e:
                body = getattr(e, "body", None)
                msg = error_message(e)
                raise KernelNetworkError(
                    msg,
                    provider="litellm",
                    retryable=True,
                ) from e
            except litellm.Timeout as e:
                raise KernelLLMTimeoutError(
                    f"Request timed out after {timeout}s",
                    provider="litellm",
                    retryable=True,
                ) from e
            except KernelLLMError:
                raise  # Already translated
            except Exception as e:
                error_msg = error_message(e)
                raise KernelLLMError(
                    error_msg,
                    provider="litellm",
                    retryable=True,
                ) from e

        async def _on_retry(attempt: int, delay: float, error: KernelLLMError):
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "provider:retry",
                    {
                        "provider": "litellm",
                        "model": model,
                        "attempt": attempt,
                        "delay": delay,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    },
                )

        # ----------------------------------------------------------------
        # STREAMING PATH
        # ----------------------------------------------------------------
        if _use_streaming:
            streaming_kwargs = {
                **litellm_kwargs,
                "stream": True,
                "stream_options": {"include_usage": True},
            }

            try:
                # Step 1: Open the stream with error translation.
                # The retry_with_backoff wrapper is BYPASSED for streaming because
                # mid-stream retries are incompatible with chunk-based iteration.
                # Connection-time errors are translated here; mid-stream errors
                # are handled by the inner try/except below.
                try:
                    stream = await litellm.acompletion(**streaming_kwargs)
                except litellm.AuthenticationError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelAuthenticationError(
                        msg, provider="litellm", status_code=401
                    ) from e
                except getattr(litellm, "PermissionDeniedError", ()) as e:
                    body = getattr(e, "body", None)
                    status = getattr(e, "status_code", 403) or 403
                    msg = error_message(e)
                    if status == 403 and body is None:
                        logger.warning(
                            "[PROVIDER] Cloudflare challenge detected (HTTP 403 "
                            "with no body). Treating as transient — will retry."
                        )
                        raise KernelProviderUnavailableError(
                            msg, provider="litellm", status_code=status, retryable=True
                        ) from e
                    raise KernelAccessDeniedError(
                        msg, provider="litellm", status_code=status
                    ) from e
                except litellm.RateLimitError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelRateLimitError(
                        msg,
                        provider="litellm",
                        status_code=429,
                        retryable=True,
                        retry_after=_extract_retry_after(e),
                    ) from e
                except litellm.ContextWindowExceededError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelContextLengthError(
                        msg, provider="litellm", status_code=400
                    ) from e
                except litellm.ContentPolicyViolationError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelContentFilterError(
                        msg, provider="litellm", status_code=400
                    ) from e
                except litellm.BadRequestError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelInvalidRequestError(
                        msg, provider="litellm", status_code=400
                    ) from e
                except litellm.ServiceUnavailableError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    status = getattr(e, "status_code", 503) or 503
                    is_overloaded = status == 529 or "overloaded" in str(e).lower()
                    multiplier = self._overloaded_delay_multiplier if is_overloaded else 1.0
                    raise KernelProviderUnavailableError(
                        msg,
                        provider="litellm",
                        status_code=status,
                        retryable=True,
                        retry_after=_extract_retry_after(e),
                        delay_multiplier=multiplier,
                    ) from e
                except litellm.NotFoundError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelNotFoundError(
                        msg, provider="litellm", status_code=404
                    ) from e
                except litellm.APIConnectionError as e:
                    body = getattr(e, "body", None)
                    msg = error_message(e)
                    raise KernelNetworkError(
                        msg, provider="litellm", retryable=True
                    ) from e
                except litellm.Timeout as e:
                    raise KernelLLMTimeoutError(
                        f"Request timed out after {timeout}s",
                        provider="litellm",
                        retryable=True,
                    ) from e
                except KernelLLMError:
                    raise  # Already translated
                except Exception as e:
                    error_msg = error_message(e)
                    raise KernelLLMError(
                        error_msg, provider="litellm", retryable=True
                    ) from e

                # Step 2: Iterate the stream, synthesising block boundaries and emitting events.
                request_id = str(uuid.uuid4())
                seq: dict[int, int] = {}           # block_index -> next sequence number
                block_types: dict[int, str] = {}   # block_index -> type (for block_end)
                block_index = 0
                partial_emitted = False

                # Currently-open block indices (None = no open block of that type)
                current_thinking_bidx: int | None = None
                current_text_bidx: int | None = None

                # Tool call accumulation
                tool_call_state: dict[int, dict[str, Any]] = {}

                # Accumulated final-response data
                full_text = ""
                full_thinking = ""
                assembled_tool_calls: list[ToolCall] = []
                final_usage = None
                finish_reason: str | None = None

                hooks_available = bool(
                    self.coordinator and hasattr(self.coordinator, "hooks")
                )

                try:
                    async for chunk in stream:
                        # Usage-only chunks have empty choices
                        if not chunk.choices:
                            if hasattr(chunk, "usage") and chunk.usage:
                                final_usage = chunk.usage
                            continue

                        choice = chunk.choices[0]
                        delta = choice.delta
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                        if hasattr(chunk, "usage") and chunk.usage:
                            final_usage = chunk.usage

                        # ---- thinking / reasoning content ----
                        thinking_text = getattr(delta, "reasoning_content", None)
                        if thinking_text:
                            if current_thinking_bidx is None:
                                current_thinking_bidx = block_index
                                seq[block_index] = 0
                                block_types[block_index] = "thinking"
                                block_index += 1
                                if hooks_available:
                                    await self.coordinator.hooks.emit(
                                        "llm:stream_block_start",
                                        {
                                            "request_id": request_id,
                                            "block_index": current_thinking_bidx,
                                            "block_type": "thinking",
                                        },
                                    )
                            if hooks_available:
                                await self.coordinator.hooks.emit(
                                    "llm:stream_block_delta",
                                    {
                                        "request_id": request_id,
                                        "block_index": current_thinking_bidx,
                                        "block_type": "thinking",
                                        "sequence": seq[current_thinking_bidx],
                                        "text": thinking_text,
                                    },
                                )
                                seq[current_thinking_bidx] += 1
                            partial_emitted = True
                            full_thinking += thinking_text

                        # ---- text content ----
                        text_content = delta.content
                        if text_content:
                            # Synthesise thinking block_end on transition to text
                            if current_thinking_bidx is not None:
                                if hooks_available:
                                    await self.coordinator.hooks.emit(
                                        "llm:stream_block_end",
                                        {
                                            "request_id": request_id,
                                            "block_index": current_thinking_bidx,
                                            "block_type": "thinking",
                                        },
                                    )
                                current_thinking_bidx = None

                            if current_text_bidx is None:
                                current_text_bidx = block_index
                                seq[block_index] = 0
                                block_types[block_index] = "text"
                                block_index += 1
                                if hooks_available:
                                    await self.coordinator.hooks.emit(
                                        "llm:stream_block_start",
                                        {
                                            "request_id": request_id,
                                            "block_index": current_text_bidx,
                                            "block_type": "text",
                                        },
                                    )
                            if hooks_available:
                                await self.coordinator.hooks.emit(
                                    "llm:stream_block_delta",
                                    {
                                        "request_id": request_id,
                                        "block_index": current_text_bidx,
                                        "block_type": "text",
                                        "sequence": seq[current_text_bidx],
                                        "text": text_content,
                                    },
                                )
                                seq[current_text_bidx] += 1
                            partial_emitted = True
                            full_text += text_content

                        # ---- tool calls ----
                        if delta.tool_calls:
                            for tc in delta.tool_calls:
                                tc_idx = tc.index
                                if tc_idx not in tool_call_state:
                                    tc_name = (
                                        (tc.function.name or "")
                                        if tc.function
                                        else ""
                                    )
                                    tc_id = tc.id or ""
                                    tc_bidx = block_index
                                    tool_call_state[tc_idx] = {
                                        "name": tc_name,
                                        "id": tc_id,
                                        "args_parts": [],
                                        "block_index": tc_bidx,
                                    }
                                    block_types[tc_bidx] = "tool_use"
                                    seq[tc_bidx] = 0
                                    block_index += 1
                                    if hooks_available:
                                        tc_payload: dict[str, Any] = {
                                            "request_id": request_id,
                                            "block_index": tc_bidx,
                                            "block_type": "tool_use",
                                        }
                                        if tc_name:
                                            tc_payload["name"] = tc_name
                                        await self.coordinator.hooks.emit(
                                            "llm:stream_block_start", tc_payload
                                        )
                                if tc.function and tc.function.arguments:
                                    tool_call_state[tc_idx]["args_parts"].append(
                                        tc.function.arguments
                                    )

                    # ---- stream ended normally: close open blocks ----
                    if current_thinking_bidx is not None and hooks_available:
                        await self.coordinator.hooks.emit(
                            "llm:stream_block_end",
                            {
                                "request_id": request_id,
                                "block_index": current_thinking_bidx,
                                "block_type": "thinking",
                            },
                        )
                        current_thinking_bidx = None

                    if current_text_bidx is not None and hooks_available:
                        await self.coordinator.hooks.emit(
                            "llm:stream_block_end",
                            {
                                "request_id": request_id,
                                "block_index": current_text_bidx,
                                "block_type": "text",
                            },
                        )
                        current_text_bidx = None

                    # Close tool_use blocks and assemble final tool calls
                    for tc_idx in sorted(tool_call_state.keys()):
                        tc_state = tool_call_state[tc_idx]
                        if hooks_available:
                            await self.coordinator.hooks.emit(
                                "llm:stream_block_end",
                                {
                                    "request_id": request_id,
                                    "block_index": tc_state["block_index"],
                                    "block_type": "tool_use",
                                },
                            )
                        args_str = "".join(tc_state["args_parts"])
                        try:
                            args = json.loads(args_str) if args_str else {}
                        except (json.JSONDecodeError, TypeError):
                            args = {"raw": args_str}
                        assembled_tool_calls.append(
                            ToolCall(
                                id=tc_state["id"],
                                name=tc_state["name"],
                                arguments=args,
                            )
                        )

                except Exception as e:
                    # Mid-stream abort: emit stream_aborted only after partial emit
                    if partial_emitted and hooks_available:
                        await self.coordinator.hooks.emit(
                            "llm:stream_aborted",
                            {
                                "request_id": request_id,
                                "error": {
                                    "type": type(e).__name__,
                                    "msg": error_message(e),
                                },
                            },
                        )
                    if image_request:
                        raise KernelLLMError(
                            error_message(e), provider="litellm", retryable=False
                        ) from None
                    raise

                # ---- Build final ChatResponse ----
                elapsed_ms = int((time.time() - start_time) * 1000)

                stream_content: list[TextBlock | ThinkingBlock] = []
                # Apply the same whitespace guard as _from_litellm_response (~line 888)
                if full_thinking and isinstance(full_thinking, str) and full_thinking.strip():
                    stream_content.append(
                        ThinkingBlock(thinking=full_thinking, visibility="internal")
                    )
                if full_text:
                    stream_content.append(TextBlock(text=full_text))

                stream_usage: Usage | None = None
                if final_usage:
                    in_toks = getattr(final_usage, "prompt_tokens", 0) or 0
                    out_toks = getattr(final_usage, "completion_tokens", 0) or 0
                    su_kwargs: dict[str, Any] = {
                        "input_tokens": in_toks,
                        "output_tokens": out_toks,
                        "total_tokens": in_toks + out_toks,
                    }
                    if (
                        hasattr(final_usage, "prompt_tokens_details")
                        and final_usage.prompt_tokens_details
                    ):
                        ptd = final_usage.prompt_tokens_details
                        if hasattr(ptd, "cached_tokens") and ptd.cached_tokens:
                            su_kwargs["cache_read_tokens"] = ptd.cached_tokens
                    if (
                        hasattr(final_usage, "cache_creation_input_tokens")
                        and final_usage.cache_creation_input_tokens
                    ):
                        su_kwargs["cache_write_tokens"] = (
                            final_usage.cache_creation_input_tokens
                        )
                    cds = getattr(final_usage, "completion_tokens_details", None)
                    if cds and getattr(cds, "reasoning_tokens", None):
                        su_kwargs["reasoning_tokens"] = cds.reasoning_tokens
                    stream_usage = Usage(**su_kwargs)

                # Emit llm:response
                if self.coordinator and hasattr(self.coordinator, "hooks"):
                    resp_event: dict[str, Any] = {
                        "provider": "litellm",
                        "model": model,
                        "status": "ok",
                        "duration_ms": elapsed_ms,
                    }
                    if stream_usage:
                        su_ev: dict[str, Any] = {
                            "input": stream_usage.input_tokens,
                            "output": stream_usage.output_tokens,
                        }
                        if (
                            hasattr(stream_usage, "cache_read_tokens")
                            and stream_usage.cache_read_tokens
                        ):
                            su_ev["cache_read"] = stream_usage.cache_read_tokens
                        if (
                            hasattr(stream_usage, "cache_write_tokens")
                            and stream_usage.cache_write_tokens
                        ):
                            su_ev["cache_write"] = stream_usage.cache_write_tokens
                        resp_event["usage"] = su_ev
                    await self.coordinator.hooks.emit("llm:response", resp_event)

                return ChatResponse(
                    content=stream_content,
                    tool_calls=assembled_tool_calls if assembled_tool_calls else None,
                    usage=stream_usage,
                    finish_reason=finish_reason,
                    metadata={"model": model} if model else None,
                )

            except KernelLLMError as e:
                # Connection-time errors land here; emit llm:response error
                if image_request:
                    e.__cause__ = e.__context__ = None
                    e.__suppress_context__ = True
                elapsed_ms = int((time.time() - start_time) * 1000)
                logger.error("[PROVIDER] litellm streaming error: %s", str(e))
                if self.coordinator and hasattr(self.coordinator, "hooks"):
                    await self.coordinator.hooks.emit(
                        "llm:response",
                        {
                            "provider": "litellm",
                            "model": model,
                            "status": "error",
                            "duration_ms": elapsed_ms,
                            "error": str(e),
                        },
                    )
                raise
            # Non-KernelLLMError mid-stream exceptions (already had stream_aborted
            # emitted above) propagate naturally without llm:response error.

        # ----------------------------------------------------------------
        # NON-STREAMING PATH (original blocking path, preserved unchanged)
        # ----------------------------------------------------------------
        try:
            response = await retry_with_backoff(
                _do_complete,
                self._retry_config,
                on_retry=_on_retry,
            )

            elapsed_ms = int((time.time() - start_time) * 1000)

            # Emit llm:response event
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                response_event: dict[str, Any] = {
                    "provider": "litellm",
                    "model": model,
                    "status": "ok",
                    "duration_ms": elapsed_ms,
                }
                if response.usage:
                    usage_event: dict[str, Any] = {
                        "input": response.usage.prompt_tokens or 0,
                        "output": response.usage.completion_tokens or 0,
                    }
                    # Include cache metrics when available
                    if (
                        hasattr(response.usage, "prompt_tokens_details")
                        and response.usage.prompt_tokens_details
                    ):
                        details = response.usage.prompt_tokens_details
                        if hasattr(details, "cached_tokens") and details.cached_tokens:
                            usage_event["cache_read"] = details.cached_tokens
                    if (
                        hasattr(response.usage, "cache_creation_input_tokens")
                        and response.usage.cache_creation_input_tokens
                    ):
                        usage_event["cache_write"] = (
                            response.usage.cache_creation_input_tokens
                        )
                    response_event["usage"] = usage_event
                if self._raw_debug:
                    try:
                        raw = (
                            response.model_dump()
                            if hasattr(response, "model_dump")
                            else str(response)
                        )
                        raw_str = (
                            "[image request response omitted]"
                            if image_request
                            else json.dumps(diagnostic_copy(raw), default=str)
                        )
                        # Truncate to prevent event bloat (16KB max)
                        if len(raw_str) > 16384:
                            raw_str = raw_str[:16384] + "...[truncated]"
                        response_event["raw_response"] = raw_str
                    except Exception:
                        pass  # Don't let debug mode break the provider
                await self.coordinator.hooks.emit("llm:response", response_event)

            return _from_litellm_response(response)

        except KernelLLMError as e:
            if image_request:
                e.__cause__ = e.__context__ = None
                e.__suppress_context__ = True
            elapsed_ms = int((time.time() - start_time) * 1000)
            logger.error("[PROVIDER] litellm error: %s", str(e))
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "llm:response",
                    {
                        "provider": "litellm",
                        "model": model,
                        "status": "error",
                        "duration_ms": elapsed_ms,
                        "error": str(e),
                    },
                )
            raise

    def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]:
        """Extract tool calls from a ChatResponse."""
        if not response.tool_calls:
            return []

        valid = []
        for tc in response.tool_calls:
            if tc.arguments is None:
                logger.debug("Filtering tool call '%s' with None arguments", tc.name)
                continue
            valid.append(tc)
        return valid


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _image_support(
    model: str | None, custom_llm_provider: str | None
) -> tuple[bool, bool]:
    """Vision metadata is not a guarantee of tool-position image support.

    Only the Anthropic adapter's qualified tool-result translation is enabled.
    OpenAI chat tool messages are text-only even on vision models. Unknown
    backends/SDKs fail truthfully in the original slot, never as a new user turn.
    """
    if not isinstance(model, str):
        return False, False
    try:
        _, backend, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=custom_llm_provider
        )
        vision = litellm.supports_vision(model=model, custom_llm_provider=backend) is True
        sdk_version = tuple(int(v) for v in version("litellm").split(".")[:3])
        return vision, vision and backend == "anthropic" and sdk_version >= (1, 53, 2)
    except Exception:
        # Metadata lookup is local and cannot establish support for aliases.
        return False, False


def _to_litellm_messages(
    request: ChatRequest,
    *,
    model: str | None = None,
    custom_llm_provider: str | None = None,
) -> list[dict[str, Any]]:
    """Convert ChatRequest messages to litellm format (OpenAI-compatible)."""
    vision, tool_images = _image_support(model or request.model, custom_llm_provider)
    messages = []
    for msg in request.messages:
        role = msg.role
        content = msg.content

        # Some Core histories wrap a result block inside a tool message, with
        # adjacent text. Keep that one tool slot intact and take its nested ID
        # when the outer message has none.
        if role == "tool" and isinstance(content, list):
            results = [
                block_dict(b) for b in content
                if isinstance(block_dict(b), dict)
                and block_dict(b).get("type") == "tool_result"
            ]
            if len(results) == 1:
                messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or results[0].get("tool_call_id", ""),
                    "content": tool_content(content, images=tool_images),
                })
                continue

        if isinstance(content, list) and any(
            isinstance(block_dict(b), dict)
            and block_dict(b).get("type") == "tool_result"
            for b in content
        ):
            # Unwrap only the Core result schema. Preserve IDs and sequence,
            # without copying pixels into an invented user message.
            for block in content:
                data = block_dict(block)
                if isinstance(data, dict) and data.get("type") == "tool_result":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": data.get("tool_call_id", ""),
                        "content": tool_content(data.get("output", data.get("content", "")), images=tool_images),
                    })
                else:
                    messages.append({
                        "role": role,
                        "content": content_parts(data, images=vision and role == "user"),
                    })
            continue

        if role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(msg, "tool_call_id", "") or "",
                    "content": tool_content(content, images=tool_images),
                }
            )
            continue

        # Developer/system context messages -> user messages with XML wrapping
        # (same pattern as anthropic and vllm providers)
        if role == "developer":
            content_str = tool_content(content, images=False)
            messages.append(
                {
                    "role": "user",
                    "content": f"<context_file>\n{content_str}\n</context_file>",
                }
            )
            continue

        entry: dict[str, Any] = {"role": role}

        if isinstance(content, str):
            entry["content"] = content
        elif isinstance(content, list):
            # Multi-part content (text + images)
            # Serialize Pydantic models to dicts — the loop module may store
            # content blocks as TextBlock/ToolCallBlock objects, but litellm
            # expects plain dicts or strings.
            serialized = []
            for block in content:
                data = block_dict(block)
                if isinstance(data, dict) and data.get("type") in {"image", "image_url", "input_image"}:
                    serialized.extend(content_parts(data, images=vision and role == "user"))
                elif isinstance(data, dict) and data.get("type") == "tool_call" and role == "assistant":
                    entry.setdefault("tool_calls", []).append({
                        "id": data.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": data.get("name", ""),
                            "arguments": json.dumps(data.get("input", {})),
                        },
                    })
                elif contains_image(data):
                    serialized.extend(content_parts(data, images=False))
                elif hasattr(block, "model_dump"):
                    serialized.append(block.model_dump())
                elif isinstance(block, dict):
                    serialized.append(dict(block))
                else:
                    serialized.append(str(block))
            entry["content"] = serialized
        else:
            entry["content"] = str(content) if content else ""

        # Preserve tool_calls on assistant messages
        # Tool calls may be ToolCall objects OR plain dicts (from context storage)
        # Use getattr because Message objects from context replay may lack
        # the tool_calls attribute entirely (not just None).
        if role == "assistant" and getattr(msg, "tool_calls", None):
            normalized_tcs = []
            for tc in msg.tool_calls:
                if isinstance(tc, dict):
                    tc_id = tc.get("id", "")
                    tc_name = tc.get("name") or tc.get("tool", "")
                    tc_args = tc.get("arguments") or {}
                else:
                    tc_id = tc.id or ""
                    tc_name = getattr(tc, "name", None) or getattr(tc, "tool", "") or ""
                    tc_args = tc.arguments if tc.arguments is not None else {}
                normalized_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": tc_name,
                            "arguments": json.dumps(tc_args)
                            if isinstance(tc_args, dict)
                            else str(tc_args or "{}"),
                        },
                    }
                )
            entry["tool_calls"] = normalized_tcs

        messages.append(entry)

    return messages


def _to_litellm_tools(request: ChatRequest) -> list[dict[str, Any]] | None:
    """Convert ChatRequest tools to litellm (OpenAI) format."""
    if not request.tools:
        return None

    tools = []
    for t in request.tools:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": t.name or "",
                    "description": t.description or "",
                    "parameters": t.parameters or t.input_schema or {"type": "object"},
                },
            }
        )
    return tools


def _from_litellm_response(response: Any) -> ChatResponse:
    """Convert litellm response to Amplifier ChatResponse."""
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice else None

    text = message.content or "" if message else ""
    tool_calls = []

    if message and message.tool_calls:
        for tc in message.tool_calls:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {"raw": args}

            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                )
            )

    # Build Usage object
    usage = None
    if response.usage:
        input_tokens = response.usage.prompt_tokens or 0
        output_tokens = response.usage.completion_tokens or 0

        usage_kwargs: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

        # Extract cache info when available
        if (
            hasattr(response.usage, "prompt_tokens_details")
            and response.usage.prompt_tokens_details
        ):
            details = response.usage.prompt_tokens_details
            if hasattr(details, "cached_tokens") and details.cached_tokens:
                usage_kwargs["cache_read_tokens"] = details.cached_tokens

        # Extract cache write (creation) tokens when available (e.g. Anthropic)
        if (
            hasattr(response.usage, "cache_creation_input_tokens")
            and response.usage.cache_creation_input_tokens
        ):
            usage_kwargs["cache_write_tokens"] = (
                response.usage.cache_creation_input_tokens
            )

        # Extract reasoning/thinking tokens when available (e.g. OpenAI o-series)
        completion_details = getattr(response.usage, "completion_tokens_details", None)
        if completion_details and getattr(completion_details, "reasoning_tokens", None):
            usage_kwargs["reasoning_tokens"] = completion_details.reasoning_tokens

        usage = Usage(**usage_kwargs)

    # Build content blocks
    content: list[TextBlock | ThinkingBlock] = []
    if text:
        content = [TextBlock(text=text)]

    # Extract thinking/reasoning content when available.
    # litellm normalizes this across providers (Anthropic thinking,
    # OpenAI reasoning, Gemini thinking) into `reasoning_content`.
    # Phase 1: output-only -- we extract but do NOT round-trip thinking
    # blocks back as input (the OpenAI-compatible API doesn't accept them).
    reasoning_text = getattr(message, "reasoning_content", None)
    if reasoning_text and isinstance(reasoning_text, str) and reasoning_text.strip():
        content.insert(0, ThinkingBlock(thinking=reasoning_text, visibility="internal"))

    return ChatResponse(
        content=content,
        tool_calls=tool_calls if tool_calls else None,
        usage=usage,
        finish_reason=choice.finish_reason if choice else None,
        metadata={"model": response.model or ""} if response.model else None,
    )
