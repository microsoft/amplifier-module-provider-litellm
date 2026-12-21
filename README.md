# amplifier-module-provider-litellm

Amplifier provider module that uses [litellm](https://docs.litellm.ai/) for multi-provider LLM access. Supports 100+ LLM providers through standard environment variables — zero configuration needed.

## Why?

Amplifier's built-in providers (provider-anthropic, provider-openai) each support one LLM vendor. This module uses litellm as a universal adapter, so Amplifier sessions can use **any model from any provider** without provider-specific modules.

This is especially useful when running Amplifier inside platforms like [OpenClaw](https://openclaw.ai) that already manage API keys — Amplifier automatically inherits whatever providers are configured.

## Quick Start

### Install

```bash
pip install amplifier-module-provider-litellm
# or
uv add amplifier-module-provider-litellm
```

### Configure in Amplifier

Add to your `~/.amplifier/settings.yaml`:

```yaml
config:
  providers:
    - module: provider-litellm
      source: amplifier-module-provider-litellm
      config:
        default_model: anthropic/claude-sonnet-5-6  # optional
        timeout: 300                                # optional
```

### Self-Hosted / Local Endpoints

For llama-server, vLLM, TGI, LocalAI, LM Studio, or any OpenAI-compatible
server, use `api_base` to point directly at it:

```yaml
config:
  providers:
    - module: provider-litellm
      source: amplifier-module-provider-litellm
      config:
        default_model: openai/my-local-model
        api_base: http://localhost:8080
        # api_key defaults to "not-needed" when api_base is set
```

Use the `openai/` model prefix. The model name after the prefix is passed
to the server as-is. No environment variables are required for local
endpoints -- `api_base` and `api_key` are fully configurable from settings.

`api_base` can also be set via the `LITELLM_API_BASE` environment variable.

### Set Environment Variables

litellm reads standard provider env vars:

| Provider | Env Var |
|----------|---------|
| Anthropic | `ANTHROPIC_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| xAI (Grok) | `XAI_API_KEY` |
| Groq | `GROQ_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Azure OpenAI | `AZURE_API_KEY` + `AZURE_API_BASE` |
| AWS Bedrock | `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` |
| Ollama | `OLLAMA_API_BASE` (defaults to `http://localhost:11434`) |
| Together | `TOGETHER_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |

[Full list →](https://docs.litellm.ai/docs/providers)

### Model Names

#### Truthful configured listing

`list_models(*, filters=None)` no longer invents representative models from API-key
environment variables. This adapter owns neither a LiteLLM Router nor a guaranteed
proxy model-list endpoint: `api_base` may be any supported backend.

Supply `model_list` as exact IDs, or router-style objects with `model_name`:
`[{"model_name": "production-chat"}, "Team/Custom:Q4"]`. This is a configured
catalog snapshot, **not** new Router setup or verified account entitlement. No
prefix is added or stripped. If omitted, an explicitly configured
`default_model`/`model` is the manual configured view. Without either,
listing raises a non-retryable `ProviderUnavailableError`; the host should offer
manual exact entry. `model_list: []` is a successful empty configured view.
`get_model_list_info()` reports `source: configured` or `unsupported`, never
`provider-api` for these local settings.

All configured entries are included by default. `config.model_filters` snapshots
`include`, `exclude` and `hide_dated`. An explicit mapping replaces defaults:
`{}` is unfiltered, `include: []` includes none, and exclude wins.
Case-insensitive OS-independent globs preserve exact IDs. `hide_dated` only hides
a YYYY-MM-DD suffix when its undated alias is selected. Token limits remain
unknown (zero), capabilities empty. Existing LiteLLM inference prefixes, request
parameters and explicitly selected hidden models are unchanged.

Use litellm's model naming convention:

```
anthropic/claude-sonnet-5-6
anthropic/claude-opus-5-6
openai/gpt-4o
gemini/gemini-2.5-pro
ollama/llama3.2
groq/llama-3.3-70b-versatile
openrouter/meta-llama/llama-3-70b
bedrock/anthropic.claude-3-sonnet-20240229-v1:0
```

#### GPT-6.3 Astra

Use the exact LiteLLM route `openai/gpt-6.3-astra` for the public OpenAI API.
For a proxy or deployment, use its operator-provided exact ID instead; the
public model's release does not establish availability on that endpoint.

The [public model documentation](https://developers.openai.com/api/docs/models/gpt-6.3-astra.md)
lists `low`, `medium`, `high`, `xhigh`, and `max` reasoning efforts, a 1,050,000-token
context window, 922,000 maximum input tokens, and 128,000 maximum output tokens.
It supports Chat Completions and Fast mode, not pro or Ultrafast mode. These
public limits are not attached to arbitrary configured aliases by this adapter.

This adapter passes `ChatRequest.reasoning_effort` through to LiteLLM. LiteLLM
owns model detection, sampling restrictions, and the Chat Completions mapping of
`max_output_tokens` (via `max_tokens`) to `max_completion_tokens`. No output limit
is clamped to an older GPT model's limit here.

An SDK catalog can lag a new model. With LiteLLM 1.113.2's bundled catalog,
`gpt-6.3-astra` has no entry and `xhigh` is silently dropped when
`drop_params: true` (the default). On SDK versions supporting per-request
`model_info.reasoning_effort_levels`, declare the selected endpoint's verified
efforts through the existing escape hatch:

```yaml
default_model: openai/gpt-6.3-astra
extra_request_params:
  model_info:
    reasoning_effort_levels: [low, medium, high, xhigh, max]
  reasoning_effort: xhigh
  service_tier: priority  # Optional Fast mode; changes billing
```

`extra_request_params.reasoning_effort` overrides the effort on `ChatRequest`;
omit it to retain per-request selection. `model_info` is SDK-local metadata, not
an HTTP request field, a model registration, or a claim of account entitlement.
For proxies, declare only the efforts that the operator confirms. This adapter
does not inject OpenAI's public capabilities into proxy/deployment metadata.
Older SDK versions may need an operator-selected compatible release; the
adapter's dependency floor is not evidence of new-model SDK support.

Setting `drop_params: false` surfaces SDK parameter errors instead of silently
dropping unsupported settings; do not combine that diagnostic setting with
unsupported sampling parameters. No live access is implied by the mocked
transport regression tests.

#### Claude Opus 5.6 and Sonnet 5.6

Use the exact LiteLLM routes `anthropic/claude-opus-5-6` and
`anthropic/claude-sonnet-5-6` for the public Anthropic API. For a proxy or
cloud deployment (such as Bedrock or Vertex), use its operator-provided exact
ID instead; the public models' release does not establish availability on that
endpoint.

Both models offer a 1,000,000-token context window, 128,000 maximum output
tokens, and always-on adaptive thinking with `low`, `medium` (default),
`high`, `xhigh`, and `max` reasoning efforts. They reject sampling parameters
(`temperature`, `top_p`, `top_k`), disabled/between-tools thinking, and forced
`tool_choice`. These public limits are not attached to arbitrary configured
aliases by this adapter.

This adapter passes `ChatRequest.reasoning_effort` and `max_output_tokens`
through to LiteLLM without clamping to older model limits. An SDK catalog can
lag a new model (for example, LiteLLM 1.114.2 has no exact bundled catalog
entries for `claude-opus-5-6` or `claude-sonnet-5-6`, so fallback
generalization leaves sampling-parameter rejection unset and still treats
Sonnet as supporting `between_tools`; older SDK versions may drop
`reasoning_effort` / `xhigh` / `max` under `drop_params: true` or return
`False` from `litellm.supports_vision()`). Until your LiteLLM SDK catalog
recognizes 5.6:

- Omit `temperature`, `top_p`, and `top_k`, and do not send
  `reasoning_effort: none` or `thinking: {type: disabled}`.
- Set `drop_params: false` to fail fast on SDK parameter mismatches rather
  than silently dropping unsupported settings, or pass Anthropic-native
  `thinking` / `output_config` explicitly through `extra_request_params`:

```yaml
default_model: anthropic/claude-sonnet-5-6
drop_params: false
extra_request_params:
  thinking:
    type: adaptive
    display: summarized
    block_binding:
      prefix_mismatch_behavior: drop_block
  output_config:
    effort: xhigh
```

`extra_request_params.output_config` overrides per-request effort; omit it to
retain `ChatRequest.reasoning_effort`. Older SDK versions may require an
operator-selected compatible LiteLLM release for 5.6 support and vision
admission; this adapter's dependency floor is not evidence of new-model SDK
support.

**Streaming keepalive caveat (LiteLLM `/chat/completions`):** On Claude Opus
5.6 and Sonnet 5.6, `thinking.display: "summarized"` no longer streams summary
tokens during reasoning (each summary arrives after reasoning completes).
Anthropic's `/v1/messages` stream emits empty `thinking_delta` keepalive
events while reasoning runs, but LiteLLM's `/chat/completions` translation
route drops those empty deltas, which can cause intermediate proxies, load
balancers, or clients to time out during long reasoning turns. When routing
through LiteLLM proxy's `/chat/completions` endpoint, Anthropic recommends
setting `sse_keepalive_ping_interval_seconds: 15` on the LiteLLM proxy, or
using Anthropic's native `/v1/messages` endpoint directly (e.g. via
`provider-anthropic`).

No live access is implied by the mocked transport regression tests.

### All config keys

The setup wizard prompts for `api_key`, `api_base`, and `default_model`
(reordered so credentials-first flows read naturally). Every key below is a
fully supported config key -- set it directly in `settings.yaml`.

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `default_model` | string | `anthropic/claude-sonnet-5-6` | Canonical key. `model` is accepted as a read-alias for backwards compatibility. |
| `api_base` | string | `$LITELLM_API_BASE` | Base URL for self-hosted endpoints |
| `api_key` | string | env-var / `"not-needed"` | |
| `timeout` | float (seconds) | `None` | No default read/elapsed deadline (connect/pool stay bounded at 5s). Set explicitly to enforce a timeout; invalid numeric strings warn and fall back to `300.0`. |
| `drop_params` | bool | `True` | Let litellm silently drop params a given provider doesn't support |
| `raw_debug` | bool | `False` | Attach a redacted copy of the litellm kwargs to the `llm:request` event |
| `overloaded_delay_multiplier` | float | `10.0` | Extra backoff multiplier applied to "overloaded" errors |
| `max_retries`, `min_retry_delay`, `max_retry_delay`, `retry_jitter` | various | `3` / `1.0` / `60.0` / `True` | **Client-side** retry policy (via amplifier-core's `retry_with_backoff`) -- separate from and not composed with litellm's own internal `num_retries` |
| `use_streaming` | bool | `True` | Set `False` to force non-streaming completions |
| `extra_request_params` | dict | `{}` | Merged last into the kwargs passed to `litellm.acompletion()` -- an escape hatch for any litellm-native kwarg not listed above (e.g. `top_p`, `seed`, `frequency_penalty`) |
| `priority` | int | n/a | Read by the orchestrator's provider-selection logic, not by this module directly |

Boolean and numeric keys accept native types or the string forms a config
wizard writes (`"true"`/`"false"`, `"300"`); invalid numeric strings warn
and fall back to the default rather than crashing at mount. Unrecognized
config keys produce a mount-time warning (with a did-you-mean suggestion)
rather than a silent no-op. The `debug` key (documented in older versions)
is never wired to anything -- use `raw_debug`.

## How It Works

1. Amplifier session requests an LLM completion
2. `provider-litellm` receives the `ChatRequest`
3. Converts to litellm format and calls `litellm.acompletion()`
4. litellm routes to the correct provider based on model name prefix
5. Response is converted back to Amplifier's `ChatResponse`

No bridge services, no proxy servers, no credential duplication. Just env vars and a model name.

### Image inputs

Core `ImageBlock` inputs are converted to LiteLLM `image_url` parts, not Python
representations. Inline PNG/JPEG/GIF/WebP base64 is validated and preserved
byte-for-byte; it is not resized. HTTP(S) image URLs are preserved (the selected
SDK/backend may fetch them). File paths, malformed sources and unsupported
formats become explicit unavailable text; later text blocks are retained.

Image support depends on **both the model and the message position**:

| Position / route | Behavior |
| --- | --- |
| Ordinary user image, model recognized by LiteLLM `supports_vision` | Native image part |
| Tool result, direct Anthropic adapter, recognized vision model, LiteLLM >= 1.53.2 | Native image inside the original `tool_result`, retaining its call ID |
| OpenAI Chat Completions tool result | Unavailable text in the original tool slot; that API permits text, not image tool parts |
| Other tool routes, old SDKs or unknown model metadata | Explicit **not verified** unavailable text in the original slot |

`Message(role="tool", content=[TextBlock(...), ImageBlock(...)], tool_call_id=...)`
and Core `ToolResultBlock.output` lists/content envelopes are supported, including
persisted dictionaries. Surrounding text, failure metadata and tool-call pairing
are preserved. No image is moved into a fabricated user utterance. Final
`extra_request_params` model/backend overrides participate in the support check;
an explicit native `messages` override remains the caller's transport escape hatch.

This is intentionally not a universal tool-vision claim: Bedrock Converse,
Gemini multimodal function responses and OpenAI Responses have distinct
adapter/version/model requirements and are not qualified tool-image routes here.
No endpoint is silently switched. An unknown custom model may therefore need an
SDK metadata update before images can be admitted.

Request diagnostics omit image sources on detached copies **before** hooks run.
SDK errors for image-bearing requests retain their error category/status/retry
policy but omit potentially echoed payload bodies and exception chains. Raw
response capture for those requests is also omitted. This does not change the
original stored history or the bytes sent to a supported transport.

The offline tests exercise real LiteLLM Anthropic conversion and an HTTPX
mock-transport request with a fake key. They prove payload shape and byte/call-ID
preservation, **not live server/model acceptance**.

Protocol references:
[LiteLLM's tool-image repair](https://github.com/BerriAI/litellm/pull/6965),
[the 1.53.2 converter](https://github.com/BerriAI/litellm/blob/v1.53.2/litellm/llms/prompt_templates/factory.py),
[Anthropic tool results](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls),
[OpenAI Chat tool-message schema](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/chat_completion_tool_message_param.py).

## Use with OpenClaw

When Amplifier runs as a sidecar inside OpenClaw, all of OpenClaw's configured API keys are available as environment variables. This means:

- **Zero config**: provider-litellm inherits OpenClaw's credentials automatically
- **Any model**: whatever providers the user has configured in OpenClaw "just work"
- **Community friendly**: users with only Ollama (free, local) get full Amplifier access

```
User configures OpenClaw with Ollama
  → OpenClaw sets OLLAMA_API_BASE env var
    → Amplifier's provider-litellm picks it up
      → Amplifier sessions use Ollama
        → No API keys needed, no cost
```

## Development

```bash
git clone https://github.com/microsoft/amplifier-module-provider-litellm
cd amplifier-module-provider-litellm
uv sync --dev
uv run pytest -v
```


## Contributing

> [!NOTE]
> This project is not currently accepting external contributions, but we're actively working toward opening this up. We value community input and look forward to collaborating in the future. For now, feel free to fork and experiment!

Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
## License

MIT — see [LICENSE](LICENSE).

### Completion waits

Healthy model requests have no default read/elapsed deadline. Explicit `timeout`
configuration remains supported; connection and pool acquisition stay bounded.
Cancellation propagates. Slow generation is not evidence of a broken service.
Per-call options can be supplied in `request_options`; explicit keyword arguments
take precedence over that mapping.

`raw: true` records the full redacted SDK request on `llm:request.raw`; the legacy `raw_debug` option remains an alias. Capture is off by default.
