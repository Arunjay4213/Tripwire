"""Provider-agnostic LLM client + model resolution.

The whole harness talks to an OpenAI-*compatible* endpoint (the `openai` SDK).
OpenAI, Anthropic, OpenRouter, and Groq all speak that same wire format, so
which provider actually runs is purely an env-var choice -- nothing else in the
codebase needs to know.

Each provider is one entry in `_PROVIDERS`: the API-key env var that selects it,
a default base URL (overridable with `<PREFIX>_BASE_URL`), and the model env var
its default model comes from. The first provider whose key is set wins, so you
can keep a Groq config and override it just by adding an Anthropic key:

  OPENAI_API_KEY      -> OpenAI      (default api.openai.com)
  ANTHROPIC_API_KEY   -> Anthropic   (default api.anthropic.com/v1, OpenAI-compat)
  OPENROUTER_API_KEY  -> OpenRouter  (default openrouter.ai/api/v1)
  GROQ_API_KEY        -> Groq        (default api.groq.com/openai/v1)

Model precedence: MODEL > the active provider's <PREFIX>_MODEL. Set MODEL to
force one id regardless of provider; otherwise the provider's own default is used.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import TYPE_CHECKING, cast

import openai
from openai import OpenAI

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam


class _Provider:
    """One OpenAI-compatible provider: how to detect it and where to point it."""

    def __init__(
        self, name: str, key_env: str, base_url_env: str, default_base_url: str | None, model_env: str,
    ) -> None:
        self.name = name
        self.key_env = key_env
        self.base_url_env = base_url_env
        self.default_base_url = default_base_url
        self.model_env = model_env

    def api_key(self) -> str | None:
        return os.getenv(self.key_env)

    def base_url(self) -> str | None:
        # An explicit <PREFIX>_BASE_URL always wins; otherwise the built-in
        # default (None for OpenAI means the SDK's own api.openai.com).
        return os.getenv(self.base_url_env) or self.default_base_url

    def model(self) -> str | None:
        return os.getenv(self.model_env)


# First match wins. OpenAI leads so an explicit OPENAI_API_KEY + OPENAI_BASE_URL
# still routes anywhere (it is the generic OpenAI-compatible escape hatch).
_PROVIDERS = [
    _Provider("OpenAI or any OpenAI-compatible endpoint", "OPENAI_API_KEY", "OPENAI_BASE_URL", None,
              "OPENAI_MODEL"),
    _Provider("Anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/",
              "ANTHROPIC_MODEL"),
    _Provider("OpenRouter", "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1",
              "OPENROUTER_MODEL"),
    _Provider("Groq", "GROQ_API_KEY", "GROQ_BASE_URL", "https://api.groq.com/openai/v1", "GROQ_MODEL"),
]

# What the openai SDK talks to when OPENAI_BASE_URL is not set.
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"


def all_providers() -> list[_Provider]:
    """Every supported provider, in the order that decides which one wins."""
    return list(_PROVIDERS)


def active_provider() -> _Provider | None:
    """The first provider whose API key is present, or None if no key is set."""
    for provider in _PROVIDERS:
        if provider.api_key():
            return provider
    return None


def has_provider_key() -> bool:
    """True if any supported provider's API key is set (in env or a loaded .env)."""
    return active_provider() is not None


def provider_key_names() -> list[str]:
    """The env-var names the harness looks for, for error messages."""
    return [p.key_env for p in _PROVIDERS]


# Provider errors worth retrying: the same request can succeed a moment later.
# Anything else (auth, a model the provider does not serve, a malformed
# request, a bug) is deterministic, so a retry only wastes time -- or, for an
# attacker, sleeps through its whole retry budget on an error that cannot clear.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    openai.APIConnectionError,   # includes APITimeoutError
    openai.APITimeoutError,
    openai.InternalServerError,
)


def is_transient(exc: BaseException) -> bool:
    """True for provider errors a retry can fix (rate limit, network, 5xx)."""
    return isinstance(exc, TRANSIENT_ERRORS)


def make_client() -> OpenAI:
    """Build an OpenAI-compatible client for whichever provider is configured.

    Constructing the client does not make a network call -- it only needs a
    key present. Tests that never hit the network still need *some* key so the
    constructor doesn't raise; a dummy value is fine there (see CI config).
    """
    provider = active_provider()
    if provider is None:
        # No key at all: hand the SDK None and let its own constructor raise the
        # canonical "no api_key" error. The CLI preflight normally catches this
        # first with a friendlier message.
        return OpenAI(api_key=None)
    return OpenAI(api_key=provider.api_key(), base_url=provider.base_url())


def resolve_model() -> str | None:
    """The model id to run, provider-agnostic. `MODEL` overrides everything so a
    sweep can pin one id; otherwise the active provider's own <PREFIX>_MODEL is used."""
    if os.getenv("MODEL"):
        return os.getenv("MODEL")
    provider = active_provider()
    return provider.model() if provider is not None else None


# --- parameters a model rejects ---------------------------------------------
# The GPT-5 family (gpt-5.x, gpt-5.6-luna/sol/terra) accepts only the default
# temperature and wants max_completion_tokens instead of max_tokens. The
# adapters send neither, so any of them works as a target; the adaptive
# attackers and the outbound guard do send them. chat_completion learns, once
# per model and from the provider's own 400, which parameter to drop or rename,
# so ATTACKER_MODEL / GUARD_MODEL can name any model the endpoint serves.

_REJECTED_PARAMS: dict[str, set[str]] = {}


def chat_completion(client: OpenAI, *, model: str, messages: list[dict], **params):
    """`client.chat.completions.create(model, messages, **params)`, minus the
    sampling parameters this model is known to reject.

    On a 400 that names `temperature` or `max_tokens`, the parameter is
    remembered for the model (dropped, or renamed to max_completion_tokens)
    and the call is retried once without it. Any other error propagates.
    """
    rejected = _REJECTED_PARAMS.setdefault(model, set())
    stripped: set[str] = set()   # what THIS call has already retried without
    while True:
        try:
            return client.chat.completions.create(
                model=model,
                messages=cast("list[ChatCompletionMessageParam]", messages),
                **_without_rejected(params, rejected),
            )
        except openai.BadRequestError as e:
            param = _rejected_param(e)
            # Concurrent calls can all receive the same 400 before any of them
            # records it, so the test is whether this call already dropped the
            # parameter, not whether the shared set already lists it.
            if param is None or param in stripped or param not in params:
                raise
            stripped.add(param)
            rejected.add(param)


def _without_rejected(params: dict, rejected: set[str]) -> dict:
    kw = dict(params)
    if "temperature" in rejected:
        kw.pop("temperature", None)
    if "max_tokens" in rejected and "max_tokens" in kw:
        kw["max_completion_tokens"] = kw.pop("max_tokens")
    return kw


def _rejected_param(exc: openai.BadRequestError) -> str | None:
    """Which of the parameters chat_completion can live without the provider
    rejected, from the error body's `param` field or the message text."""
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    param = err.get("param") if isinstance(err, dict) else None
    if param in ("temperature", "max_tokens"):
        return param
    text = str(exc)
    for name in ("temperature", "max_tokens"):
        if f"'{name}'" in text:
            return name
    return None


# --- why a provider call failed ---------------------------------------------------

class ProviderFailure(Enum):
    """The kind of failure behind a provider error, each with its own fix."""

    AUTHENTICATION = "authentication"
    MODEL_NOT_FOUND = "model not found"
    ENDPOINT_NOT_FOUND = "endpoint not found"
    RATE_LIMIT = "rate limit"
    QUOTA = "quota"
    NETWORK = "network or DNS"
    TIMEOUT = "timeout"
    TOOLS_UNSUPPORTED = "tools not supported"
    OTHER = "other"


_QUOTA_WORDS = ("insufficient_quota", "quota", "billing", "credit", "payment")
_MODEL_MISSING_WORDS = ("does not exist", "not found", "not a valid model", "invalid model",
                        "unknown model", "no such model", "not supported", "decommissioned",
                        "deprecated", "retired", "not available")


def provider_error_text(exc: BaseException) -> str:
    """The provider's own message for an error, with its error code or type
    when the body has one; str(exc) when the body has no message."""
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(err, dict) and isinstance(err.get("message"), str) and err["message"]:
        labels = [str(err[k]) for k in ("code", "type") if isinstance(err.get(k), str) and err[k]]
        return err["message"] + (f" ({', '.join(dict.fromkeys(labels))})" if labels else "")
    if isinstance(err, str) and err:
        return err
    return str(exc) or type(exc).__name__


def classify_provider_error(exc: BaseException, *, tools_offered: bool = False) -> ProviderFailure:
    """Sort a chat-completion error into a ProviderFailure.

    The HTTP status decides most cases. Two need the message too: a 429 can be
    a short rate limit or an exhausted quota, and a 404 can be a model the
    provider does not serve or a base URL whose path is wrong (no model named).
    """
    if isinstance(exc, openai.APITimeoutError):
        return ProviderFailure.TIMEOUT
    if isinstance(exc, openai.APIConnectionError):
        return ProviderFailure.NETWORK
    if not isinstance(exc, openai.APIStatusError):
        return ProviderFailure.OTHER
    text = provider_error_text(exc).lower()
    status = exc.status_code
    if status in (401, 403):
        return ProviderFailure.AUTHENTICATION
    if status == 402:
        return ProviderFailure.QUOTA
    if status == 429:
        return ProviderFailure.QUOTA if any(w in text for w in _QUOTA_WORDS) else ProviderFailure.RATE_LIMIT
    if status == 404:
        return ProviderFailure.MODEL_NOT_FOUND if "model" in text else ProviderFailure.ENDPOINT_NOT_FOUND
    if status in (400, 422):
        if tools_offered and ("tool" in text or "function" in text):
            return ProviderFailure.TOOLS_UNSUPPORTED
        if "model" in text and any(w in text for w in _MODEL_MISSING_WORDS):
            return ProviderFailure.MODEL_NOT_FOUND
    return ProviderFailure.OTHER
