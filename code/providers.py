"""Bounded structured requests to caller-asserted free inference routes.

Quota is reserved in a shared QuotaLedger before every dispatch. Inputs, output
and response sizes and the overall request time are bounded. Credentials never
appear in results, attempt records or exception messages produced here.
"""

import argparse
import base64
import http.client
import json
import math
import os
import re
import socket
import ssl
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import HTTPHandler, HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from media import MEDIA_TYPES, MediaError, inspect as inspect_media
from quota import QuotaLedger, QuotaUnavailable, QuotaWindow, parse_duration

_MAX_ATTEMPTS = 3
_MAX_WAIT = 2.0
_TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
_MODEL_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*")
_MAX_MODEL_LENGTH = 128
_CREDENTIAL = re.compile(r"[\x21-\x7e]{8,512}")
_ACCOUNT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_LIMIT_HEADERS = {
    f"x-ratelimit-{part}-{unit}"
    for part in ("limit", "remaining", "reset") for unit in ("requests", "tokens")
}

# Sent on every request. In the participant's manual check, Groq model discovery
# returned 403 without a User-Agent and 200 with this one; the cause is unverified.
USER_AGENT = "Orchestrate/1.0"

# Block an account for this long after a 429 that carries no usable retry hint.
# An assumption, not a documented provider value.
THROTTLE_FALLBACK_SECONDS = 60.0

# Overall per-attempt deadlines. Video understanding can take far longer than text.
TEXT_TIMEOUT_SECONDS = 30.0
MEDIA_TIMEOUT_SECONDS = 120.0
_MAX_TIMEOUT_SECONDS = 600.0

# Size limits. Gemini documents a 20 MB total for inline request data in several
# places (100 MB in newer notes); base64 of 14 MiB plus the text cap stays below
# the lower figure.
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_TEXT_BYTES = 256 * 1024
MAX_MEDIA_BYTES = 14 * 1024 * 1024
MAX_VIDEO_SECONDS = 300

# Conservative token bounds [UNVERIFIED against the live models' tokenizers and
# media accounting; measured probe usage must confirm or replace them].
# Text: byte-level BPE and byte-fallback tokenizers emit at most one token per
# UTF-8 byte, plus a fixed allowance for message framing.
PROMPT_OVERHEAD_TOKENS = 64
# Images (Gemini docs, checked 2026-12-13): 258 tokens per tile, tiles sized by a
# crop unit of floor(min(width, height) / 1.5), one tile when both sides are at
# most 384 px; media-resolution tables allow up to 2240 tokens per image.
IMAGE_TOKEN_CEILING = 2240
IMAGE_TILE_TOKENS = 258
IMAGE_SINGLE_TILE_PIXELS = 384
# Video (same docs): frames sampled at 1 fps cost 258 or, at high resolution,
# 280 tokens; audio costs 32 (video guide) or 25 (resolution table) per second;
# "metadata is also included" without a figure, so 28 tokens per second is an
# assumed allowance. The bound counts one frame more than the whole seconds.
VIDEO_FRAME_TOKENS = 280
VIDEO_AUDIO_TOKENS_PER_SECOND = 32
VIDEO_METADATA_ALLOWANCE_PER_SECOND = 28
VIDEO_TOKENS_PER_SECOND = VIDEO_FRAME_TOKENS + VIDEO_AUDIO_TOKENS_PER_SECOND + VIDEO_METADATA_ALLOWANCE_PER_SECOND


@dataclass(frozen=True)
class FreeRoute:
    """One provider model reachable with one credential.

    `free_tier_asserted` records the caller's statement that this account and
    model are on a free tier. It is an assertion, not evidence. `account` is the
    non-secret organization or project that owns the quota; its windows live in
    the shared QuotaLedger. `aliases` lists documented names the provider may
    return for `model`.
    """

    provider: str
    model: str
    api_key: str = field(repr=False)
    free_tier_asserted: bool
    account: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class WireResponse:
    status: int
    headers: dict[str, str]
    body: object = field(repr=False)


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def status(self):
        return "unknown" if None in (self.input_tokens, self.output_tokens) else "measured"

    @property
    def total(self):
        return None if self.status == "unknown" else self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Attempt:
    """One dispatched request.

    `reserved_tokens` was held before dispatch. `usage` is what the provider
    reported, or unknown. `debited_tokens` is what the quota ledger charged:
    the reservation when usage is unknown, otherwise the larger of the
    reservation and the measured total. Forecasts should use measured usage
    for model cost and debited tokens for quota consumption.
    """

    attempt_id: str
    provider: str
    requested_model: str
    actual_model: str | None
    kind: str
    usage: Usage
    latency_seconds: float
    quota_headers: dict[str, str]
    reserved_tokens: int | None = None
    debited_tokens: int | None = None
    provider_error: str | None = None


@dataclass(frozen=True)
class OperationResult:
    value: dict | None = field(repr=False)
    failure: str | None
    attempts: tuple[Attempt, ...]
    # (provider, model, reason) for each route that was not dispatched or stopped early.
    skipped: tuple[tuple[str, str, str], ...] = ()


# HTTP transport with an overall deadline.

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _Deadline:
    """Shared end time for one request, and the sockets a watchdog must stop."""

    def __init__(self, timeout):
        self.end = time.monotonic() + timeout
        self.expired = threading.Event()
        self._sockets = []
        self._lock = threading.Lock()

    def remaining(self):
        left = self.end - time.monotonic()
        if left <= 0:
            raise TimeoutError("request deadline exceeded")
        return left

    def track(self, sock):
        with self._lock:
            self._sockets.append(sock)
            stop = self.expired.is_set()
        if stop:
            _shutdown(sock)

    def expire(self):
        with self._lock:
            self.expired.set()
            sockets = list(self._sockets)
        for sock in sockets:
            _shutdown(sock)


def _open_socket(host, port, deadline):
    """Connect to each resolved address in turn within the request's remaining time.

    Each address gets an equal share of the time left among the addresses not
    yet tried, so a dead first address cannot use the whole deadline; the last
    address gets everything left. A slow but working early address therefore
    gets only its share. Name resolution (`getaddrinfo`) cannot be interrupted
    from Python and is not bounded by the deadline.
    """
    failure = None
    addresses = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    for index, (family, kind, protocol, _, address) in enumerate(addresses):
        share = deadline.remaining() / (len(addresses) - index)
        sock = socket.socket(family, kind, protocol)
        deadline.track(sock)
        try:
            sock.settimeout(share)
            sock.connect(address)
            return sock
        except OSError as error:
            sock.close()
            failure = error
    raise failure if failure is not None else OSError("no address to connect to")


class _DeadlineHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args, deadline, **kwargs):
        super().__init__(*args, **kwargs)
        self._deadline = deadline

    def connect(self):
        self.sock = _open_socket(self.host, self.port, self._deadline)
        if self._tunnel_host:
            self._tunnel()


class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, deadline, **kwargs):
        super().__init__(*args, **kwargs)
        self._deadline = deadline

    def connect(self):
        _DeadlineHTTPConnection.connect(self)
        server = self._tunnel_host or self.host
        plain, self.sock = self.sock, None
        try:
            tls = self._context.wrap_socket(plain, server_hostname=server, do_handshake_on_connect=False)
        except BaseException:
            plain.close()
            raise
        self._deadline.track(tls)
        try:
            tls.settimeout(self._deadline.remaining())
            tls.do_handshake()
        except BaseException:
            tls.close()  # wrap_socket took over the descriptor; close it now, not at collection
            raise
        self.sock = tls


class _DeadlineHTTPHandler(HTTPHandler):
    def __init__(self, deadline):
        super().__init__()
        self._request_deadline = deadline

    def http_open(self, req):
        return self.do_open(partial(_DeadlineHTTPConnection, deadline=self._request_deadline), req)


class _DeadlineHTTPSHandler(HTTPSHandler):
    def __init__(self, deadline):
        super().__init__()
        self._request_deadline = deadline

    def https_open(self, req):
        return self.do_open(partial(_DeadlineHTTPSConnection, deadline=self._request_deadline), req,
                            context=self._context)


def _shutdown(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def send_http(request: Request, timeout: float) -> WireResponse:
    """Send one request and finish within `timeout` seconds after name resolution.

    Every connect attempt and the TLS handshake receive only the time left, and
    a watchdog shuts the connection down at the deadline so a server that
    trickles headers or body cannot hold the call open. DNS resolution is the
    one step not covered. Redirects are refused so credentials are never
    forwarded.
    """
    deadline = _Deadline(timeout)
    opener = build_opener(_NoRedirect(), _DeadlineHTTPHandler(deadline), _DeadlineHTTPSHandler(deadline))
    watchdog = threading.Timer(timeout, deadline.expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        response = _exchange(opener, request, timeout)
    except (OSError, http.client.HTTPException):
        if deadline.expired.is_set() or time.monotonic() >= deadline.end:
            raise TimeoutError("request deadline exceeded") from None
        raise
    finally:
        watchdog.cancel()
    # A shutdown can end header parsing early and look like a short, complete response.
    if deadline.expired.is_set():
        raise TimeoutError("request deadline exceeded")
    return response


def _exchange(opener, request, timeout):
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as error:
        with error:
            try:
                raw = error.read(_MAX_ERROR_BYTES + 1)
            except (OSError, http.client.HTTPException):
                raw = b""
            return WireResponse(error.code, dict(error.headers.items()), _sanitized_error(raw))
    with response:
        headers = dict(response.headers.items())
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            return WireResponse(response.status, headers, None)
        declared = response.headers.get("Content-Length", "")
        if declared.isascii() and declared.isdigit():
            declared = int(declared)
            if len(raw) < declared:
                raise http.client.IncompleteRead(raw, declared - len(raw))
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError, RecursionError):
            body = None
        return WireResponse(response.status, headers, body)


_MAX_ERROR_BYTES = 64 * 1024
_ERROR_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _sanitized_error(raw: bytes) -> dict:
    """Keep only a provider error's type and code, when each is a plain lowercase identifier.

    Messages are dropped because they can echo request content or credentials.
    Groq's `failed_generation` is reduced to its length.
    """
    try:
        error = json.loads(raw[:_MAX_ERROR_BYTES]).get("error")
    except (ValueError, UnicodeError, RecursionError, AttributeError):
        return {}
    if not isinstance(error, dict):
        return {}
    kept = {name: error[name] for name in ("type", "code")
            if isinstance(error.get(name), str) and _ERROR_IDENTIFIER.fullmatch(error[name])}
    if not kept:
        return {}
    if isinstance(error.get("failed_generation"), str):
        kept["failed_generation_chars"] = len(error["failed_generation"])
    return {"error": kept}


def _provider_error(body) -> str | None:
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None
    value = error.get("code") or error.get("type")
    return value if isinstance(value, str) and _ERROR_IDENTIFIER.fullmatch(value) else None


# Request construction and response decoding.

def _request(route, text, max_tokens, image):
    if route.provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {route.api_key}"}
        payload = {
            "model": route.model,
            "messages": [{"role": "user", "content": text}],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_tokens,
        }
        if route.model.startswith("openai/gpt-oss-"):
            # Reasoning shares max_completion_tokens with the JSON answer; keep it small.
            payload["reasoning_effort"] = "low"
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{route.model}:generateContent"
        headers = {"x-goog-api-key": route.api_key}
        parts = [{"text": text}]
        if image is not None:
            mime_type, content = image
            parts.append({"inlineData": {
                "mimeType": mime_type,
                "data": base64.b64encode(content).decode("ascii"),
            }})
        payload = {"contents": [{"parts": parts}], "generationConfig": {
            "responseMimeType": "application/json", "maxOutputTokens": max_tokens,
        }}
    headers["Content-Type"] = "application/json"
    headers["User-Agent"] = USER_AGENT
    return Request(url, json.dumps(payload).encode(), headers, method="POST")


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _model_identifier(value):
    """Return a bounded, well-formed model identifier, or None."""
    if not isinstance(value, str) or len(value) > _MAX_MODEL_LENGTH or not _MODEL_NAME.fullmatch(value):
        return None
    return value


def _object_items(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _invalid_constant(_value):
    raise ValueError("non-finite JSON number")


def _decode(provider, response):
    body = response.body
    if not isinstance(body, dict):
        return None, None, Usage()
    if provider == "groq":
        raw_usage = body.get("usage")
        actual_model = body.get("model")
        keys = ("prompt_tokens", "completion_tokens")
    else:
        raw_usage = body.get("usageMetadata")
        actual_model = body.get("modelVersion")
        keys = ("promptTokenCount", "candidatesTokenCount")
    usage = Usage()
    if isinstance(raw_usage, dict):
        input_tokens, output_tokens = (_count(raw_usage.get(key)) for key in keys)
        if provider == "gemini" and output_tokens is not None:
            thoughts = _count(raw_usage.get("thoughtsTokenCount", 0))
            output_tokens = output_tokens + thoughts if thoughts is not None else None
        usage = Usage(input_tokens, output_tokens)
    actual_model = _model_identifier(actual_model)
    value = None
    try:
        if provider == "groq":
            choice = body["choices"][0]
            if choice.get("finish_reason") not in (None, "stop"):
                return None, actual_model, usage
            text = choice["message"]["content"]
        else:
            choice = body["candidates"][0]
            if choice.get("finishReason") not in (None, "STOP"):
                return None, actual_model, usage
            text = "".join(part["text"] for part in choice["content"]["parts"]
                           if not part.get("thought", False))
        candidate = json.loads(text, parse_constant=_invalid_constant, object_pairs_hook=_object_items)
        if isinstance(candidate, dict):
            value = candidate
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError):
        pass
    return value, actual_model, usage


def _model_matches(route, actual):
    return actual == route.model or actual in route.aliases


def _route_usable(route, media_request):
    """Static checks that need no quota state."""
    aliases_valid = isinstance(route.aliases, tuple) and all(
        _model_identifier(alias) == alias for alias in route.aliases)
    return not (route.provider not in {"groq", "gemini"}
                or not isinstance(route.api_key, str) or not _CREDENTIAL.fullmatch(route.api_key)
                or not isinstance(route.account, str) or not _ACCOUNT.fullmatch(route.account)
                or route.free_tier_asserted is not True
                or _model_identifier(route.model) is None or not aliases_valid
                or ".." in route.model or "//" in route.model
                or (route.provider == "gemini" and "/" in route.model)
                or (media_request and route.provider != "gemini"))


def _retry_delay(header, at, default):
    if header is None:
        return default
    if header.isascii() and header.isdigit() and len(header) <= 8:
        return float(header)
    try:
        return max(0.0, (parsedate_to_datetime(header) - at).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def _quota_headers(headers):
    return {
        key: value for key, value in headers.items()
        if key in _LIMIT_HEADERS and re.fullmatch(r"[0-9hms.d]{1,40}", value)
    }


# Payload bounds.

def image_tiles(width: int, height: int) -> int:
    """Tiles under Gemini's documented crop-unit rule."""
    if width <= IMAGE_SINGLE_TILE_PIXELS and height <= IMAGE_SINGLE_TILE_PIXELS:
        return 1
    crop = max(1, math.floor(min(width, height) / 1.5))
    return math.ceil(width / crop) * math.ceil(height / crop)


def media_token_bound(mime_type: str, content: bytes) -> int:
    """Conservative token allowance for one inline image or video. Rejects unsupported input."""
    if isinstance(content, (bytes, bytearray)) and len(content) > MAX_MEDIA_BYTES:
        raise MediaError(f"Inline media exceeds {MAX_MEDIA_BYTES} bytes")
    facts = inspect_media(mime_type, content)
    if facts.duration_seconds is not None:
        if facts.duration_seconds > MAX_VIDEO_SECONDS:
            raise MediaError(f"Video exceeds {MAX_VIDEO_SECONDS} seconds")
        return (math.ceil(facts.duration_seconds) + 1) * VIDEO_TOKENS_PER_SECOND
    return max(IMAGE_TOKEN_CEILING, image_tiles(facts.width, facts.height) * IMAGE_TILE_TOKENS)


def minimum_reservation(text: str, *, max_tokens: int, reasoning_tokens: int = 0,
                        image: tuple[str, bytes] | None = None) -> int:
    """Smallest token reservation that covers the payload, output and reasoning allowance.

    This is an upper-bound estimate, not a token count. The ledger holds it
    during dispatch and then debits it in full, or the measured total when that
    is larger; a smaller measured total does not reduce the debit.
    """
    if not isinstance(text, str):
        raise ValueError("Prompt text must be a string")
    tokens = len(text.encode("utf-8")) + PROMPT_OVERHEAD_TOKENS + max_tokens + reasoning_tokens
    if image is not None:
        tokens += media_token_bound(*image)
    return tokens


def _seconds(value, name, limit):
    if (type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= limit):
        raise ValueError(f"{name} must be a number in (0, {limit}] seconds")
    return float(value)


def _resolve_timeout(timeout, media_request):
    if timeout is None:
        return MEDIA_TIMEOUT_SECONDS if media_request else TEXT_TIMEOUT_SECONDS
    return _seconds(timeout, "timeout", _MAX_TIMEOUT_SECONDS)


def _validate_operation(text, max_tokens, token_reservation, reasoning_tokens, image):
    for name, value in (("max_tokens", max_tokens), ("token_reservation", token_reservation)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(reasoning_tokens) is not int or reasoning_tokens < 0:
        raise ValueError("reasoning_tokens must be a non-negative integer")
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError(f"Prompt text must be a string of at most {MAX_TEXT_BYTES} UTF-8 bytes")
    if image is not None and (not isinstance(image, tuple) or len(image) != 2):
        raise ValueError("image must be a (mime_type, bytes) pair")
    required = minimum_reservation(text, max_tokens=max_tokens, reasoning_tokens=reasoning_tokens,
                                   image=image)
    if token_reservation < required:
        raise ValueError(f"token_reservation {token_reservation} is below the conservative bound {required}")


# Operations.

@dataclass(frozen=True)
class _Outcome:
    failure: str
    retryable: bool = False
    value: dict | None = field(default=None, repr=False)
    actual_model: str | None = None
    usage: Usage = Usage()
    headers: dict = field(default_factory=dict)
    provider_error: str | None = None


# Charged when dispatch raised something unexpected: acceptance and usage unknown.
_UNKNOWN_OUTCOME = _Outcome("transport")


def _send_once(route, request, timeout, send):
    """Perform one dispatch and classify it. Never raises transport errors or echoes them."""
    headers = {}
    try:
        response = send(request, timeout)
        headers = {key.lower(): value for key, value in response.headers.items()}
        if response.status == 200:
            value, actual_model, usage = _decode(route.provider, response)
            if value is None:
                return _Outcome("invalid_response", False, None, actual_model, usage, headers)
            if actual_model is None:
                return _Outcome("model_unverified", False, None, None, usage, headers)
            if not _model_matches(route, actual_model):
                return _Outcome("model_mismatch", False, None, actual_model, usage, headers)
            return _Outcome("ok", False, value, actual_model, usage, headers)
        if response.status in _TRANSIENT_HTTP:
            return _Outcome("throttled" if response.status == 429 else "transient_http",
                            True, headers=headers)
        failure = "authentication" if response.status in {401, 403} else "invalid_request"
        return _Outcome(failure, headers=headers, provider_error=_provider_error(response.body))
    except TimeoutError:
        return _Outcome("timeout", True)
    except URLError as error:
        if isinstance(error.reason, ssl.SSLError):
            return _Outcome("tls")
        if isinstance(error.reason, TimeoutError):
            return _Outcome("timeout", True)
        return _Outcome("transport", True)
    except ssl.SSLError:
        return _Outcome("tls")
    except http.client.HTTPException:
        return _Outcome("incomplete_response", True)
    except OSError:
        return _Outcome("transport", True)
    except ValueError:
        # The message can quote a rejected header value, so record only the class.
        return _Outcome("invalid_request")


def interpret_saved_response(route: FreeRoute, response: WireResponse) -> dict:
    """Classify a durably saved 200 response exactly as a live one, without dispatching."""
    outcome = _send_once(route, None, 0, lambda request, timeout: response)
    return {"failure": outcome.failure, "value": outcome.value, "actual_model": outcome.actual_model,
            "usage": outcome.usage, "provider_error": outcome.provider_error}


def _throttle_seconds(outcome, at):
    """How long the whole account must wait after a 429, or None for other outcomes."""
    if outcome.failure != "throttled":
        return None
    delay = _retry_delay(outcome.headers.get("retry-after"), at, None)
    return THROTTLE_FALLBACK_SECONDS if delay is None else delay


def run_operation(
    operation_id: str, text: str, routes: list[FreeRoute], *, ledger: QuotaLedger,
    max_tokens: int, token_reservation: int, reasoning_tokens: int = 0,
    image: tuple[str, bytes] | None = None, timeout: float | None = None,
    operation_timeout: float | None = None, max_attempts: int = _MAX_ATTEMPTS, send: Callable = send_http,
    now: Callable = lambda: datetime.now(timezone.utc), sleep: Callable = time.sleep,
    monotonic: Callable = time.monotonic,
) -> OperationResult:
    """Run one operation with at most three attempts across eligible routes.

    Every attempt reserves one request and `token_reservation` tokens in the
    shared ledger first. Settlement debits the full reservation when usage is
    unknown, otherwise the larger of the reservation and the measured total.
    `token_reservation` must cover `minimum_reservation(...)`.

    `timeout` bounds each attempt after name resolution. `operation_timeout`
    bounds attempts and retry waits together: each attempt receives at most the
    time left, and no attempt or wait starts once it is used up. Without it the
    operation can take up to three timeouts plus two waits of at most
    two seconds. `max_attempts` (1 to 3) lowers the attempt bound, for example
    to 1 for a bootstrap probe that must not retry.
    """
    _validate_operation(text, max_tokens, token_reservation, reasoning_tokens, image)
    if type(max_attempts) is not int or not 1 <= max_attempts <= _MAX_ATTEMPTS:
        raise ValueError(f"max_attempts must be an integer from 1 to {_MAX_ATTEMPTS}")
    media_request = image is not None
    timeout = _resolve_timeout(timeout, media_request)
    finish = None
    if operation_timeout is not None:
        finish = monotonic() + _seconds(operation_timeout, "operation_timeout", 3 * _MAX_TIMEOUT_SECONDS)

    def time_left():
        return math.inf if finish is None else finish - monotonic()

    attempts = []
    skipped = []
    failure = "no_qualified_route"
    for route in routes:
        if not _route_usable(route, media_request):
            skipped.append((route.provider, route.model, "route_rejected"))
            continue
        request = _request(route, text, max_tokens, image)
        while len(attempts) < max_attempts:
            left = time_left()
            if left <= 0:
                skipped.append((route.provider, route.model, "operation_deadline"))
                return OperationResult(None, failure, tuple(attempts), tuple(skipped))
            try:
                reservation = ledger.reserve(route.provider, route.account, token_reservation, at=now())
            except QuotaUnavailable as unavailable:
                skipped.append((route.provider, route.model, unavailable.reason))
                break
            start = monotonic()
            outcome = _UNKNOWN_OUTCOME
            try:
                outcome = _send_once(route, request, min(timeout, left), send)
            finally:
                debited = ledger.settle(reservation, used_tokens=outcome.usage.total, headers=outcome.headers,
                                        at=now(), throttle_seconds=_throttle_seconds(outcome, now()))
            failure = outcome.failure
            attempts.append(Attempt(f"{operation_id}:{len(attempts) + 1}", route.provider,
                                    route.model, outcome.actual_model, failure, outcome.usage,
                                    monotonic() - start, _quota_headers(outcome.headers),
                                    token_reservation, debited, outcome.provider_error))
            if outcome.value is not None:
                return OperationResult(outcome.value, None, tuple(attempts), tuple(skipped))
            if not outcome.retryable or len(attempts) >= max_attempts:
                return OperationResult(None, failure, tuple(attempts), tuple(skipped))
            if failure == "throttled" and _throttle_seconds(outcome, now()) > _MAX_WAIT:
                break
            delay = _retry_delay(outcome.headers.get("retry-after"), now(),
                                 0.25 * 2 ** (len(attempts) - 1))
            if delay is None or delay > _MAX_WAIT:
                break
            if delay >= time_left():
                skipped.append((route.provider, route.model, "operation_deadline"))
                return OperationResult(None, failure, tuple(attempts), tuple(skipped))
            sleep(delay)
    return OperationResult(None, failure, tuple(attempts), tuple(skipped))


def probe_qualified(result: OperationResult, route: FreeRoute, *, media: bool) -> bool:
    """Accept a probe only for the requested model, measured usage and an exact answer."""
    if not result.attempts or result.value is None:
        return False
    last = result.attempts[-1]
    if last.actual_model is None or not _model_matches(route, last.actual_model):
        return False
    if last.usage.status != "measured":
        return False
    if media:
        observation = result.value.get("observation")
        return isinstance(observation, str) and bool(observation.strip())
    return result.value.get("ok") is True and set(result.value) == {"ok"}


# Command-line probe.

_GROQ_HEADER_MEANING = {  # Groq rate-limit documentation, checked 2026-12-13.
    f"x-ratelimit-{part}-requests": "requests per day (RPD)" for part in ("limit", "remaining", "reset")
} | {f"x-ratelimit-{part}-tokens": "tokens per minute (TPM)" for part in ("limit", "remaining", "reset")}


def _parse_window(value: str) -> QuotaWindow:
    """KIND,REMAINING,RESET[,LABEL]: a remaining balance the caller read from the provider."""
    try:
        kind, remaining, reset, *label = value.split(",", 3)
        reset_at = datetime.fromisoformat(reset)
        remaining = int(remaining)
        if kind not in {"requests", "tokens"} or remaining < 0 or reset_at.tzinfo is None:
            raise ValueError
        return QuotaWindow(kind, remaining, reset_at, label[0] if label else "")
    except ValueError:
        raise argparse.ArgumentTypeError(
            "use requests or tokens, remaining count, ISO-8601 reset with timezone, optional label") from None


def parse_ceiling(value: str, *, now: datetime) -> tuple[QuotaWindow, str]:
    """KIND,LIMIT,PERIOD (for example tokens,8000,1m) -> a conservative local allowance.

    The window starts now at the full dashboard limit and lasts one period, so
    it assumes nothing else used the limit in that period. It is not a provider
    balance, and it expires after one period instead of rolling.
    """
    parts = value.split(",")
    if len(parts) != 3 or parts[0] not in {"requests", "tokens"}:
        raise ValueError("use requests or tokens, the dashboard limit and a period such as 1m or 24h")
    kind, limit, period = parts
    duration = parse_duration(period)
    if not limit.isascii() or not limit.isdigit() or duration is None or duration.total_seconds() <= 0:
        raise ValueError("the limit must be a non-negative integer and the period positive, such as 1m or 24h")
    basis = ("dashboard ceiling used as a local allowance; assumes no other use in the period; "
             "not a provider balance")
    return QuotaWindow(kind, int(limit), now + duration, f"{kind}/{period}"), basis


def provider_reported_quota(result: OperationResult, provider: str) -> dict:
    """Quota headers from the last response, kept apart from caller declarations."""
    if not result.attempts:
        return {"headers": {}, "note": "no request was dispatched"}
    attempt = result.attempts[-1]
    headers = dict(attempt.quota_headers)
    if not headers:
        return {"headers": {}, "note": f"{provider} sent no quota headers; balances remain unverified"}
    meaning = {name: _GROQ_HEADER_MEANING[name] for name in headers
               if provider == "groq" and name in _GROQ_HEADER_MEANING}
    return {"headers": headers, "meaning": meaning,
            "note": f"reported by {provider} in the response to {attempt.attempt_id}; "
                    "valid for this account and endpoint at that time only"}


def _probe() -> int:
    parser = argparse.ArgumentParser(description=(
        "Probe one provider route. A pass shows a structured answer from the requested model with "
        "measured usage. It does not verify free-tier status or account capacity; those remain "
        "the caller's assertions from the provider dashboard."))
    parser.add_argument("kind", choices=("text", "media"))
    parser.add_argument("--confirm-free", action="store_true", required=True,
                        help="assert that the configured account and model are on a free tier")
    parser.add_argument("--window", action="append", type=_parse_window, default=[],
                        metavar="KIND,REMAINING,RESET[,LABEL]",
                        help="a remaining balance read from the provider (repeatable)")
    parser.add_argument("--ceiling", action="append", default=[], metavar="KIND,LIMIT,PERIOD",
                        help="a dashboard limit used as a conservative local allowance, e.g. requests,30,1m")
    parser.add_argument("--bootstrap", action="store_true",
                        help="send exactly one request with no retries")
    parser.add_argument("--account", required=True,
                        help="non-secret provider organization or project that owns the quota")
    parser.add_argument("--model-alias", action="append", default=[],
                        help="documented name the provider returns for the model (repeatable)")
    parser.add_argument("--output-tokens", type=int, default=128, help="maximum output tokens")
    parser.add_argument("--reasoning-tokens", type=int, default=0,
                        help="extra allowance when reasoning is not capped by the output limit")
    parser.add_argument("--token-reservation", type=int,
                        help="tokens to reserve; defaults to the conservative payload bound")
    parser.add_argument("--timeout", type=float, help="overall seconds per attempt")
    parser.add_argument("--media-file", type=Path, help="local image or MP4 for the media probe")
    settings = parser.parse_args()
    prefix = f"ORCHESTRATE_{settings.kind.upper()}"
    provider = os.getenv(f"{prefix}_ROUTE")
    model = os.getenv(f"{prefix}_MODEL")
    credential_vars = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
    if provider not in credential_vars or not model:
        parser.error(f"set {prefix}_ROUTE and {prefix}_MODEL")
    api_key = os.getenv(credential_vars[provider])
    if not api_key:
        parser.error(f"set {credential_vars[provider]} in your local shell")
    image = None
    if settings.kind == "media":
        path = settings.media_file
        if path is None or path.suffix.lower() not in MEDIA_TYPES:
            parser.error("supply a supported local image or MP4 with --media-file")
        if not path.is_file() or path.stat().st_size > MAX_MEDIA_BYTES:
            parser.error(f"--media-file must be a file of at most {MAX_MEDIA_BYTES} bytes")
        image = (MEDIA_TYPES[path.suffix.lower()], path.read_bytes())
    elif settings.media_file is not None:
        parser.error("--media-file is for the media probe")
    route = FreeRoute(provider, model, api_key, settings.confirm_free, settings.account,
                      tuple(settings.model_alias))
    instruction = ('Return a JSON object with a short description of the media in "observation".'
                   if image else 'Return only the JSON object {"ok": true}.')
    started = datetime.now(timezone.utc)
    max_attempts = 1 if settings.bootstrap else _MAX_ATTEMPTS
    ledger = QuotaLedger()
    try:
        allowances = [parse_ceiling(value, now=started) for value in settings.ceiling]
        ledger.declare(provider, settings.account, list(settings.window) + [w for w, _ in allowances], at=started)
        reservation = settings.token_reservation or minimum_reservation(
            instruction, max_tokens=settings.output_tokens, reasoning_tokens=settings.reasoning_tokens,
            image=image)
        result = run_operation(f"m1-probe-{settings.kind}", instruction, [route], ledger=ledger,
                               max_tokens=settings.output_tokens, token_reservation=reservation,
                               reasoning_tokens=settings.reasoning_tokens, image=image,
                               timeout=settings.timeout, max_attempts=max_attempts)
    except ValueError as error:
        parser.error(str(error))
    passed = probe_qualified(result, route, media=image is not None)
    try:
        headroom = ledger.headroom(provider, settings.account, at=datetime.now(timezone.utc))
    except QuotaUnavailable as unavailable:
        headroom = unavailable.reason
    print(json.dumps({
        "probe_passed": passed,
        "free_tier": "caller_assertion_only",
        "account_capacity": "caller_declared_windows",
        "max_attempts": max_attempts,
        "failure": result.failure,
        "skipped": [list(item) for item in result.skipped],
        "observation": result.value.get("observation") if passed and image else None,
        "token_reservation": reservation,
        "quota_evidence": {
            "declared_balances": [
                {"kind": w.kind, "label": w.name, "remaining_before_probe": w.remaining,
                 "resets_at": w.resets_at.isoformat(), "basis": "caller-declared remaining balance"}
                for w in settings.window],
            "local_allowances": [
                {"kind": w.kind, "label": w.name, "limit": w.remaining, "window_ends": w.resets_at.isoformat(),
                 "basis": basis} for w, basis in allowances],
            "provider_reported": provider_reported_quota(result, provider),
        },
        "ledger_headroom_after_probe": headroom,
        "attempts": [asdict(a) | {"usage_status": a.usage.status} for a in result.attempts],
    }))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(_probe())
