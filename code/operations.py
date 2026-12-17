"""Provider operations made durable across interruptions.

Per attempt, `attempts.jsonl` records `prepared`, then `dispatch_started`
(fsynced before the request leaves), the saved response under
`results/<attempt_id>.json`, and `finished`. On a later run:

* a `finished` successful attempt is reused with zero provider calls;
* a saved response without `finished` is reclassified locally and reused;
* `dispatch_started` with nothing saved has unknown acceptance: it counts
  against the three-attempt budget and its quota reservation is debited in
  full, because the provider may have processed it;
* `prepared` alone cost nothing and is simply prepared again.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from providers import (WireResponse, interpret_saved_response, run_operation, send_http)
from quota import QuotaLedger, Reservation
from store import DurabilityError, atomic_write_json, read_json

MAX_ATTEMPTS = 3
# Kinds that may use the remaining attempt allowance on resume; everything else is terminal.
RETRYABLE_KINDS = {"timeout", "transient_http", "throttled", "transport", "incomplete_response",
                   "unknown_acceptance"}


@dataclass
class OperationOutcome:
    value: dict | None
    failure: str | None
    attempts: list


def _now():
    return datetime.now(timezone.utc)


def recover_ledger(store, windows) -> QuotaLedger:
    """Rebuild the ledger from its journal, debit reservations left in flight, then declare windows."""
    ledger = QuotaLedger.replay(store.quota_events, journal=store.append_quota_event)
    settled = {event["reservation_id"] for event in store.quota_events if event["type"] == "settle"}
    for event in list(store.quota_events):
        if event["type"] == "reserve" and event["reservation_id"] not in settled:
            ledger.settle(Reservation(event["reservation_id"], event["provider"], event["account"], event["tokens"]),
                          used_tokens=None, headers={}, at=_now())
    for (provider, account), declared in windows.items():
        at = _now()
        active = ledger.active_windows(provider, account, at=at)
        # Keep each still-active window exactly as journaled; renew only the expired ones.
        merged = [active.get(window.name, window) for window in declared]
        if any(window.name not in active for window in declared):
            ledger.declare(provider, account, merged, at=at)
    return ledger


class DurableOperations:
    def __init__(self, store, ledger: QuotaLedger, send: Callable = send_http, sleep: Callable | None = None,
                 faults: Callable | None = None):
        self.store, self.ledger, self.send = store, ledger, send
        self.sleep, self.faults = sleep, faults or (lambda point: None)

    def _history(self, operation_id):
        started, finished = {}, {}
        for event in self.store.read_attempt_events():
            if event.get("operation_id") != operation_id:
                continue
            if event["event"] == "dispatch_started":
                started[event["attempt_id"]] = event
            elif event["event"] == "finished":
                finished[event["attempt_id"]] = event
        return started, finished

    def _finish(self, operation_id, attempt_id, route, record):
        event = {"event": "finished", "operation_id": operation_id, "attempt_id": attempt_id,
                 "provider": route.provider if route else None, "model": route.model if route else None, **record}
        self.store.append_attempt_event(event)
        return event

    def _route(self, routes, provider, model):
        return next((r for r in routes if (r.provider, r.model) == (provider, model)), None)

    def run(self, operation_id, text, routes, *, max_tokens, token_reservation, image=None,
            timeout=None) -> OperationOutcome:
        started, finished = self._history(operation_id)
        attempts = []
        for attempt_id, event in started.items():
            done = finished.get(attempt_id)
            route = self._route(routes, event["provider"], event["model"])
            saved = self.store.path("results", f"{_safe(attempt_id)}.json")
            if done is None and saved.exists() and route is not None:
                body = read_json(saved)
                result = interpret_saved_response(route, WireResponse(body["status"], body["headers"], body["body"]))
                done = self._finish(operation_id, attempt_id, route, {
                    "kind": result["failure"], "usage_status": result["usage"].status,
                    "input_tokens": result["usage"].input_tokens, "output_tokens": result["usage"].output_tokens,
                    "reserved_tokens": event["reserved_tokens"], "debited_tokens": event["reserved_tokens"],
                    "actual_model": result["actual_model"], "recovered_from_saved_response": True,
                    "provider_error": result["provider_error"]})
            elif done is None:
                done = self._finish(operation_id, attempt_id, route, {
                    "kind": "unknown_acceptance", "usage_status": "unknown", "input_tokens": None,
                    "output_tokens": None, "reserved_tokens": event["reserved_tokens"],
                    "debited_tokens": event["reserved_tokens"], "actual_model": None})
            attempts.append(done)
        for done in attempts:
            if done["kind"] == "ok":
                route = self._route(routes, done["provider"], done["model"])
                body = read_json(self.store.path("results", f"{_safe(done['attempt_id'])}.json"))
                value = interpret_saved_response(route, WireResponse(body["status"], body["headers"],
                                                                     body["body"]))["value"]
                return OperationOutcome(value, None, attempts)
        terminal = [done for done in attempts if done["kind"] not in RETRYABLE_KINDS]
        if terminal:
            code = f" ({terminal[-1]['provider_error']})" if terminal[-1].get("provider_error") else ""
            return OperationOutcome(None, f"terminal {terminal[-1]['kind']}{code} recorded; not re-sent", attempts)
        remaining = MAX_ATTEMPTS - len(attempts)
        if remaining <= 0:
            return OperationOutcome(None, "attempt budget exhausted", attempts)

        dispatched = []

        def durable(write):
            try:
                write()
            except (OSError, ValueError, TypeError) as error:
                raise DurabilityError(f"required write failed: {type(error).__name__}") from None

        def durable_send(request, attempt_timeout):
            number = len(attempts) + len(dispatched) + 1
            attempt_id = f"{operation_id}:{number}"
            route = _route_for(request, routes)
            durable(lambda: self.store.append_attempt_event({"event": "prepared", "operation_id": operation_id,
                                                             "attempt_id": attempt_id}))
            self.faults("before_dispatch_marker")
            durable(lambda: self.store.append_attempt_event({
                "event": "dispatch_started", "operation_id": operation_id, "attempt_id": attempt_id,
                "provider": route.provider, "model": route.model, "reserved_tokens": token_reservation}))
            dispatched.append((attempt_id, route))
            self.faults("after_dispatch_marker")
            response = self.send(request, attempt_timeout)
            durable(lambda: atomic_write_json(self.store.path("results", f"{_safe(attempt_id)}.json"),
                                              {"status": response.status, "headers": dict(response.headers),
                                               "body": response.body}))
            self.faults("after_saved_response")
            return response

        options = {"sleep": self.sleep} if self.sleep else {}
        result = run_operation(operation_id, text, routes, ledger=self.ledger, max_tokens=max_tokens,
                               token_reservation=token_reservation, image=image, timeout=timeout,
                               max_attempts=remaining, send=durable_send, **options)
        if len(dispatched) != len(result.attempts):
            raise DurabilityError("attempt records do not match dispatched requests")
        for (attempt_id, route), attempt in zip(dispatched, result.attempts):
            attempts.append(self._finish(operation_id, attempt_id, route, {
                "kind": attempt.kind, "usage_status": attempt.usage.status,
                "input_tokens": attempt.usage.input_tokens, "output_tokens": attempt.usage.output_tokens,
                "reserved_tokens": attempt.reserved_tokens, "debited_tokens": attempt.debited_tokens,
                "actual_model": attempt.actual_model, "latency_seconds": round(attempt.latency_seconds, 4),
                "provider_error": attempt.provider_error}))
        failure = result.failure if result.value is None else None
        if failure and result.attempts and result.attempts[-1].provider_error:
            failure = f"{failure} ({result.attempts[-1].provider_error})"
        if result.value is None and not result.attempts and result.skipped:
            failure = "; ".join(f"{p}/{m}: {reason}" for p, m, reason in result.skipped)
        return OperationOutcome(result.value, failure, attempts)


def _route_for(request, routes):
    """The route a built request belongs to: Groq names the model in the body, Gemini in the URL path."""
    import json
    from urllib.parse import urlsplit

    host = urlsplit(request.full_url).hostname
    if host == "api.groq.com":
        provider, model = "groq", json.loads(request.data)["model"]
    else:
        provider, model = "gemini", urlsplit(request.full_url).path.split("/models/", 1)[1].split(":", 1)[0]
    matches = [r for r in routes if (r.provider, r.model) == (provider, model)]
    if len(matches) != 1:
        raise ValueError("request does not match exactly one configured route")
    return matches[0]


def _safe(attempt_id: str) -> str:
    return attempt_id.replace("/", "_").replace(":", "__")
