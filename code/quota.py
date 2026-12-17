"""Thread-safe in-memory quota ledger shared by every provider operation.

One pool exists per provider account (organization or project). Every model and
credential of that account draws from the same pool, because the provider may
apply limits at that level. A pool holds one or more labelled windows per kind,
for example a per-minute and a per-day request window, and enforces all of
them. Windows are caller declarations: either balances read from a provider or
conservative local allowances. The ledger never raises capacity above any of
them.

Every state change is a plain JSON-compatible event that passes through one
method, `_apply`. The optional journal receives each event before it takes
effect, so a durable store (M2) can persist events and rebuild the same state
with `QuotaLedger.replay` without repeating any quota logic.
"""

import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Mapping

QUOTA_KINDS = ("requests", "tokens")
_REMAINING_HEADER = "x-ratelimit-remaining-{}"
_RESET_HEADER = "x-ratelimit-reset-{}"
_DURATION = re.compile(r"(?:(\d{1,4})h)?(?:(\d{1,4})m(?!s))?(?:(\d{1,6}(?:\.\d{1,6})?)s)?"
                       r"(?:(\d{1,9})ms)?")


@dataclass(frozen=True)
class QuotaWindow:
    """Caller-declared remaining allowance for one quota kind, valid until `resets_at`.

    `label` names the window (for example `requests/1m`); it defaults to the kind.
    """

    kind: str
    remaining: int
    resets_at: datetime
    label: str = ""

    @property
    def name(self):
        return self.label or self.kind


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    provider: str
    account: str
    tokens: int


class QuotaUnavailable(Exception):
    """No dispatch is allowed. `reason` is one of the documented reason codes."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _Observation:
    """A provider-reported limit: total consumption may not pass `ceiling` before `expires_at`."""

    ceiling: int
    expires_at: datetime


class _Pool:
    """Consumption totals only grow; each window is a ceiling on that total."""

    def __init__(self):
        self.windows: dict[str, QuotaWindow] = {}
        self.window_ceilings: dict[str, int] = {}
        self.consumed = dict.fromkeys(QUOTA_KINDS, 0)
        self.inflight: dict[str, int] = {}
        self.observations: dict[str, list[_Observation]] = {kind: [] for kind in QUOTA_KINDS}
        self.blocked_until: datetime | None = None

    def inflight_total(self, kind):
        return len(self.inflight) if kind == "requests" else sum(self.inflight.values())

    def headroom(self, kind, at):
        """Capacity left under the declared window and every unexpired observation."""
        ceilings = [self.window_ceilings[name] for name, window in self.windows.items() if window.kind == kind]
        ceilings += [item.ceiling for item in self.observations[kind] if at < item.expires_at]
        return min(ceilings) - self.consumed[kind] - self.inflight_total(kind)

    def observe(self, kind, observation, at):
        """Add a constraint; drop expired ones and any that another kept constraint implies."""
        kept = {item for item in self.observations[kind] if at < item.expires_at} | {observation}
        self.observations[kind] = sorted(
            (item for item in kept
             if not any(other != item and other.ceiling <= item.ceiling and other.expires_at >= item.expires_at
                        for other in kept)),
            key=lambda item: (item.expires_at, item.ceiling))


def _as_iso(value: datetime) -> str:
    return value.isoformat()


def _from_iso(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _counter(value):
    return type(value) is int and value >= 0


def parse_duration(value):
    """Parse provider reset durations such as `7.66s`, `2m59.56s` or `120ms`."""
    if not isinstance(value, str) or not value or len(value) > 40:
        return None
    match = _DURATION.fullmatch(value)
    if match is None or not any(match.groups()):
        return None
    hours, minutes, seconds, millis = match.groups()
    return timedelta(hours=int(hours or 0), minutes=int(minutes or 0),
                     seconds=float(seconds or 0), milliseconds=int(millis or 0))


class QuotaLedger:
    def __init__(self, journal: Callable[[dict], None] | None = None):
        self._lock = threading.Lock()
        self._pools: dict[tuple[str, str], _Pool] = {}
        self._journal = journal

    @classmethod
    def replay(cls, events, journal: Callable[[dict], None] | None = None) -> "QuotaLedger":
        """Rebuild a ledger from journaled events without re-deciding anything."""
        ledger = cls(journal=journal)
        for event in events:
            ledger._apply(event)
        return ledger

    # Public decisions. Each one validates, builds one event and commits it.

    def declare(self, provider: str, account: str, windows, *, at: datetime) -> None:
        """Install windows with unique labels, at least one per kind.

        An active window may only be re-declared unchanged. A new or expired
        window starts from the consumption total at declaration time.
        """
        windows = tuple(windows)
        if {window.kind for window in windows} != set(QUOTA_KINDS) or any(
                window.kind not in QUOTA_KINDS for window in windows):
            raise ValueError("Declare at least one requests window and one tokens window")
        if len({window.name for window in windows}) != len(windows):
            raise ValueError("Window labels must be unique")
        for window in windows:
            if (not _counter(window.remaining) or not isinstance(window.resets_at, datetime)
                    or window.resets_at.tzinfo is None or window.resets_at <= at
                    or not isinstance(window.label, str)):
                raise ValueError("Each window needs a non-negative integer and a future timezone-aware reset")
        with self._lock:
            pool = self._pools.get((provider, account))
            changed = []
            for window in windows:
                current = pool.windows.get(window.name) if pool else None
                if current is not None and at < current.resets_at:
                    if current != window:
                        raise ValueError(f"Conflicting declaration for the active {window.name} window")
                    continue
                changed.append([window.kind, window.remaining, _as_iso(window.resets_at), window.name])
            if changed:
                self._commit({"type": "declare", "provider": provider, "account": account,
                              "windows": changed, "at": _as_iso(at)})

    def reserve(self, provider: str, account: str, tokens: int, *, at: datetime) -> Reservation:
        """Hold one request and `tokens` before dispatch, or raise QuotaUnavailable."""
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("Reserve a positive integer number of tokens")
        with self._lock:
            pool = self._active_pool(provider, account, at)
            if pool.blocked_until is not None and at < pool.blocked_until:
                raise QuotaUnavailable("throttled")
            if pool.headroom("requests", at) < 1 or pool.headroom("tokens", at) < tokens:
                raise QuotaUnavailable("quota_exhausted")
            reservation = Reservation(uuid.uuid4().hex, provider, account, tokens)
            self._commit({"type": "reserve", "provider": provider, "account": account,
                          "reservation_id": reservation.reservation_id, "tokens": tokens,
                          "at": _as_iso(at)})
            return reservation

    def settle(self, reservation: Reservation, *, used_tokens: int | None,
               headers: Mapping[str, str], at: datetime, throttle_seconds: float | None = None) -> int:
        """Close a dispatched attempt and return the tokens debited.

        The debit is the full reservation when usage is unknown, otherwise the
        provider-measured total. A request is always
        debited. Response headers add constraints; they never add capacity.
        """
        if used_tokens is not None and not _counter(used_tokens):
            raise ValueError("Measured usage must be a non-negative integer or None")
        with self._lock:
            pool = self._pools.get((reservation.provider, reservation.account))
            if pool is None or reservation.reservation_id not in pool.inflight:
                raise ValueError("Unknown or already settled reservation")
            # Provider-measured usage is the debit; unknown usage keeps the full reservation.
            charged = reservation.tokens if used_tokens is None else used_tokens
            observations = {}
            for kind in QUOTA_KINDS:
                remaining = headers.get(_REMAINING_HEADER.format(kind))
                if not (isinstance(remaining, str) and remaining.isascii()
                        and remaining.isdigit() and len(remaining) <= 12):
                    continue
                # Without a parsable reset, keep the constraint until the latest window of its kind resets.
                resets = [window.resets_at for window in pool.windows.values() if window.kind == kind]
                duration = parse_duration(headers.get(_RESET_HEADER.format(kind)))
                expires = at + duration if duration is not None else max(resets, default=at)
                observations[kind] = [int(remaining), _as_iso(expires)]
            blocked = None
            if throttle_seconds is not None:
                blocked = at + timedelta(seconds=max(0.0, float(throttle_seconds)))
            self._commit({"type": "settle", "provider": reservation.provider,
                          "account": reservation.account, "reservation_id": reservation.reservation_id,
                          "charged_tokens": charged, "observations": observations,
                          "blocked_until": None if blocked is None else _as_iso(blocked),
                          "at": _as_iso(at)})
            return charged

    def headroom(self, provider: str, account: str, *, at: datetime) -> dict[str, int]:
        """Remaining conservative capacity per kind, ignoring any temporary throttle."""
        with self._lock:
            pool = self._active_pool(provider, account, at)
            return {kind: pool.headroom(kind, at) for kind in QUOTA_KINDS}

    def active_windows(self, provider: str, account: str, *, at: datetime) -> dict[str, QuotaWindow]:
        """Declared windows that have not reached their reset, by label."""
        with self._lock:
            pool = self._pools.get((provider, account))
            if pool is None:
                return {}
            return {name: window for name, window in pool.windows.items() if at < window.resets_at}

    def active_labels(self, provider: str, account: str, *, at: datetime) -> set[str]:
        """Labels of declared windows that have not reached their reset."""
        return set(self.active_windows(provider, account, at=at))

    def window_headroom(self, provider: str, account: str, label: str, *, at: datetime) -> int:
        """Capacity left in one labelled window alone, before other windows and observations."""
        with self._lock:
            pool = self._active_pool(provider, account, at)
            window = pool.windows[label]
            return pool.window_ceilings[label] - pool.consumed[window.kind] - pool.inflight_total(window.kind)

    # State transitions.

    def _active_pool(self, provider, account, at):
        pool = self._pools.get((provider, account))
        if pool is None or {window.kind for window in pool.windows.values()} != set(QUOTA_KINDS):
            raise QuotaUnavailable("quota_undeclared")
        for window in pool.windows.values():
            if at >= window.resets_at:
                raise QuotaUnavailable("quota_expired")
        return pool

    def _commit(self, event):
        if self._journal is not None:
            self._journal(event)
        self._apply(event)

    def _apply(self, event):
        pool = self._pools.setdefault((event["provider"], event["account"]), _Pool())
        kind = event["type"]
        if kind == "declare":
            for window_kind, remaining, resets_at, label in event["windows"]:
                stored_label = "" if label == window_kind else label
                pool.windows[label] = QuotaWindow(window_kind, remaining, _from_iso(resets_at), stored_label)
                # Ceilings are on the ever-growing total, so header observations stay valid unchanged.
                pool.window_ceilings[label] = pool.consumed[window_kind] + remaining
        elif kind == "reserve":
            pool.inflight[event["reservation_id"]] = event["tokens"]
        elif kind == "settle":
            del pool.inflight[event["reservation_id"]]
            pool.consumed["requests"] += 1
            pool.consumed["tokens"] += event["charged_tokens"]
            at = _from_iso(event["at"])
            for window_kind, (remaining, expires_at) in event["observations"].items():
                ceiling = remaining + pool.consumed[window_kind]
                pool.observe(window_kind, _Observation(ceiling, _from_iso(expires_at)), at)
            blocked = _from_iso(event["blocked_until"])
            if blocked is not None and (pool.blocked_until is None or blocked > pool.blocked_until):
                pool.blocked_until = blocked
        else:
            raise ValueError(f"Unknown quota event type {kind!r}")
