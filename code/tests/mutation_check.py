"""Developer check: apply single source mutations and report which ones the suite misses.

Each mutation replaces one exact snippet in one source file inside a temporary
copy of `code/` and an independent copy of every kickoff input (databases,
CSVs, briefs and media; no symlinks or hard links), then runs the unittest
suite there. A surviving mutation is a candidate coverage gap; a reviewer still
decides whether it is equivalent. The original dataset is fingerprinted
recursively before the run and after every mutation, and the run stops if it
changed. Run from the repository root: `python3 code/tests/mutation_check.py`.
Standard library only. Nothing in the checkout is modified.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Mutation:
    mutation_id: str
    path: str
    old: str
    new: str
    intent: str


def fingerprint(root):
    """SHA-256 of every file under `root`, keyed by its relative POSIX path."""
    root = Path(root)
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def copy_inputs(dataset, target):
    """Copy every kickoff input into `target` as new, independent files."""
    shutil.copytree(dataset, target, symlinks=False)
    linked = [path for path in Path(target).rglob("*") if path.is_symlink()]
    if linked:
        raise RuntimeError(f"copied inputs contain links: {linked[:3]}")


def run_mutation(mutation, code_dir=CODE, timeout=180):
    """Return 'killed', 'survived', 'stale' (snippet absent or ambiguous) or 'timeout'."""
    dataset = Path(code_dir).resolve().parent / "dataset"
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / "code"
        shutil.copytree(code_dir, copy, ignore=shutil.ignore_patterns("__pycache__"))
        copy_inputs(dataset, Path(temp) / "dataset")
        target = copy / mutation.path
        source = target.read_text(encoding="utf-8")
        if source.count(mutation.old) != 1:
            return "stale"
        target.write_text(source.replace(mutation.old, mutation.new), encoding="utf-8")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        try:
            finished = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
                cwd=copy, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout"
    return "survived" if finished.returncode == 0 else "killed"


def main(mutations, code_dir=CODE):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated mutation IDs")
    parser.add_argument("--json", action="store_true", help="print JSON lines")
    parser.add_argument("--timeout", type=float, default=180, help="seconds allowed per mutation")
    parser.add_argument("--max-seconds", type=float, default=3600, help="stop starting mutations after this")
    settings = parser.parse_args()
    selected = set(settings.only.split(",")) if settings.only else None
    chosen = [m for m in mutations if not selected or m.mutation_id in selected]
    dataset = Path(code_dir).resolve().parent / "dataset"
    original = fingerprint(dataset)
    counts = {}
    started = time.monotonic()
    for index, mutation in enumerate(chosen, 1):
        if time.monotonic() - started > settings.max_seconds:
            counts["not_run"] = len(chosen) - index + 1
            print(f"time budget reached; {counts['not_run']} mutations not run", flush=True)
            break
        result = run_mutation(mutation, code_dir, settings.timeout)
        if fingerprint(dataset) != original:
            raise SystemExit(f"{mutation.mutation_id} changed the kickoff dataset; stopping")
        counts[result] = counts.get(result, 0) + 1
        elapsed = time.monotonic() - started
        if settings.json:
            print(json.dumps({"id": mutation.mutation_id, "result": result, "intent": mutation.intent}), flush=True)
        else:
            print(f"[{index}/{len(chosen)} {elapsed:6.0f}s] {result:8} {mutation.mutation_id:5} {mutation.intent}",
                  flush=True)
    print(json.dumps(counts, sort_keys=True))
    return 0 if not counts.get("stale") else 2


E, P, Q, M = "evidence.py", "providers.py", "quota.py", "media.py"
CURRENT = [
    # Evidence: cutoff, scope, supersession, citations, definitions, read-only access.
    Mutation("E01", E, 'eligible = _visible(deliveries, "delivery_date"',
             'eligible = (lambda rows, *a: rows)(deliveries, "delivery_date"', "owned delivery cutoff removed"),
    Mutation("E02", E, 'limits = _visible(limits, "reported_on", cutoff, "ad_limits", limit_id, exclusions)',
             "pass", "ad_limits publication cutoff removed"),
    Mutation("E03", E, '("scope_id", "ad_id", "effective_on")', '("scope_id", "ad_id")',
             "ad_limits supersession ignores effective_on"),
    Mutation("E04", E, 'assignments = _visible(assignments, "reported_on", cutoff, "ab_tests",',
             'assignments = (lambda rows, *a: rows)(assignments, "reported_on", cutoff, "ab_tests",',
             "ab_tests assignment cutoff removed"),
    Mutation("E06", E, "if delivery in delivery_ids:", "if True:", "assignments not limited to visible deliveries"),
    Mutation("E07", E, '("delivery_id", "event", "stage", "measurement_definition")', '("delivery_id",)',
             "outcome supersession key coarsened"),
    Mutation("E08", E, '("delivery_id", "metric", "window_days")', '("delivery_id",)',
             "secondary supersession key coarsened"),
    Mutation("E09", E, '("delivery_id", "segment_start_ms", "segment_end_ms")', '("delivery_id",)',
             "video segment supersession key coarsened"),
    Mutation("E10", E, 'rows = _visible(rows, "reported_on", cutoff, table, identity, exclusions)', "pass",
             "report publication cutoff removed"),
    Mutation("E11", E, 'if row["reported_on"] == latest:', "if True:", "superseded snapshots kept"),
    Mutation("E12", E, 'if len({row["measurement_definition"] for row in group}) > 1:', "if False:",
             "changed definitions pooled in the flat list"),
    Mutation("E13", E, 'elif campaigns.get(row["ad_id"]) != self.campaign_id:', "elif False:",
             "cited delivery campaign check removed"),
    Mutation("E14", E, 'if date.fromisoformat(row["delivery_date"]) > self.cutoff:', "if False:",
             "cited delivery cutoff removed"),
    Mutation("E15", E, 'elif row["campaign_id"] != self.campaign_id:', "elif False:", "cited ad campaign check removed"),
    Mutation("E16", E, 'self.mark("ad", ref, "unknown", "ads")', "pass", "unknown cited ad not reported"),
    Mutation("E17", E, "if owner == case_id:", "if owner == case_id or owner is not None:",
             "cited scope of another case treated as owned"),
    Mutation("E18", E, 'if affiliation != "same":', "if False:", "cited comparison campaign check removed"),
    Mutation("E20", E, '"owned" if owned[ref]["eligible"] else "owned_ineligible"', '"owned"',
             "ineligible owned scope not flagged"),
    Mutation("E21", E, 'connection.execute("PRAGMA query_only = ON")', "pass",
             "query_only pragma removed (mode=ro remains)"),
    Mutation("E22", E, "?mode=ro", "?mode=rw", "read-only URI mode removed (query_only remains)"),
    Mutation("E22b", E, 'connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)\n    try:\n        connection.row_factory = sqlite3.Row\n        connection.execute("PRAGMA query_only = ON")',
             'connection = sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)\n    try:\n        connection.row_factory = sqlite3.Row',
             "both read-only guards removed"),
    Mutation("E23", E, '"pending_report_ids": [row["report_id"] for row in group if row["count"] is None],',
             '"pending_report_ids": [],', "pending snapshots not identified"),
    Mutation("E24", E, "if len(matches) != 1:\n        raise ValueError(f\"Expected one brief",
             "if not matches:\n        raise ValueError(f\"Expected one brief", "ambiguous brief accepted"),
    # Providers: structured validation, model identity, credentials, transport, payload.
    Mutation("P01", P, "or len(value) > _MAX_MODEL_LENGTH", "", "model identifier length cap removed"),
    Mutation("P02", P, "or not _MODEL_NAME.fullmatch(value):", ":", "model identifier pattern removed"),
    Mutation("P03", P, "if not _model_matches(route, actual_model):", "if False:", "returned model mismatch accepted"),
    Mutation("P04", P, "if actual_model is None:\n                return _Outcome(\"model_unverified\"",
             "if False:\n                return _Outcome(\"model_unverified\"", "missing returned model accepted"),
    Mutation("P05", P, 'raise ValueError("duplicate JSON member")', "pass", "duplicate JSON keys accepted"),
    Mutation("P06", P, 'raise ValueError("non-finite JSON number")', "return float('nan')",
             "non-finite JSON numbers accepted"),
    Mutation("P07", P, "return value if type(value) is int and value >= 0 else None",
             "return value if isinstance(value, int) and value >= 0 else None", "bool accepted as token count"),
    Mutation("P08", P, 'if choice.get("finish_reason") not in (None, "stop"):', "if False:",
             "truncated Groq completion accepted"),
    Mutation("P09", P, 'if choice.get("finishReason") not in (None, "STOP"):', "if False:",
             "truncated Gemini completion accepted"),
    Mutation("P10", P, '\n                           if not part.get("thought", False))', ")",
             "Gemini thought parts included"),
    Mutation("P11", P, 'thoughts = _count(raw_usage.get("thoughtsTokenCount", 0))', "thoughts = 0",
             "Gemini reasoning tokens not counted"),
    Mutation("P12", P, "if isinstance(candidate, dict):", "if True:", "non-object JSON accepted"),
    Mutation("P13", P, "or route.free_tier_asserted is not True", "or not route.free_tier_asserted",
             "truthy free-tier assertion accepted"),
    Mutation("P14", P, "or not isinstance(route.api_key, str) or not _CREDENTIAL.fullmatch(route.api_key)",
             "or not route.api_key", "credential format check removed"),
    Mutation("P15", P, '\n                or (media_request and route.provider != "gemini"))', ")",
             "media sent to text-only route"),
    Mutation("P16", P, '\n                or (route.provider == "gemini" and "/" in route.model)', "",
             "Gemini model path segment allowed"),
    Mutation("P17", P, '\n                or ".." in route.model or "//" in route.model', "",
             "dot-dot model path allowed"),
    Mutation("P18", P, 'route.provider not in {"groq", "gemini"}', "False", "provider allow-list removed"),
    Mutation("P19", P, "except ValueError:\n        # The message", "except ZeroDivisionError:\n        # The message",
             "send-time ValueError escapes with header text"),
    Mutation("P20", P, "    except http.client.HTTPException:\n        return", "    except ZeroDivisionError:\n        return",
             "incomplete response escapes"),
    Mutation("P21", P, "if len(raw) < declared:", "if False:", "short body accepted"),
    Mutation("P22", P, "if len(raw) > MAX_RESPONSE_BYTES:", "if False:", "response size cap removed"),
    Mutation("P23", P, "    watchdog.start()\n", "\n", "overall deadline watchdog removed"),
    Mutation("P24", P, "    # A shutdown can end header parsing early and look like a short, complete response.\n    if deadline.expired.is_set():",
             "    if False:", "deadline after early header end ignored"),
    Mutation("P25", P, "_TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}",
             "_TRANSIENT_HTTP = {425, 429, 500, 502, 503, 504}", "408 not retried"),
    Mutation("P26", P, "return max(0.0, (parsedate_to_datetime(header) - at).total_seconds())", "return None",
             "HTTP-date Retry-After ignored"),
    Mutation("P27", P, "if delay is None or delay > _MAX_WAIT:\n                break", "if False:\n                break",
             "long non-throttle delay waited"),
    Mutation("P28", P, "def redirect_request(self, *args, **kwargs):\n        return None",
             "def redirect_request(self, *args, **kwargs):\n        return super().redirect_request(*args, **kwargs)",
             "redirects followed with credentials"),
    Mutation("P29", P, "if isinstance(content, (bytes, bytearray)) and len(content) > MAX_MEDIA_BYTES:", "if False:",
             "media size cap removed"),
    Mutation("P30", P, "if token_reservation < required:", "if False:", "reservation not tied to payload"),
    Mutation("P31", P, "if facts.duration_seconds > MAX_VIDEO_SECONDS:", "if False:", "video duration cap removed"),
    Mutation("P32", P, "len(text.encode(\"utf-8\")) + PROMPT_OVERHEAD_TOKENS", "len(text) + PROMPT_OVERHEAD_TOKENS",
             "reservation counts characters, not bytes"),
    Mutation("P33", P, "or len(text.encode(\"utf-8\")) > MAX_TEXT_BYTES:", ":", "text size cap removed"),
    Mutation("P34", P, "max_tokens + reasoning_tokens", "max_tokens", "reasoning allowance ignored"),
    Mutation("P35", P, 'return result.value.get("ok") is True and set(result.value) == {"ok"}',
             'return bool(result.value.get("ok"))', "probe accepts non-exact ok"),
    Mutation("P36", P, 'if last.usage.status != "measured":', "if False:", "probe accepts unknown usage"),
    Mutation("P37", P, "return THROTTLE_FALLBACK_SECONDS if delay is None else delay", "return delay",
             "throttle without hint does not block the account"),
    Mutation("P38", P, 'if failure == "throttled" and _throttle_seconds(outcome, now()) > _MAX_WAIT:\n                break',
             'if False:\n                break', "long throttle retried on the same account"),
    Mutation("P39", P, "used_tokens=outcome.usage.total", "used_tokens=0", "measured usage not reported to the ledger"),
    Mutation("P40", P, "or not 0 < value <= limit):", "):", "timeout range unchecked"),
    Mutation("P41", P, "return MEDIA_TIMEOUT_SECONDS if media_request else TEXT_TIMEOUT_SECONDS",
             "return TEXT_TIMEOUT_SECONDS", "media uses the text timeout"),
    Mutation("P42", P, "_MAX_ATTEMPTS = 3", "_MAX_ATTEMPTS = 4", "attempt bound raised"),
    # Quota ledger.
    Mutation("Q01", Q, "            if at >= window.resets_at:\n                raise QuotaUnavailable",
             "            if False:\n                raise QuotaUnavailable", "expired window accepted"),
    Mutation("Q02", Q, "return min(ceilings) - self.consumed[kind] - self.inflight_total(kind)",
             "return min(ceilings) - self.consumed[kind]", "in-flight reservations ignored"),
    Mutation("Q03", Q, "else max(reservation.tokens, used_tokens)", "else used_tokens",
             "measured usage below the reservation under-debits"),
    Mutation("Q04", Q, "charged = reservation.tokens if used_tokens is None", "charged = 0 if used_tokens is None",
             "unknown usage charged as zero"),
    Mutation("Q06", Q, "if pool.blocked_until is not None and at < pool.blocked_until:", "if False:",
             "throttle block ignored"),
    Mutation("Q07", Q, "        with self._lock:\n            pool = self._active_pool(provider, account, at)\n            if pool.blocked_until",
             "        if True:\n            pool = self._active_pool(provider, account, at)\n            if pool.blocked_until",
             "reserve not serialized"),
    Mutation("Q09", Q, 'if pool.headroom("requests", at) < 1 or pool.headroom("tokens", at) < tokens:',
             'if pool.headroom("requests", at) < 1:', "token window not enforced"),
    Mutation("Q10", Q, "if current != window:", "if False:", "conflicting active declaration accepted"),
    Mutation("Q12", Q, "        if self._journal is not None:\n            self._journal(event)\n        self._apply(event)",
             "        self._apply(event)\n        if self._journal is not None:\n            self._journal(event)",
             "state applied before the journal accepts the event"),
    Mutation("Q14", Q, "or window.resets_at.tzinfo is None or window.resets_at <= at", "False",
             "naive or past reset accepted"),
    Mutation("M01", M, 'if data[:8] != b"\\x89PNG\\r\\n\\x1a\\n" or data[12:16] != b"IHDR":', "if False:",
             "PNG signature not checked"),
    Mutation("M02", M, "if not (0 < width <= _MAX_DIMENSION and 0 < height <= _MAX_DIMENSION):", "if False:",
             "image dimensions not bounded"),
    Mutation("M03", M, 'if boxes[0][0] != b"ftyp":', "if False:", "MP4 without ftyp accepted"),
    Mutation("M04", M, "    if timescale == 0:\n        raise MediaError", "    if False:\n        raise MediaError",
             "zero timescale accepted"),
    Mutation("R01", M, "    if not movie:\n", "    if movie is None:\n", "zero MP4 duration accepted"),
    Mutation("R02", M, "return timescale, (None if duration == unknown else duration)", "return timescale, duration",
             "undefined (all-ones) MP4 duration accepted"),
    Mutation("R03", M, 'if any(kind == b"moof" for kind, _, _ in boxes):', "if False:",
             "movie fragments accepted"),
    Mutation("R04", M, 'if any(kind == b"mvex" for kind, _, _ in children):', "if False:",
             "fragmented movie header accepted"),
    Mutation("R05", P, "VIDEO_METADATA_ALLOWANCE_PER_SECOND = 28", "VIDEO_METADATA_ALLOWANCE_PER_SECOND = 0",
             "video rate without metadata allowance"),
    Mutation("R06", P, "crop = max(1, math.floor(min(width, height) / 1.5))", "crop = 768",
             "image tiles ignore the documented crop unit"),
    Mutation("R07", E, 'status = "peer" if row["ad_source"] == "peer" else "owned" if ref in used else "referenced"',
             'status = "owned" if ref in used else "referenced"', "peer ads not distinguished"),
    Mutation("R08", E, 'resolver.ads(cited["ad"], {row["ad_id"] for row in eligible + limits})',
             'resolver.ads(cited["ad"], {row["ad_id"] for row in deliveries + limits})',
             "ad ownership uses deliveries after the cutoff"),
    Mutation("R09", E, 'visible = [d for d in deliveries if date.fromisoformat(d["delivery_date"]) <= self.cutoff]',
             "visible = deliveries", "scope affiliation uses future deliveries"),
    Mutation("R10", E, 'published = [row for row in assignments if date.fromisoformat(row["reported_on"]) <= self.cutoff]',
             "published = assignments", "comparison status uses future assignments"),
    Mutation("R11", E, '                          if date.fromisoformat(row["delivery_date"]) <= self.cutoff]',
             "                          ]", "comparison affiliation uses future deliveries"),
    Mutation("R12", E, 'reason = f"{excluded_reasons[delivery]}_delivery"', 'reason = "after_cutoff_delivery"',
             "arm exclusion reason mislabelled"),
    Mutation("R13", E, "            if ident in cited:\n                self.mark(\"delivery\"",
             "            if True:\n                self.mark(\"delivery\"", "uncited deliveries reported as citations"),
    Mutation("R14", Q, "ceilings += [item.ceiling for item in self.observations[kind] if at < item.expires_at]",
             "ceilings += []", "header observations ignored"),
    Mutation("R15", Q, "ceilings += [item.ceiling for item in self.observations[kind] if at < item.expires_at]",
             "ceilings += [item.ceiling for item in self.observations[kind]]", "header observations never expire"),
    Mutation("R16", Q, "kept = {item for item in self.observations[kind] if at < item.expires_at} | {observation}",
             "kept = {observation}", "new header erases older restrictions"),
    Mutation("R17", Q, "             if not any(other != item and other.ceiling <= item.ceiling and other.expires_at >= item.expires_at\n                        for other in kept)),",
             "             if True),", "implied observations kept (performance only)"),
    Mutation("R18", P, "            sock.settimeout(share)", "            sock.settimeout(share * 3)",
             "each address gets more than its share"),
    Mutation("R19", P, "        self._deadline.track(tls)\n", "\n", "TLS socket not stopped at the deadline"),
    Mutation("R20", P, "        tls.settimeout(self._deadline.remaining())", "        tls.settimeout(None)",
             "TLS handshake timeout removed (watchdog remains)"),
    Mutation("R21", P, "outcome = _send_once(route, request, min(timeout, left), send)",
             "outcome = _send_once(route, request, timeout, send)", "attempt ignores the operation deadline"),
    Mutation("R22", P, "            if delay >= time_left():", "            if False:", "retry wait passes the deadline"),
    Mutation("R23", P, "            if left <= 0:", "            if False:", "attempt starts after the deadline"),
    Mutation("R24", P, "token_reservation, debited))", "token_reservation, None))", "debit not recorded on the attempt"),
    Mutation("R25", P, "        if deadline.expired.is_set() or time.monotonic() >= deadline.end:",
             "        if deadline.expired.is_set():", "late connect failure not reported as a timeout"),
    # Round 4: published arms, comparison ownership, TLS cleanup, address shares, MP4 structure,
    # labelled windows and the bootstrap probe.
    Mutation("S01", E, 'published_arms = {row["delivery_id"] for rows in cited_comparisons.values() for row in rows}',
             'published_arms = {row["delivery_id"] for row in select("ab_tests", "comparison_id", set(cited_comparisons))}',
             "future assignments bring arm deliveries in"),
    Mutation("S02", E, '"owned" if visible_arms <= owned_deliveries else "referenced"', '"referenced"',
             "owned comparison labelled referenced"),
    Mutation("S03", P, "            tls.close()  # wrap_socket took over", "            pass  # wrap_socket took over",
             "failed handshake leaves the TLS socket open"),
    Mutation("S04", P, "share = deadline.remaining() / (len(addresses) - index)", "share = deadline.remaining()",
             "first address may use the whole deadline"),
    Mutation("S05", M, "if size < header or index + size > end:", "if size < header:", "overrunning box accepted"),
    Mutation("S06", M, '        if index + 8 > end:\n            raise MediaError("MP4 box header is truncated")',
             "        if index + 8 > end:\n            break", "truncated trailing box header accepted"),
    Mutation("S07", M, "seconds += [track / movie_scale, media / media_scale]", "seconds += []",
             "track durations ignored"),
    Mutation("S08", M, "    if not tracks:\n        raise MediaError", "    if False:\n        raise MediaError",
             "movie without tracks accepted"),
    Mutation("S09", Q, "ceilings = [self.window_ceilings[name] for name, window in self.windows.items() if window.kind == kind]",
             "ceilings = [next(self.window_ceilings[n] for n, w in self.windows.items() if w.kind == kind)]",
             "only the first window of a kind enforced"),
    Mutation("S10", Q, "pool.window_ceilings[label] = pool.consumed[window_kind] + remaining",
             "pool.window_ceilings[label] = remaining", "re-declared window ignores consumption so far"),
    Mutation("S11", Q, "if len({window.name for window in windows}) != len(windows):", "if False:",
             "duplicate window labels accepted"),
    Mutation("S12", Q, "max(resets, default=at)", "min(resets, default=at)",
             "unparsed header expires with the earliest window"),
    Mutation("S13", P, '    headers["User-Agent"] = USER_AGENT', "    pass", "requests sent without a User-Agent"),
    Mutation("S14", P, "while len(attempts) < max_attempts:", "while len(attempts) < _MAX_ATTEMPTS:",
             "single-attempt mode retries"),
]

if __name__ == "__main__":
    raise SystemExit(main(CURRENT))
