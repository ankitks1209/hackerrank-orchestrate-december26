import csv
import json
import socket as _socket
import sqlite3
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DATASET = Path(__file__).resolve().parents[2] / "dataset"


class EvidenceTests(unittest.TestCase):
    def test_source_cutoff_preserves_pending_and_excludes_future(self):
        from evidence import load_case, read_database

        path = DATASET / "sample_marketing_requests.csv"
        evidence = load_case("case_01", dataset_dir=DATASET, request_csv=path)
        rows = evidence.records
        self.assertEqual(evidence.request["as_of"], "2026-06-05")
        self.assertIn("campaign_03", evidence.brief)
        self.assertEqual(
            {r["scope_id"] for r in rows["case_scopes"]}, {"scope_110", "scope_29"}
        )
        reports = {r["report_id"]: r for r in rows["secondary_reports"]}
        self.assertIsNone(reports["secondary-report_04"]["numerator"])
        self.assertNotIn("secondary-report_05", reports)
        self.assertIn(("secondary_reports", "secondary-report_05", "after_cutoff"), evidence.exclusions)
        self.assertEqual({r["arm_id"] for r in rows["ab_tests"] if r["comparison_id"] == "ab-test_01"},
                         {"arm_01", "arm_02"})
        self.assertIn("ad-limit_01", {r["limit_id"] for r in rows["ad_limits"]})
        # Probe writes against a copy so a broken build cannot alter the kickoff inputs.
        with read_database(dataset_copy(self), "case_scopes") as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("CREATE TABLE should_fail (id INTEGER)")

    def test_source_cutoff_later_snapshot_supersedes_pending(self):
        from evidence import load_case

        with (DATASET / "sample_marketing_requests.csv").open(newline="") as file:
            request = next(row for row in csv.DictReader(file) if row["case_id"] == "case_01")
        request["as_of"] = "2026-06-08"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "request.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(request))
                writer.writeheader()
                writer.writerow(request)
            evidence = load_case("case_01", dataset_dir=DATASET, request_csv=path)
        reports = {r["report_id"]: r for r in evidence.records["secondary_reports"]}
        self.assertEqual(reports["secondary-report_05"]["numerator"], 0)
        self.assertNotIn("secondary-report_04", reports)
        self.assertIn(("secondary_reports", "secondary-report_04", "superseded"), evidence.exclusions)


class ReferencedDeliveryTests(unittest.TestCase):
    """Explicit delivery references outside the case-owned scopes."""

    @staticmethod
    def request_file(directory, case_id, **changes):
        with (DATASET / "marketing_requests.csv").open(encoding="utf-8", newline="") as file:
            request = next(row for row in csv.DictReader(file) if row["case_id"] == case_id)
        request.update(changes)
        path = Path(directory) / "request.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(request))
            writer.writeheader()
            writer.writerow(request)
        return path

    def test_peer_delivery_reference_is_loaded_with_its_evidence(self):
        from evidence import load_case

        evidence = load_case("case_68", dataset_dir=DATASET,
                             request_csv=DATASET / "marketing_requests.csv")
        referenced = {r["delivery_id"]: r for r in evidence.records["referenced_deliveries"]}
        self.assertEqual(set(referenced), {"delivery_1977"})
        self.assertEqual(referenced["delivery_1977"]["scope_id"], "scope_1091")
        self.assertIn("scope_1091", {r["scope_id"] for r in evidence.records["referenced_scopes"]})
        ads = {r["ad_id"]: r for r in evidence.records["ads"]}
        self.assertEqual(ads["ad_95"]["ad_source"], "peer")
        self.assertNotIn("delivery_1977", {r["delivery_id"] for r in evidence.records["delivery_report"]})
        self.assertNotIn("scope_1091", {r["scope_id"] for r in evidence.records["case_scopes"]})

    def test_every_scored_delivery_reference_is_visible_to_its_case(self):
        import re
        from evidence import load_case

        path = DATASET / "marketing_requests.csv"
        with path.open(encoding="utf-8", newline="") as file:
            requests = list(csv.DictReader(file))
        peer_cases = 0
        for request in requests:
            references = set(re.findall(r"\bdelivery_\d+\b", request["question"]))
            if not references:
                continue
            evidence = load_case(request["case_id"], dataset_dir=DATASET, request_csv=path)
            loaded = {r["delivery_id"] for key in ("delivery_report", "referenced_deliveries")
                      for r in evidence.records[key]}
            with self.subTest(case=request["case_id"]):
                self.assertTrue(references <= loaded, references - loaded)
            peer_cases += bool(references & {r["delivery_id"]
                                             for r in evidence.records["referenced_deliveries"]})
        self.assertEqual(peer_cases, 17)

    def test_reference_after_cutoff_or_from_another_campaign_is_excluded(self):
        from evidence import load_case

        with TemporaryDirectory() as temp:
            early = self.request_file(temp, "case_68", as_of="2026-01-01")
            evidence = load_case("case_68", dataset_dir=DATASET, request_csv=early)
            self.assertEqual(evidence.records["referenced_deliveries"], [])
            self.assertIn(("delivery_report", "delivery_1977", "after_cutoff"), evidence.exclusions)
        with TemporaryDirectory() as temp:
            other = self.request_file(temp, "case_68", question="Use delivery_2014 as the reference.")
            evidence = load_case("case_68", dataset_dir=DATASET, request_csv=other)
            self.assertEqual(evidence.records["referenced_deliveries"], [])
            self.assertIn(("delivery_report", "delivery_2014", "other_campaign"), evidence.exclusions)
        with TemporaryDirectory() as temp:
            unknown = self.request_file(temp, "case_68", question="Use delivery_999999 as the reference.")
            evidence = load_case("case_68", dataset_dir=DATASET, request_csv=unknown)
            self.assertIn(("delivery_report", "delivery_999999", "unknown"), evidence.exclusions)


def png_bytes(width=2, height=2):
    """A complete, valid RGB PNG of the given size."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b""))


def mp4_bytes(seconds=3, timescale=1000):
    """A structurally complete MP4 header: ftyp, then moov with mvhd and one track."""
    return mp4_custom(seconds * timescale, timescale=timescale)


class ProviderFixture(unittest.TestCase):
    model = "openai/gpt-oss-20b"

    def setUp(self):
        from providers import FreeRoute

        self.now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        self.clock = [self.now]
        self.calls = []
        self.delays = []
        self.ledger = self.make_ledger()
        self.route = FreeRoute("groq", self.model, "fixture-key", True, "fixture-account")

    def make_ledger(self, requests=10, tokens=100_000, accounts=("fixture-account", "other-account"),
                    resets_in=timedelta(hours=1)):
        from quota import QuotaLedger, QuotaWindow

        ledger = QuotaLedger()
        windows = (QuotaWindow("requests", requests, self.now + resets_in),
                   QuotaWindow("tokens", tokens, self.now + resets_in))
        for provider in ("groq", "gemini"):
            for account in accounts:
                ledger.declare(provider, account, windows, at=self.now)
        return ledger

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.clock[0] += timedelta(seconds=seconds)

    def sender(self, responses):
        outcomes = iter(responses)

        def send(request, timeout):
            self.calls.append(request)
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return send

    def run_route(self, responses, routes=None, image=None, ledger=None, text="Read the source", **options):
        from providers import run_operation

        options.setdefault("token_reservation", 3000 if image else 200)
        return run_operation("m1-test", text, routes or [self.route], ledger=ledger or self.ledger,
                             max_tokens=50, image=image, send=self.sender(responses),
                             now=lambda: self.clock[0], sleep=self.sleep, **options)

    def success(self, model=None, headers=None, content='{"ok": true}'):
        from providers import WireResponse

        return WireResponse(200, headers or {}, {
            "model": model or self.model, "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        })


class ProviderTests(ProviderFixture):
    def test_provider_limits_timeout_throttle_and_cross_route_budget(self):
        from providers import FreeRoute, WireResponse

        fallback = FreeRoute("groq", "free-fallback", "other-fixture-key", True, "other-account")
        success = WireResponse(200, {}, {
            "model": "free-fallback", "choices": [{"message": {"content": '{"value": 1}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5},
        })
        run = self.run_route([
            TimeoutError(), WireResponse(429, {"retry-after": "30"}, {}), success,
        ], [self.route, fallback])
        self.assertEqual(run.value, {"value": 1})
        self.assertEqual([r.kind for r in run.attempts], ["timeout", "throttled", "ok"])
        self.assertEqual(run.attempts[0].usage.status, "unknown")
        self.assertEqual(run.attempts[-1].usage.input_tokens, 11)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(delay <= 2 for delay in self.delays))

    def test_provider_limits_stops_permanent_and_never_exceeds_three(self):
        from providers import WireResponse

        run = self.run_route([WireResponse(401, {}, {"error": "fixture-key"})])
        self.assertEqual(run.failure, "authentication")
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("fixture-key", repr(run))
        self.calls.clear()
        run = self.run_route([TimeoutError(), TimeoutError(), TimeoutError()])
        self.assertEqual(run.failure, "timeout")
        self.assertEqual(len(self.calls), 3)

    def test_provider_limits_rejects_expired_unattested_or_insufficient_quota(self):
        from dataclasses import replace
        from quota import QuotaLedger, QuotaWindow

        stale = QuotaLedger()
        stale.declare("groq", "fixture-account", (QuotaWindow("requests", 10, self.now),
                                                  QuotaWindow("tokens", 1000, self.now)),
                      at=self.now - timedelta(hours=1))
        for ledger, route in ((stale, self.route), (self.make_ledger(requests=0), self.route),
                              (self.make_ledger(tokens=10), self.route),
                              (self.ledger, replace(self.route, free_tier_asserted=False))):
            with self.subTest(route=route):
                self.assertEqual(self.run_route([], [route], ledger=ledger).failure, "no_qualified_route")
        self.assertEqual(self.calls, [])

    def test_provider_limits_media_and_structured_response_validation(self):
        from providers import FreeRoute, WireResponse

        route = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        response = WireResponse(200, {}, {
            "modelVersion": "test-media-model", "candidates": [
                {"content": {"parts": [{"text": '{"color": "red"}'}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4},
        })
        run = self.run_route([response], [route], image=("image/png", png_bytes()))
        self.assertEqual(run.value, {"color": "red"})
        payload = json.loads(self.calls[0].data)
        self.assertEqual(payload["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png")
        run = self.run_route([WireResponse(200, {}, {
            "model": self.model, "choices": [{"message": {"content": "[1]"}}],
        })])
        self.assertEqual(run.failure, "invalid_response")

    def test_provider_limits_video_and_gemini_reasoning_usage(self):
        from providers import FreeRoute, WireResponse

        route = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        response = WireResponse(200, {}, {
            "modelVersion": "test-media-model", "candidates": [
                {"content": {"parts": [{"text": '{"visible": true}'}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "thoughtsTokenCount": 6},
        })
        run = self.run_route([response], [route], image=("video/mp4", mp4_bytes()))
        self.assertEqual(run.value, {"visible": True})
        self.assertEqual(run.attempts[-1].usage.output_tokens, 10)

    def test_provider_limits_long_throttle_blocks_same_credential(self):
        from dataclasses import replace
        from providers import WireResponse

        alias = replace(self.route, model="second-model")
        run = self.run_route([WireResponse(429, {"retry-after": "60"}, {})], [self.route, alias])
        self.assertEqual(run.failure, "throttled")
        self.assertEqual(len(self.calls), 1)


class ProviderRegressionTests(ProviderFixture):
    """Regressions for the independent M1 review findings."""

    # P1: quota is enforced per provider account, not per credential.
    def test_quota_second_key_of_same_account_is_blocked_after_long_throttle(self):
        from dataclasses import replace
        from providers import WireResponse

        sibling = replace(self.route, api_key="sibling-fixture-key")
        run = self.run_route([WireResponse(429, {"retry-after": "60"}, {}), self.success()],
                             [self.route, sibling])
        self.assertEqual((run.failure, len(self.calls)), ("throttled", 1))
        self.calls.clear()
        self.clock[0] += timedelta(seconds=60)
        other = replace(self.route, api_key="other-fixture-key", account="other-account")
        run = self.run_route([WireResponse(429, {"retry-after": "60"}, {}), self.success()],
                             [self.route, other])
        self.assertEqual((run.failure, len(self.calls)), (None, 2))

    def test_quota_request_window_is_shared_by_credentials_of_one_account(self):
        from dataclasses import replace

        sibling = replace(self.route, api_key="sibling-fixture-key")
        run = self.run_route([TimeoutError()] * 3, [self.route, sibling], ledger=self.make_ledger(requests=2))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(run.attempts), 2)
        self.calls.clear()
        other = replace(sibling, account="other-account")
        self.run_route([TimeoutError()] * 3, [self.route, other], ledger=self.make_ledger(requests=2))
        self.assertEqual(len(self.calls), 3)

    def test_quota_response_headers_reconcile_before_a_retry(self):
        from providers import WireResponse

        for header, value, expected in (
            ("x-ratelimit-remaining-tokens", "10", 1),
            ("x-ratelimit-remaining-requests", "0", 1),
            ("x-ratelimit-remaining-tokens", "5000", 2),
            ("x-ratelimit-remaining-tokens", "not-a-number", 2),
        ):
            with self.subTest(header=header, value=value):
                self.calls.clear()
                self.run_route([WireResponse(503, {header: value}, {}), self.success()],
                               ledger=self.make_ledger())
                self.assertEqual(len(self.calls), expected)

    def test_quota_header_observation_constrains_every_model_of_the_account(self):
        from dataclasses import replace
        from providers import WireResponse

        sibling_model = replace(self.route, model="other-free-model")
        run = self.run_route([WireResponse(503, {"x-ratelimit-remaining-tokens": "10"}, {}),
                              self.success("other-free-model")], [self.route, sibling_model])
        self.assertEqual((run.value, run.failure, len(self.calls)), (None, "transient_http", 1))

    def test_quota_rejects_missing_or_malformed_account_identity(self):
        from dataclasses import replace

        for account in ("", "has space", "line\nbreak", "x" * 129):
            with self.subTest(account=account):
                run = self.run_route([], [replace(self.route, account=account)])
                self.assertEqual(run.failure, "no_qualified_route")
        self.assertEqual(self.calls, [])

    # P2: incomplete bodies are typed, retried within budget and never raised.
    def test_incomplete_response_is_a_typed_bounded_attempt(self):
        from http.client import IncompleteRead

        run = self.run_route([IncompleteRead(b"par", 10), self.success()])
        self.assertEqual([a.kind for a in run.attempts], ["incomplete_response", "ok"])
        self.assertEqual(run.attempts[0].usage.status, "unknown")
        self.calls.clear()
        run = self.run_route([IncompleteRead(b"par", 10)] * 5)
        self.assertEqual((run.failure, len(run.attempts), len(self.calls)), ("incomplete_response", 3, 3))

    def test_truncated_socket_body_is_accounted_end_to_end(self):
        from urllib.request import Request
        from providers import run_operation, send_http

        def handler(request):
            request.send_response(200)
            request.send_header("Content-Length", "100")
            request.end_headers()
            request.wfile.write(b'{"par')

        url = local_server(self, handler)
        run = run_operation("m1-test", "Read", [self.route], ledger=self.ledger, max_tokens=50,
                            token_reservation=200,
                            send=lambda request, timeout: send_http(Request(url), timeout),
                            now=lambda: self.clock[0], sleep=self.sleep)
        self.assertEqual((run.failure, len(run.attempts)), ("incomplete_response", 3))

    # P2: returned model identity and strict Boolean probe validation.
    def test_returned_model_must_match_or_be_a_documented_alias(self):
        from dataclasses import replace

        run = self.run_route([self.success("some-paid-model")])
        self.assertEqual((run.value, run.failure, len(self.calls)), (None, "model_mismatch", 1))
        self.assertEqual(run.attempts[0].actual_model, "some-paid-model")
        self.assertEqual(run.attempts[0].usage.input_tokens, 3)
        self.calls.clear()
        aliased = replace(self.route, aliases=("resolved-model-001",))
        run = self.run_route([self.success("resolved-model-001")], [aliased])
        self.assertEqual(run.value, {"ok": True})

    def test_probe_qualification_is_strict(self):
        from dataclasses import replace
        from providers import Attempt, OperationResult, Usage, probe_qualified

        def result(value, model=self.model, usage=Usage(3, 2)):
            attempt = Attempt("m1-probe:1", "groq", self.route.model, model, "ok", usage, 0.1, {})
            return OperationResult(value, None, (attempt,))

        self.assertTrue(probe_qualified(result({"ok": True}), self.route, media=False))
        for value in ({"ok": 1}, {"ok": 1.0}, {"ok": "true"}, {"ok": True, "extra": 1}, None):
            with self.subTest(value=value):
                self.assertFalse(probe_qualified(result(value), self.route, media=False))
        self.assertFalse(probe_qualified(result({"ok": True}, model="other"), self.route, media=False))
        self.assertFalse(probe_qualified(result({"ok": True}, model=None), self.route, media=False))
        self.assertFalse(probe_qualified(result({"ok": True}, usage=Usage()), self.route, media=False))
        aliased = replace(self.route, aliases=("resolved-model-001",))
        self.assertTrue(probe_qualified(result({"ok": True}, model="resolved-model-001"), aliased, media=False))
        self.assertTrue(probe_qualified(result({"observation": "a red square"}), self.route, media=True))
        self.assertFalse(probe_qualified(result({"observation": "  "}), self.route, media=True))
        self.assertFalse(probe_qualified(result({"observation": 7}), self.route, media=True))

    # P2: malformed credentials never reach a request and never appear in output.
    def test_credential_must_be_printable_ascii_without_whitespace(self):
        from dataclasses import replace

        for key in ("bad\nkey-value", "has space-key", "tab\tkey-value", "short", "k\u00e9y-valu\u00fc12",
                    "x" * 513, ""):
            with self.subTest(key=key.encode("unicode_escape")):
                run = self.run_route([], [replace(self.route, api_key=key)])
                self.assertEqual(run.failure, "no_qualified_route")
                self.assertNotIn(key or "\0", repr(run))
        self.assertEqual(self.calls, [])

    def test_transport_value_error_cannot_expose_the_credential(self):
        secret = "gs" "k_FIXTURE_SECRET_VALUE"
        from dataclasses import replace

        route = replace(self.route, api_key=secret)
        run = self.run_route([ValueError(f"Invalid header value 'Bearer {secret}'")], [route])
        self.assertEqual((run.failure, len(self.calls)), ("invalid_request", 1))
        self.assertNotIn(secret, repr(run))

    def test_probe_command_does_not_echo_a_malformed_credential(self):
        finished = run_probe_command("PROBESECRETVALUE\nTRAILING")
        self.assertEqual(finished.returncode, 1)
        self.assertNotIn("PROBESECRETVALUE", finished.stdout + finished.stderr)
        self.assertIn('"probe_passed": false', finished.stdout)


def local_server(test, handler, method="GET"):
    """Serve `handler(request)` on 127.0.0.1 for one test and return its URL."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from unittest import mock

    class Handler(BaseHTTPRequestHandler):
        def handle_one(self):
            try:
                handler(self)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

        do_GET = do_POST = handle_one

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    test.addCleanup(thread.join, 5)
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    patcher = mock.patch.dict("os.environ", {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"})
    patcher.start()
    test.addCleanup(patcher.stop)
    return f"http://127.0.0.1:{server.server_port}/"


def run_probe_command(secret, *extra):
    import os
    import subprocess

    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ORCHESTRATE_", "GROQ_", "GEMINI_"))}
    env.update(ORCHESTRATE_TEXT_ROUTE="groq", ORCHESTRATE_TEXT_MODEL="fixture-model",
               PYTHONDONTWRITEBYTECODE="1", **{"GROQ_API_" "KEY": secret})
    reset = "2099-01-01T00:00:00+00:00"
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "providers.py"), "text",
         "--confirm-free", "--account", "fixture-account", "--token-reservation", "500",
         "--window", f"requests,10,{reset}", "--window", f"tokens,1000,{reset}", *extra],
        env=env, capture_output=True, text=True, timeout=30)


class ProviderQuotaSharingTests(ProviderFixture):
    """One ledger is shared across operations, credentials and models of an account."""

    def test_quota_sequential_operations_share_one_account_budget(self):
        ledger = self.make_ledger(requests=10)
        results = [self.run_route([self.success()], ledger=ledger) for _ in range(50)]
        self.assertEqual(len(self.calls), 10)
        self.assertEqual(sum(result.value is not None for result in results), 10)
        refused = results[-1]
        self.assertEqual((refused.failure, refused.attempts), ("no_qualified_route", ()))
        self.assertEqual(refused.skipped, (("groq", self.model, "quota_exhausted"),))

    def test_quota_concurrent_operations_never_oversubscribe(self):
        import threading
        from providers import run_operation

        ledger = self.make_ledger(requests=5)
        release = threading.Event()
        lock = threading.Lock()
        dispatched = []

        def send(request, timeout):
            with lock:
                dispatched.append(request)
            release.wait(10)
            return self.success()

        results = []

        def operation(index):
            results.append(run_operation(f"op-{index}", "Read the source", [self.route], ledger=ledger,
                                         max_tokens=50, token_reservation=200, send=send,
                                         now=lambda: self.now, sleep=lambda seconds: None))

        threads = [threading.Thread(target=operation, args=(index,)) for index in range(20)]
        for thread in threads:
            thread.start()
        for _ in range(200):
            if sum(not t.is_alive() for t in threads) == 15:
                break
            threading.Event().wait(0.01)
        release.set()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len(dispatched), 5)
        self.assertEqual(sum(result.value is not None for result in results), 5)

    def test_quota_credentials_and_models_of_one_account_share_the_budget(self):
        from dataclasses import replace

        ledger = self.make_ledger(requests=3)
        routes = [self.route, replace(self.route, api_key="second-fixture-key"),
                  replace(self.route, model="other-free-model", api_key="third-fixture-key")]
        for route in routes * 2:
            self.run_route([self.success(route.model)], [route], ledger=ledger)
        self.assertEqual(len(self.calls), 3)

    def test_quota_unknown_usage_charges_the_reservation_and_measured_usage_its_total(self):
        ledger = self.make_ledger(tokens=10_000)
        self.run_route([TimeoutError(), self.success()], ledger=ledger, token_reservation=1000)
        self.assertEqual(ledger.headroom("groq", "fixture-account", at=self.clock[0]),
                         {"requests": 8, "tokens": 10_000 - 1000 - 5})

    def test_quota_exhaustion_stops_retries_within_an_operation(self):
        run = self.run_route([TimeoutError()] * 3, ledger=self.make_ledger(tokens=450))
        self.assertEqual((len(self.calls), run.failure), (2, "timeout"))
        self.assertEqual(run.skipped, (("groq", self.model, "quota_exhausted"),))

    def test_quota_window_reset_boundary_stops_dispatch(self):
        ledger = self.make_ledger(resets_in=timedelta(seconds=0.3))
        run = self.run_route([TimeoutError()] * 3, ledger=ledger)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(run.skipped, (("groq", self.model, "quota_expired"),))

    def test_quota_long_throttle_blocks_later_operations_until_it_expires(self):
        from dataclasses import replace
        from providers import WireResponse

        self.run_route([WireResponse(429, {"retry-after": "60"}, {})])
        sibling = replace(self.route, api_key="sibling-fixture-key")
        blocked = self.run_route([self.success()], [sibling])
        self.assertEqual((blocked.failure, blocked.skipped),
                         ("no_qualified_route", (("groq", self.model, "throttled"),)))
        self.clock[0] += timedelta(seconds=60)
        self.assertEqual(self.run_route([self.success()], [sibling]).value, {"ok": True})
        self.assertEqual(len(self.calls), 2)

    def test_quota_throttle_without_hint_blocks_for_the_documented_fallback(self):
        from providers import WireResponse, THROTTLE_FALLBACK_SECONDS

        self.run_route([WireResponse(429, {}, {})])
        self.clock[0] += timedelta(seconds=THROTTLE_FALLBACK_SECONDS - 1)
        self.assertEqual(self.run_route([self.success()]).skipped, (("groq", self.model, "throttled"),))
        self.clock[0] += timedelta(seconds=1)
        self.assertEqual(self.run_route([self.success()]).value, {"ok": True})


class QuotaLedgerTests(unittest.TestCase):
    """Shared, conservative quota accounting for one provider account."""

    def setUp(self):
        from quota import QuotaLedger, QuotaWindow

        self.at = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
        self.windows = (QuotaWindow("requests", 3, self.at + timedelta(hours=1)),
                        QuotaWindow("tokens", 1000, self.at + timedelta(minutes=1)))
        self.ledger = QuotaLedger()
        self.ledger.declare("groq", "acct", self.windows, at=self.at)

    def reason(self, call):
        from quota import QuotaUnavailable

        with self.assertRaises(QuotaUnavailable) as raised:
            call()
        return raised.exception.reason

    def test_quota_ledger_reserves_requests_and_tokens_atomically(self):
        first = self.ledger.reserve("groq", "acct", 400, at=self.at)
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at), {"requests": 2, "tokens": 600})
        self.ledger.reserve("groq", "acct", 400, at=self.at)
        self.assertEqual(self.reason(lambda: self.ledger.reserve("groq", "acct", 400, at=self.at)),
                         "quota_exhausted")
        self.ledger.settle(first, used_tokens=50, headers={}, at=self.at)
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at), {"requests": 1, "tokens": 550})

    def test_quota_ledger_charges_measured_usage_or_the_reservation_when_unknown(self):
        for used, charged in ((120, 120), (500, 500), (None, 300)):
            with self.subTest(used=used):
                from quota import QuotaLedger

                ledger = QuotaLedger()
                ledger.declare("groq", "acct", self.windows, at=self.at)
                ledger.settle(ledger.reserve("groq", "acct", 300, at=self.at),
                              used_tokens=used, headers={}, at=self.at)
                self.assertEqual(ledger.headroom("groq", "acct", at=self.at),
                                 {"requests": 2, "tokens": 1000 - charged})

    def test_quota_ledger_requires_declared_active_windows(self):
        from dataclasses import replace

        self.assertEqual(self.reason(lambda: self.ledger.reserve("groq", "other", 1, at=self.at)),
                         "quota_undeclared")
        boundary = self.at + timedelta(minutes=1)
        self.ledger.reserve("groq", "acct", 1, at=boundary - timedelta(microseconds=1))
        self.assertEqual(self.reason(lambda: self.ledger.reserve("groq", "acct", 1, at=boundary)),
                         "quota_expired")
        tokens = replace(self.windows[1], remaining=50, resets_at=boundary + timedelta(minutes=1))
        self.ledger.declare("groq", "acct", (self.windows[0], tokens), at=boundary)
        # The reservation made before the reset is still in flight and counts against both windows.
        self.assertEqual(self.ledger.headroom("groq", "acct", at=boundary), {"requests": 2, "tokens": 49})

    def test_quota_ledger_rejects_conflicting_or_invalid_declarations(self):
        from dataclasses import replace
        from quota import QuotaWindow

        self.ledger.declare("groq", "acct", self.windows, at=self.at)
        with self.assertRaises(ValueError):
            self.ledger.declare("groq", "acct", (replace(self.windows[0], remaining=99), self.windows[1]),
                                at=self.at)
        later = self.at + timedelta(hours=2)
        for windows in (
            (self.windows[0],),
            (QuotaWindow("requests", True, later), QuotaWindow("tokens", 5, later)),
            (QuotaWindow("requests", -1, later), QuotaWindow("tokens", 5, later)),
            (QuotaWindow("requests", 1, later.replace(tzinfo=None)), QuotaWindow("tokens", 5, later)),
            (QuotaWindow("requests", 1, self.at), QuotaWindow("tokens", 5, later)),
            (QuotaWindow("requests", 1, later), QuotaWindow("bytes", 5, later)),
        ):
            with self.subTest(windows=windows):
                with self.assertRaises(ValueError):
                    self.ledger.declare("groq", "new", windows, at=self.at)

    def test_quota_ledger_fresh_headers_only_tighten_until_their_reset(self):
        reservation = self.ledger.reserve("groq", "acct", 100, at=self.at)
        self.ledger.settle(reservation, used_tokens=10, at=self.at, headers={
            "x-ratelimit-remaining-tokens": "150", "x-ratelimit-reset-tokens": "2.5s",
            "x-ratelimit-remaining-requests": "999"})
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at), {"requests": 2, "tokens": 150})
        second = self.ledger.reserve("groq", "acct", 100, at=self.at)
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at)["tokens"], 50)
        self.ledger.settle(second, used_tokens=None, headers={}, at=self.at)
        later = self.at + timedelta(seconds=2.5)
        self.assertEqual(self.ledger.headroom("groq", "acct", at=later), {"requests": 1, "tokens": 890})

    def test_quota_ledger_unparsed_header_reset_lasts_until_window_reset(self):
        for headers in ({"x-ratelimit-remaining-tokens": "40"},
                        {"x-ratelimit-remaining-tokens": "40", "x-ratelimit-reset-tokens": "soon"}):
            with self.subTest(headers=headers):
                from quota import QuotaLedger

                ledger = QuotaLedger()
                ledger.declare("groq", "acct", self.windows, at=self.at)
                ledger.settle(ledger.reserve("groq", "acct", 10, at=self.at), used_tokens=10,
                              headers=headers, at=self.at)
                almost = self.at + timedelta(seconds=59)
                self.assertEqual(ledger.headroom("groq", "acct", at=almost)["tokens"], 40)

    def test_quota_ledger_ignores_malformed_quota_headers(self):
        self.ledger.settle(self.ledger.reserve("groq", "acct", 10, at=self.at), used_tokens=10, at=self.at,
                           headers={"x-ratelimit-remaining-tokens": "-5",
                                    "x-ratelimit-remaining-requests": "1e3"})
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at), {"requests": 2, "tokens": 990})

    def test_quota_ledger_throttle_blocks_the_account_until_it_expires(self):
        self.ledger.settle(self.ledger.reserve("groq", "acct", 10, at=self.at), used_tokens=None,
                           headers={}, at=self.at, throttle_seconds=30)
        self.assertEqual(self.reason(lambda: self.ledger.reserve("groq", "acct", 1, at=self.at)), "throttled")
        self.ledger.reserve("groq", "acct", 1, at=self.at + timedelta(seconds=30))

    def test_quota_ledger_rejects_double_settlement_and_bad_amounts(self):
        reservation = self.ledger.reserve("groq", "acct", 10, at=self.at)
        self.ledger.settle(reservation, used_tokens=1, headers={}, at=self.at)
        with self.assertRaises(ValueError):
            self.ledger.settle(reservation, used_tokens=1, headers={}, at=self.at)
        for tokens in (0, -1, True, 1.5):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    self.ledger.reserve("groq", "acct", tokens, at=self.at)

    def test_quota_ledger_concurrent_reservations_never_oversubscribe(self):
        import threading
        from quota import QuotaLedger, QuotaUnavailable, QuotaWindow

        ledger = QuotaLedger()
        reset = self.at + timedelta(hours=1)
        ledger.declare("groq", "acct", (QuotaWindow("requests", 10, reset),
                                        QuotaWindow("tokens", 10_000, reset)), at=self.at)
        start = threading.Barrier(32)
        granted, refused = [], []

        def worker():
            start.wait()
            try:
                granted.append(ledger.reserve("groq", "acct", 100, at=self.at))
            except QuotaUnavailable:
                refused.append(1)

        threads = [threading.Thread(target=worker) for _ in range(32)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual((len(granted), len(refused)), (10, 22))
        self.assertEqual(len({r.reservation_id for r in granted}), 10)

    def test_quota_ledger_journal_replays_the_same_state(self):
        from quota import QuotaLedger

        events = []
        ledger = QuotaLedger(journal=events.append)
        ledger.declare("groq", "acct", self.windows, at=self.at)
        done = ledger.reserve("groq", "acct", 200, at=self.at)
        ledger.reserve("groq", "acct", 100, at=self.at)  # still in flight
        ledger.settle(done, used_tokens=250, at=self.at, throttle_seconds=5,
                      headers={"x-ratelimit-remaining-tokens": "600", "x-ratelimit-reset-tokens": "9s"})
        stored = [json.loads(json.dumps(event)) for event in events]
        replayed = QuotaLedger.replay(stored)
        for at in (self.at, self.at + timedelta(seconds=5), self.at + timedelta(seconds=9)):
            with self.subTest(at=at):
                self.assertEqual(replayed.headroom("groq", "acct", at=at),
                                 ledger.headroom("groq", "acct", at=at))
        self.assertEqual(self.reason(lambda: replayed.reserve("groq", "acct", 1, at=self.at)), "throttled")

    def test_quota_ledger_journal_failure_leaves_state_unchanged(self):
        from quota import QuotaLedger

        def failing(event):
            if event["type"] == "reserve":
                raise OSError("disk full")

        ledger = QuotaLedger(journal=failing)
        ledger.declare("groq", "acct", self.windows, at=self.at)
        with self.assertRaises(OSError):
            ledger.reserve("groq", "acct", 100, at=self.at)
        self.assertEqual(ledger.headroom("groq", "acct", at=self.at), {"requests": 3, "tokens": 1000})


class ReturnedModelTests(ProviderFixture):
    """A successful body counts only when it names the qualified model or a documented alias."""

    def gemini(self, body_model):
        from providers import WireResponse

        body = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2}}
        if body_model is not None:
            body["modelVersion"] = body_model
        return WireResponse(200, {}, body)

    def test_returned_model_missing_or_malformed_is_unverified_for_groq(self):
        from providers import WireResponse

        usage = {"prompt_tokens": 3, "completion_tokens": 2}
        choices = [{"message": {"content": '{"ok": true}'}}]
        for body in ({"choices": choices, "usage": usage},
                     {"model": 123, "choices": choices, "usage": usage},
                     {"model": "paid model!", "choices": choices, "usage": usage},
                     {"model": "a" * 129, "choices": choices, "usage": usage},
                     {"model": "", "choices": choices, "usage": usage}):
            with self.subTest(model=repr(body.get("model"))[:20]):
                self.calls.clear()
                run = self.run_route([WireResponse(200, {}, body)])
                self.assertEqual((run.value, run.failure, len(self.calls)), (None, "model_unverified", 1))
                self.assertIsNone(run.attempts[0].actual_model)
                self.assertEqual(run.attempts[0].usage.input_tokens, 3)

    def test_returned_model_is_checked_for_gemini(self):
        from providers import FreeRoute

        route = FreeRoute("gemini", "gemini-test-flash", "fixture-key", True, "fixture-account")
        for body_model, failure in ((None, "model_unverified"), ("gemini-other", "model_mismatch"),
                                    ("bad model", "model_unverified"), ("gemini-test-flash", None)):
            with self.subTest(model=body_model):
                run = self.run_route([self.gemini(body_model)], [route])
                self.assertEqual(run.failure, failure)
                self.assertEqual(run.value is not None, failure is None)

    def test_returned_model_length_bound_is_inclusive(self):
        from dataclasses import replace

        long_name = "m" * 128
        route = replace(self.route, model=long_name)
        self.assertEqual(self.run_route([self.success(long_name)], [route]).value, {"ok": True})
        self.assertEqual(self.run_route([], [replace(self.route, model="m" * 129)]).failure,
                         "no_qualified_route")

    def test_route_aliases_must_be_valid_identifiers(self):
        from dataclasses import replace

        for aliases in (("bad alias",), ("x" * 129,), (7,)):
            with self.subTest(aliases=aliases):
                run = self.run_route([], [replace(self.route, aliases=aliases)])
                self.assertEqual(run.skipped, (("groq", self.model, "route_rejected"),))


class FreeTierAssertionTests(ProviderFixture):
    def test_free_tier_assertion_must_be_exactly_true(self):
        from dataclasses import replace

        for value in ("false", "true", 1, None, [True]):
            with self.subTest(value=value):
                run = self.run_route([], [replace(self.route, free_tier_asserted=value)])
                self.assertEqual(run.failure, "no_qualified_route")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.run_route([self.success()]).value, {"ok": True})

    def test_probe_output_separates_assertion_probe_and_capacity(self):
        finished = run_probe_command("PROBESECRETVALUE\nTRAILING")
        report = json.loads(finished.stdout)
        self.assertIs(report["probe_passed"], False)
        self.assertEqual(report["free_tier"], "caller_assertion_only")
        self.assertEqual(report["account_capacity"], "caller_declared_windows")
        self.assertNotIn("qualified", report)
        self.assertEqual(report["skipped"], [["groq", "fixture-model", "route_rejected"]])


class RequestDeadlineTests(ProviderFixture):
    """The configured timeout bounds the whole request, not each socket read."""

    def drip_server(self, header_drip=False, count=60, pause=0.05):
        import time as clock

        def handler(request):
            if header_drip:
                request.wfile.write(b"HTTP/1.1 200 OK\r\n")
                for _ in range(count):
                    request.wfile.write(b"X-Pad: 1\r\n")
                    request.wfile.flush()
                    clock.sleep(pause)
                return
            request.send_response(200)
            request.send_header("Content-Length", str(count))
            request.end_headers()
            for _ in range(count):
                request.wfile.write(b" ")
                request.wfile.flush()
                clock.sleep(pause)

        return local_server(self, handler)

    def test_send_http_deadline_bounds_a_slow_body(self):
        import time as clock
        from urllib.request import Request
        from providers import send_http

        url = self.drip_server()
        started = clock.monotonic()
        with self.assertRaises(TimeoutError):
            send_http(Request(url), 0.5)
        self.assertLess(clock.monotonic() - started, 1.5)

    def test_send_http_deadline_bounds_slow_headers(self):
        import time as clock
        from urllib.request import Request
        from providers import send_http

        url = self.drip_server(header_drip=True)
        started = clock.monotonic()
        with self.assertRaises(TimeoutError):
            send_http(Request(url), 0.5)
        self.assertLess(clock.monotonic() - started, 1.5)

    def test_send_http_fast_response_is_unaffected(self):
        from urllib.request import Request
        from providers import send_http

        def handler(request):
            body = b'{"ok": true}'
            request.send_response(200)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)

        response = send_http(Request(local_server(self, handler)), 2.0)
        self.assertEqual((response.status, response.body), (200, {"ok": True}))

    def test_send_http_rejects_an_oversized_body(self):
        from urllib.request import Request
        from providers import send_http, MAX_RESPONSE_BYTES

        def handler(request):
            body = b'{"ok": true}' + b" " * MAX_RESPONSE_BYTES
            request.send_response(200)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)

        response = send_http(Request(local_server(self, handler)), 5.0)
        self.assertEqual(response.status, 200)
        self.assertIsNone(response.body)

    def test_slow_provider_attempts_time_out_are_charged_and_do_not_leak_the_key(self):
        import time as clock
        from dataclasses import replace
        from urllib.request import Request
        from providers import run_operation, send_http

        secret = "gs" "k_DEADLINE_FIXTURE_SECRET"
        url = self.drip_server()
        route = replace(self.route, api_key=secret)
        self.now = datetime.now(timezone.utc)  # this test uses the wall clock
        ledger = self.make_ledger(tokens=10_000)

        def send(request, timeout):
            local = Request(url, data=request.data, headers=dict(request.header_items()), method="POST")
            return send_http(local, timeout)

        started = clock.monotonic()
        run = run_operation("m1-deadline", "Read the source", [route], ledger=ledger, max_tokens=50,
                            token_reservation=1000, timeout=0.3, send=send,
                            now=lambda: datetime.now(timezone.utc), sleep=clock.sleep)
        self.assertLess(clock.monotonic() - started, 3.0)
        self.assertEqual([a.kind for a in run.attempts], ["timeout"] * 3)
        self.assertTrue(all(a.usage.status == "unknown" for a in run.attempts))
        self.assertEqual(ledger.headroom("groq", "fixture-account", at=datetime.now(timezone.utc))["tokens"],
                         7000)
        self.assertNotIn(secret, repr(run))

    def test_timeouts_default_by_payload_and_are_validated(self):
        from providers import FreeRoute, MEDIA_TIMEOUT_SECONDS, TEXT_TIMEOUT_SECONDS

        seen = []
        original = self.sender

        def recording(responses):
            send = original(responses)
            return lambda request, timeout: (seen.append(timeout), send(request, timeout))[1]

        self.sender = recording
        gemini = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        self.run_route([self.success()])
        self.run_route([TimeoutError()] * 3, [gemini], image=("image/png", png_bytes()))
        self.run_route([self.success()], timeout=12.5)
        self.assertEqual(seen, [TEXT_TIMEOUT_SECONDS] + [MEDIA_TIMEOUT_SECONDS] * 3 + [12.5])
        for timeout in (0, -1, 601, "5", True, float("nan")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    self.run_route([], timeout=timeout)


class PayloadLimitTests(ProviderFixture):
    """Inputs are bounded and the token reservation must cover the payload."""

    def test_reservation_must_cover_text_output_and_reasoning(self):
        from providers import minimum_reservation

        text = "é" * 500  # 1000 UTF-8 bytes
        needed = minimum_reservation(text, max_tokens=50)
        self.assertGreaterEqual(needed, 1000 + 50)
        self.assertEqual(minimum_reservation(text, max_tokens=50, reasoning_tokens=200), needed + 200)
        with self.assertRaises(ValueError) as raised:
            self.run_route([], text=text, token_reservation=needed - 1)
        self.assertNotIn("é", str(raised.exception))
        with self.assertRaises(ValueError):
            self.run_route([], text=text, token_reservation=needed + 199, reasoning_tokens=200)
        self.assertEqual(self.run_route([self.success()], text=text, token_reservation=needed).value,
                         {"ok": True})
        self.assertEqual(json.loads(self.calls[0].data)["messages"][0]["content"], text)

    def test_reservation_accounts_for_media_separately(self):
        from providers import minimum_reservation

        small = minimum_reservation("x", max_tokens=10, image=("image/png", png_bytes(2, 2)))
        # A panorama needs more tiles than the per-image ceiling under the documented crop unit.
        large = minimum_reservation("x", max_tokens=10, image=("image/png", png_bytes(6000, 400)))
        short = minimum_reservation("x", max_tokens=10, image=("video/mp4", mp4_bytes(2)))
        long = minimum_reservation("x", max_tokens=10, image=("video/mp4", mp4_bytes(60)))
        text = minimum_reservation("x", max_tokens=10)
        self.assertGreater(small, text)
        self.assertGreater(large, small)
        self.assertGreater(long, short)
        self.assertGreaterEqual(long - text, 60 * 280)

    def test_oversized_malformed_or_unsupported_inputs_are_rejected_before_dispatch(self):
        from providers import FreeRoute, MAX_MEDIA_BYTES, MAX_TEXT_BYTES, MAX_VIDEO_SECONDS

        gemini = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        oversized = png_bytes() + bytes(MAX_MEDIA_BYTES)
        for kwargs in (
            {"text": "x" * (MAX_TEXT_BYTES + 1)},
            {"image": ("image/png", oversized)},
            {"image": ("image/png", b"not a png at all")},
            {"image": ("image/jpeg", png_bytes())},
            {"image": ("video/mp4", b"\x00\x00\x00\x08free")},
            {"image": ("video/mp4", mp4_bytes(MAX_VIDEO_SECONDS + 1))},
            {"image": ("image/gif", b"GIF89a")},
            {"image": ("image/png", "text, not bytes")},
        ):
            with self.subTest(case=next(iter(kwargs))):
                with self.assertRaises(ValueError) as raised:
                    self.run_route([], [gemini], token_reservation=10_000_000, **kwargs)
                self.assertLess(len(str(raised.exception)), 200)
        self.assertEqual(self.calls, [])

    def test_every_supplied_media_file_is_supported(self):
        from providers import MEDIA_TYPES, minimum_reservation

        paths = sorted(p for p in (DATASET / "media").rglob("*") if p.is_file())
        self.assertGreater(len(paths), 80)
        for path in paths:
            with self.subTest(path=path.name):
                bound = minimum_reservation("x", max_tokens=1,
                                            image=(MEDIA_TYPES[path.suffix.lower()], path.read_bytes()))
                self.assertGreater(bound, 258)

    def test_token_bounds_must_be_integers(self):
        for kwargs in ({"max_tokens": 0}, {"max_tokens": 50.0}, {"token_reservation": True},
                       {"reasoning_tokens": -1}, {"reasoning_tokens": 1.5}):
            with self.subTest(kwargs=kwargs):
                from providers import run_operation

                options = {"max_tokens": 50, "token_reservation": 500, **kwargs}
                with self.assertRaises(ValueError):
                    run_operation("bad", "text", [self.route], ledger=self.ledger, send=self.sender([]),
                                  now=lambda: self.now, sleep=self.sleep, **options)


def load_with(case_id, **changes):
    """Load a scored case, optionally with an edited copy of its request row."""
    from evidence import load_case

    if not changes:
        return load_case(case_id, dataset_dir=DATASET, request_csv=DATASET / "marketing_requests.csv")
    with TemporaryDirectory() as temp:
        path = ReferencedDeliveryTests.request_file(temp, case_id, **changes)
        return load_case(case_id, dataset_dir=DATASET, request_csv=path)


class CitationTests(unittest.TestCase):
    """Every identifier the request cites resolves to evidence or an explicit reason."""

    def statuses(self, evidence):
        return {(row["kind"], row["id"]): row["status"] for row in evidence.records["citations"]}

    def test_citations_resolve_each_kind_with_campaign_cutoff_and_ownership_rules(self):
        question = ("Compare delivery_1977, ad_96, ad_01, ad_99999, scope_1092, scope_1093, scope_351, "
                    "scope_1091, scope_01, scope_99999, ab-test_78, ab-test_01 and ab-test_9999.")
        evidence = load_with("case_68", question=question)
        self.assertEqual(self.statuses(evidence), {
            ("delivery", "delivery_1977"): "referenced",
            ("ad", "ad_96"): "referenced", ("ad", "ad_01"): "other_campaign", ("ad", "ad_99999"): "unknown",
            ("scope", "scope_1092"): "owned", ("scope", "scope_1093"): "owned_ineligible",
            ("scope", "scope_351"): "referenced", ("scope", "scope_1091"): "referenced",
            ("scope", "scope_01"): "other_campaign", ("scope", "scope_99999"): "unknown",
            ("comparison", "ab-test_78"): "referenced", ("comparison", "ab-test_01"): "other_campaign",
            ("comparison", "ab-test_9999"): "unknown",
        })
        records = evidence.records
        self.assertNotIn("ad_01", {row["ad_id"] for row in records["ads"]})
        self.assertIn("ad_96", {row["ad_id"] for row in records["ads"]})
        self.assertEqual({row["scope_id"] for row in records["case_scopes"]}, {"scope_1092", "scope_1093"})
        self.assertEqual({row["scope_id"] for row in records["referenced_scopes"]},
                         {"scope_1091", "scope_351"} | {row["scope_id"] for row in records["referenced_deliveries"]
                                                       if row["scope_id"] not in {"scope_1092", "scope_1093"}})
        self.assertIn("ab-test_78", {row["comparison_id"] for row in records["ab_tests"]})
        self.assertNotIn("ab-test_01", {row["comparison_id"] for row in records["ab_tests"]})
        for reason, ident in (("other_campaign", "ad_01"), ("unknown", "ad_99999"),
                              ("other_campaign", "scope_01"), ("unknown", "scope_99999"),
                              ("other_campaign", "ab-test_01"), ("unknown", "ab-test_9999")):
            with self.subTest(ident=ident):
                self.assertTrue(any(e[1] == ident and e[2] == reason for e in evidence.exclusions))

    def test_cited_comparison_brings_its_visible_arm_deliveries_as_evidence_only(self):
        evidence = load_with("case_68", question="What did ab-test_78 establish?")
        arms = [row for row in evidence.records["ab_tests"] if row["comparison_id"] == "ab-test_78"]
        referenced = {row["delivery_id"] for row in evidence.records["referenced_deliveries"]}
        self.assertTrue(arms)
        self.assertTrue({row["delivery_id"] for row in arms} <= referenced)
        owned = {row["delivery_id"] for row in evidence.records["delivery_report"]}
        self.assertFalse(referenced & owned)
        reported = {row["delivery_id"] for row in evidence.records["outcome_reports"]}
        self.assertTrue(referenced & reported)

    def test_citations_respect_the_cutoff(self):
        evidence = load_with("case_68", as_of="2026-09-20",
                             question="Use ab-test_78, delivery_1977 and scope_351.")
        statuses = self.statuses(evidence)
        self.assertEqual(statuses[("comparison", "ab-test_78")], "after_cutoff")
        self.assertEqual(statuses[("delivery", "delivery_1977")], "referenced")
        self.assertFalse(any(row["comparison_id"] == "ab-test_78" for row in evidence.records["ab_tests"]))
        late = [row for row in evidence.records["referenced_deliveries"] if row["delivery_date"] > "2026-09-20"]
        self.assertEqual(late, [])
        evidence = load_with("case_68", as_of="2026-09-01", question="Use delivery_1977.")
        self.assertEqual(self.statuses(evidence)[("delivery", "delivery_1977")], "after_cutoff")

    def test_owned_citations_after_cutoff_are_reported(self):
        evidence = load_with("case_46")
        statuses = self.statuses(evidence)
        self.assertEqual(statuses[("delivery", "delivery_1963")], "owned")
        early = load_with("case_46", as_of="2020-01-01")
        self.assertEqual(self.statuses(early)[("delivery", "delivery_1963")], "after_cutoff")

    def test_every_scored_citation_has_a_status(self):
        import re

        path = DATASET / "marketing_requests.csv"
        with path.open(encoding="utf-8", newline="") as file:
            requests = [row for row in csv.DictReader(file)
                        if re.search(r"\b(?:ad_|delivery_|scope_|ab-test_)\d+\b", row["question"])]
        statuses = {}
        for request in requests:
            evidence = load_with(request["case_id"])
            cited = set(re.findall(r"\b(?:ad_|delivery_|scope_|ab-test_)\d+\b", request["question"]))
            self.assertEqual({row["id"] for row in evidence.records["citations"]}, cited)
            for row in evidence.records["citations"]:
                statuses[row["status"]] = statuses.get(row["status"], 0) + 1
        # 40 deliveries and 72 ads used in the case's own scopes, and 17 peer deliveries.
        self.assertEqual(statuses, {"owned": 40 + 72, "referenced": 17})


class OutcomeDefinitionTests(unittest.TestCase):
    """Snapshots with different measurement definitions are kept apart, not summed or discarded."""

    def series(self, evidence, delivery_id):
        return [group for group in evidence.records["outcome_revisions"] if group["delivery_id"] == delivery_id]

    def test_pending_then_final_definition_change_is_grouped_not_pooled(self):
        evidence = load_with("case_43")
        flat = {row["report_id"] for row in evidence.records["outcome_reports"]}
        self.assertFalse({"outcome-report_1642", "outcome-report_1643"} & flat)
        (group,) = self.series(evidence, "delivery_820")
        self.assertEqual(group["relation"], "definition_changed")
        self.assertEqual(group["report_ids"], ["outcome-report_1642", "outcome-report_1643"])
        self.assertEqual(group["pending_report_ids"], ["outcome-report_1642"])
        snapshots = {row["report_id"]: row for row in group["snapshots"]}
        self.assertIsNone(snapshots["outcome-report_1642"]["count"])
        self.assertEqual(snapshots["outcome-report_1643"]["count"], 20)
        self.assertIn("outcome-report_1639", flat)

    def test_single_visible_definition_stays_in_the_flat_series(self):
        evidence = load_with("case_43", as_of="2026-03-22")
        flat = {row["report_id"]: row for row in evidence.records["outcome_reports"]}
        self.assertIsNone(flat["outcome-report_1642"]["count"])
        self.assertEqual(self.series(evidence, "delivery_820"), [])

    def test_documented_reconciliation_keeps_both_original_counts(self):
        evidence = load_with("case_161")
        (group,) = self.series(evidence, "delivery_649")
        self.assertEqual([row["count"] for row in group["snapshots"]], [90, 83])
        self.assertIn("Seven of the 90", group["snapshots"][1]["measurement_definition"])

    def test_latest_dated_snapshot_is_not_chosen_automatically(self):
        evidence = load_with("case_323")
        (group,) = self.series(evidence, "delivery_1061")
        # 2200 is a signed review that replaces 2197; 5211 is a later dashboard export.
        self.assertEqual(group["report_ids"],
                         ["outcome-report_2197", "outcome-report_2200", "outcome-report_5211"])
        self.assertEqual([row["count"] for row in group["snapshots"]], [23, 13, 27])
        self.assertFalse(any(e[1] in group["report_ids"] for e in evidence.exclusions))
        self.assertIn("Operational dashboard", group["snapshots"][-1]["measurement_definition"])

    def test_flat_outcomes_hold_at_most_one_row_per_series_in_every_case(self):
        for name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
            path = DATASET / name
            with path.open(encoding="utf-8", newline="") as file:
                case_ids = [row["case_id"] for row in csv.DictReader(file)]
            from evidence import load_case

            for case_id in case_ids:
                evidence = load_case(case_id, dataset_dir=DATASET, request_csv=path)
                keys = [(r["delivery_id"], r["event"], r["stage"]) for r in evidence.records["outcome_reports"]]
                grouped = {(g["delivery_id"], g["event"], g["stage"]) for g in evidence.records["outcome_revisions"]}
                with self.subTest(case=case_id):
                    self.assertEqual(len(keys), len(set(keys)))
                    self.assertFalse(set(keys) & grouped)


def dataset_copy(test, statements=(), extra_files=()):
    """An independent temporary copy of every kickoff input, with optional SQL edits."""
    import shutil
    import sqlite3

    temp = TemporaryDirectory()
    test.addCleanup(temp.cleanup)
    root = Path(temp.name) / "dataset"
    shutil.copytree(DATASET, root, symlinks=False)
    from contextlib import closing

    for table, statement, params in statements:
        with closing(sqlite3.connect(root / f"{table}.sqlite")) as db, db:
            db.execute(statement, params)
    for relative, text in extra_files:
        (root / relative).write_text(text, encoding="utf-8")
    return root


class EvidenceCoverageTests(unittest.TestCase):
    """Behaviors that the mutation check showed were not pinned by any test."""

    def test_source_cutoff_ad_limits_keep_distinct_effective_dates_and_hide_later_publications(self):
        evidence = load_with("case_50")
        limits = {row["limit_id"]: row for row in evidence.records["ad_limits"] if row["ad_id"] == "ad_01"}
        self.assertEqual(set(limits), {"ad-limit_09", "ad-limit_10"})
        self.assertIn(("ad_limits", "ad-limit_11", "after_cutoff"), evidence.exclusions)
        self.assertNotIn(("ad_limits", "ad-limit_09", "superseded"), evidence.exclusions)

    def test_source_cutoff_future_comparison_assignments_are_excluded(self):
        evidence = load_with("case_78", as_of="2026-09-23")
        self.assertEqual(evidence.records["ab_tests"], [])
        self.assertIn(("ab_tests", "ab-test_78:arm_01:delivery_1993", "after_cutoff"), evidence.exclusions)
        visible = load_with("case_78")
        self.assertEqual({row["arm_id"] for row in visible.records["ab_tests"]}, {"arm_01", "arm_02"})

    def test_source_cutoff_assignment_outside_the_case_scopes_is_excluded(self):
        from evidence import load_case

        root = dataset_copy(self, [("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    ("ab-test_78", "arm_03", "delivery_01", "fixture", "x", "y", "2026-09-24"))])
        evidence = load_case("case_78", dataset_dir=root, request_csv=root / "marketing_requests.csv")
        self.assertNotIn("delivery_01", {row["delivery_id"] for row in evidence.records["ab_tests"]})
        self.assertIn(("ab_tests", "ab-test_78:arm_03:delivery_01", "out_of_scope_delivery"), evidence.exclusions)

    def test_source_cutoff_secondary_and_video_series_keep_each_distinct_key(self):
        import sqlite3

        for case_id, request_csv, table, delivery, key in (
            ("case_76", "marketing_requests.csv", "secondary_reports", "delivery_850", ("metric", "window_days")),
            ("case_01", "sample_marketing_requests.csv", "video_segment_metrics", "delivery_03",
             ("segment_start_ms", "segment_end_ms")),
        ):
            with self.subTest(table=table):
                from evidence import load_case

                evidence = load_case(case_id, dataset_dir=DATASET, request_csv=DATASET / request_csv)
                as_of = evidence.request["as_of"]
                from contextlib import closing

                with closing(sqlite3.connect(f"file:{(DATASET / f'{table}.sqlite').resolve()}?mode=ro",
                                             uri=True)) as db:
                    expected = {tuple(row) for row in db.execute(
                        f"SELECT {', '.join(key)} FROM {table} WHERE delivery_id = ? AND reported_on <= ?",
                        (delivery, as_of))}
                kept = [tuple(row[k] for k in key) for row in evidence.records[table]
                        if row["delivery_id"] == delivery]
                self.assertGreater(len(expected), 1)
                self.assertEqual(sorted(kept), sorted(expected))

    def test_source_cutoff_later_video_snapshot_supersedes_only_its_own_segment(self):
        from evidence import load_case

        # No supplied delivery has segment snapshots on two dates, so add one to a copy.
        root = dataset_copy(self, [("video_segment_metrics",
                                    "INSERT INTO video_segment_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                    ("video-segment_fixture", "delivery_03", 0, 3000, 1200, 700, 15, "2026-05-29"))])
        evidence = load_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv")
        kept = {row["segment_report_id"] for row in evidence.records["video_segment_metrics"]
                if row["delivery_id"] == "delivery_03"}
        self.assertIn("video-segment_fixture", kept)
        self.assertNotIn("video-segment_01", kept)
        self.assertTrue({"video-segment_02", "video-segment_471"} <= kept)
        self.assertIn(("video_segment_metrics", "video-segment_01", "superseded"), evidence.exclusions)

    def test_ambiguous_campaign_brief_is_rejected(self):
        from evidence import load_case

        brief = (DATASET / "campaign_briefs" / "nike.md").read_text(encoding="utf-8")
        root = dataset_copy(self, extra_files=[("campaign_briefs/duplicate.md", brief)])
        with self.assertRaises(ValueError):
            load_case("case_68", dataset_dir=root, request_csv=root / "marketing_requests.csv")

    def test_dataset_copies_leave_the_kickoff_inputs_untouched(self):
        import hashlib

        before = hashlib.sha256((DATASET / "ab_tests.sqlite").read_bytes()).hexdigest()
        dataset_copy(self, [("ab_tests", "DELETE FROM ab_tests", ())])
        self.assertEqual(hashlib.sha256((DATASET / "ab_tests.sqlite").read_bytes()).hexdigest(), before)


class ResponseValidationTests(ProviderFixture):
    def gemini_route(self, model="test-media-model"):
        from providers import FreeRoute

        return FreeRoute("gemini", model, "fixture-key", True, "fixture-account")

    def gemini(self, parts, finish="STOP", usage=None):
        from providers import WireResponse

        return WireResponse(200, {}, {
            "modelVersion": "test-media-model",
            "candidates": [{"content": {"parts": parts}, "finishReason": finish}],
            "usageMetadata": usage or {"promptTokenCount": 5, "candidatesTokenCount": 2},
        })

    def test_structured_json_must_be_unambiguous_and_finite(self):
        for content in ('{"ok": true, "ok": false}', '{"value": NaN}', '{"value": Infinity}', "[1]", "true"):
            with self.subTest(content=content):
                run = self.run_route([self.success(content=content)])
                self.assertEqual((run.value, run.failure), (None, "invalid_response"))

    def test_truncated_completions_are_rejected_for_both_providers(self):
        from providers import WireResponse

        body = {"model": self.model, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "length"}]}
        self.assertEqual(self.run_route([WireResponse(200, {}, body)]).failure, "invalid_response")
        run = self.run_route([self.gemini([{"text": '{"ok": true}'}], finish="MAX_TOKENS")], [self.gemini_route()])
        self.assertEqual(run.failure, "invalid_response")

    def test_gemini_thought_parts_are_not_part_of_the_answer(self):
        run = self.run_route([self.gemini([{"text": "thinking...", "thought": True}, {"text": '{"ok": true}'}])],
                             [self.gemini_route()])
        self.assertEqual(run.value, {"ok": True})

    def test_usage_counts_must_be_non_negative_integers(self):
        from providers import WireResponse

        for usage in ({"prompt_tokens": True, "completion_tokens": 2}, {"prompt_tokens": -1, "completion_tokens": 2},
                      {"prompt_tokens": 1.0, "completion_tokens": 2}, "12"):
            with self.subTest(usage=usage):
                body = {"model": self.model, "usage": usage,
                        "choices": [{"message": {"content": '{"ok": true}'}}]}
                run = self.run_route([WireResponse(200, {}, body)])
                self.assertEqual(run.attempts[0].usage.status, "unknown")

    def test_measured_usage_above_the_reservation_is_charged(self):
        from providers import WireResponse

        ledger = self.make_ledger(tokens=10_000)
        body = {"model": self.model, "usage": {"prompt_tokens": 900, "completion_tokens": 300},
                "choices": [{"message": {"content": '{"ok": true}'}}]}
        self.run_route([WireResponse(200, {}, body)], ledger=ledger)
        self.assertEqual(ledger.headroom("groq", "fixture-account", at=self.now)["tokens"], 8800)


class RouteValidationTests(ProviderFixture):
    def test_routes_are_limited_to_supported_providers_safe_model_paths_and_media(self):
        from dataclasses import replace
        from providers import FreeRoute

        gemini = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        for route, image in (
            (replace(self.route, provider="openai"), None),
            (replace(self.route, model="team/../admin"), None),
            (replace(self.route, model="team//model"), None),
            (replace(gemini, model="models/other"), None),
            (self.route, ("image/png", png_bytes())),
        ):
            with self.subTest(provider=route.provider, model=route.model, media=image is not None):
                run = self.run_route([], [route], image=image)
                self.assertEqual(run.skipped, ((route.provider, route.model, "route_rejected"),))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.run_route([self.success("team/model")], [replace(self.route, model="team/model")]).value,
                         {"ok": True})


class RetryPolicyTests(ProviderFixture):
    def test_request_timeout_status_is_retried(self):
        from providers import WireResponse

        run = self.run_route([WireResponse(408, {}, {}), self.success()])
        self.assertEqual([a.kind for a in run.attempts], ["transient_http", "ok"])

    def test_http_date_retry_after_is_honoured_within_the_wait_bound(self):
        from email.utils import format_datetime
        from providers import WireResponse

        soon = format_datetime(self.now + timedelta(seconds=1), usegmt=True)
        run = self.run_route([WireResponse(503, {"retry-after": soon}, {}), self.success()])
        self.assertEqual((run.value, self.delays), ({"ok": True}, [1.0]))
        self.calls.clear()
        self.delays.clear()
        later = format_datetime(self.clock[0] + timedelta(seconds=30), usegmt=True)
        run = self.run_route([WireResponse(503, {"retry-after": later}, {})])
        self.assertEqual((run.failure, len(self.calls), self.delays), ("transient_http", 1, []))

    def test_long_retry_hint_stops_without_waiting(self):
        from providers import WireResponse

        run = self.run_route([WireResponse(503, {"retry-after": "30"}, {}), self.success()])
        self.assertEqual((run.failure, len(self.calls), self.delays), ("transient_http", 1, []))

    def test_unhinted_throttle_moves_to_another_account_without_waiting(self):
        from dataclasses import replace
        from providers import WireResponse

        other = replace(self.route, api_key="other-fixture-key", account="other-account")
        run = self.run_route([WireResponse(429, {}, {}), self.success()], [self.route, other])
        self.assertEqual((run.value, self.delays), ({"ok": True}, []))
        self.assertEqual(run.skipped, ())

    def test_redirects_are_not_followed(self):
        from urllib.request import Request
        from providers import send_http

        reached = []

        def target(request):
            reached.append(request.headers.get("Authorization"))
            request.send_response(200)
            request.end_headers()

        elsewhere = local_server(self, target)

        def redirect(request):
            request.send_response(302)
            request.send_header("Location", elsewhere)
            request.send_header("Content-Length", "0")
            request.end_headers()

        start = local_server(self, redirect)
        response = send_http(Request(start, headers={"Authorization": "Bearer fixture-secret"}), 5.0)
        self.assertEqual((response.status, reached), (302, []))


class QuotaCoverageTests(unittest.TestCase):
    setUp = QuotaLedgerTests.setUp

    def test_quota_redeclared_window_replaces_consumption_from_the_old_window(self):
        from dataclasses import replace

        self.ledger.settle(self.ledger.reserve("groq", "acct", 300, at=self.at), used_tokens=300,
                           headers={}, at=self.at)
        reset = self.at + timedelta(minutes=1)
        fresh = replace(self.windows[1], remaining=1000, resets_at=reset + timedelta(minutes=1))
        self.ledger.declare("groq", "acct", (self.windows[0], fresh), at=reset)
        self.assertEqual(self.ledger.headroom("groq", "acct", at=reset), {"requests": 2, "tokens": 1000})

    def test_quota_looser_header_does_not_replace_a_tighter_active_one(self):
        for remaining in ("100", "500"):
            self.ledger.settle(self.ledger.reserve("groq", "acct", 10, at=self.at), used_tokens=10, at=self.at,
                               headers={"x-ratelimit-remaining-tokens": remaining,
                                        "x-ratelimit-reset-tokens": "10s"})
        self.assertEqual(self.ledger.headroom("groq", "acct", at=self.at)["tokens"], 90)


class MediaValidationTests(unittest.TestCase):
    def facts(self, mime, data):
        import media

        return media.inspect(mime, data)

    def assert_rejected(self, mime, data):
        import media

        with self.assertRaises(media.MediaError):
            media.inspect(mime, data)

    def test_png_signature_and_dimensions_are_checked(self):
        good = png_bytes(3, 2)
        self.assertEqual((self.facts("image/png", good).width, self.facts("image/png", good).height), (3, 2))
        self.assert_rejected("image/png", b"\x00" * 8 + good[8:])
        self.assert_rejected("image/png", png_bytes(0, 2))
        self.assert_rejected("image/png", png_bytes(70_000, 2))

    def test_mp4_requires_ftyp_and_a_valid_movie_header(self):
        import struct

        self.assertEqual(self.facts("video/mp4", mp4_bytes(7)).duration_seconds, 7)
        moov_only = mp4_bytes(7)[len(b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isomiso2"):]
        self.assertEqual(moov_only[4:8], b"moov")
        self.assert_rejected("video/mp4", moov_only)
        self.assert_rejected("video/mp4", mp4_bytes(7, timescale=0))
        truncated = mp4_bytes(7)[:-60]
        self.assert_rejected("video/mp4", truncated)

    def test_jpeg_headers_are_read_and_webp_is_not_supported(self):
        import struct

        sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 480, 640, 1) + b"\x01\x11\x00"
        jpeg = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 4) + b"JF" + sof + b"\xff\xd9"
        self.assertEqual((self.facts("image/jpeg", jpeg).width, self.facts("image/jpeg", jpeg).height), (640, 480))
        self.assert_rejected("image/jpeg", b"\xff\xd8\xff\xd9")
        # No supplied asset is WebP, so the format is out of scope rather than half-supported.
        vp8x = b"RIFF" + bytes(4) + b"WEBPVP8X" + bytes(8) + (99).to_bytes(3, "little") + (49).to_bytes(3, "little")
        self.assert_rejected("image/webp", vp8x)
        from media import MEDIA_TYPES

        self.assertNotIn(".webp", MEDIA_TYPES)


# Round 3: regressions for the second independent review of the M1 fixes.

def mp4_box(kind, payload):
    import struct

    return struct.pack(">I", 8 + len(payload)) + kind + payload


def mp4_track(duration, timescale=1000, movie_duration=None):
    """trak(tkhd, mdia(mdhd)); tkhd uses the movie timescale, mdhd its own."""
    import struct

    tkhd = struct.pack(">B3xIIIII", 0, 0, 0, 1, 0, duration if movie_duration is None else movie_duration)
    mdhd = struct.pack(">B3xIIII", 0, 0, 0, timescale, duration) + bytes(4)
    return mp4_box(b"trak", mp4_box(b"tkhd", tkhd + bytes(60)) + mp4_box(b"mdia", mp4_box(b"mdhd", mdhd)))


def mp4_custom(duration, timescale=1000, version=0, moov_extra=b"", top_extra=b"", tracks=None):
    """ftyp + moov(mvhd + tracks [+ extra children]) [+ extra top-level boxes]."""
    import struct

    if version == 0:
        mvhd = struct.pack(">B3xIIII", 0, 0, 0, timescale, duration) + bytes(80)
    else:
        mvhd = struct.pack(">B3xQQIQ", 1, 0, 0, timescale, duration) + bytes(80)
    if tracks is None:
        safe = duration if duration < 0xFFFFFFFF and timescale else 1000
        tracks = mp4_track(safe, timescale or 1000)
    ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2")
    return ftyp + mp4_box(b"moov", mp4_box(b"mvhd", mvhd) + tracks + moov_extra) + top_extra


class MediaDurationTests(unittest.TestCase):
    """A video is reserved only when its real, positive duration is known."""

    def assert_unsupported(self, content):
        from media import MediaError
        from providers import media_token_bound

        with self.assertRaises(MediaError):
            media_token_bound("video/mp4", content)

    def test_zero_or_indeterminate_duration_is_rejected(self):
        self.assert_unsupported(mp4_custom(0))
        self.assert_unsupported(mp4_custom(0xFFFFFFFF))  # ISO-BMFF all-ones: duration unknown
        self.assert_unsupported(mp4_custom(0, version=1))
        self.assert_unsupported(mp4_custom(0xFFFFFFFFFFFFFFFF, version=1))

    def test_inspection_rejects_undefined_duration_and_zero_timescale(self):
        from media import MediaError, inspect

        for content in (mp4_custom(0xFFFFFFFF), mp4_custom(0xFFFFFFFFFFFFFFFF, version=1),
                        mp4_custom(5000, timescale=0)):
            with self.subTest(size=len(content)):
                with self.assertRaises(MediaError):
                    inspect("video/mp4", content)

    def test_fragmented_mp4_is_rejected_because_its_length_is_not_established(self):
        import struct

        mehd = mp4_box(b"mehd", struct.pack(">B3xI", 0, 600_000))
        fragment = mp4_box(b"moof", mp4_box(b"mfhd", bytes(8))) + mp4_box(b"mdat", bytes(64))
        self.assert_unsupported(mp4_custom(0, moov_extra=mp4_box(b"mvex", mehd), top_extra=fragment))
        self.assert_unsupported(mp4_custom(5000, moov_extra=mp4_box(b"mvex", mehd)))
        self.assert_unsupported(mp4_custom(5000, top_extra=fragment))

    def test_version_one_header_and_duration_cap(self):
        from providers import MAX_VIDEO_SECONDS, VIDEO_TOKENS_PER_SECOND, media_token_bound

        self.assertEqual(media_token_bound("video/mp4", mp4_custom(7500, version=1)),
                         (8 + 1) * VIDEO_TOKENS_PER_SECOND)
        self.assert_unsupported(mp4_custom((MAX_VIDEO_SECONDS + 1) * 1000, version=1))

    def test_rates_cover_the_documented_maximum_per_second(self):
        from providers import VIDEO_TOKENS_PER_SECOND

        # Gemini docs: 258 or 280 tokens per frame at 1 fps and 25 or 32 tokens per second of
        # audio depending on model family, plus unquantified metadata.
        self.assertGreater(VIDEO_TOKENS_PER_SECOND, 280 + 32)

    def test_every_supplied_video_has_a_positive_bounded_duration(self):
        import math
        from media import inspect
        from providers import MAX_VIDEO_SECONDS, VIDEO_TOKENS_PER_SECOND, media_token_bound

        videos = sorted((DATASET / "media").rglob("*.mp4"))
        self.assertEqual(len(videos), 28)
        total = 0.0
        for path in videos:
            with self.subTest(video=path.name):
                content = path.read_bytes()
                seconds = inspect("video/mp4", content).duration_seconds
                self.assertTrue(0 < seconds <= MAX_VIDEO_SECONDS)
                self.assertEqual(media_token_bound("video/mp4", content),
                                 (math.ceil(seconds) + 1) * VIDEO_TOKENS_PER_SECOND)
                total += seconds
        # Movie headers sum to 564.2 s; reconciling with the longer track headers gives 567.1 s.
        self.assertAlmostEqual(total, 567.1, delta=0.1)

    def test_image_tiles_follow_the_documented_crop_unit(self):
        from providers import IMAGE_TOKEN_CEILING, IMAGE_TILE_TOKENS, media_token_bound

        from providers import image_tiles

        # Documented example: 960x540 -> crop unit 360 -> 3 x 2 tiles.
        self.assertEqual(image_tiles(960, 540), 6)
        self.assertEqual(image_tiles(384, 384), 1)
        self.assertEqual(media_token_bound("image/png", png_bytes(960, 540)), IMAGE_TOKEN_CEILING)
        # A 6000x400 panorama: crop unit 266 -> 23 x 2 tiles exceeds the per-image ceiling.
        self.assertEqual(media_token_bound("image/png", png_bytes(6000, 400)), 46 * IMAGE_TILE_TOKENS)
        self.assertEqual(media_token_bound("image/png", png_bytes(300, 300)), IMAGE_TOKEN_CEILING)


class AdOwnershipTests(unittest.TestCase):
    """Cited ads distinguish case use, peer evidence and other same-campaign ads."""

    def statuses(self, evidence):
        return {row["id"]: row["status"] for row in evidence.records["citations"] if row["kind"] == "ad"}

    def test_cited_ads_are_owned_peer_or_referenced(self):
        evidence = load_with("case_68", question="Compare ad_92, ad_93, ad_95, ad_96 and ad_01.")
        self.assertEqual(self.statuses(evidence), {
            "ad_92": "owned", "ad_93": "owned", "ad_95": "peer", "ad_96": "referenced",
            "ad_01": "other_campaign"})

    def test_ad_ownership_uses_only_cutoff_visible_case_records(self):
        evidence = load_with("case_68", as_of="2026-08-20", question="Compare ad_92 and ad_93.")
        self.assertEqual(self.statuses(evidence), {"ad_92": "referenced", "ad_93": "owned"})

    def test_ad_ownership_counts_cutoff_visible_limits_in_case_scopes(self):
        evidence = load_with("case_50", question="Check ad_01.")
        self.assertIn("ad_01", {row["ad_id"] for row in evidence.records["ad_limits"]})
        self.assertEqual(self.statuses(evidence)["ad_01"], "owned")

    def test_ownership_never_widens_the_case_scopes(self):
        evidence = load_with("case_68", question="Fund ad_95 and ad_96.")
        self.assertEqual({row["scope_id"] for row in evidence.records["case_scopes"]},
                         {"scope_1092", "scope_1093"})
        self.assertEqual(evidence.records["referenced_deliveries"], [])

    def test_every_cited_ad_in_all_requests_has_an_ownership_status(self):
        import re
        from evidence import load_case

        counts = {}
        for name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
            path = DATASET / name
            with path.open(encoding="utf-8", newline="") as file:
                for request in csv.DictReader(file):
                    cited = set(re.findall(r"\bad_\d+\b", request["question"]))
                    evidence = load_case(request["case_id"], dataset_dir=DATASET, request_csv=path)
                    statuses = self.statuses(evidence)
                    self.assertEqual(set(statuses), cited)
                    used = ({row["ad_id"] for row in evidence.records["delivery_report"]}
                            | {row["ad_id"] for row in evidence.records["ad_limits"]})
                    for ad, status in statuses.items():
                        self.assertEqual(status == "owned", ad in used)
                        key = (name, status)
                        counts[key] = counts.get(key, 0) + 1
        self.assertEqual(counts, {("marketing_requests.csv", "owned"): 72})


class HistoricalCutoffTests(unittest.TestCase):
    """Records published after the cutoff cannot change what the case could know."""

    def statuses(self, evidence):
        return {(row["kind"], row["id"]): row["status"] for row in evidence.records["citations"]}

    def load(self, root, case_id="case_68", **changes):
        from evidence import load_case

        with TemporaryDirectory() as temp:
            path = ReferencedDeliveryTests.request_file(temp, case_id, **changes)
            return load_case(case_id, dataset_dir=root, request_csv=path)

    def test_future_assignment_cannot_change_a_cited_comparison(self):
        insert = ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                  ("ab-test_78", "arm_03", "delivery_2014", "fixture", "x", "y", "2099-01-01"))
        before = load_with("case_68", question="What did ab-test_78 establish?")
        after = self.load(dataset_copy(self, [insert]), question="What did ab-test_78 establish?")
        self.assertEqual(self.statuses(after)[("comparison", "ab-test_78")], "referenced")
        self.assertEqual(after.records["ab_tests"], before.records["ab_tests"])
        self.assertIn(("ab_tests", "ab-test_78:arm_03:delivery_2014", "after_cutoff"), after.exclusions)

    def test_future_delivery_cannot_change_a_cited_scope(self):
        insert = ("delivery_report", "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  ("delivery_fixture", "scope_351", "2099-01-01", 1, 1, 1, None, 1.0, "ad_01"))
        after = self.load(dataset_copy(self, [insert]), question="Compare scope_351.")
        self.assertEqual(self.statuses(after)[("scope", "scope_351")], "referenced")
        self.assertIn(("delivery_report", "delivery_fixture", "after_cutoff"), after.exclusions)

    def test_future_delivery_in_a_visible_assignment_cannot_change_a_comparison(self):
        root = dataset_copy(self, [
            ("delivery_report", "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
             ("delivery_future_peer", "scope_1104", "2099-01-01", 1, 1, 1, None, 1.0, "ad_01")),
            ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
             ("ab-test_78", "arm_03", "delivery_future_peer", "fixture", "x", "y", "2026-09-24")),
        ])
        evidence = self.load(root, question="What did ab-test_78 establish?")
        self.assertEqual(self.statuses(evidence)[("comparison", "ab-test_78")], "referenced")
        self.assertIn(("ab_tests", "ab-test_78:arm_03:delivery_future_peer", "after_cutoff_delivery"),
                      evidence.exclusions)

    def test_cited_scope_with_only_future_deliveries_is_after_cutoff(self):
        evidence = load_with("case_68", as_of="2026-09-01", question="Compare scope_351.")
        self.assertEqual(self.statuses(evidence)[("scope", "scope_351")], "after_cutoff")
        self.assertEqual(evidence.records["referenced_scopes"], [])
        self.assertIn(("case_scopes", "scope_351", "after_cutoff"), evidence.exclusions)

    def test_cited_scope_without_any_delivery_has_unverified_campaign(self):
        evidence = load_with("case_68", question="Compare scope_210.")
        self.assertEqual(self.statuses(evidence)[("scope", "scope_210")], "unverified_campaign")
        self.assertIn(("case_scopes", "scope_210", "unverified_campaign"), evidence.exclusions)

    def test_comparison_without_visible_deliveries_has_unverified_campaign(self):
        insert = ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                  ("ab-test_9001", "arm_01", "delivery_999999", "fixture", "x", "y", "2026-01-01"))
        evidence = self.load(dataset_copy(self, [insert]), question="Use ab-test_9001.")
        self.assertEqual(self.statuses(evidence)[("comparison", "ab-test_9001")], "unverified_campaign")

    def test_arm_exclusions_name_the_real_reason(self):
        root = dataset_copy(self, [
            ("delivery_report", "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
             ("delivery_late", "scope_1104", "2099-01-01", 1, 1, 1, None, 1.0, "ad_92")),
            ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
             ("ab-test_78", "arm_03", "delivery_late", "fixture", "x", "y", "2026-09-24")),
            ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
             ("ab-test_78", "arm_04", "delivery_999999", "fixture", "x", "y", "2026-09-24")),
        ])
        evidence = self.load(root, question="What did ab-test_78 establish?")
        self.assertEqual(self.statuses(evidence), {("comparison", "ab-test_78"): "referenced"})
        self.assertIn(("ab_tests", "ab-test_78:arm_03:delivery_late", "after_cutoff_delivery"), evidence.exclusions)
        self.assertIn(("ab_tests", "ab-test_78:arm_04:delivery_999999", "unknown_delivery"), evidence.exclusions)
        self.assertEqual({row["arm_id"] for row in evidence.records["ab_tests"]}, {"arm_01", "arm_02"})


class QuotaObservationTests(unittest.TestCase):
    """Every unexpired header constraint applies until its own reset."""

    def setUp(self):
        from quota import QuotaLedger, QuotaWindow

        self.at = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
        reset = self.at + timedelta(hours=1)
        self.ledger = QuotaLedger()
        self.ledger.declare("groq", "acct", (QuotaWindow("requests", 1000, reset),
                                             QuotaWindow("tokens", 100_000, reset)), at=self.at)

    def observe(self, remaining, reset, at=None, tokens=10):
        at = at or self.at
        self.ledger.settle(self.ledger.reserve("groq", "acct", tokens, at=at), used_tokens=tokens, at=at,
                           headers={"x-ratelimit-remaining-tokens": str(remaining),
                                    "x-ratelimit-reset-tokens": reset})

    def tokens(self, seconds=0):
        return self.ledger.headroom("groq", "acct", at=self.at + timedelta(seconds=seconds))["tokens"]

    def test_tighter_short_lived_header_keeps_the_longer_restriction(self):
        self.observe(1000, "60s")
        self.observe(500, "1s")
        self.assertEqual(self.tokens(), 500)
        self.assertEqual(self.tokens(2), 990)
        self.assertEqual(self.tokens(60), 100_000 - 20)

    def test_overlapping_headers_apply_their_intersection_until_each_expires(self):
        self.observe(3000, "30s")
        self.observe(800, "10s")
        self.observe(2000, "20s")
        self.assertEqual(self.tokens(), 790)
        self.assertEqual(self.tokens(10), 2000)
        self.assertEqual(self.tokens(20), 3000 - 20)
        self.assertEqual(self.tokens(30), 100_000 - 30)

    def test_later_header_after_expiry_applies_on_its_own(self):
        self.observe(500, "1s")
        later = self.at + timedelta(seconds=5)
        self.observe(4000, "5s", at=later)
        self.assertEqual(self.tokens(5), 4000)

    def test_redeclared_window_keeps_unexpired_header_constraints(self):
        from quota import QuotaLedger, QuotaWindow

        ledger = QuotaLedger()
        short = (QuotaWindow("requests", 1000, self.at + timedelta(minutes=1)),
                 QuotaWindow("tokens", 100_000, self.at + timedelta(minutes=1)))
        ledger.declare("groq", "acct", short, at=self.at)
        ledger.settle(ledger.reserve("groq", "acct", 100, at=self.at), used_tokens=100, at=self.at,
                      headers={"x-ratelimit-remaining-tokens": "500", "x-ratelimit-reset-tokens": "10m"})
        later = self.at + timedelta(minutes=2)
        fresh = (QuotaWindow("requests", 1000, later + timedelta(hours=1)),
                 QuotaWindow("tokens", 100_000, later + timedelta(hours=1)))
        ledger.declare("groq", "acct", fresh, at=later)
        self.assertEqual(ledger.headroom("groq", "acct", at=later)["tokens"], 500)
        self.assertEqual(ledger.headroom("groq", "acct", at=self.at + timedelta(minutes=10))["tokens"], 100_000)

    def test_concurrent_reservations_respect_a_header_ceiling(self):
        import threading
        from quota import QuotaUnavailable

        self.observe(1010, "60s")
        start = threading.Barrier(16)
        granted = []

        def worker():
            start.wait()
            try:
                granted.append(self.ledger.reserve("groq", "acct", 100, at=self.at))
            except QuotaUnavailable:
                pass

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len(granted), 10)

    def test_replay_reproduces_multiple_observations(self):
        from quota import QuotaLedger, QuotaWindow

        events = []
        ledger = QuotaLedger(journal=events.append)
        reset = self.at + timedelta(hours=1)
        ledger.declare("groq", "acct", (QuotaWindow("requests", 1000, reset),
                                        QuotaWindow("tokens", 100_000, reset)), at=self.at)
        for remaining, after in (("1000", "60s"), ("500", "1s"), ("700", "10s")):
            ledger.settle(ledger.reserve("groq", "acct", 10, at=self.at), used_tokens=10, at=self.at,
                          headers={"x-ratelimit-remaining-tokens": remaining, "x-ratelimit-reset-tokens": after})
        replayed = QuotaLedger.replay([json.loads(json.dumps(event)) for event in events])
        for seconds in (0, 2, 11, 61):
            at = self.at + timedelta(seconds=seconds)
            self.assertEqual(replayed.headroom("groq", "acct", at=at), ledger.headroom("groq", "acct", at=at))


class UsageAccountingTests(ProviderFixture):
    """Attempts separate the reservation, measured usage and the quota debit."""

    def test_attempt_records_reservation_usage_and_debit(self):
        from providers import WireResponse

        big = WireResponse(200, {}, {"model": self.model, "usage": {"prompt_tokens": 900, "completion_tokens": 300},
                                     "choices": [{"message": {"content": '{"ok": true}'}}]})
        rows = []
        for response in (self.success(), TimeoutError(), big):
            run = self.run_route([response] + [TimeoutError()] * 2, token_reservation=200)
            attempt = run.attempts[0]
            rows.append((attempt.reserved_tokens, attempt.usage.total, attempt.debited_tokens))
        self.assertEqual(rows, [(200, 5, 5), (200, None, 200), (200, 1200, 1200)])

    def test_settle_returns_the_debit(self):
        from quota import QuotaLedger, QuotaWindow

        ledger = QuotaLedger()
        reset = self.now + timedelta(hours=1)
        ledger.declare("groq", "a", (QuotaWindow("requests", 5, reset), QuotaWindow("tokens", 5000, reset)),
                       at=self.now)
        self.assertEqual(ledger.settle(ledger.reserve("groq", "a", 300, at=self.now), used_tokens=40,
                                       headers={}, at=self.now), 40)
        self.assertEqual(ledger.settle(ledger.reserve("groq", "a", 300, at=self.now), used_tokens=None,
                                       headers={}, at=self.now), 300)


class OperationDeadlineTests(ProviderFixture):
    """The operation deadline bounds attempts and waits together."""

    def test_operation_deadline_shortens_the_last_attempt_and_stops(self):
        from providers import run_operation

        clock = [0.0]
        seen = []

        def send(request, timeout):
            seen.append(timeout)
            clock[0] += timeout
            raise TimeoutError

        def sleep(seconds):
            clock[0] += seconds

        run = run_operation("deadline", "Read the source", [self.route], ledger=self.ledger, max_tokens=50,
                            token_reservation=200, timeout=10, operation_timeout=25, send=send,
                            now=lambda: self.now, sleep=sleep, monotonic=lambda: clock[0])
        self.assertEqual(seen, [10, 10, 4.25])
        self.assertLessEqual(clock[0], 25)
        self.assertEqual(len(run.attempts), 3)

    def test_no_attempt_or_wait_starts_after_the_deadline(self):
        from providers import WireResponse, run_operation

        clock = [0.0]
        seen = []

        slept = []

        def send(request, timeout):
            seen.append(timeout)
            clock[0] += 0.9
            return WireResponse(503, {"retry-after": "2"}, {})

        def sleep(seconds):
            slept.append(seconds)
            clock[0] += seconds

        run = run_operation("deadline", "Read the source", [self.route], ledger=self.ledger, max_tokens=50,
                            token_reservation=200, timeout=5, operation_timeout=2.5, send=send,
                            now=lambda: self.now, sleep=sleep, monotonic=lambda: clock[0])
        self.assertEqual((len(seen), slept), (1, []))
        self.assertEqual(run.skipped, (("groq", self.model, "operation_deadline"),))

    def test_fallback_route_does_not_start_after_the_deadline(self):
        from dataclasses import replace
        from providers import WireResponse, run_operation

        clock = [0.0]

        def send(request, timeout):
            clock[0] += timeout
            return WireResponse(429, {"retry-after": "60"}, {})

        other = replace(self.route, api_key="other-fixture-key", account="other-account")
        run = run_operation("deadline", "Read the source", [self.route, other], ledger=self.ledger,
                            max_tokens=50, token_reservation=200, timeout=5, operation_timeout=3, send=send,
                            now=lambda: self.now, sleep=lambda s: None, monotonic=lambda: clock[0])
        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(run.skipped, (("groq", self.model, "operation_deadline"),))

    def test_operation_timeout_is_validated(self):
        for value in (0, -1, "3", True, float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.run_route([], operation_timeout=value)


class FakeConnectSocket:
    """Socket double whose connect waits for its timeout, then fails like a dead address."""

    instances = []

    def __init__(self, *args):
        self.timeout = None
        FakeConnectSocket.instances.append(self)

    def settimeout(self, value):
        self.timeout = value

    def connect(self, address):
        import time as clock

        clock.sleep(self.timeout)
        raise TimeoutError

    def shutdown(self, how):
        pass

    def close(self):
        pass


class ConnectDeadlineTests(unittest.TestCase):
    def test_connect_across_several_addresses_shares_one_deadline(self):
        import socket
        import time as clock
        from unittest import mock
        from urllib.request import Request
        from providers import send_http

        addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (f"192.0.2.{n}", 443)) for n in (1, 2, 3)]
        FakeConnectSocket.instances = []
        with mock.patch("providers.socket.getaddrinfo", return_value=addresses), \
                mock.patch("providers.socket.socket", FakeConnectSocket):
            started = clock.monotonic()
            with self.assertRaises(TimeoutError):
                send_http(Request("https://api.example.invalid/"), 0.6)
            elapsed = clock.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertLessEqual(sum(sock.timeout for sock in FakeConnectSocket.instances), 0.6 + 1e-6)


def self_signed_certificate(test):
    """Create a throwaway certificate for 127.0.0.1 with the system openssl, or skip."""
    import shutil
    import subprocess

    openssl = shutil.which("openssl")
    if openssl is None:
        test.skipTest("openssl command not available")
    temp = TemporaryDirectory()
    test.addCleanup(temp.cleanup)
    cert, key = Path(temp.name) / "cert.pem", Path(temp.name) / "key.pem"
    made = subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
         "-keyout", str(key), "-out", str(cert),
         "-addext", "subjectAltName=IP:127.0.0.1",
         "-addext", "basicConstraints=critical,CA:TRUE",
         "-addext", "keyUsage=critical,digitalSignature,keyCertSign"],
        capture_output=True, text=True, timeout=60)
    if made.returncode != 0:
        test.skipTest("openssl could not create a test certificate")
    return cert, key


def tls_server(test, handler, cert, key):
    """HTTPS server on 127.0.0.1 using a throwaway certificate."""
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                handler(self)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
                pass
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    test.addCleanup(thread.join, 5)
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"https://127.0.0.1:{server.server_port}/"


class HttpsTransportTests(unittest.TestCase):
    """The HTTPS path verifies certificates and keeps the overall deadline."""

    def setUp(self):
        from unittest import mock

        patcher = mock.patch.dict("os.environ", {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def trust(self, cert):
        from unittest import mock

        patcher = mock.patch.dict("os.environ", {"SSL_CERT_FILE": str(cert)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_https_handshake_with_a_silent_server_ends_at_the_deadline(self):
        import socket
        import threading
        import time as clock
        from urllib.request import Request
        from providers import send_http

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)
        accepted = []
        threading.Thread(target=lambda: accepted.append(listener.accept()), daemon=True).start()
        self.addCleanup(lambda: [connection.close() for connection, _ in accepted])
        started = clock.monotonic()
        with self.assertRaises(TimeoutError):
            send_http(Request(f"https://127.0.0.1:{listener.getsockname()[1]}/"), 0.5)
        self.assertLess(clock.monotonic() - started, 1.0)

    def test_https_rejects_an_untrusted_certificate(self):
        import ssl
        from urllib.error import URLError
        from urllib.request import Request
        from providers import send_http

        cert, key = self_signed_certificate(self)
        url = tls_server(self, lambda request: request.send_response(200), cert, key)
        with self.assertRaises(URLError) as raised:
            send_http(Request(url), 5.0)
        self.assertIsInstance(raised.exception.reason, ssl.SSLError)

    def test_https_success_and_slow_body_deadline(self):
        import time as clock
        from urllib.request import Request
        from providers import send_http

        cert, key = self_signed_certificate(self)
        self.trust(cert)

        def fast(request):
            body = b'{"ok": true}'
            request.send_response(200)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)

        response = send_http(Request(tls_server(self, fast, cert, key)), 5.0)
        self.assertEqual((response.status, response.body), (200, {"ok": True}))

        def drip(request):
            request.send_response(200)
            request.send_header("Content-Length", "100")
            request.end_headers()
            for _ in range(100):
                request.wfile.write(b" ")
                request.wfile.flush()
                clock.sleep(0.05)

        started = clock.monotonic()
        with self.assertRaises(TimeoutError):
            send_http(Request(tls_server(self, drip, cert, key)), 0.5)
        self.assertLess(clock.monotonic() - started, 1.5)


class DatasetIsolationTests(unittest.TestCase):
    def test_dataset_copies_share_no_files_or_links_with_the_kickoff_inputs(self):
        import os

        root = dataset_copy(self)
        originals = {path.relative_to(DATASET): path for path in DATASET.rglob("*") if path.is_file()}
        copies = {path.relative_to(root): path for path in root.rglob("*") if path.is_file() or path.is_symlink()}
        self.assertEqual(set(copies), set(originals))
        for relative, copy in copies.items():
            self.assertFalse(copy.is_symlink(), relative)
            self.assertNotEqual(os.stat(copy).st_ino, os.stat(originals[relative]).st_ino, relative)
        self.assertFalse(any(path.is_symlink() for path in root.rglob("*")))

    def test_mutation_harness_copies_and_fingerprints_media_recursively(self):
        import tempfile
        from mutation_check import copy_inputs, fingerprint

        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "dataset"
            copy_inputs(DATASET, target)
            self.assertEqual(fingerprint(target), fingerprint(DATASET))
            self.assertFalse(any(path.is_symlink() for path in target.rglob("*")))
            media_file = next(target.rglob("*.mp4"))
            media_file.write_bytes(b"changed")
            self.assertNotEqual(fingerprint(target), fingerprint(DATASET))
        self.assertTrue(any("media/" in name for name in fingerprint(DATASET)))


_DATASET_FINGERPRINT = {}


def setUpModule():
    import hashlib

    _DATASET_FINGERPRINT.update({str(path.relative_to(DATASET)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(DATASET.rglob("*")) if path.is_file()})


def tearDownModule():
    import hashlib

    after = {str(path.relative_to(DATASET)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(DATASET.rglob("*")) if path.is_file()}
    if after != _DATASET_FINGERPRINT:
        changed = sorted(name for name in set(after) | set(_DATASET_FINGERPRINT)
                         if after.get(name) != _DATASET_FINGERPRINT.get(name))
        raise AssertionError(f"The test run changed kickoff inputs: {changed[:5]}")


# Round 4: regressions for the third independent review, and qualification support.

def record_sets(evidence):
    return {table: sorted(json.dumps(row, sort_keys=True, default=str) for row in rows)
            for table, rows in evidence.records.items()}


class ComparisonCutoffInvarianceTests(unittest.TestCase):
    def load(self, root, case_id, question):
        from evidence import load_case

        with TemporaryDirectory() as temp:
            path = ReferencedDeliveryTests.request_file(temp, case_id, question=question)
            return load_case(case_id, dataset_dir=root, request_csv=path)

    def test_future_assignment_adds_no_evidence_and_only_its_own_exclusion(self):
        question = "What did ab-test_78 establish?"
        insert = ("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                  ("ab-test_78", "arm_09", "delivery_337", "fixture", "x", "y", "2099-01-01"))
        before = self.load(dataset_copy(self), "case_68", question)
        after = self.load(dataset_copy(self, [insert]), "case_68", question)
        self.assertEqual(record_sets(after), record_sets(before))
        self.assertEqual(set(after.exclusions) - set(before.exclusions),
                         {("ab_tests", "ab-test_78:arm_09:delivery_337", "after_cutoff")})
        self.assertEqual(set(before.exclusions) - set(after.exclusions), set())


class ComparisonOwnershipTests(unittest.TestCase):
    def status(self, evidence, ident):
        return next(row["status"] for row in evidence.records["citations"] if row["id"] == ident)

    def test_comparison_is_owned_when_every_visible_arm_is_the_cases_own(self):
        owned = load_with("case_78", question="Use ab-test_78.")
        self.assertEqual(self.status(owned, "ab-test_78"), "owned")
        self.assertEqual(owned.records["referenced_deliveries"], [])
        other = load_with("case_68", question="Use ab-test_78.")
        self.assertEqual(self.status(other, "ab-test_78"), "referenced")

    def test_comparison_with_a_non_owned_visible_arm_is_referenced(self):
        from evidence import load_case

        root = dataset_copy(self, [("ab_tests", "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    ("ab-test_78", "arm_03", "delivery_337", "fixture", "x", "y", "2026-09-24"))])
        with TemporaryDirectory() as temp:
            path = ReferencedDeliveryTests.request_file(temp, "case_78", question="Use ab-test_78.")
            evidence = load_case("case_78", dataset_dir=root, request_csv=path)
        self.assertEqual(self.status(evidence, "ab-test_78"), "referenced")
        self.assertEqual({row["delivery_id"] for row in evidence.records["referenced_deliveries"]}, {"delivery_337"})
        self.assertEqual({row["scope_id"] for row in evidence.records["case_scopes"]},
                         {row["scope_id"] for row in load_with("case_78").records["case_scopes"]})


class Mp4StructureTests(unittest.TestCase):
    """Only a complete, consistent MP4 structure yields a duration."""

    def rejected(self, content):
        from media import MediaError, inspect

        with self.assertRaises(MediaError):
            inspect("video/mp4", content)

    def test_truncated_or_overrunning_boxes_are_rejected(self):
        import struct

        good = mp4_custom(10_000)
        self.rejected(good + struct.pack(">I4s", 10_000_000, b"mdat") + bytes(16))
        self.rejected(good + struct.pack(">I4s", 0xFFFFFFF0, b"free") + mp4_box(b"moof", bytes(8)))
        self.rejected(good + b"\x00\x00\x00")
        self.rejected(good[:-4])

    def test_movie_needs_a_track_with_a_media_header(self):
        self.rejected(mp4_custom(10_000, tracks=b""))
        self.rejected(mp4_custom(10_000, tracks=mp4_box(b"trak", mp4_box(b"tkhd", bytes(84)))))
        self.rejected(mp4_custom(10_000, tracks=mp4_track(0xFFFFFFFF)))
        self.rejected(mp4_custom(10_000, tracks=mp4_track(10_000, timescale=0)))

    def test_duration_is_the_longest_of_movie_and_track_headers(self):
        from media import inspect

        self.assertEqual(inspect("video/mp4", mp4_custom(10_000, tracks=mp4_track(600_000))).duration_seconds, 600)
        self.assertEqual(inspect("video/mp4", mp4_custom(10_000, tracks=mp4_track(
            10_000, movie_duration=20_000))).duration_seconds, 20)
        both = mp4_track(8_000) + mp4_track(12_000)
        self.assertEqual(inspect("video/mp4", mp4_custom(10_000, tracks=both)).duration_seconds, 12)

    def test_longer_track_duration_triggers_the_video_cap(self):
        from media import MediaError
        from providers import media_token_bound

        with self.assertRaises(MediaError):
            media_token_bound("video/mp4", mp4_custom(10_000, tracks=mp4_track(600_000)))

    def test_supplied_videos_reconcile_close_to_their_movie_header(self):
        import struct
        from media import inspect

        for path in sorted((DATASET / "media").rglob("*.mp4")):
            with self.subTest(video=path.name):
                content = path.read_bytes()
                movie = content.index(b"mvhd") - 4
                version = content[movie + 8]
                timescale, duration = (struct.unpack(">II", content[movie + 20:movie + 28]) if version == 0
                                       else struct.unpack(">IQ", content[movie + 28:movie + 40]))
                reconciled = inspect("video/mp4", content).duration_seconds
                self.assertGreaterEqual(reconciled, duration / timescale)
                self.assertLess(reconciled - duration / timescale, 0.5)


class TlsCleanupTests(unittest.TestCase):
    """Failed handshakes release their descriptors without relying on garbage collection."""

    def setUp(self):
        import gc
        from unittest import mock

        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        patcher = mock.patch.dict("os.environ", {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def open_descriptors():
        import os

        return len(os.listdir("/dev/fd"))

    def run_failures(self, server_reply, count=4, timeout=0.3):
        import socket
        import threading
        from urllib.request import Request
        from providers import send_http

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(count)
        port = listener.getsockname()[1]
        accepted = []

        def serve():
            for _ in range(count):
                connection, _ = listener.accept()
                accepted.append(connection)
                if server_reply:
                    connection.sendall(server_reply)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        before = self.open_descriptors()
        failures = []
        for _ in range(count):
            try:
                send_http(Request(f"https://127.0.0.1:{port}/"), timeout)
            except OSError as error:
                failures.append(type(error).__name__)
        thread.join(5)
        for connection in accepted:
            connection.close()
        listener.close()
        return before, self.open_descriptors() + 1, failures  # +1: the listener counted in `before`

    def test_handshake_timeout_closes_the_tls_socket(self):
        before, after, failures = self.run_failures(b"")
        self.assertEqual(failures, ["TimeoutError"] * 4)
        self.assertLessEqual(after, before)

    def test_handshake_error_closes_the_tls_socket(self):
        before, after, failures = self.run_failures(b"HTTP/1.1 400 Not TLS\r\n\r\n" * 4)
        self.assertEqual(len(failures), 4)
        self.assertLessEqual(after, before)


class HangingSocket(_socket.socket):
    """A real socket whose connects to TEST-NET-1 addresses wait out their timeout."""

    connects = []

    def connect(self, address):
        HangingSocket.connects.append((address[0], self.gettimeout()))
        if address[0].startswith("192.0.2."):
            import time as clock

            clock.sleep(self.gettimeout() or 0)
            raise TimeoutError
        return super().connect(address)


class AddressFallbackTests(unittest.TestCase):
    def test_dead_addresses_leave_time_for_a_working_one(self):
        import socket
        import time as clock
        from unittest import mock
        from urllib.request import Request
        from providers import send_http

        def handler(request):
            body = b'{"ok": true}'
            request.send_response(200)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)

        port = int(local_server(self, handler).rsplit(":", 1)[1].strip("/"))
        addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", port)),
                     (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.2", port)),
                     (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
        HangingSocket.connects = []
        with mock.patch.dict("os.environ", {"no_proxy": "*", "NO_PROXY": "*"}), \
                mock.patch("providers.socket.getaddrinfo", return_value=addresses), \
                mock.patch("providers.socket.socket", HangingSocket):
            started = clock.monotonic()
            response = send_http(Request(f"http://api.example.invalid:{port}/"), 1.2)
            elapsed = clock.monotonic() - started
        self.assertEqual(response.body, {"ok": True})
        self.assertLess(elapsed, 1.2)
        waits = [timeout for host, timeout in HangingSocket.connects if host.startswith("192.0.2.")]
        self.assertEqual(len(waits), 2)
        self.assertTrue(all(wait <= 1.2 / 3 + 0.05 for wait in waits))


class LabelledWindowTests(unittest.TestCase):
    """Per-minute and per-day windows are kept and enforced separately."""

    def setUp(self):
        from quota import QuotaLedger, QuotaWindow

        self.at = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
        self.minute = self.at + timedelta(minutes=1)
        self.day = self.at + timedelta(days=1)
        self.windows = (QuotaWindow("requests", 30, self.minute, "rpm"), QuotaWindow("requests", 1000, self.day, "rpd"),
                        QuotaWindow("tokens", 8000, self.minute, "tpm"), QuotaWindow("tokens", 200_000, self.day, "tpd"))
        self.ledger = QuotaLedger()
        self.ledger.declare("groq", "org", self.windows, at=self.at)

    def spend(self, tokens, at=None, count=1):
        at = at or self.at
        for _ in range(count):
            self.ledger.settle(self.ledger.reserve("groq", "org", tokens, at=at), used_tokens=tokens,
                               headers={}, at=at)

    def test_tightest_window_of_each_kind_applies(self):
        self.spend(2000, count=3)
        self.assertEqual(self.ledger.headroom("groq", "org", at=self.at), {"requests": 27, "tokens": 2000})

    def test_a_later_declared_tighter_window_is_enforced(self):
        from quota import QuotaLedger, QuotaWindow

        ledger = QuotaLedger()
        ledger.declare("groq", "org", (QuotaWindow("requests", 30, self.minute, "rpm"),
                                       QuotaWindow("requests", 2, self.day, "rpd"),
                                       QuotaWindow("tokens", 8000, self.minute, "tpm"),
                                       QuotaWindow("tokens", 500, self.day, "tpd")), at=self.at)
        self.assertEqual(ledger.headroom("groq", "org", at=self.at), {"requests": 2, "tokens": 500})

    def test_minute_window_renews_while_the_day_window_keeps_its_consumption(self):
        from quota import QuotaWindow, QuotaUnavailable

        self.spend(2000, count=4)
        with self.assertRaises(QuotaUnavailable):
            self.ledger.reserve("groq", "org", 100, at=self.at)
        renewed = (QuotaWindow("requests", 30, self.minute + timedelta(minutes=1), "rpm"), self.windows[1],
                   QuotaWindow("tokens", 8000, self.minute + timedelta(minutes=1), "tpm"), self.windows[3])
        self.ledger.declare("groq", "org", renewed, at=self.minute)
        self.assertEqual(self.ledger.headroom("groq", "org", at=self.minute),
                         {"requests": 30, "tokens": 8000})
        self.spend(6000, at=self.minute)
        self.assertEqual(self.ledger.headroom("groq", "org", at=self.minute)["tokens"], 2000)
        later = self.minute + timedelta(minutes=1)
        self.ledger.declare("groq", "org", (
            QuotaWindow("requests", 30, later + timedelta(minutes=1), "rpm"), self.windows[1],
            QuotaWindow("tokens", 8000, later + timedelta(minutes=1), "tpm"), self.windows[3]), at=later)
        # The day window still carries all 14000 tokens debited since it was declared.
        self.assertEqual(self.ledger.headroom("groq", "org", at=later), {"requests": 30, "tokens": 8000})
        self.assertEqual(200_000 - 14_000, self.ledger.window_headroom("groq", "org", "tpd", at=later))

    def test_header_without_reset_lasts_until_the_latest_window_of_its_kind(self):
        from quota import QuotaWindow

        self.ledger.settle(self.ledger.reserve("groq", "org", 100, at=self.at), used_tokens=100, at=self.at,
                           headers={"x-ratelimit-remaining-tokens": "500"})
        renewed = (QuotaWindow("requests", 30, self.minute + timedelta(minutes=1), "rpm"), self.windows[1],
                   QuotaWindow("tokens", 8000, self.minute + timedelta(minutes=1), "tpm"), self.windows[3])
        self.ledger.declare("groq", "org", renewed, at=self.minute)
        self.assertEqual(self.ledger.headroom("groq", "org", at=self.minute)["tokens"], 500)

    def test_any_expired_window_stops_dispatch(self):
        from quota import QuotaUnavailable

        with self.assertRaises(QuotaUnavailable) as raised:
            self.ledger.reserve("groq", "org", 10, at=self.minute)
        self.assertEqual(raised.exception.reason, "quota_expired")

    def test_labels_must_be_unique_and_active_labels_unchanged(self):
        from dataclasses import replace
        from quota import QuotaLedger, QuotaWindow

        duplicate = self.windows + (QuotaWindow("requests", 5, self.day, "rpd"),)
        with self.assertRaises(ValueError):
            QuotaLedger().declare("groq", "x", duplicate, at=self.at)
        with self.assertRaises(ValueError):
            self.ledger.declare("groq", "org", (replace(self.windows[0], remaining=29),) + self.windows[1:], at=self.at)
        self.ledger.declare("groq", "org", self.windows, at=self.at)

    def test_replay_reproduces_labelled_windows(self):
        from quota import QuotaLedger

        events = []
        ledger = QuotaLedger(journal=events.append)
        ledger.declare("groq", "org", self.windows, at=self.at)
        ledger.settle(ledger.reserve("groq", "org", 700, at=self.at), used_tokens=900, headers={}, at=self.at)
        replayed = QuotaLedger.replay([json.loads(json.dumps(event)) for event in events])
        self.assertEqual(replayed.headroom("groq", "org", at=self.at), ledger.headroom("groq", "org", at=self.at))
        self.assertEqual(replayed.window_headroom("groq", "org", "tpd", at=self.at), 200_000 - 900)


class BootstrapProbeTests(ProviderFixture):
    def test_requests_identify_the_client(self):
        from providers import FreeRoute, USER_AGENT

        gemini = FreeRoute("gemini", "test-media-model", "fixture-key", True, "fixture-account")
        self.run_route([self.success()])
        self.run_route([self.success("test-media-model")], [gemini])
        self.assertEqual([request.get_header("User-agent") for request in self.calls], [USER_AGENT] * 2)

    def test_single_attempt_mode_never_retries(self):
        run = self.run_route([TimeoutError(), self.success()], max_attempts=1)
        self.assertEqual((len(self.calls), run.failure), (1, "timeout"))
        for value in (0, 4, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.run_route([], max_attempts=value)

    def test_single_attempt_mode_does_not_fall_back_to_another_route(self):
        from dataclasses import replace
        from providers import WireResponse

        other = replace(self.route, api_key="other-fixture-key", account="other-account")
        run = self.run_route([WireResponse(429, {"retry-after": "60"}, {}), self.success()],
                             [self.route, other], max_attempts=1)
        self.assertEqual((len(self.calls), run.failure), (1, "throttled"))

    def test_ceilings_become_labelled_local_allowances(self):
        from providers import parse_ceiling

        window, basis = parse_ceiling("tokens,8000,1m", now=self.now)
        self.assertEqual((window.kind, window.remaining, window.resets_at, window.label),
                         ("tokens", 8000, self.now + timedelta(minutes=1), "tokens/1m"))
        self.assertIn("not a provider balance", basis)
        for bad in ("tokens,8000", "bytes,1,1m", "tokens,-1,1m", "tokens,5,soon", "tokens,5,0s"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_ceiling(bad, now=self.now)

    def test_provider_reported_quota_is_separated_and_labelled(self):
        from providers import Attempt, OperationResult, Usage, provider_reported_quota

        headers = {"x-ratelimit-remaining-requests": "999", "x-ratelimit-remaining-tokens": "7900",
                   "x-ratelimit-reset-requests": "1m26.4s", "x-ratelimit-reset-tokens": "7.66s"}
        attempt = Attempt("p:1", "groq", self.model, self.model, "ok", Usage(40, 9), 0.2, headers, 300, 300)
        report = provider_reported_quota(OperationResult({"ok": True}, None, (attempt,)), "groq")
        self.assertEqual(report["headers"], headers)
        self.assertEqual(report["meaning"]["x-ratelimit-remaining-requests"], "requests per day (RPD)")
        self.assertEqual(report["meaning"]["x-ratelimit-remaining-tokens"], "tokens per minute (TPM)")
        empty = provider_reported_quota(OperationResult({"ok": True}, None, (replace_headers(attempt),)), "gemini")
        self.assertEqual(empty["headers"], {})
        self.assertIn("no quota headers", empty["note"])

    def test_bootstrap_command_reports_evidence_categories_without_dispatch(self):
        finished = run_probe_command("PROBESECRETVALUE\nTRAILING", "--bootstrap",
                                     "--ceiling", "requests,30,1m", "--ceiling", "requests,1000,24h",
                                     "--ceiling", "tokens,8000,1m", "--ceiling", "tokens,200000,24h")
        report = json.loads(finished.stdout)
        self.assertNotIn("PROBESECRETVALUE", finished.stdout + finished.stderr)
        self.assertEqual(report["max_attempts"], 1)
        labels = [item["label"] for item in report["quota_evidence"]["local_allowances"]]
        self.assertEqual(labels, ["requests/1m", "requests/24h", "tokens/1m", "tokens/24h"])
        self.assertEqual(len(report["quota_evidence"]["declared_balances"]), 2)
        self.assertEqual(report["quota_evidence"]["provider_reported"]["headers"], {})


def replace_headers(attempt):
    from dataclasses import replace

    return replace(attempt, provider="gemini", quota_headers={})
