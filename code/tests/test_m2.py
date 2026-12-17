"""M2 acceptance: the Starbucks case 01 slice end to end, with attempt recovery.

Provider responses are controlled fixtures. The extraction fixture is what a
correct reading of the case_01 request produces; the media fixture describes
the Seattle video's shots as checked against frames extracted locally from the
original file. Expected allocations are derived independently in this file from
the published rules, not from the planner or the worked sample answer.
"""

import csv
import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DATASET = Path(__file__).resolve().parents[2] / "dataset"
SAMPLE = DATASET / "sample_marketing_requests.csv"
with SAMPLE.open(encoding="utf-8", newline="") as _file:
    QUESTION = next(row for row in csv.DictReader(_file) if row["case_id"] == "case_01")["question"]

EXTRACTION = {
    "amount_directive": {"kind": "divide_budget", "excerpt": "Divide the $180", "amount_usd": 180, "volume": None},
    "required_explanations": [{"topic": "pending_result",
                               "excerpt": "Explain why the pending Seattle text result cannot change today's booking"}],
    "test_request": {"requested": True, "element": "opening_shot", "needs_timestamp": True,
                     "excerpt": "propose a single opening-shot test with a timestamp"},
    "constraints": [],
    "qualifying_event_excerpt": ("Count one first paid app order per new customer after an ad-attributed install, "
                                 "once a participating store fulfills it."),
}

OBSERVATION = {"shots": [
    {"start_ms": 0, "end_ms": 2200, "description": "woman holding a green Starbucks iced drink",
     "on_screen_text": "Coffee break? We've got you."},
    {"start_ms": 2200, "end_ms": 4300, "description": "hand holding a phone to order in the Starbucks app",
     "on_screen_text": "Order ahead in the app"},
    {"start_ms": 4300, "end_ms": 7500, "description": "coffee close-up with the app pickup-time selector",
     "on_screen_text": "Pick the time that works for you"},
    {"start_ms": 7500, "end_ms": 10005, "description": "coffee close-up with the join call to action",
     "on_screen_text": "Download the app and join"},
]}

EXPECTED_ALLOCATIONS = {("ad_13", "scope_29"): 110.0, ("ad_12", "scope_110"): 55.0}
EXPECTED_UNALLOCATED = 15.0


def groq_body(value, model="openai/gpt-oss-20b"):
    return {"model": model, "choices": [{"message": {"content": json.dumps(value)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 250}}


def gemini_body(value, model="gemini-3.5-flash-lite"):
    return {"modelVersion": model, "candidates": [{"content": {"parts": [{"text": json.dumps(value)}]},
                                                   "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2100, "candidatesTokenCount": 180}}


class ControlledTransport:
    """Answers provider requests from fixtures and counts every dispatch."""

    def __init__(self, extraction=EXTRACTION, observation=OBSERVATION, failures=()):
        from providers import WireResponse

        self.WireResponse = WireResponse
        self.extraction, self.observation = extraction, observation
        self.failures = list(failures)
        self.calls = []
        self.requests = []

    def __call__(self, request, timeout):
        kind = "text" if "groq.com" in request.full_url else "media"
        self.calls.append(kind)
        self.requests.append(request)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
        body = groq_body(self.extraction) if kind == "text" else gemini_body(self.observation)
        return self.WireResponse(200, {}, body)


def runtime_for(transport, faults=None, text_model="openai/gpt-oss-20b"):
    from main import Runtime
    from providers import FreeRoute
    from quota import QuotaWindow

    now = datetime.now(timezone.utc)
    windows = lambda: [QuotaWindow("requests", 100, now + timedelta(days=1), "requests/24h"),
                       QuotaWindow("tokens", 1_000_000, now + timedelta(days=1), "tokens/24h")]
    return Runtime(
        text_routes=[FreeRoute("groq", text_model, "fixture-groq-key", True, "fixture-org")],
        media_routes=[FreeRoute("gemini", "gemini-3.5-flash-lite", "fixture-gemini-key", True, "fixture-project")],
        windows={("groq", "fixture-org"): windows(), ("gemini", "fixture-project"): windows()},
        send=transport, sleep=lambda seconds: None, faults=faults)


class RunFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "run"

    def plan(self, transport=None, faults=None, model_reads_all=False, **kwargs):
        from unittest import mock
        import main
        from clauses import BoundClauses, bind_clauses, sentences

        self.transport = transport or getattr(self, "transport", None) or ControlledTransport()

        def nothing_bound(question, **_):
            empty = bind_clauses("", budget_usd="0").raw
            return BoundClauses(empty, None, tuple((s, "residual") for s in sentences(question)),
                                tuple(sentences(question)))

        with mock.patch.object(main, "bind_clauses", nothing_bound if model_reads_all else bind_clauses):
            return main.plan_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE, run_dir=self.run_dir,
                                  runtime=runtime_for(self.transport, faults, **kwargs))

    def evaluate(self):
        from evaluation.main import evaluate_case

        return evaluate_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE, run_dir=self.run_dir)

    def row(self, result):
        return {key: (json.loads(value) if key.endswith("_json") else value) for key, value in result["row"].items()}


class StarbucksSliceTests(RunFixture):
    def test_starbucks_slice_allocates_the_independently_derived_split(self):
        row = self.row(self.plan())
        allocations = {(item["ad_variant_id"], item["scope"]["scope_id"]): item["allocation_usd"]
                       for item in row["allocations_json"]}
        self.assertEqual(allocations, EXPECTED_ALLOCATIONS)
        self.assertEqual(float(row["unallocated_budget_usd"]), EXPECTED_UNALLOCATED)

    def test_starbucks_slice_reports_metrics_guardrails_and_pending(self):
        metrics = {(item["ad_variant_id"], item["scope"]["scope_id"]): item
                   for item in self.row(self.plan())["decision_metrics_json"]}
        boston_video, boston_text = metrics[("ad_13", "scope_110")], metrics[("ad_12", "scope_110")]
        seattle_video, seattle_text = metrics[("ad_13", "scope_29")], metrics[("ad_12", "scope_29")]
        self.assertEqual([m["primary"]["value"] for m in (boston_video, boston_text, seattle_video, seattle_text)],
                         [6, 9, 6, 10])
        self.assertEqual((boston_video["secondary"]["value"], boston_video["secondary"]["meets_limit"]), (12, False))
        self.assertEqual((boston_text["secondary"]["value"], boston_text["secondary"]["meets_limit"]), (4, True))
        self.assertEqual(seattle_text["secondary"]["value"], None)
        self.assertEqual((seattle_text["secondary"]["status"], seattle_text["secondary"]["meets_limit"]),
                         ("pending", None))
        self.assertEqual({m["secondary"]["operator"] for m in metrics.values()}, {"<="})
        self.assertEqual({m["secondary"]["limit"] for m in metrics.values()}, {10})

    def test_starbucks_slice_reports_the_completed_comparison_and_a_timestamped_test(self):
        row = self.row(self.plan())
        analyzed = [c for c in row["comparisons_json"] if c["status"] == "analyzed"]
        proposed = [c for c in row["comparisons_json"] if c["status"] == "proposed"]
        self.assertEqual(len(analyzed), 1)
        self.assertEqual((analyzed[0]["comparison_id"], analyzed[0]["arms"]), ("ab-test_01", ["arm_01", "arm_02"]))
        results = {arm["arm_id"]: arm for arm in analyzed[0]["arm_results"]}
        self.assertEqual((results["arm_01"]["spend_usd"], results["arm_01"]["outcomes"]), (72, 12))
        self.assertEqual((results["arm_02"]["spend_usd"], results["arm_02"]["outcomes"]), (72, 8))
        self.assertEqual(analyzed[0]["met_secondary_limit"], ["arm_02"])
        self.assertIn("text only", " ".join(analyzed[0]["varied"]))
        self.assertIn("audience", analyzed[0]["held_fixed"])
        self.assertEqual(len(proposed), 1)
        self.assertIsNone(proposed[0]["comparison_id"])
        self.assertEqual(proposed[0]["varied"], ["opening scene"])
        self.assertIn("10%", proposed[0]["decision_rule"])
        (creative,) = row["creative_recommendations_json"]
        self.assertEqual((creative["ad_variant_id"], creative["element"], creative["reference"]),
                         ("ad_13", "video opening", "00:03–00:04"))
        self.assertIn("Order ahead in the app", creative["proposed_change"])

    def test_starbucks_slice_cites_only_cutoff_visible_records(self):
        from evidence import load_case

        evidence = load_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE)
        visible = {row[key] for rows in evidence.records.values() for row in rows for key in row
                   if key in {"report_id", "segment_report_id", "limit_id", "comparison_id", "delivery_id", "scope_id"}}
        refs = {item["source_id"] for item in self.row(self.plan())["evidence_refs_json"]}
        self.assertTrue({"secondary-report_04", "ad-limit_01", "ab-test_01", "video-segment_02"} <= refs)
        self.assertTrue(refs <= visible | {"case_01", "campaign_03"}, refs - visible)
        self.assertNotIn("secondary-report_05", refs)

    def test_starbucks_slice_rationale_explains_the_pending_result_and_holds(self):
        rationale = self.plan()["row"]["rationale"]
        self.assertIn("2026-06-08", rationale)
        self.assertIn("2026-06-07", rationale)
        self.assertIn("$15", rationale)

    def test_starbucks_slice_writes_the_contract_csv_and_a_passing_verdict(self):
        from main import main

        transport = ControlledTransport()
        code = main(["--dataset-dir", str(DATASET), "--sample-case", "case_01", "--run-dir", str(self.run_dir)],
                    runtime=runtime_for(transport))
        self.assertEqual(code, 0)
        raw = (self.run_dir / "output.csv").read_bytes()
        self.assertNotIn(b"\r", raw)
        header = (DATASET / "output.csv").read_text(encoding="utf-8").splitlines()[0]
        rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
        self.assertEqual(raw.decode("utf-8").splitlines()[0], header)
        self.assertEqual([row["case_id"] for row in rows], ["case_01"])
        for key in [k for k in rows[0] if k.endswith("_json")]:
            value = json.loads(rows[0][key])
            self.assertIsInstance(value, list)
            self.assertTrue(all(isinstance(item, dict) for item in value))
            self.assertEqual(rows[0][key], json.dumps(value, separators=(",", ":"), ensure_ascii=False))
        verdict = json.loads((self.run_dir / "verdicts" / "case_01.json").read_text())
        self.assertEqual(verdict["verdict"], "pass", verdict)
        self.assertEqual(transport.calls, ["text", "media"])

    def test_starbucks_slice_records_usage_for_every_attempt(self):
        result = self.plan()
        operations = result["trace"]["operations"]
        self.assertEqual([op["kind"] for op in operations], ["extract_rules", "observe_media"])
        for op in operations:
            (attempt,) = op["attempts"]
            self.assertEqual(attempt["usage_status"], "measured")
            self.assertGreater(attempt["debited_tokens"], 0)

    def test_completed_case_is_reused_with_zero_provider_calls(self):
        first = self.plan()
        calls = list(self.transport.calls)
        second = self.plan(transport=ControlledTransport())
        self.assertEqual(second["row"], first["row"])
        self.assertEqual(self.transport.calls, [])
        self.assertEqual(calls, ["text", "media"])


class ArmResultTests(RunFixture):
    def test_arm_results_use_only_the_arms_own_deliveries(self):
        """An extra delivery of the same ad and scope must not leak into a completed arm's result."""
        import sqlite3
        from contextlib import closing
        from main import plan_case

        root = Path(tempfile.mkdtemp()) / "dataset"
        self.addCleanup(shutil.rmtree, root.parent)
        shutil.copytree(DATASET, root, symlinks=False)
        with closing(sqlite3.connect(root / "delivery_report.sqlite")) as db, db:
            db.execute("INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       ("delivery_extra", "scope_110", "2026-05-27", 100, 5, 5, None, 10.0, "ad_12"))
        with closing(sqlite3.connect(root / "outcome_reports.sqlite")) as db, db:
            db.execute("INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       ("outcome-report_extra", "delivery_extra", "first_fulfilled_attributed_app_order", "outcome",
                        2, "2026-05-29", None, None))
        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=self.run_dir, runtime=runtime_for(ControlledTransport()))
        analyzed = next(c for c in json.loads(result["row"]["comparisons_json"]) if c["status"] == "analyzed")
        arm = next(a for a in analyzed["arm_results"] if a["arm_id"] == "arm_02")
        self.assertEqual((arm["delivery_ids"], arm["spend_usd"], arm["outcomes"]), (["delivery_02"], 72, 8))
        from evaluation.main import evaluate_case

        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertTrue(next(c for c in verdict["checks_performed"] if c["check"] == "comparison_arms")["passed"])


def variant_dataset(test, statements=(), request_changes=None):
    """Independent copy of the inputs with SQL edits and an edited case_01 sample request."""
    import sqlite3
    from contextlib import closing

    root = Path(tempfile.mkdtemp()) / "dataset"
    test.addCleanup(shutil.rmtree, root.parent)
    shutil.copytree(DATASET, root, symlinks=False)
    for table, sql, params in statements:
        with closing(sqlite3.connect(root / f"{table}.sqlite")) as db, db:
            db.execute(sql, params)
    if request_changes:
        path = root / "sample_marketing_requests.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            if row["case_id"] == "case_01":
                row.update(request_changes)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return root


class AllocationPolicyTests(RunFixture):
    def plan_on(self, root, extraction=EXTRACTION):
        from main import plan_case

        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=self.run_dir, runtime=runtime_for(ControlledTransport(extraction=extraction)))
        return {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                for a in json.loads(result["row"]["allocations_json"])}, result

    def test_ad_limit_effective_after_the_decision_date_authorizes_nothing(self):
        root = variant_dataset(self, [("ad_limits", "UPDATE ad_limits SET effective_on = ? WHERE limit_id = ?",
                                       ("2026-06-06", "ad-limit_01"))])
        allocations, _ = self.plan_on(root)
        self.assertEqual(allocations, {("ad_13", "scope_29"): 110})

    def test_ads_in_one_scope_share_the_scope_cap(self):
        root = variant_dataset(self, [("secondary_reports", "UPDATE secondary_reports SET numerator = 1 WHERE report_id = ?",
                                       ("secondary-report_01",))], {"budget_usd": "300.0"})
        extraction = json.loads(json.dumps(EXTRACTION))
        extraction["amount_directive"]["amount_usd"] = None
        allocations, _ = self.plan_on(root, extraction)
        self.assertEqual(allocations, {("ad_13", "scope_29"): 110, ("ad_13", "scope_110"): 70})
        self.assertLessEqual(sum(v for (ad, scope), v in allocations.items() if scope == "scope_110"), 70)

    def test_a_shared_scope_cap_that_binds_two_ads_must_be_cited(self):
        """scope_110's $70 binds the sum $40 + $30 although neither ad's own amount equals it."""
        from evaluation.main import evaluate_case

        root = variant_dataset(self, [
            ("secondary_reports", "UPDATE secondary_reports SET numerator = 1 WHERE report_id = ?", ("secondary-report_01",)),
            ("ad_limits", "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
             ("ad-limit_fixture", "scope_110", "ad_13", 40.0, None, "2026-06-05", "2026-06-05", "fixture")),
        ], {"budget_usd": "300.0"})
        extraction = json.loads(json.dumps(EXTRACTION))
        extraction["amount_directive"]["amount_usd"] = None
        allocations, result = self.plan_on(root, extraction)
        self.assertEqual(allocations, {("ad_13", "scope_29"): 110, ("ad_13", "scope_110"): 40,
                                       ("ad_12", "scope_110"): 30})
        self.assertIn("scope_110", {r["source_id"] for r in json.loads(result["row"]["evidence_refs_json"])})
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        refs = json.loads(case["row"]["evidence_refs_json"])
        case["row"]["evidence_refs_json"] = json.dumps([r for r in refs if r["source_id"] != "scope_110"])
        path.write_text(json.dumps(case))
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("binding_caps_cited"), verdict["first_material_discrepancy"])
        self.assertIn("scope_110", verdict["first_material_discrepancy"])

    def test_a_binding_budget_goes_to_the_cheapest_supported_option_first(self):
        root = variant_dataset(self, request_changes={"budget_usd": "120.0"})
        extraction = json.loads(json.dumps(EXTRACTION))
        extraction["amount_directive"]["amount_usd"] = None
        allocations, _ = self.plan_on(root, extraction)
        self.assertEqual(allocations, {("ad_13", "scope_29"): 110, ("ad_12", "scope_110"): 10})

    def test_evaluator_rejects_a_split_that_ignores_cost_order(self):
        from evaluation.main import evaluate_case

        root = variant_dataset(self, request_changes={"budget_usd": "120.0",
                                                      "question": QUESTION.replace("$180", "$120")})
        extraction = json.loads(json.dumps(EXTRACTION))
        extraction["amount_directive"].update(excerpt="Divide the $120", amount_usd=120)
        self.plan_on(root, extraction)
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        case["row"]["allocations_json"] = json.dumps([
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 65}])
        path.write_text(json.dumps(case))
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("independent_split"), verdict["first_material_discrepancy"])


_CRASH_SCRIPT = """
import os, sys
sys.path.insert(0, {code!r}); sys.path.insert(0, {tests!r})
import test_m2
from main import plan_case
def fault(point):
    if point == {point!r}:
        os._exit(9)
plan_case("case_01", dataset_dir=test_m2.DATASET, request_csv=test_m2.SAMPLE, run_dir={run!r},
          runtime=test_m2.runtime_for(test_m2.ControlledTransport(), fault))
"""


class ProcessCrashTests(RunFixture):
    """A real process exit skips every finally block, as a power loss would."""

    def crash(self, point):
        import subprocess

        code = str(Path(__file__).resolve().parents[1])
        script = _CRASH_SCRIPT.format(code=code, tests=str(Path(__file__).resolve().parent), point=point,
                                      run=str(self.run_dir))
        finished = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=120,
                                  env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
        self.assertEqual(finished.returncode, 9, finished.stderr.decode()[-400:])

    def quota_events(self):
        return [json.loads(line) for line in (self.run_dir / "quota.jsonl").read_text().splitlines()]

    def test_reservation_left_in_flight_by_a_crash_is_debited_on_recovery(self):
        self.crash("after_dispatch_marker")
        before = self.quota_events()
        reserved = [e for e in before if e["type"] == "reserve"]
        self.assertEqual(len(reserved), 1)
        self.assertFalse(any(e["type"] == "settle" for e in before))
        result = self.plan()
        self.assertEqual(result["status"], "complete")
        after = self.quota_events()
        settles = {e["reservation_id"]: e for e in after if e["type"] == "settle"}
        self.assertEqual({e["reservation_id"] for e in after if e["type"] == "reserve"}, set(settles))
        self.assertEqual(settles[reserved[0]["reservation_id"]]["charged_tokens"], reserved[0]["tokens"])
        self.assertEqual(result["trace"]["operations"][0]["attempts"][0]["kind"], "unknown_acceptance")

    def test_saved_response_survives_a_process_crash(self):
        self.crash("after_saved_response")
        result = self.plan()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.transport.calls, ["media"])


class InterpretationTests(RunFixture):
    def test_extraction_excerpts_must_quote_the_request(self):
        bad = json.loads(json.dumps(EXTRACTION))
        bad["amount_directive"]["excerpt"] = "Spend everything"
        result = self.plan(transport=ControlledTransport(extraction=bad), model_reads_all=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("excerpt", result["reason"])

    def test_unsupported_amount_directive_holds_spend_and_stays_unresolved(self):
        other = json.loads(json.dumps(EXTRACTION))
        other["amount_directive"] = {"kind": "fixed_spend", "excerpt": "Divide the $180", "amount_usd": 180,
                                     "volume": None}
        result = self.plan(transport=ControlledTransport(extraction=other), model_reads_all=True)
        row = self.row(result)
        self.assertEqual((row["allocations_json"], float(row["unallocated_budget_usd"])), ([], 180.0))
        self.assertTrue(result["trace"]["unresolved"])
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("no_unnecessary_hold"))

    def test_unrecognised_constraint_is_kept_visible(self):
        extra = json.loads(json.dumps(EXTRACTION))
        extra["constraints"] = [{"kind": "other", "excerpt": "Seattle has a video and a text ad under review",
                                 "ad_id": None, "scope_id": None, "quantity": None}]
        result = self.plan(transport=ControlledTransport(extraction=extra))
        self.assertEqual(result["trace"]["unresolved"][0]["excerpt"], "Seattle has a video and a text ad under review")


class EvaluatorTests(RunFixture):
    def tamper(self, change):
        self.plan()
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        change(case["row"])
        path.write_text(json.dumps(case))
        return self.evaluate()

    @staticmethod
    def edit(field, mutate):
        def change(row):
            value = json.loads(row[field])
            row[field] = json.dumps(mutate(value) if mutate(value) is not None else value, separators=(",", ":"))
        return change

    def test_evaluator_has_its_own_read_path(self):
        source = (Path(__file__).resolve().parents[1] / "evaluation" / "main.py").read_text()
        for forbidden in ("import plan", "from plan", "import evidence", "from evidence", "import interpret",
                          "from interpret"):
            self.assertNotIn(forbidden, source)

    def test_clean_plan_passes(self):
        self.plan()
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "pass", verdict)
        self.assertGreaterEqual(len(verdict["checks_performed"]), 6)

    def test_guardrail_violation_fails(self):
        def fund_boston_video(row):
            allocations = json.loads(row["allocations_json"])
            allocations[1] = {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
            row["allocations_json"] = json.dumps(allocations)
        verdict = self.tamper(fund_boston_video)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("secondary", verdict["first_material_discrepancy"])

    def test_cap_violation_fails(self):
        def overfund(row):
            allocations = json.loads(row["allocations_json"])
            for item in allocations:
                if item["scope"]["scope_id"] == "scope_110":
                    item["allocation_usd"] = 70
            row["allocations_json"] = json.dumps(allocations)
            row["unallocated_budget_usd"] = "0"
        verdict = self.tamper(overfund)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("cap", verdict["first_material_discrepancy"])

    def test_budget_that_does_not_reconcile_fails(self):
        def drift(row):
            row["unallocated_budget_usd"] = "20"
        self.assertEqual(self.tamper(drift)["verdict"], "fail")

    def test_unnecessary_hold_fails(self):
        def underfund(row):
            allocations = json.loads(row["allocations_json"])
            for item in allocations:
                if item["scope"]["scope_id"] == "scope_29":
                    item["allocation_usd"] = 100
            row["allocations_json"] = json.dumps(allocations)
            row["unallocated_budget_usd"] = "25"
        verdict = self.tamper(underfund)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("hold", verdict["first_material_discrepancy"])

    def test_pending_reported_as_confirmed_fails(self):
        def confirm_pending(row):
            metrics = json.loads(row["decision_metrics_json"])
            for item in metrics:
                if item["secondary"]["status"] == "pending":
                    item["secondary"].update(status="confirmed", value=0, meets_limit=True)
            row["decision_metrics_json"] = json.dumps(metrics)
        verdict = self.tamper(confirm_pending)
        self.assertEqual(verdict["verdict"], "fail")

    def test_future_evidence_reference_fails(self):
        def cite_future(row):
            refs = json.loads(row["evidence_refs_json"])
            refs.append({"source_id": "secondary-report_05", "detail": "Seattle text settled"})
            row["evidence_refs_json"] = json.dumps(refs)
        verdict = self.tamper(cite_future)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("secondary-report_05", verdict["first_material_discrepancy"])

    def test_timestamp_outside_a_measured_segment_fails(self):
        def move(row):
            creative = json.loads(row["creative_recommendations_json"])
            creative[0]["reference"] = "00:11–00:12"
            row["creative_recommendations_json"] = json.dumps(creative)
        self.assertEqual(self.tamper(move)["verdict"], "fail")


REALISTIC = json.loads(json.dumps(EXTRACTION))
REALISTIC["constraints"] = [
    {"kind": "booking", "excerpt": "Boston's cheaper Starbucks video is on the booking list",
     "ad_id": "ad_13", "scope_id": "scope_110", "quantity": None},
    {"kind": "other", "excerpt": "Seattle has a video and a text ad under review",
     "ad_id": None, "scope_id": "scope_29", "quantity": None}]


class ReviewRegressionTests(RunFixture):
    """Regressions for the material findings of the M2 focused review."""

    def tamper(self, change, extraction=EXTRACTION):
        self.plan(transport=ControlledTransport(extraction=extraction))
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        change(case)
        path.write_text(json.dumps(case))
        return self.evaluate()

    def test_m1_unresolved_terms_are_reported_without_claiming_a_hold(self):
        """M2 binds no extracted constraint; it says so instead of implying spend was withheld."""
        row = self.row(self.plan(transport=ControlledTransport(extraction=REALISTIC)))
        allocations = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in row["allocations_json"]}
        self.assertEqual(allocations, EXPECTED_ALLOCATIONS)
        self.assertIn("not yet applied, so no spend is withheld for them", row["rationale"])
        self.assertIn("Boston's cheaper Starbucks video is on the booking list", row["rationale"])
        self.assertNotIn("hold dependent spend", row["rationale"])
        self.assertEqual(self.evaluate()["verdict"], "insufficient_evidence")

    def test_m1_rationale_gives_the_actual_reason_for_held_money(self):
        unsupported = json.loads(json.dumps(EXTRACTION))
        unsupported["amount_directive"]["kind"] = "fixed_spend"
        row = self.row(self.plan(transport=ControlledTransport(extraction=unsupported), model_reads_all=True))
        self.assertIn("$180 stays unallocated because the amount directive 'fixed_spend' is not applied yet",
                      row["rationale"])
        self.assertNotIn("no other eligible option has supported room", row["rationale"])

    def test_m2_planner_unresolved_items_never_switch_off_evaluator_checks(self):
        def underfund(case):
            allocations = json.loads(case["row"]["allocations_json"])
            for item in allocations:
                if item["scope"]["scope_id"] == "scope_29":
                    item["allocation_usd"] = 50
            case["row"]["allocations_json"] = json.dumps(allocations)
            case["row"]["unallocated_budget_usd"] = "75"
            case["trace"]["unresolved"] = [{"kind": "other", "excerpt": "anything", "reason": "x"}]
        verdict = self.tamper(underfund)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("no_unnecessary_hold"))

    def test_m3_evaluator_requires_every_arm_of_the_completed_comparison(self):
        def drop_arm(case):
            comparisons = json.loads(case["row"]["comparisons_json"])
            comparisons[0]["arm_results"] = comparisons[0]["arm_results"][:1]
            case["row"]["comparisons_json"] = json.dumps(comparisons)

        def drop_comparison(case):
            comparisons = json.loads(case["row"]["comparisons_json"])
            case["row"]["comparisons_json"] = json.dumps([c for c in comparisons if c["status"] != "analyzed"])

        def wrong_limit(case):
            comparisons = json.loads(case["row"]["comparisons_json"])
            comparisons[0]["met_secondary_limit"] = ["arm_01"]
            comparisons[0]["arm_results"][0]["secondary_value_pct"] = 3
            case["row"]["comparisons_json"] = json.dumps(comparisons)

        def membership_only(case):
            comparisons = json.loads(case["row"]["comparisons_json"])
            comparisons[0]["met_secondary_limit"] = ["arm_01", "arm_02"]
            case["row"]["comparisons_json"] = json.dumps(comparisons)

        for change in (drop_arm, drop_comparison, wrong_limit, membership_only):
            with self.subTest(change=change.__name__):
                try:
                    verdict = self.tamper(change)
                    self.assertEqual(verdict["verdict"], "fail")
                    self.assertTrue(verdict["first_material_discrepancy"].startswith("comparison_arms"),
                                    verdict["first_material_discrepancy"])
                finally:
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_m4_evaluator_derives_the_test_cue_and_its_media(self):
        def cat(case):
            creative = json.loads(case["row"]["creative_recommendations_json"])
            creative[0].update(reference="00:07–00:10", proposed_change="Open with a cat.")
            case["row"]["creative_recommendations_json"] = json.dumps(creative)

        def current_opening(case):
            creative = json.loads(case["row"]["creative_recommendations_json"])
            creative[0]["reference"] = "00:00–00:03"
            case["row"]["creative_recommendations_json"] = json.dumps(creative)

        def unrelated_shot(case):
            creative = json.loads(case["row"]["creative_recommendations_json"])
            creative[0]["proposed_change"] = "Open with a cat."
            case["row"]["creative_recommendations_json"] = json.dumps(creative)

        def other_media(case):
            case["trace"]["media_path"] = "media/starbucks/payment-and-rewards.mp4"

        for change in (cat, current_opening, unrelated_shot, other_media):
            with self.subTest(change=change.__name__):
                try:
                    verdict = self.tamper(change)
                    self.assertEqual(verdict["verdict"], "fail")
                    self.assertTrue(verdict["first_material_discrepancy"].startswith("timestamped_test"),
                                    verdict["first_material_discrepancy"])
                finally:
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_m5_saved_permanent_failure_is_not_resent(self):
        from providers import WireResponse

        class Refusing(ControlledTransport):
            def __call__(self, request, timeout):
                self.calls.append("text")
                return WireResponse(401, {}, {"error": "denied"})

        for _ in range(3):
            result = self.plan(transport=Refusing())
            self.assertEqual(result["status"], "incomplete")
        self.assertEqual(self.transport.calls, [])
        events = [json.loads(line) for line in (self.run_dir / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["event"] == "dispatch_started" for e in events), 1)

    def test_m6_durability_failure_stops_dispatch(self):
        from unittest import mock
        import operations
        from store import DurabilityError

        def failing_write(path, value, fault=None):
            raise OSError(28, "No space left on device")

        with mock.patch.object(operations, "atomic_write_json", failing_write):
            with self.assertRaises(DurabilityError):
                self.plan()
        self.assertEqual(self.transport.calls, ["text"])

    def test_m7_amount_must_appear_in_its_excerpt(self):
        for amount, excerpt in ((50, "Divide the $180"), (180, "Divide")):
            with self.subTest(amount=amount, excerpt=excerpt):
                extraction = json.loads(json.dumps(EXTRACTION))
                extraction["amount_directive"].update(amount_usd=amount, excerpt=excerpt)
                try:
                    result = self.plan(transport=ControlledTransport(extraction=extraction), model_reads_all=True)
                    self.assertEqual(result["status"], "incomplete")
                    self.assertIn("amount_directive", result["reason"])
                finally:
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_m8_row_is_validated_before_publication(self):
        from unittest import mock
        import main
        import plan

        real = plan.build_plan

        def ungrounded(*args, **kwargs):
            row, trace = real(*args, **kwargs)
            row["evidence_refs_json"].append({"source_id": "secondary-report_05", "detail": "future"})
            return row, trace

        with mock.patch.object(main, "build_plan", ungrounded):
            result = self.plan()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("secondary-report_05", result["reason"])
        self.assertFalse((self.run_dir / "cases" / "case_01.json").exists())

    def test_observed_video_must_belong_to_the_tested_ad(self):
        from interpret import validate_rules
        from evidence import load_case
        from plan import build_plan

        evidence = load_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE)
        rules = validate_rules(EXTRACTION, evidence.request["question"])
        row, _ = build_plan(evidence, rules, OBSERVATION["shots"], observed_ad_id="ad_12")
        self.assertEqual(row["creative_recommendations_json"], [])


class GroundingCrossCheckTests(RunFixture):
    """Gaps found by applying the independent Antigravity contract (b4747ed) to the M2 row."""

    tamper = ReviewRegressionTests.tamper

    def test_row_cites_the_request_and_every_binding_cap(self):
        row = self.row(self.plan())
        refs = {ref["source_id"]: ref["detail"] for ref in row["evidence_refs_json"]}
        self.assertIn("case_01", refs)
        self.assertIn("$180", refs["case_01"])
        self.assertIn("scope_29", refs)
        self.assertIn("$110", refs["scope_29"])
        self.assertIn("ad-limit_01", refs)
        self.assertEqual(self.evaluate()["verdict"], "pass")

    def test_evaluator_fails_a_row_missing_a_binding_cap_citation(self):
        for dropped in ("scope_29", "ad-limit_01"):
            def drop(case):
                refs = json.loads(case["row"]["evidence_refs_json"])
                case["row"]["evidence_refs_json"] = json.dumps([r for r in refs if r["source_id"] != dropped])
            with self.subTest(dropped=dropped):
                try:
                    verdict = self.tamper(drop)
                    self.assertEqual(verdict["verdict"], "fail")
                    self.assertTrue(verdict["first_material_discrepancy"].startswith("binding_caps_cited"),
                                    verdict["first_material_discrepancy"])
                    self.assertIn(dropped, verdict["first_material_discrepancy"])
                finally:
                    shutil.rmtree(self.run_dir, ignore_errors=True)


GROQ_JSON_FAILURE = (b'{"error":{"message":"Failed to generate JSON. Please adjust your prompt. See '
                     b"'failed_generation' for more details.\",\"type\":\"invalid_request_error\","
                     b'"code":"json_validate_failed","failed_generation":""}}')


class LiveSampleRegressionTests(RunFixture):
    """The first live sample got Groq HTTP 400 with a 202-byte body that the client discarded."""

    def test_an_http_error_body_is_kept_only_as_a_sanitized_provider_error(self):
        from urllib.request import Request
        from providers import send_http
        from test_agent import local_server

        secret = "gs" "k_FixtureSecretValue123"
        bodies = {
            "groq_json_failure": (GROQ_JSON_FAILURE,
                                  {"type": "invalid_request_error", "code": "json_validate_failed",
                                   "failed_generation_chars": 0}),
            "message_echoes_a_secret": (json.dumps({"error": {
                "message": f"Invalid API Key {secret}", "type": "invalid_request_error",
                "code": "invalid_api_key", "failed_generation": "abc"}}).encode(),
                {"type": "invalid_request_error", "code": "invalid_api_key", "failed_generation_chars": 3}),
            "credential_shaped_code": (json.dumps({"error": {"type": secret, "code": secret}}).encode(),
                                       {}),
            "not_json": (b"<html>bad gateway</html>", {}),
        }
        for name, (raw, expected) in bodies.items():
            with self.subTest(name=name):
                def handler(request, raw=raw):
                    request.send_response(400)
                    request.send_header("Content-Type", "application/json")
                    request.send_header("Content-Length", str(len(raw)))
                    request.end_headers()
                    request.wfile.write(raw)

                response = send_http(Request(local_server(self, handler), data=b"{}", method="POST"), 5.0)
                self.assertEqual(response.status, 400)
                self.assertEqual(response.body, {"error": expected} if expected else {})
                self.assertNotIn(secret, json.dumps(response.body))

    def test_a_provider_rejection_names_its_code_in_the_attempt_and_reason(self):
        from providers import WireResponse

        sanitized = {"error": {"type": "invalid_request_error", "code": "json_validate_failed",
                               "failed_generation_chars": 0}}
        calls = []

        def reject(request, timeout):
            calls.append(request)
            return WireResponse(400, {}, sanitized)

        for crash in (None, "after_saved_response"):
            with self.subTest(crash=crash):
                try:
                    if crash:
                        with self.assertRaises(SimulatedCrash):
                            self.plan(transport=reject, faults=crash_at(crash))
                    result = self.plan(transport=reject)
                    self.assertEqual(result["status"], "incomplete")
                    self.assertEqual(result["reason"], "rule extraction failed: " + (
                        "terminal invalid_request (json_validate_failed) recorded; not re-sent" if crash
                        else "invalid_request (json_validate_failed)"))
                    attempt = result["trace"]["operations"][0]["attempts"][0]
                    self.assertEqual((attempt["kind"], attempt["provider_error"]),
                                     ("invalid_request", "json_validate_failed"))
                    events = [json.loads(line) for line in (self.run_dir / "attempts.jsonl").read_text().splitlines()]
                    self.assertEqual([e.get("provider_error") for e in events if e["event"] == "finished"],
                                     ["json_validate_failed"])
                    self.assertEqual(len(calls), 1)
                finally:
                    calls.clear()
                    self.transport = None
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_groq_gpt_oss_requests_low_reasoning_effort(self):
        from providers import FreeRoute, _request

        def payload(provider, model):
            route = FreeRoute(provider, model, "fixture-key-value", True, "fixture-account")
            return json.loads(_request(route, "Return a JSON object.", 1024, None).data)

        self.assertEqual(payload("groq", "openai/gpt-oss-20b")["reasoning_effort"], "low")
        self.assertEqual(payload("groq", "openai/gpt-oss-20b")["max_completion_tokens"], 1024)
        self.assertNotIn("reasoning_effort", payload("groq", "llama-3.1-8b-instant"))
        self.assertNotIn("reasoning_effort", json.dumps(payload("gemini", "gemini-3.5-flash-lite")))


class ReReviewRegressionTests(RunFixture):
    """F-1 of the M2 re-review and the design's verdict wording."""

    def test_malformed_rows_become_incomplete_records_instead_of_crashing(self):
        from unittest import mock
        import main
        import plan

        real = plan.build_plan
        damage = {
            "non_object_allocation": lambda row: row.update(allocations_json=[1]),
            "non_numeric_unallocated": lambda row: row.update(unallocated_budget_usd=None),
            "non_object_reference": lambda row: row["evidence_refs_json"].append("x"),
            "non_object_metric": lambda row: row["decision_metrics_json"].append("x"),
        }
        for name, change in damage.items():
            with self.subTest(name=name):
                def broken(*args, change=change, **kwargs):
                    row, trace = real(*args, **kwargs)
                    change(row)
                    return row, trace
                try:
                    with mock.patch.object(main, "build_plan", broken):
                        result = self.plan()
                    self.assertEqual(result["status"], "incomplete")
                    self.assertIn("row failed validation", result["reason"])
                    self.assertTrue((self.run_dir / "cases" / "case_01.incomplete.json").exists())
                    self.assertFalse((self.run_dir / "cases" / "case_01.json").exists())
                finally:
                    self.transport = None
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_verdict_uses_the_design_fields(self):
        self.plan()
        verdict = self.evaluate()
        self.assertEqual(set(verdict), {"case_id", "verdict", "reason", "first_material_discrepancy",
                                        "affected_claims", "source_ids", "checks_performed", "unresolved"})
        self.assertEqual((verdict["verdict"], verdict["first_material_discrepancy"], verdict["affected_claims"]),
                         ("pass", None, []))
        self.assertTrue(verdict["reason"])
        self.assertTrue({"case_01", "scope_29", "ad-limit_01", "secondary-report_01"} <= set(verdict["source_ids"]))
        self.assertNotIn("secondary-report_05", verdict["source_ids"])
        self.assertTrue(all({"check", "passed", "detail"} == set(c) for c in verdict["checks_performed"]))

    def test_a_failed_verdict_names_the_affected_claims_and_reason(self):
        def overfund(case):
            allocations = json.loads(case["row"]["allocations_json"])
            allocations[1]["allocation_usd"] = 70
            case["row"]["allocations_json"] = json.dumps(allocations)
            case["row"]["unallocated_budget_usd"] = "0"
        verdict = ReviewRegressionTests.tamper(self, overfund)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("caps", verdict["affected_claims"])
        self.assertEqual(verdict["reason"], verdict["first_material_discrepancy"])


class SimulatedCrash(Exception):
    pass


def crash_at(point, after=1):
    seen = {"count": 0}

    def fault(name):
        if name == point:
            seen["count"] += 1
            if seen["count"] == after:
                raise SimulatedCrash(point)
    return fault


class AttemptRecoveryTests(RunFixture):
    def events(self):
        path = self.run_dir / "attempts.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_attempt_recovery_crash_before_dispatch_marker_needs_no_debit(self):
        with self.assertRaises(SimulatedCrash):
            self.plan(faults=crash_at("before_dispatch_marker"))
        self.assertEqual(self.transport.calls, [])
        self.assertFalse(any(e["event"] == "dispatch_started" for e in self.events()))
        result = self.plan()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.transport.calls, ["text", "media"])
        first = result["trace"]["operations"][0]
        self.assertEqual(len(first["attempts"]), 1)

    def test_attempt_recovery_unknown_acceptance_is_debited_and_bounded(self):
        with self.assertRaises(SimulatedCrash):
            self.plan(faults=crash_at("after_dispatch_marker"))
        self.assertEqual(self.transport.calls, [])
        result = self.plan()
        self.assertEqual(result["status"], "complete")
        extract = result["trace"]["operations"][0]
        self.assertEqual([a["kind"] for a in extract["attempts"]], ["unknown_acceptance", "ok"])
        self.assertEqual(extract["attempts"][0]["usage_status"], "unknown")
        self.assertGreater(extract["attempts"][0]["debited_tokens"], 0)
        self.assertLessEqual(len(extract["attempts"]), 3)

    def test_attempt_recovery_unknown_attempts_consume_the_three_attempt_budget(self):
        for _ in range(3):
            with self.assertRaises(SimulatedCrash):
                self.plan(faults=crash_at("after_dispatch_marker"))
        result = self.plan()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("attempt", result["reason"])
        self.assertEqual(self.transport.calls, [])

    def test_attempt_recovery_saved_response_is_reused_without_another_call(self):
        with self.assertRaises(SimulatedCrash):
            self.plan(faults=crash_at("after_saved_response"))
        self.assertEqual(self.transport.calls, ["text"])
        result = self.plan(transport=ControlledTransport())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.transport.calls, ["media"])
        self.assertEqual([a["kind"] for a in result["trace"]["operations"][0]["attempts"]], ["ok"])

    def test_attempt_recovery_interrupted_verdict_is_rebuilt_without_inference(self):
        from main import main

        with self.assertRaises(SimulatedCrash):
            main(["--dataset-dir", str(DATASET), "--sample-case", "case_01", "--run-dir", str(self.run_dir)],
                 runtime=runtime_for(ControlledTransport(), crash_at("during_verdict_publication")))
        self.assertTrue((self.run_dir / "cases" / "case_01.json").exists())
        self.assertFalse((self.run_dir / "verdicts" / "case_01.json").exists())
        transport = ControlledTransport()
        code = main(["--dataset-dir", str(DATASET), "--sample-case", "case_01", "--run-dir", str(self.run_dir),
                     "--resume"], runtime=runtime_for(transport))
        self.assertEqual(code, 0)
        self.assertEqual(transport.calls, [])
        self.assertEqual(sorted(p.name for p in (self.run_dir / "verdicts").iterdir()), ["case_01.json"])

    def test_attempt_recovery_quota_journal_survives_a_crash(self):
        with self.assertRaises(SimulatedCrash):
            self.plan(faults=crash_at("after_dispatch_marker"))
        from quota import QuotaLedger

        events = [json.loads(line) for line in (self.run_dir / "quota.jsonl").read_text().splitlines()]
        self.assertTrue(any(event["type"] == "reserve" for event in events))
        QuotaLedger.replay(events)

    def test_resume_with_changed_configuration_is_refused(self):
        self.plan()
        from main import ManifestMismatch

        with self.assertRaises(ManifestMismatch):
            self.plan(transport=ControlledTransport(), text_model="openai/gpt-oss-120b")

    def test_torn_final_journal_line_is_preserved_and_truncated(self):
        from store import RunStore

        self.plan()
        journal = self.run_dir / "attempts.jsonl"
        good = journal.read_bytes()
        journal.write_bytes(good + b'{"event": "dispatch_sta')
        store = RunStore.open(self.run_dir)
        self.assertEqual(journal.read_bytes(), good)
        self.assertTrue(list(self.run_dir.glob("attempts.jsonl.torn-*")))
        self.assertEqual(len(store.read_attempt_events()), len(good.splitlines()))

    def test_earlier_journal_corruption_stops(self):
        from store import JournalCorrupt, RunStore

        self.plan()
        journal = self.run_dir / "attempts.jsonl"
        lines = journal.read_bytes().splitlines(keepends=True)
        journal.write_bytes(lines[0] + b"not json\n" + b"".join(lines[1:]))
        with self.assertRaises(JournalCorrupt):
            RunStore.open(self.run_dir)


class SupportHelperTests(unittest.TestCase):
    def test_active_labels_reports_unexpired_declarations(self):
        from quota import QuotaLedger, QuotaWindow

        at = datetime(2026, 12, 13, tzinfo=timezone.utc)
        ledger = QuotaLedger()
        self.assertEqual(ledger.active_labels("groq", "org", at=at), set())
        ledger.declare("groq", "org", (QuotaWindow("requests", 5, at + timedelta(minutes=1), "requests/1m"),
                                       QuotaWindow("tokens", 50, at + timedelta(days=1), "tokens/24h")), at=at)
        self.assertEqual(ledger.active_labels("groq", "org", at=at), {"requests/1m", "tokens/24h"})
        self.assertEqual(ledger.active_labels("groq", "org", at=at + timedelta(minutes=2)), {"tokens/24h"})

    def test_saved_response_is_classified_like_a_live_one(self):
        from providers import FreeRoute, WireResponse, interpret_saved_response

        route = FreeRoute("groq", "openai/gpt-oss-20b", "fixture-key", True, "org")
        ok = interpret_saved_response(route, WireResponse(200, {}, groq_body({"a": 1})))
        self.assertEqual((ok["failure"], ok["value"], ok["usage"].total), ("ok", {"a": 1}, 1150))
        wrong = interpret_saved_response(route, WireResponse(200, {}, groq_body({"a": 1}, model="other")))
        self.assertEqual((wrong["failure"], wrong["value"]), ("model_mismatch", None))


class LedgerRecoveryTests(unittest.TestCase):
    def test_resume_renews_only_expired_windows_and_keeps_day_consumption(self):
        from operations import recover_ledger
        from quota import QuotaLedger, QuotaWindow
        from store import RunStore

        with tempfile.TemporaryDirectory() as temp:
            store = RunStore.open(Path(temp) / "run")
            now = datetime.now(timezone.utc)
            earlier = now - timedelta(minutes=2)
            ledger = QuotaLedger(journal=store.append_quota_event)
            day = [QuotaWindow("requests", 1000, earlier + timedelta(days=1), "requests/24h"),
                   QuotaWindow("tokens", 200_000, earlier + timedelta(days=1), "tokens/24h")]
            ledger.declare("groq", "org", day + [QuotaWindow("requests", 30, earlier + timedelta(minutes=1), "requests/1m"),
                                                 QuotaWindow("tokens", 8000, earlier + timedelta(minutes=1), "tokens/1m")],
                           at=earlier)
            ledger.settle(ledger.reserve("groq", "org", 3000, at=earlier), used_tokens=None, headers={}, at=earlier)
            renewed = [QuotaWindow("requests", 30, now + timedelta(minutes=1), "requests/1m"),
                       QuotaWindow("tokens", 8000, now + timedelta(minutes=1), "tokens/1m"),
                       QuotaWindow("requests", 1000, now + timedelta(days=1), "requests/24h"),
                       QuotaWindow("tokens", 200_000, now + timedelta(days=1), "tokens/24h")]
            recovered = recover_ledger(RunStore.open(Path(temp) / "run"), {("groq", "org"): renewed})
            self.assertEqual(recovered.headroom("groq", "org", at=now), {"requests": 30, "tokens": 8000})
            self.assertEqual(recovered.window_headroom("groq", "org", "tokens/24h", at=now), 197_000)


class AtomicPublicationTests(unittest.TestCase):
    def test_atomic_write_never_leaves_a_partial_target(self):
        from store import atomic_write_json

        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "cases" / "x.json"
            atomic_write_json(target, {"a": 1})

            def boom(point):
                if point == "before_replace":
                    raise SimulatedCrash(point)

            with self.assertRaises(SimulatedCrash):
                atomic_write_json(target, {"a": 2}, fault=boom)
            self.assertEqual(json.loads(target.read_text()), {"a": 1})
            self.assertEqual([p.name for p in target.parent.iterdir()], ["x.json"])


if __name__ == "__main__":
    unittest.main()


class ClauseBindingTests(RunFixture):
    """M3: deterministic binding of general clause forms, with the model reading only the residual."""

    QUALIFIER = "Count one first paid app order per new customer after an ad-attributed install, once a participating store fulfills it."

    def test_case_01_clauses_are_bound_and_only_context_is_residual(self):
        from clauses import bind_clauses

        bound = bind_clauses(QUESTION, budget_usd="180.0")
        self.assertEqual(bound.raw["amount_directive"]["kind"], "divide_budget")
        self.assertEqual(bound.raw["amount_directive"]["amount_usd"], 180)
        self.assertTrue(bound.raw["test_request"]["requested"])
        self.assertEqual(bound.raw["test_request"]["element"], "opening_shot")
        self.assertTrue(bound.raw["test_request"]["needs_timestamp"])
        self.assertEqual([e["topic"] for e in bound.raw["required_explanations"]], ["pending_result"])
        self.assertEqual(bound.raw["qualifying_event_excerpt"], self.QUALIFIER)
        self.assertEqual(bound.residual, ("Boston's cheaper Starbucks video is on the booking list and Seattle has a "
                                          "video and a text ad under review.",))

    def test_an_envelope_must_name_the_request_budget(self):
        from clauses import bind_clauses

        self.assertEqual(bind_clauses("Can we commit the last $180 today?", budget_usd="180.0")
                         .raw["amount_directive"]["amount_usd"], 180)
        other = bind_clauses("Can we commit the last $90 today?", budget_usd="180.0")
        self.assertEqual(other.raw["amount_directive"]["kind"], "none")
        self.assertEqual(other.residual, ("Can we commit the last $90 today?",))

    def test_the_model_reads_only_residual_sentences(self):
        self.plan()
        text_requests = [json.loads(r.data)["messages"][0]["content"] for r in self.transport.requests
                         if "groq.com" in r.full_url]
        self.assertEqual(len(text_requests), 1)
        self.assertIn("Boston's cheaper Starbucks video is on the booking list", text_requests[0])
        self.assertNotIn("Divide the $180", text_requests[0])
        self.assertNotIn(self.QUALIFIER, text_requests[0])

    def fully_bound_root(self):
        question = ("Can we commit the last $180 today? Require at least 10 confirmed outcomes before funding an "
                    "unproven option. " + self.QUALIFIER)
        return variant_dataset(self, request_changes={"question": question})

    def test_a_fully_bound_request_needs_no_text_call_and_enforces_minimum_outcomes(self):
        from evaluation.main import evaluate_case
        from main import plan_case

        root = self.fully_bound_root()
        transport = ControlledTransport()
        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=self.run_dir, runtime=runtime_for(transport))
        self.assertEqual(result["status"], "complete")
        self.assertNotIn("text", transport.calls)
        allocations = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                       for a in json.loads(result["row"]["allocations_json"])}
        self.assertEqual(allocations, {("ad_13", "scope_29"): 110})
        self.assertIn("fewer than 10 confirmed outcomes", result["row"]["rationale"])
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertEqual(verdict["verdict"], "pass", verdict["reason"])

    def test_evaluator_independently_fails_funding_below_the_minimum(self):
        from evaluation.main import evaluate_case
        from main import plan_case

        root = self.fully_bound_root()
        plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                  run_dir=self.run_dir, runtime=runtime_for(ControlledTransport()))
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        case["row"]["allocations_json"] = json.dumps([
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}])
        case["row"]["unallocated_budget_usd"] = "15"
        path.write_text(json.dumps(case))
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("ad_12", verdict["first_material_discrepancy"])


class MeasuredSettlementTests(unittest.TestCase):
    def test_measured_usage_is_charged_and_unknown_usage_keeps_the_reservation(self):
        from quota import QuotaLedger, QuotaWindow

        at = datetime(2026, 12, 13, tzinfo=timezone.utc)
        for used, charged in ((120, 120), (500, 500), (None, 300)):
            with self.subTest(used=used):
                ledger = QuotaLedger()
                ledger.declare("groq", "acct", (QuotaWindow("requests", 3, at + timedelta(hours=1)),
                                                QuotaWindow("tokens", 1000, at + timedelta(hours=1))), at=at)
                self.assertEqual(ledger.settle(ledger.reserve("groq", "acct", 300, at=at), used_tokens=used,
                                               headers={}, at=at), charged)
                self.assertEqual(ledger.headroom("groq", "acct", at=at)["tokens"], 1000 - charged)


class ClauseRoleTests(unittest.TestCase):
    """Recurring wordings get one role by meaning, whatever ids, amounts or dates they carry."""

    def roles(self, text, budget="180.0"):
        from clauses import bind_clauses

        return dict(bind_clauses(text, budget_usd=budget).spans)

    def test_decision_questions_and_default_guidance_are_bound_as_planner_behaviour(self):
        for sentence in ("Which version should we fund, where, and how much?",
                         "Use the settled historical secondary rate to check eligibility.",
                         "Use ad_77 as the reference extract for this review.",
                         "Use delivery_2 as the reference extract for this review.",
                         "Account note: Use the available room in each approved market where the delivery-level results support it."):
            with self.subTest(sentence=sentence):
                self.assertEqual(self.roles(sentence), {sentence: "default_behavior"})

    def test_reporting_asks_are_understood_but_marked_as_needing_comparison_support(self):
        for sentence in ("Report both completed arms and what actually changed.",
                         "Say whether the proposed creative comparison should affect today’s spend."):
            with self.subTest(sentence=sentence):
                self.assertEqual(self.roles(sentence), {sentence: "reporting_ask"})

    def test_enforceable_terms_the_planner_cannot_apply_stay_open(self):
        from clauses import bind_clauses

        text = ("The shared cap covers ad_12 and ad_13 together. The shared cap published and effective on 2026-06-01 "
                "was $70. Book at most one complete block at its signed amount. No partial blocks. "
                "The audited rate must be at least 4%.")
        bound = bind_clauses(text, budget_usd="180.0")
        self.assertEqual(bound.residual, ())
        self.assertEqual([kind for _, kind, _ in bound.open_terms],
                         ["cap", "cap", "booking", "booking", "minimum_evidence"])
        self.assertEqual(len(bound.raw["constraints"]), 5)

    def test_open_terms_become_unresolved_rules_and_the_verdict_is_not_a_pass(self):
        from evaluation.main import evaluate_case
        from main import plan_case

        question = ("Can we commit the last $180 today? The shared cap covers ad_12 and ad_13 together. "
                    + ClauseBindingTests.QUALIFIER)
        root = variant_dataset(self, request_changes={"question": question})
        transport = ControlledTransport()
        run_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, run_dir, True)
        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=run_dir / "run", runtime=runtime_for(transport))
        self.assertEqual(result["status"], "complete")
        self.assertNotIn("text", transport.calls)
        self.assertIn("The shared cap covers ad_12 and ad_13 together.",
                      [u["excerpt"] for u in result["trace"]["unresolved"]])
        self.assertIn("not yet applied, so no spend is withheld", result["row"]["rationale"])
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=run_dir / "run")
        self.assertEqual(verdict["verdict"], "insufficient_evidence")

    def test_unrecognized_and_brand_specific_sentences_stay_residual(self):
        from clauses import bind_clauses

        text = "Boston's cheaper video is on the booking list. Which version should we fund, where, and how much?"
        bound = bind_clauses(text, budget_usd="180.0")
        self.assertEqual(bound.residual, ("Boston's cheaper video is on the booking list.",))

    def test_a_question_that_names_an_amount_other_than_the_budget_is_not_bound(self):
        from clauses import bind_clauses

        bound = bind_clauses("Where should the next $90 go?", budget_usd="180.0")
        self.assertEqual(bound.residual, ("Where should the next $90 go?",))


class ImplicitBudgetTests(RunFixture):
    """A request that names no amount other than its budget asks where the request budget should go."""

    def run_question(self, question, extraction=None):
        from evaluation.main import evaluate_case
        from main import plan_case

        root = variant_dataset(self, request_changes={"question": question})
        transport = ControlledTransport(extraction=extraction or EXTRACTION)
        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=self.run_dir, runtime=runtime_for(transport))
        verdict = (evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                 run_dir=self.run_dir) if result["status"] == "complete" else None)
        return result, verdict, transport

    def test_no_amount_directive_allocates_the_request_budget_and_the_evaluator_agrees(self):
        result, verdict, transport = self.run_question(
            "Which version should we fund, where, and how much? " + ClauseBindingTests.QUALIFIER)
        self.assertEqual(result["status"], "complete")
        self.assertNotIn("text", transport.calls)
        allocations = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                       for a in json.loads(result["row"]["allocations_json"])}
        self.assertEqual(allocations, EXPECTED_ALLOCATIONS)
        self.assertEqual(result["trace"]["amount_directive"]["kind"], "request_budget")
        self.assertEqual(verdict["verdict"], "pass", verdict["reason"])

    def test_a_different_amount_in_the_request_is_never_replaced_by_the_budget(self):
        none = json.loads(json.dumps(EXTRACTION))
        none["amount_directive"] = {"kind": "none", "excerpt": "", "amount_usd": None, "volume": None}
        none["required_explanations"] = []
        none["test_request"] = {"requested": False, "element": None, "needs_timestamp": False, "excerpt": None}
        result, verdict, _ = self.run_question(
            "Where should the next $90 go? " + ClauseBindingTests.QUALIFIER, extraction=none)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(json.loads(result["row"]["allocations_json"]), [])
        self.assertEqual(result["row"]["unallocated_budget_usd"], "180")
        self.assertEqual(verdict["verdict"], "insufficient_evidence")


class RevisedOutcomeAgreementTests(RunFixture):
    """A delivery with two qualifying outcome rows must read as unknown on both sides, not as the last row."""

    def test_planner_and_evaluator_agree_when_a_comparison_delivery_has_two_outcome_rows(self):
        from evaluation.main import evaluate_case
        from main import plan_case

        root = variant_dataset(self, [(
            "outcome_reports",
            "INSERT INTO outcome_reports (report_id, delivery_id, event, stage, count, reported_on, settles_on, "
            "measurement_definition) SELECT 'outcome-report_fixture', delivery_id, event, stage, count + 3, "
            "'2026-06-04', NULL, 'alternate definition' FROM outcome_reports "
            "WHERE delivery_id = 'delivery_02' AND stage = 'outcome'", ())])
        result = plan_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                           run_dir=self.run_dir, runtime=runtime_for(ControlledTransport()))
        self.assertEqual(result["status"], "complete")
        arms = {a["arm_id"]: a for c in json.loads(result["row"]["comparisons_json"]) if c["status"] == "analyzed"
                for a in c["arm_results"]}
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=root / "sample_marketing_requests.csv",
                                run_dir=self.run_dir)
        self.assertNotIn("comparison_arms", verdict["affected_claims"], verdict["reason"])
        self.assertIsNone(arms["arm_02"]["outcomes"])


class CompactPromptTests(unittest.TestCase):
    def test_the_extraction_prompt_carries_only_the_unbound_sentences_and_the_vocabulary(self):
        from clauses import bind_clauses
        from evidence import load_case
        from interpret import extraction_prompt

        request = load_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE).request
        residual = " ".join(bind_clauses(request["question"], budget_usd=request["budget_usd"]).residual)
        prompt = extraction_prompt(request, residual)
        self.assertIn(residual, prompt)
        self.assertNotIn("Divide the $180", prompt)
        for noise in ("success_event", "secondary_operator", "decision_deadline", "Request fields"):
            self.assertNotIn(noise, prompt)
        for vocabulary in ("divide_budget", "opening_shot", "minimum_evidence", "excerpt"):
            self.assertIn(vocabulary, prompt)
        self.assertLess(len(prompt.encode()), 1250)


class GoldfishRegressionTests(RunFixture):
    """The six MATERIAL findings recorded in gate_f_reviews/m2_goldfish_ccccbcf.md, reproduced on the current code."""

    def analyzed(self, case):
        comparisons = json.loads(case["row"]["comparisons_json"])
        return comparisons, next(c for c in comparisons if c["status"] == "analyzed")

    def test_g1_arm_cost_and_finding_must_follow_the_recomputed_results(self):
        def cost(case):
            comparisons, analyzed = self.analyzed(case)
            analyzed["arm_results"][0]["cost_per_outcome_usd"] = 900
            case["row"]["comparisons_json"] = json.dumps(comparisons)

        def finding(case):
            comparisons, analyzed = self.analyzed(case)
            analyzed["finding"] = "Boston video passes at 3% and should receive the spend"
            case["row"]["comparisons_json"] = json.dumps(comparisons)
        for change in (cost, finding):
            with self.subTest(change=change.__name__):
                try:
                    verdict = ReviewRegressionTests.tamper(self, change)
                    self.assertEqual(verdict["verdict"], "fail")
                    self.assertTrue(verdict["first_material_discrepancy"].startswith("comparison_arms"),
                                    verdict["first_material_discrepancy"])
                finally:
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_g2_the_proposed_comparison_must_match_the_observed_cue(self):
        def variant(case):
            comparisons = json.loads(case["row"]["comparisons_json"])
            proposed = next(c for c in comparisons if c["status"] == "proposed")
            proposed["arms"] = ["current opening", "open on a cat"]
            proposed["varied"] = ["cat opening shot"]
            case["row"]["comparisons_json"] = json.dumps(comparisons)
        verdict = ReviewRegressionTests.tamper(self, variant)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("timestamped_test"),
                        verdict["first_material_discrepancy"])

    def test_g3_the_request_and_a_binding_zero_cap_must_be_cited(self):
        from evaluation.main import evaluate_case
        from main import plan_case

        def drop_request(case):
            refs = json.loads(case["row"]["evidence_refs_json"])
            case["row"]["evidence_refs_json"] = json.dumps([r for r in refs if r["source_id"] != "case_01"])
        verdict = ReviewRegressionTests.tamper(self, drop_request)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(verdict["first_material_discrepancy"].startswith("binding_caps_cited"))
        shutil.rmtree(self.run_dir, ignore_errors=True)

        root = variant_dataset(self, [("ad_limits", "UPDATE ad_limits SET max_spend_usd = 0 WHERE limit_id = ?",
                                       ("ad-limit_01",))])
        request_csv = root / "sample_marketing_requests.csv"
        result = plan_case("case_01", dataset_dir=root, request_csv=request_csv, run_dir=self.run_dir,
                           runtime=runtime_for(ControlledTransport()))
        self.assertNotIn(("ad_12", "scope_110"), {(a["ad_variant_id"], a["scope"]["scope_id"])
                                                  for a in json.loads(result["row"]["allocations_json"])})
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        refs = json.loads(case["row"]["evidence_refs_json"])
        case["row"]["evidence_refs_json"] = json.dumps([r for r in refs if r["source_id"] != "ad-limit_01"])
        path.write_text(json.dumps(case))
        verdict = evaluate_case("case_01", dataset_dir=root, request_csv=request_csv, run_dir=self.run_dir)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("ad-limit_01", verdict["first_material_discrepancy"])

    def test_g4_the_amount_must_be_a_positive_dollar_figure_in_its_excerpt(self):
        from interpret import ExtractionError, validate_rules

        question = QUESTION + " Keep uninstalls below 10%. Refund -$5 if late."
        for amount, excerpt in ((10, "Keep uninstalls below 10%"), (5, "Refund -$5 if late"),
                                (2, "Divide the $180 across 2 ads")):
            raw = json.loads(json.dumps(EXTRACTION))
            raw["amount_directive"].update(kind="divide_budget", excerpt=excerpt, amount_usd=amount)
            with self.subTest(excerpt=excerpt), self.assertRaises(ExtractionError):
                validate_rules(raw, question.replace("Divide the $180 using", "Divide the $180 across 2 ads using"))
        raw = json.loads(json.dumps(EXTRACTION))
        self.assertEqual(validate_rules(raw, QUESTION).amount_usd, 180)

    def test_g5_malformed_rows_and_negative_or_unplaced_allocations_are_incomplete(self):
        from unittest import mock
        import main
        import plan

        real = plan.build_plan
        damage = {
            "metric_is_none": lambda row: row.update(decision_metrics_json=[None]),
            "reference_without_id": lambda row: row.update(evidence_refs_json=[{}]),
            "negative_and_unplaced": lambda row: row.update(
                allocations_json=[{"allocation_usd": -5}, {"allocation_usd": 170}], unallocated_budget_usd=15),
        }
        for name, change in damage.items():
            with self.subTest(name=name):
                def broken(*args, change=change, **kwargs):
                    row, trace = real(*args, **kwargs)
                    change(row)
                    return row, trace
                try:
                    with mock.patch.object(main, "build_plan", broken):
                        result = self.plan()
                    self.assertEqual(result["status"], "incomplete")
                    self.assertIn("row failed validation", result["reason"])
                finally:
                    self.transport = None
                    shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_g6_a_local_save_failure_is_not_recorded_as_a_provider_failure(self):
        from providers import WireResponse

        body = groq_body(EXTRACTION)
        body["system_fingerprint"] = "fp_\ud800"

        class Odd(ControlledTransport):
            def __call__(self, request, timeout):
                self.calls.append("text" if "groq.com" in request.full_url else "media")
                if "groq.com" in request.full_url:
                    return WireResponse(200, {}, body)
                return super().__call__(request, timeout)
        extraction = json.loads(json.dumps(EXTRACTION))
        extraction["amount_directive"] = {"kind": "none", "excerpt": "", "amount_usd": None, "volume": None}
        result = self.plan(transport=Odd(), model_reads_all=True)
        self.assertEqual(result["status"], "complete", result.get("reason"))
        events = [json.loads(line) for line in (self.run_dir / "attempts.jsonl").read_text().splitlines()]
        self.assertNotIn("invalid_request", [e.get("kind") for e in events])


class FullRunTests(RunFixture):
    """The dataset-wide loop: every requested case goes through plan_case and evaluate_case, nothing is filled in."""

    def setUp(self):
        super().setUp()
        self.reports = self.run_dir.parent / "reports"
        self.csv = self.run_dir.parent / "output.csv"

    def run_loop(self, runtime, case_ids=None, **kwargs):
        from runner import run_cases

        return run_cases(dataset_dir=DATASET, request_csv=SAMPLE, run_dir=self.run_dir, runtime=runtime,
                         case_ids=case_ids, output_csv=self.csv, report_dir=self.reports, **kwargs)

    def test_a_run_publishes_matching_case_verdict_csv_and_reports(self):
        transport = ControlledTransport()
        summary = self.run_loop(runtime_for(transport), case_ids=["case_01"])
        self.assertEqual((summary["requested"], summary["complete"], summary["stopped"]), (1, 1, None))
        rows = list(csv.DictReader(self.csv.read_text(encoding="utf-8").splitlines(keepends=True)))
        self.assertEqual([r["case_id"] for r in rows], ["case_01"])
        self.assertTrue((self.run_dir / "cases" / "case_01.json").exists())
        self.assertEqual(json.loads((self.run_dir / "verdicts" / "case_01.json").read_text())["verdict"], "pass")
        evaluation = (self.reports / "evaluation.md").read_text()
        self.assertIn("case_01", evaluation)
        self.assertIn("pass", evaluation)
        usage = (self.reports / "usage_report.md").read_text()
        for expected in ("groq", "openai/gpt-oss-20b", "gemini", "gemini-3.5-flash-lite", "| 900 |", "| 250 |", "3430",
                         "$0.00"):
            self.assertIn(expected, usage)

    def test_a_second_run_over_the_same_directory_makes_no_provider_calls(self):
        self.run_loop(runtime_for(ControlledTransport()), case_ids=["case_01"])
        again = ControlledTransport()
        summary = self.run_loop(runtime_for(again), case_ids=["case_01"])
        self.assertEqual((summary["complete"], again.calls), (1, []))

    def test_cases_the_run_could_not_plan_are_listed_not_filled_in(self):
        transport = ControlledTransport()
        summary = self.run_loop(runtime_for(transport), case_ids=["case_01", "case_no_such"])
        self.assertEqual(summary["requested"], 2)
        self.assertEqual(summary["complete"], 1)
        self.assertIn("case_no_such", summary["incomplete"])
        rows = list(csv.DictReader(self.csv.read_text(encoding="utf-8").splitlines(keepends=True)))
        self.assertEqual([r["case_id"] for r in rows], ["case_01"])
        evaluation = (self.reports / "evaluation.md").read_text()
        self.assertRegex(evaluation, r"case_no_such[^\n]*incomplete")

    def test_exhausted_quota_stops_the_run_and_keeps_every_checkpoint(self):
        from quota import QuotaWindow

        runtime = runtime_for(ControlledTransport())
        now = datetime.now(timezone.utc)
        runtime.windows[("groq", "fixture-org")] = [QuotaWindow("requests", 100, now + timedelta(days=1), "requests/24h"),
                                                    QuotaWindow("tokens", 500, now + timedelta(days=1), "tokens/24h")]
        summary = self.run_loop(runtime, case_ids=["case_01"], quota_waits=2)
        self.assertIn("quota", summary["stopped"])
        self.assertEqual(summary["complete"], 0)
        self.assertEqual(runtime.send.calls, [])
        self.assertEqual(len(list(csv.DictReader(self.csv.read_text(encoding="utf-8").splitlines(keepends=True)))), 0)


class ScoredCommandTests(RunFixture):
    def test_the_scored_command_runs_the_loop_and_a_limit_selects_a_prefix(self):
        import io
        from contextlib import redirect_stdout
        from main import main

        root = variant_dataset(self)
        shutil.copy(root / "sample_marketing_requests.csv", root / "marketing_requests.csv")
        out = self.run_dir.parent / "out"
        out.mkdir()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--dataset-dir", str(root), "--run-dir", str(self.run_dir), "--limit", "1",
                         "--output-csv", str(out / "output.csv"), "--report-dir", str(out)],
                        runtime=runtime_for(ControlledTransport()))
        summary = json.loads(buffer.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, summary["requested"], summary["complete"]), (0, 1, 1))
        self.assertEqual([r["case_id"] for r in csv.DictReader((out / "output.csv").open(encoding="utf-8"))], ["case_01"])
        self.assertTrue((out / "evaluation.md").exists() and (out / "usage_report.md").exists())

    def test_a_scored_run_directory_refuses_a_sample_run_and_vice_versa(self):
        from main import main

        root = variant_dataset(self)
        shutil.copy(root / "sample_marketing_requests.csv", root / "marketing_requests.csv")
        main(["--dataset-dir", str(root), "--run-dir", str(self.run_dir), "--sample-case", "case_01"],
             runtime=runtime_for(ControlledTransport()))
        with self.assertRaises(SystemExit):
            main(["--dataset-dir", str(root), "--run-dir", str(self.run_dir), "--resume", "--limit", "1"],
                 runtime=runtime_for(ControlledTransport()))


class ReducedInferenceTests(RunFixture):
    """No text model: unbound sentences become open limitations. Media observation stays optional and is never invented."""

    def reduced(self, text=False, media=False):
        from dataclasses import replace

        runtime = runtime_for(self.transport)
        return replace(runtime, text_routes=runtime.text_routes if text else [],
                       media_routes=runtime.media_routes if media else [])

    def plan_with(self, runtime):
        from main import plan_case

        return plan_case("case_01", dataset_dir=DATASET, request_csv=SAMPLE, run_dir=self.run_dir, runtime=runtime)

    def test_without_any_model_the_plan_is_evidence_based_and_the_limits_are_explicit(self):
        self.transport = ControlledTransport()
        result = self.plan_with(self.reduced())
        self.assertEqual((result["status"], self.transport.calls), ("complete", []))
        allocations = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                       for a in json.loads(result["row"]["allocations_json"])}
        self.assertEqual(allocations, EXPECTED_ALLOCATIONS)
        self.assertEqual(json.loads(result["row"]["creative_recommendations_json"]), [])
        excerpts = [u["excerpt"] for u in result["trace"]["unresolved"]]
        self.assertTrue(any("booking list" in e for e in excerpts))
        self.assertTrue(any(u["kind"] == "media_observation" for u in result["trace"]["unresolved"]))
        self.assertIn("not proposed", result["row"]["rationale"])
        self.assertIn("2026-06-08", result["row"]["rationale"])
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "insufficient_evidence", verdict["reason"])
        self.assertEqual(verdict["affected_claims"], [])

    def test_media_only_mode_observes_the_original_video_and_proposes_the_test(self):
        self.transport = ControlledTransport()
        result = self.plan_with(self.reduced(media=True))
        self.assertEqual(self.transport.calls, ["media"])
        creative = json.loads(result["row"]["creative_recommendations_json"])
        self.assertEqual(creative[0]["reference"], "00:03–00:04")
        self.assertFalse(any(u["kind"] == "media_observation" for u in result["trace"]["unresolved"]))
        self.assertEqual(self.evaluate()["verdict"], "insufficient_evidence")  # the booking-list sentence is still open

    def test_a_row_that_drops_a_delivered_test_still_fails(self):
        self.transport = ControlledTransport()
        self.plan_with(self.reduced(media=True))
        path = self.run_dir / "cases" / "case_01.json"
        case = json.loads(path.read_text())
        case["row"]["comparisons_json"] = json.dumps([c for c in json.loads(case["row"]["comparisons_json"])
                                                      if c["status"] != "proposed"])
        case["row"]["creative_recommendations_json"] = json.dumps(
            [{"ad_variant_id": "ad_13", "element": "video opening", "proposed_change": "Open with a cat.",
              "reference": "00:07–00:10"}])
        path.write_text(json.dumps(case))
        self.assertEqual(self.evaluate()["verdict"], "fail")


class NoInferenceCommandTests(RunFixture):
    def test_the_command_runs_with_no_model_and_no_key(self):
        import io
        import os
        from contextlib import redirect_stdout
        from unittest import mock
        from main import main

        root = variant_dataset(self)
        shutil.copy(root / "sample_marketing_requests.csv", root / "marketing_requests.csv")
        out = self.run_dir.parent / "out"
        out.mkdir()
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(buffer):
            code = main(["--dataset-dir", str(root), "--run-dir", str(self.run_dir), "--limit", "2",
                         "--no-text-inference", "--no-media-inference",
                         "--output-csv", str(out / "output.csv"), "--report-dir", str(out)])
        summary = json.loads(buffer.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, summary["requested"], summary["complete"]), (0, 2, 2))
        self.assertIn("| no | no |", (out / "usage_report.md").read_text().replace("| all | all | 0 | 0 | 0 | 0 | 0 |", "| no | no |"))
        self.assertEqual((out / "usage_report.md").read_text().count("Estimated cost: $0.00"), 1)
