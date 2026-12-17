"""Case API and command line for campaign budget plans.

`plan_case` retrieves cutoff-visible evidence, asks the text route to read the
request, observes the creative a proposed test depends on, computes the plan
and publishes the case with its trace. Every provider attempt is durable, so an
interrupted run resumes without repeating completed inference.

Sample run (one worked request; output under the run directory):

    python3 code/main.py --dataset-dir dataset --sample-case case_01 --run-dir .runs/sample-01 \\
      --confirm-free --text-ceiling requests,30,1m ... --media-ceiling requests,15,1m ...

The scored full run belongs to milestone M7 and is not available yet.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from clauses import bind_clauses, merge_model_reading  # noqa: E402
from evidence import load_case  # noqa: E402
from interpret import (ExtractionError, canonical, extraction_prompt, media_prompt, validate_rules,  # noqa: E402
                       validate_shots)
from media import inspect as inspect_media  # noqa: E402
from operations import DurableOperations, recover_ledger  # noqa: E402
from plan import build_plan  # noqa: E402
from providers import (MEDIA_TYPES, FreeRoute, minimum_reservation, parse_ceiling, send_http)  # noqa: E402
from store import RunStore, atomic_write_bytes, atomic_write_json, read_json  # noqa: E402

COLUMNS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")
EXTRACT_OUTPUT_TOKENS = 1024
OBSERVE_OUTPUT_TOKENS = 1024


class ManifestMismatch(RuntimeError):
    """The run directory belongs to different inputs, code or routes."""


@dataclass
class Runtime:
    text_routes: list
    media_routes: list
    windows: dict  # (provider, account) -> list of QuotaWindow
    send: Callable = send_http
    sleep: Callable | None = None
    faults: Callable | None = None
    settings: dict = field(default_factory=dict)


def _digest_files(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.name).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def fingerprint(dataset_dir: Path, request_csv: Path, runtime: Runtime) -> dict:
    dataset_dir = Path(dataset_dir)
    # The worked sample answers are evaluator-side only; the planner never reads them.
    data = [p for p in dataset_dir.rglob("*") if p.is_file() and p.name != "sample_output.csv"]
    code = ([p for p in CODE.glob("*.py")] + [CODE / "evaluation" / "main.py"]
            + [p for p in (CODE / "prompts").glob("*.txt")])
    routes = [{"provider": r.provider, "model": r.model, "account": r.account, "aliases": list(r.aliases)}
              for r in runtime.text_routes + runtime.media_routes]
    return {"dataset": _digest_files(data), "request_csv": _digest_files([Path(request_csv)]),
            "code": _digest_files(code), "routes": routes, "settings": runtime.settings}


def _ensure_manifest(store, identity):
    path = store.path("manifest.json")
    if path.exists():
        current = read_json(path)
        if current["identity"] != identity:
            changed = sorted(k for k in identity if current["identity"].get(k) != identity[k])
            raise ManifestMismatch(f"run directory was created for different {', '.join(changed)}")
        return
    atomic_write_json(path, {"identity": identity, "created_at": datetime.now(timezone.utc).isoformat()})


def _operation_trace(kind, operation_id, outcome):
    return {"kind": kind, "operation_id": operation_id, "failure": outcome.failure,
            "attempts": [{key: attempt.get(key) for key in
                          ("attempt_id", "provider", "model", "actual_model", "kind", "usage_status", "input_tokens",
                           "output_tokens", "reserved_tokens", "debited_tokens", "latency_seconds",
                           "recovered_from_saved_response", "provider_error")} for attempt in outcome.attempts]}


def _incomplete(store, case_id, reason, operations):
    record = {"status": "incomplete", "case_id": case_id, "reason": reason, "trace": {"operations": operations}}
    atomic_write_json(store.path("cases", f"{case_id}.incomplete.json"), record)
    return record


def _video_needing_observation(evidence, rules):
    """The media whose opening a requested test would change: a video ad with segment metrics."""
    if not (rules.test_requested and rules.test_element == "opening_shot"):
        return None
    with_segments = {row["delivery_id"] for row in evidence.records["video_segment_metrics"]}
    ads = {row["ad_id"]: row for row in evidence.records["ads"]}
    for delivery in evidence.records["delivery_report"]:
        ad = ads.get(delivery["ad_id"])
        if delivery["delivery_id"] in with_segments and ad and ad["media_path"].endswith(".mp4"):
            return ad
    return None


def plan_case(case_id, *, dataset_dir, request_csv, run_dir, runtime: Runtime) -> dict:
    """Plan one case durably. Returns the published case, or an incomplete record with a reason."""
    store = RunStore.open(run_dir)
    _ensure_manifest(store, fingerprint(dataset_dir, request_csv, runtime))
    published = store.path("cases", f"{case_id}.json")
    if published.exists():
        return read_json(published)
    evidence = load_case(case_id, dataset_dir=dataset_dir, request_csv=request_csv)
    ledger = recover_ledger(store, runtime.windows)
    operations = DurableOperations(store, ledger, runtime.send, runtime.sleep, runtime.faults)
    traces = []

    bound = bind_clauses(evidence.request["question"], budget_usd=evidence.request["budget_usd"])
    model_reading = {}
    if bound.residual and not runtime.text_routes:
        # Reduced-inference mode: nothing reads the unbound sentences, so each one stays an explicit open limitation.
        model_reading = {"constraints": [{"kind": "other", "excerpt": s, "ad_id": None, "scope_id": None,
                                          "quantity": None} for s in bound.residual]}
        traces.append({"kind": "extract_rules", "operation_id": f"extract_rules:{case_id}", "failure": None,
                       "skipped": "reduced-inference mode: no text model configured", "attempts": []})
    elif bound.residual:
        # Selective inference: the model reads only the sentences no general clause form bound.
        prompt = extraction_prompt(evidence.request, " ".join(bound.residual))
        reservation = minimum_reservation(prompt, max_tokens=EXTRACT_OUTPUT_TOKENS)
        extract_id = f"extract_rules:{case_id}"
        extracted = operations.run(extract_id, prompt, runtime.text_routes, max_tokens=EXTRACT_OUTPUT_TOKENS,
                                   token_reservation=reservation)
        traces.append(_operation_trace("extract_rules", extract_id, extracted))
        if extracted.value is None:
            return _incomplete(store, case_id, f"rule extraction failed: {extracted.failure}", traces)
        model_reading = extracted.value
    try:
        rules = validate_rules(merge_model_reading(bound, model_reading, evidence.request["question"],
                                           evidence.request["budget_usd"]), evidence.request["question"],
                               minimum_outcomes=bound.minimum_outcomes)
    except ExtractionError as error:
        return _incomplete(store, case_id, f"rule extraction rejected: {error}", traces)

    shots = ()
    video = _video_needing_observation(evidence, rules)
    media_limit = None
    if video is not None and not runtime.media_routes:
        media_limit = {"kind": "media_observation", "excerpt": rules.test_excerpt or "requested opening-shot test",
                       "reason": "the original video was not observed (no media model configured), so no test is proposed"}
        video = None
    if video is not None:
        path = Path(dataset_dir) / video["media_path"]
        content = path.read_bytes()
        mime = MEDIA_TYPES[path.suffix.lower()]
        duration_ms = int(inspect_media(mime, content).duration_seconds * 1000)
        prompt = media_prompt(video["ad_copy"])
        reservation = minimum_reservation(prompt, max_tokens=OBSERVE_OUTPUT_TOKENS, image=(mime, content))
        observe_id = f"observe_media:{hashlib.sha256(content).hexdigest()[:16]}"
        observed = operations.run(observe_id, prompt, runtime.media_routes, max_tokens=OBSERVE_OUTPUT_TOKENS,
                                  token_reservation=reservation, image=(mime, content))
        traces.append(_operation_trace("observe_media", observe_id, observed))
        if observed.value is None:
            return _incomplete(store, case_id, f"media observation failed: {observed.failure}", traces)
        try:
            shots = validate_shots(observed.value, duration_ms)
        except ExtractionError as error:
            return _incomplete(store, case_id, f"media observation rejected: {error}", traces)

    row, plan_trace = build_plan(evidence, rules, shots, observed_ad_id=video["ad_id"] if video else None)
    if media_limit is not None:
        plan_trace["unresolved"].append(media_limit)
        row["rationale"] += (" Limitation: the requested opening-shot test is not proposed because the original video "
                             "was not observed, and no creative detail is claimed.")
    problems = validate_row(row, evidence)
    if problems:
        return _incomplete(store, case_id, "row failed validation: " + "; ".join(problems), traces)
    rendered = {key: (json.dumps(value, separators=(",", ":"), ensure_ascii=False) if key.endswith("_json")
                      else "" if value is None else str(value)) for key, value in row.items()}
    record = {"status": "complete", "case_id": case_id, "row": rendered,
              "trace": {**plan_trace, "operations": traces, "rules": json.loads(canonical(model_reading)),
                        "clause_spans": [{"sentence": s, "role": r} for s, r in bound.spans],
                        "shots": list(shots), "media_path": video["media_path"] if video else None}}
    atomic_write_json(published, record)
    return record


_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def validate_row(row: dict, evidence) -> list[str]:
    """Contract and grounding checks shared by checkpoint publication and the CSV writer."""
    from decimal import Decimal

    problems = []
    if tuple(row) != COLUMNS:
        problems.append("columns differ from the output contract")
    for key in (k for k in COLUMNS if k.endswith("_json")):
        if not isinstance(row.get(key), list) or not all(isinstance(item, dict) for item in row[key]):
            problems.append(f"{key} is not an array of objects")
    if problems:
        return problems  # The checks below index into these shapes.
    for metric in row["decision_metrics_json"]:
        for side in ("primary", "secondary"):
            part = metric.get(side)
            if not isinstance(part, dict) or part.get("status") not in _STATUSES:
                problems.append(f"{metric.get('ad_variant_id')} {side} status is not a contract status")
    for item in row["allocations_json"]:
        scope = item.get("scope")
        if not (isinstance(item.get("ad_variant_id"), str) and isinstance(scope, dict)
                and isinstance(scope.get("scope_id"), str)):
            problems.append("an allocation does not name its ad variant and scope")
        try:
            if Decimal(str(item.get("allocation_usd"))) <= 0:
                problems.append("an allocation is not a positive amount")
        except ArithmeticError:
            problems.append("an allocation amount is not a number")
    if any(not isinstance(ref.get("source_id"), str) for ref in row["evidence_refs_json"]):
        problems.append("an evidence reference has no source_id")
    if problems:
        return problems
    try:
        spent = sum((Decimal(str(a["allocation_usd"])) for a in row["allocations_json"]), Decimal(0))
        unallocated = Decimal(str(row["unallocated_budget_usd"]))
        if not (spent.is_finite() and unallocated.is_finite()):
            raise ArithmeticError
    except (KeyError, ArithmeticError, ValueError):
        problems.append("allocation or unallocated amounts are not numbers")
        return problems
    if spent + unallocated != Decimal(evidence.request["budget_usd"]):
        problems.append("allocations and unallocated budget do not reconcile to the budget")
    visible = {evidence.request["case_id"], evidence.request["campaign_id"]} | {
        row_[key] for rows in evidence.records.values() for row_ in rows for key in
        ("report_id", "segment_report_id", "limit_id", "comparison_id", "delivery_id", "scope_id", "ad_id")
        if isinstance(row_, dict) and key in row_}
    hidden = [ref["source_id"] for ref in row.get("evidence_refs_json", []) if ref.get("source_id") not in visible]
    if hidden:
        problems.append(f"references not visible at the cutoff: {hidden}")
    return problems


def write_csv(path: Path, rows) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def _runtime_from_environment(settings, parser) -> Runtime:
    routes, windows = {}, {}
    started = datetime.now(timezone.utc)
    for kind, ceilings in (("text", settings.text_ceiling), ("media", settings.media_ceiling)):
        if getattr(settings, f"no_{kind}_inference"):
            routes[kind] = []
            continue
        prefix = f"ORCHESTRATE_{kind.upper()}"
        provider, model, account = (os.getenv(f"{prefix}_{name}") for name in ("ROUTE", "MODEL", "ACCOUNT"))
        key = os.getenv({"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider or "", ""), "")
        if not (provider and model and account and key):
            parser.error(f"set {prefix}_ROUTE, {prefix}_MODEL, {prefix}_ACCOUNT and the provider API key")
        if not ceilings:
            parser.error(f"give --{kind}-ceiling for each dashboard limit of the {kind} route")
        routes[kind] = [FreeRoute(provider, model, key, settings.confirm_free, account)]
        try:
            declared = [parse_ceiling(value, now=started)[0] for value in ceilings]
        except ValueError as error:
            parser.error(str(error))
        windows.setdefault((provider, account), []).extend(declared)
    return Runtime(routes["text"], routes["media"], windows,
                   settings={"ceilings": {"text": settings.text_ceiling, "media": settings.media_ceiling}})


def _scored_run(settings, runtime, parser) -> int:
    import sys

    from runner import _request_ids, run_cases

    request_csv = settings.dataset_dir / "marketing_requests.csv"
    ids = _request_ids(request_csv, None)
    if settings.limit is not None:
        if settings.limit < 1:
            parser.error("--limit must be at least 1")
        ids = ids[:settings.limit]
    try:
        summary = run_cases(
            dataset_dir=settings.dataset_dir, request_csv=request_csv, run_dir=settings.run_dir, runtime=runtime,
            case_ids=ids, output_csv=settings.output_csv or settings.run_dir / "output.csv",
            report_dir=settings.report_dir or CODE / "evaluation",
            progress=lambda number, total, case_id: print(f"[{number}/{total}] {case_id}", file=sys.stderr, flush=True))
    except ManifestMismatch as error:
        parser.error(str(error))
    print(json.dumps({"requested": summary["requested"], "complete": summary["complete"],
                      "incomplete": len(summary["incomplete"]), "stopped": summary["stopped"],
                      "verdicts": summary["verdicts"]}))
    return 0 if summary["complete"] == summary["requested"] else 2


def main(argv=None, runtime: Runtime | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan campaign budget requests through the case API.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sample-case", help="plan one request from sample_marketing_requests.csv")
    parser.add_argument("--no-text-inference", action="store_true",
                        help="reduced-inference mode: unbound sentences stay explicit open limitations")
    parser.add_argument("--no-media-inference", action="store_true",
                        help="do not observe videos; requested opening-shot tests are reported as not proposed")
    parser.add_argument("--limit", type=int, help="scored mode: plan only the first N requests (bounded qualification)")
    parser.add_argument("--output-csv", type=Path, help="scored mode: where to publish output.csv (default: <run-dir>/output.csv)")
    parser.add_argument("--report-dir", type=Path, help="scored mode: where evaluation.md and usage_report.md go (default: code/evaluation)")
    parser.add_argument("--resume", action="store_true", help="continue an existing run directory")
    parser.add_argument("--confirm-free", action="store_true", help="assert both routes are on free tiers")
    parser.add_argument("--text-ceiling", action="append", default=[], metavar="KIND,LIMIT,PERIOD")
    parser.add_argument("--media-ceiling", action="append", default=[], metavar="KIND,LIMIT,PERIOD")
    settings = parser.parse_args(argv)
    if (settings.run_dir / "manifest.json").exists() and not settings.resume:
        parser.error("run directory already holds a run; add --resume to continue it")
    if runtime is None:
        if not settings.confirm_free and not (settings.no_text_inference and settings.no_media_inference):
            parser.error("--confirm-free is required for live provider calls")
        runtime = _runtime_from_environment(settings, parser)
    if not settings.sample_case:
        return _scored_run(settings, runtime, parser)
    request_csv = settings.dataset_dir / "sample_marketing_requests.csv"
    case = plan_case(settings.sample_case, dataset_dir=settings.dataset_dir, request_csv=request_csv,
                     run_dir=settings.run_dir, runtime=runtime)
    if case["status"] != "complete":
        print(json.dumps({"case_id": settings.sample_case, "status": case["status"], "reason": case["reason"]}))
        return 1
    from evaluation.main import evaluate_case, publish_verdict

    verdict = evaluate_case(settings.sample_case, dataset_dir=settings.dataset_dir, request_csv=request_csv,
                            run_dir=settings.run_dir)
    publish_verdict(settings.run_dir, verdict, fault=runtime.faults)
    write_csv(settings.run_dir / "output.csv", [case["row"]])
    print(json.dumps({"case_id": settings.sample_case, "status": "complete", "verdict": verdict["verdict"],
                      "first_material_discrepancy": verdict["first_material_discrepancy"],
                      "provider_attempts": [a for op in case["trace"]["operations"] for a in op["attempts"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
