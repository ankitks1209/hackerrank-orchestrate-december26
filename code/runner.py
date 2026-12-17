"""Dataset-wide execution loop: every requested case goes through the case API and the independent evaluator.

Nothing is filled in. A case that could not be planned stays listed as incomplete with its reason, and the CSV holds only
rows the agent produced. The loop is resumable because `plan_case` reuses every published checkpoint and saved response.
"""

import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from evaluation.main import evaluate_case, publish_verdict
from main import COLUMNS, ManifestMismatch, plan_case, write_csv
from providers import parse_ceiling
from store import RunStore, read_json, atomic_write_bytes

_QUOTA_REASONS = ("quota_exhausted", "quota_expired", "throttled", "quota_undeclared")
_STOP_REASONS = ("authentication",)


def _now():
    return datetime.now(timezone.utc)


def renew_expired_windows(runtime, now=None):
    """Minute windows reset on their own: replace an expired declaration by a fresh one of the same size and period."""
    now = now or _now()
    for key, windows in runtime.windows.items():
        for index, window in enumerate(windows):
            if window.resets_at > now or "/" not in window.label:
                continue
            period = window.label.split("/", 1)[1]
            fresh = parse_ceiling(f"{window.kind},{window.remaining},{period}", now=now)[0]
            windows[index] = replace(fresh, label=window.label)


def _seconds_to_next_reset(runtime, now):
    pending = [(w.resets_at - now).total_seconds() for ws in runtime.windows.values() for w in ws
               if w.resets_at > now and w.label.endswith("/1m")]
    return max(1.0, min(pending, default=5.0) + 1.0)


def _request_ids(request_csv, case_ids):
    with Path(request_csv).open(encoding="utf-8", newline="") as file:
        known = [row["case_id"] for row in csv.DictReader(file)]
    return list(case_ids) if case_ids is not None else known


def run_cases(*, dataset_dir, request_csv, run_dir, runtime, case_ids=None, output_csv, report_dir,
              quota_waits=3, progress=None):
    ids = _request_ids(request_csv, case_ids)
    store = RunStore.open(run_dir)
    incomplete, verdicts, stopped = {}, {}, None
    sleep = runtime.sleep or time.sleep
    for number, case_id in enumerate(ids, 1):
        waits = 0
        while True:
            renew_expired_windows(runtime)
            try:
                case = plan_case(case_id, dataset_dir=dataset_dir, request_csv=request_csv, run_dir=run_dir,
                                 runtime=runtime)
            except ManifestMismatch:
                raise
            except Exception as error:  # noqa: BLE001 - one unplannable case must not hide the others
                if type(error).__name__ == "DurabilityError":
                    raise
                case = {"status": "incomplete", "reason": f"error {type(error).__name__} while planning"}
            if case["status"] == "complete" or not any(t in case["reason"] for t in _QUOTA_REASONS):
                break
            waits += 1
            if waits > quota_waits:
                stopped = f"quota: {case['reason']}"
                break
            sleep(_seconds_to_next_reset(runtime, _now()))
        if stopped:
            incomplete[case_id] = case["reason"]
            break
        if case["status"] != "complete":
            incomplete[case_id] = case["reason"]
            if any(t in case["reason"] for t in _STOP_REASONS):
                stopped = f"credentials rejected: {case['reason']}"
                break
        else:
            verdict_path = store.path("verdicts", f"{case_id}.json")
            if not verdict_path.exists():
                publish_verdict(run_dir, evaluate_case(case_id, dataset_dir=dataset_dir, request_csv=request_csv,
                                                       run_dir=run_dir), fault=runtime.faults)
            verdicts[case_id] = read_json(verdict_path)
        if progress:
            progress(number, len(ids), case_id)
    for case_id in ids:  # cases after a stop that already have checkpoints from earlier runs still count
        if case_id not in verdicts and case_id not in incomplete:
            published = store.path("cases", f"{case_id}.json")
            if published.exists() and store.path("verdicts", f"{case_id}.json").exists():
                verdicts[case_id] = read_json(store.path("verdicts", f"{case_id}.json"))
            else:
                incomplete[case_id] = "not planned in this run" + (f" ({stopped})" if stopped else "")
    rows = [read_json(store.path("cases", f"{case_id}.json"))["row"] for case_id in ids if case_id in verdicts]
    write_csv(Path(output_csv), rows)
    summary = {"requested": len(ids), "complete": len(rows), "incomplete": incomplete, "stopped": stopped,
               "verdicts": dict(Counter(v["verdict"] for v in verdicts.values()))}
    write_reports(RunStore.open(run_dir), ids, verdicts, incomplete, summary, Path(report_dir))
    return summary


def write_reports(store, ids, verdicts, incomplete, summary, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(report_dir / "evaluation.md", _evaluation_md(ids, verdicts, incomplete, summary).encode("utf-8"))
    atomic_write_bytes(report_dir / "usage_report.md", _usage_md(store, len(ids)).encode("utf-8"))


def _cell(text):
    return str(text).replace("|", "/").replace("\n", " ")[:220]


def _evaluation_md(ids, verdicts, incomplete, summary):
    lines = ["# Evaluation", "",
             f"Scope: {summary['requested']} requested cases, {summary['complete']} planned by the agent and "
             f"evaluated, {len(incomplete)} incomplete. Verdict counts: {json.dumps(summary['verdicts'], sort_keys=True)}.",
             ""]
    if summary["stopped"]:
        lines += [f"The run stopped early: {summary['stopped']}. Incomplete cases have no row in `output.csv`.", ""]
    lines += ["## Review dimensions", "",
              "- **Evidence:** the evaluator re-reads the original SQLite files and the request text itself and checks that "
              "every referenced record was visible at the cutoff, that the brief, binding caps and the request are cited, "
              "and that no future or out-of-scope record was used.",
              "- **Reasoning:** it recomputes cost per outcome, the secondary metric and its status, the arm results of every "
              "completed comparison, and (when a test is requested) the timestamped cue and the shot it names.",
              "- **Decision:** it checks eligibility, the secondary limit, caps, budget reconciliation, the independently "
              "derived split and that nothing is held without a supported reason.", "",
              "## Method", "",
              "The evaluator reads the original SQLite files and request text itself and imports nothing from the planner. "
              "For each case it freezes the obligations it can establish from the request, recomputes metrics, caps, "
              "the supported split, arm results and the timestamped test, and checks that every reference was visible at "
              "the cutoff. `pass` means every check it ran succeeded and nothing was left open. "
              "`insufficient_evidence` means a clause was recognized but is not applied or independently inventoried "
              "yet; the plan holds no spend for it. `fail` names the first discrepancy.", "",
              "Limits of this evaluator: it does not inventory every sentence of every request, and it does not re-observe "
              "media. A `pass` therefore covers the obligations listed in each case's verdict file, not every clause.", "",
              "| case_id | status | verdict | first discrepancy or reason | open items |", "| --- | --- | --- | --- | --- |"]
    for case_id in ids:
        if case_id in verdicts:
            v = verdicts[case_id]
            note = v.get("first_material_discrepancy") or (v["reason"] if v["verdict"] != "pass" else "all checks passed")
            lines.append(f"| {case_id} | complete | {v['verdict']} | {_cell(note)} | {len(v.get('unresolved', []))} |")
        else:
            lines.append(f"| {case_id} | incomplete | none | {_cell(incomplete.get(case_id, 'not planned'))} | - |")
    return "\n".join(lines) + "\n"


def _usage_md(store, requests):
    finished = {}
    for event in store.read_attempt_events():
        if event.get("event") == "finished":
            finished[event["attempt_id"]] = event
    groups = defaultdict(lambda: Counter())
    unknown = Counter()
    for event in finished.values():
        key = (event.get("provider"), event.get("actual_model") or event.get("model"))
        groups[key]["calls"] += 1
        if event.get("usage_status") == "unknown":
            unknown[key] += 1
            groups[key]["debited_unknown"] += event.get("debited_tokens") or 0
        else:
            groups[key]["input"] += event.get("input_tokens") or 0
            groups[key]["output"] += event.get("output_tokens") or 0
    total_in = sum(g["input"] for g in groups.values())
    total_out = sum(g["output"] for g in groups.values())
    total = total_in + total_out
    unknown_calls = sum(unknown.values())
    lines = ["# Token usage and cost", "",
             f"Run: {requests} requested cases; {sum(g['calls'] for g in groups.values())} provider calls, "
             f"{unknown_calls} with unknown usage. Token counts are provider-measured; calls with unknown usage are "
             "listed separately and are not in the token totals, so the totals are "
             + ("partial." if unknown_calls else "complete for every call."), "",
             "| provider | model | calls | input tokens | output tokens | total tokens | unknown-usage calls |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for (provider, model), g in sorted(groups.items(), key=lambda item: str(item[0])):
        lines.append(f"| {provider} | {model} | {g['calls']} | {g['input']} | {g['output']} | "
                     f"{g['input'] + g['output']} | {unknown[(provider, model)]} |")
    lines += [f"| all | all | {sum(g['calls'] for g in groups.values())} | {total_in} | {total_out} | {total} | "
              f"{unknown_calls} |", "",
              f"Average tokens per request: {total / requests:.1f}" if requests else "Average tokens per request: n/a",
              "(known-only total divided by the number of requested cases).", "",
              "Estimated cost: $0.00. Every route used is a free-tier route and the runtime budget is zero; "
              "no paid route was configured. Shared media observations are counted once, at their source attempt."]
    return "\n".join(lines) + "\n"
