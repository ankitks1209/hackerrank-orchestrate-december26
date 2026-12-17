"""Independent evaluator for one planned case.

The evaluator shares no code with the planner. It reads the original request
and SQLite files itself (read-only), freezes the obligations it can establish
from the request text before opening any planner artifact, recomputes metrics,
caps and the supported split, and then checks the published row, including
that every cap binding a funded amount is cited.

Verdicts: `fail` on any demonstrated violation (the first one is reported),
`insufficient_evidence` when an obligation is unresolved on either side and
nothing failed, otherwise `pass`.

M2 scope: the obligation inventory recognizes a divide-the-budget directive, a
requested timestamped test and a requested explanation of pending results. A
request without a recognized amount directive is recorded as unresolved; the
evaluator does not yet inventory the request's other sentences (M6). Every
check runs from the evaluator's own obligations; the planner's unresolved list
only adds open items. Media content is not re-observed: the test check derives
the expected segment from engagement records and requires the observed file to
be the tested ad's. Evidence the case does not own counts as not visible until
the evaluator's evidence path is widened in M6.
"""

import csv
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path

_DIVIDE = re.compile(r"\b(?:divide|split)\b[^.]*?\$\s?(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_TEST = re.compile(r"\bpropose\b[^.]*\btest\b", re.IGNORECASE)
_TIMESTAMP = re.compile(r"\btimestamp\b", re.IGNORECASE)
_EXPLAIN_PENDING = re.compile(r"\bexplain\b[^.]*\bpending\b", re.IGNORECASE)
# Written independently of the planner's clause binder: a sentence spending exactly the budget.
_SPEND_BUDGET = re.compile(r"\b(?:commit|next|last|left|remaining|one more|earns|available)\b[^.?!]*?"
                           r"\$\s?(\d[\d,]*(?:\.\d+)?)|\$\s?(\d[\d,]*(?:\.\d+)?)[^.?!]*?\b(?:left|today)\b",
                           re.IGNORECASE)
_ANY_MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_MINIMUM_OUTCOMES = re.compile(r"\brequire at least (\d+) confirmed outcomes before funding\b", re.IGNORECASE)
_REFERENCE = re.compile(r"^(\d{2}):(\d{2})–(\d{2}):(\d{2})$")
_CENT = Decimal("0.01")


def _rows(dataset_dir, table, sql, params=()):
    path = (Path(dataset_dir) / f"{table}.sqlite").resolve()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql, params)]


def _in(values):
    return ",".join("?" for _ in values) or "NULL"


def _latest(rows, key):
    best = {}
    for row in rows:
        group = tuple(row[k] for k in key)
        if group not in best or row["reported_on"] > best[group]["reported_on"]:
            best[group] = row
    return list(best.values())


def _visible_evidence(dataset_dir, request):
    """Recompute the case's cutoff-visible records through this module's own reads."""
    cutoff = request["as_of"]
    scopes = _rows(dataset_dir, "case_scopes", "SELECT * FROM case_scopes WHERE case_id = ?", (request["case_id"],))
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries = _rows(dataset_dir, "delivery_report",
                       f"SELECT * FROM delivery_report WHERE scope_id IN ({_in(scope_ids)}) AND delivery_date <= ?",
                       (*scope_ids, cutoff))
    delivery_ids = [d["delivery_id"] for d in deliveries]
    report_args = (*delivery_ids, cutoff)
    outcomes = _latest(_rows(dataset_dir, "outcome_reports",
                             f"SELECT * FROM outcome_reports WHERE delivery_id IN ({_in(delivery_ids)}) AND reported_on <= ?",
                             report_args), ("delivery_id", "event", "stage", "measurement_definition"))
    secondary = _latest(_rows(dataset_dir, "secondary_reports",
                              f"SELECT * FROM secondary_reports WHERE delivery_id IN ({_in(delivery_ids)}) AND reported_on <= ?",
                              report_args), ("delivery_id", "metric", "window_days"))
    segments = _latest(_rows(dataset_dir, "video_segment_metrics",
                             f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({_in(delivery_ids)}) "
                             "AND reported_on <= ?", report_args), ("delivery_id", "segment_start_ms", "segment_end_ms"))
    limits = _latest(_rows(dataset_dir, "ad_limits",
                           f"SELECT * FROM ad_limits WHERE scope_id IN ({_in(scope_ids)}) AND reported_on <= ?",
                           (*scope_ids, cutoff)), ("scope_id", "ad_id", "effective_on"))
    tests = _rows(dataset_dir, "ab_tests",
                  f"SELECT * FROM ab_tests WHERE delivery_id IN ({_in(delivery_ids)}) AND reported_on <= ?", report_args)
    ad_ids = sorted({d["ad_id"] for d in deliveries} | {l["ad_id"] for l in limits})
    ads = _rows(dataset_dir, "ads", f"SELECT * FROM ads WHERE ad_id IN ({_in(ad_ids)})", tuple(ad_ids))
    visible = ({request["case_id"], request["campaign_id"]} | set(scope_ids) | set(delivery_ids) | set(ad_ids)
               | {r["report_id"] for r in outcomes + secondary} | {s["segment_report_id"] for s in segments}
               | {l["limit_id"] for l in limits} | {t["comparison_id"] for t in tests})
    return {"scopes": {s["scope_id"]: s for s in scopes}, "deliveries": deliveries, "outcomes": outcomes,
            "secondary": secondary, "segments": segments, "limits": limits, "tests": tests,
            "ads": {a["ad_id"]: a for a in ads}, "visible": visible}


def _options(evidence, request):
    """Per ad and scope: spend, settled outcomes, pooled secondary metric and caps."""
    cutoff = date.fromisoformat(request["as_of"])
    limit, operator = Decimal(request["secondary_limit_pct"]), request["secondary_operator"]
    by_option = defaultdict(list)
    for d in evidence["deliveries"]:
        by_option[(d["ad_id"], d["scope_id"])].append(d)
    result = {}
    for key, deliveries in by_option.items():
        ids = {d["delivery_id"] for d in deliveries}
        spend = sum((Decimal(str(d["spend_usd"])) for d in deliveries), Decimal(0))
        outcome_rows = [o for o in evidence["outcomes"] if o["delivery_id"] in ids
                        and o["event"] == request["success_event"] and o["stage"] == "outcome"]
        settled = (len(outcome_rows) == len(ids) and all(o["count"] is not None and
                   (o["settles_on"] is None or date.fromisoformat(o["settles_on"]) <= cutoff) for o in outcome_rows))
        outcomes = sum(o["count"] for o in outcome_rows) if settled else None
        sec_rows = [s for s in evidence["secondary"] if s["delivery_id"] in ids and s["metric"] == request["secondary_metric"]]
        pending = [s for s in sec_rows if s["numerator"] is None]
        value = status = meets = None
        if pending:
            status = "pending"
        elif sec_rows and len(sec_rows) == len(ids) and sum(s["denominator"] or 0 for s in sec_rows):
            value = Decimal(sum(s["numerator"] for s in sec_rows)) * 100 / sum(s["denominator"] for s in sec_rows)
            status = "confirmed"
            meets = {"<=": value <= limit, "<": value < limit, ">=": value >= limit, ">": value > limit}[operator]
        else:
            status = "unavailable"
        scope = evidence["scopes"][key[1]]
        cap_sources = ([(key[1], Decimal(str(scope["max_spend_usd"])))]
                       if scope["max_spend_usd"] is not None else [])
        for l in evidence["limits"]:
            if (l["scope_id"], l["ad_id"]) == (key[1], key[0]) and l["max_spend_usd"] is not None:
                cap_sources.append((l["limit_id"], Decimal(0) if date.fromisoformat(l["effective_on"]) > cutoff
                                    else Decimal(str(l["max_spend_usd"]))))
        caps = [amount for _, amount in cap_sources]
        ad = evidence["ads"].get(key[0], {})
        fundable = (bool(scope["eligible"]) and ad.get("ad_source") == "campaign" and bool(outcomes)
                    and status == "confirmed" and meets is True and bool(caps))
        result[key] = {"spend": spend, "outcomes": outcomes, "cpo": spend / outcomes if outcomes else None,
                       "secondary": value, "status": status, "meets": meets, "cap": min(caps) if caps else None,
                       "cap_sources": cap_sources,
                       "fundable": fundable,
                       "pending_until": max((s["settles_on"] for s in pending if s["settles_on"]), default=None)}
    return result


def _expected_split(options, scopes, envelope):
    left = envelope
    scope_left = {k: (Decimal(str(v["max_spend_usd"])) if v["max_spend_usd"] is not None else None)
                  for k, v in scopes.items()}
    split = {}
    for key in sorted((k for k, o in options.items() if o["fundable"]), key=lambda k: (options[k]["cpo"], k[1], k[0])):
        room = min(x for x in (options[key]["cap"], scope_left[key[1]], left) if x is not None)
        room = room.quantize(_CENT, rounding="ROUND_DOWN")
        if room > 0:
            split[key] = room
            left -= room
            if scope_left[key[1]] is not None:
                scope_left[key[1]] -= room
    return split


def _arm_results(evidence, request):
    """Per visible comparison and arm: deliveries, spend, settled outcomes and pooled secondary metric."""
    limit, operator = Decimal(request["secondary_limit_pct"]), request["secondary_operator"]
    spend = {d["delivery_id"]: Decimal(str(d["spend_usd"])) for d in evidence["deliveries"]}
    rows_by_delivery = defaultdict(list)
    for o in evidence["outcomes"]:
        if o["event"] == request["success_event"] and o["stage"] == "outcome":
            rows_by_delivery[o["delivery_id"]].append(o)
    # One qualifying row per delivery, as in `_options`; several revisions or definitions read as unknown.
    counts = {d: rows[0]["count"] for d, rows in rows_by_delivery.items() if len(rows) == 1}
    secondary = {s["delivery_id"]: s for s in evidence["secondary"] if s["metric"] == request["secondary_metric"]}
    assigned = defaultdict(lambda: defaultdict(set))
    for test in evidence["tests"]:
        assigned[test["comparison_id"]][test["arm_id"]].add(test["delivery_id"])
    results = {}
    for comparison_id, arms in assigned.items():
        results[comparison_id] = {}
        for arm_id, ids in arms.items():
            outcomes = sum(counts[d] for d in ids) if all(counts.get(d) is not None for d in ids) else None
            rows = [secondary.get(d) for d in ids]
            value = meets = None
            if any(r is None for r in rows):
                status = "unavailable"
            elif any(r["numerator"] is None for r in rows):
                status = "pending"
            elif sum(r["denominator"] or 0 for r in rows):
                value = Decimal(sum(r["numerator"] for r in rows)) * 100 / sum(r["denominator"] for r in rows)
                status = "confirmed"
                meets = {"<=": value <= limit, "<": value < limit, ">=": value >= limit, ">": value > limit}[operator]
            else:
                status = "unavailable"
            results[comparison_id][arm_id] = {"deliveries": ids, "spend": sum((spend.get(d, Decimal(0)) for d in ids),
                                                                              Decimal(0)),
                                              "outcomes": outcomes, "secondary": value, "status": status,
                                              "meets": meets}
    return results


def _expected_cue(evidence, allocations):
    """Best post-opening segment (CTA clicks per starting playback) of the best-funded video option."""
    segments = defaultdict(list)
    for s in evidence["segments"]:
        segments[s["delivery_id"]].append(s)
    funded = sorted(allocations.items(), key=lambda item: (-item[1], item[0][1], item[0][0]))
    for (ad_id, scope_id), _ in funded:
        ad = evidence["ads"].get(ad_id, {})
        measured = sorted((s for d in evidence["deliveries"] if (d["ad_id"], d["scope_id"]) == (ad_id, scope_id)
                           for s in segments[d["delivery_id"]]), key=lambda s: s["segment_start_ms"])
        if not (ad.get("media_path") or "").endswith(".mp4") or len(measured) < 2:
            continue
        best = max(measured[1:], key=lambda s: (s["cta_clicks"] / s["playbacks_at_start"] if s["playbacks_at_start"]
                                                else 0, -s["segment_start_ms"]))
        start, end = best["segment_start_ms"] // 1000, best["segment_end_ms"] // 1000
        return {"ad_id": ad_id, "media_path": ad["media_path"], "start_ms": best["segment_start_ms"],
                "end_ms": best["segment_end_ms"],
                "reference": f"{start // 60:02d}:{start % 60:02d}–{end // 60:02d}:{end % 60:02d}"}
    return None


def _cue_problem(expected, row, trace, evidence):
    proposed = [c for c in row["comparisons_json"] if c["status"] == "proposed"]
    if not proposed:
        return "no proposed test"
    creative = [c for c in row["creative_recommendations_json"] if c.get("ad_variant_id") == expected["ad_id"]]
    if not creative:
        return f"no creative recommendation for {expected['ad_id']}"
    if creative[0].get("reference") != expected["reference"]:
        return f"reference {creative[0].get('reference')} instead of {expected['reference']}"
    if trace.get("media_path") != expected["media_path"]:
        return f"observed media {trace.get('media_path')} is not {expected['media_path']}"
    overlapping = [shot for shot in trace.get("shots", []) if shot["start_ms"] < expected["end_ms"]
                   and shot["end_ms"] > expected["start_ms"]]
    change = creative[0].get("proposed_change") or ""
    named = [shot for shot in overlapping
             if (shot.get("on_screen_text") and shot["on_screen_text"] in change) or shot["description"] in change]
    if not named:
        return "proposed change does not name a shot observed in that window"
    labels = {shot.get("on_screen_text") or shot["description"] for shot in named}
    test = proposed[0]
    if not any(label in str(arm) for label in labels for arm in test.get("arms", [])):
        return "the proposed comparison does not test the shot named by the recommendation"
    varied = test.get("varied")
    if not (isinstance(varied, list) and len(varied) == 1 and "opening" in str(varied[0]).lower()):
        return "the proposed comparison must vary exactly one opening element"
    return None


def _obligations(question, budget=None):
    """Frozen from the request text and budget alone, before any planner artifact is read."""
    obligations, unresolved = {}, []
    divide = _DIVIDE.search(question)
    spend = [Decimal((m.group(1) or m.group(2)).replace(",", "")) for m in _SPEND_BUDGET.finditer(question)]
    if divide:
        obligations["divide_usd"] = Decimal(divide.group(1).replace(",", ""))
    elif spend and budget is not None and all(amount == budget for amount in spend):
        obligations["divide_usd"] = budget
    elif budget is not None and all(Decimal(m.replace(",", "")) == budget for m in _ANY_MONEY.findall(question)):
        obligations["divide_usd"] = budget  # no other amount is named: the request budget is the envelope
    else:
        unresolved.append("amount directive not recognized by the evaluator")
    minimum = [int(m) for m in _MINIMUM_OUTCOMES.findall(question)]
    obligations["minimum_outcomes"] = max(minimum) if minimum else None
    obligations["timestamped_test"] = bool(_TEST.search(question) and _TIMESTAMP.search(question))
    obligations["explain_pending"] = bool(_EXPLAIN_PENDING.search(question))
    return obligations, unresolved


def _number(value):
    return None if value is None else Decimal(str(value))


def evaluate_case(case_id, *, dataset_dir, request_csv, run_dir) -> dict:
    with Path(request_csv).open(encoding="utf-8", newline="") as file:
        request = next(row for row in csv.DictReader(file) if row["case_id"] == case_id)
    budget = Decimal(request["budget_usd"])
    obligations, unresolved = _obligations(request["question"], budget)
    if request["objective"] == "net_value":
        obligations.pop("divide_usd", None)
        unresolved.append("net_value objective: per-ad contribution terms are not independently applied yet")
    evidence = _visible_evidence(dataset_dir, request)
    options = _options(evidence, request)
    if obligations["minimum_outcomes"]:
        for option in options.values():
            if (option["outcomes"] or 0) < obligations["minimum_outcomes"]:
                option["fundable"] = False

    case = json.loads((Path(run_dir) / "cases" / f"{case_id}.json").read_text(encoding="utf-8"))
    row = {k: (json.loads(v) if k.endswith("_json") else v) for k, v in case["row"].items()}
    planner_unresolved = case["trace"].get("unresolved", [])
    allocations = {(a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"]))
                   for a in row["allocations_json"]}
    unallocated = Decimal(row["unallocated_budget_usd"])
    checks = []

    def check(name, passed, detail):
        checks.append({"check": name, "passed": passed, "detail": detail})

    total = sum(allocations.values(), Decimal(0))
    check("budget_reconciles", (total + unallocated).quantize(_CENT) == budget.quantize(_CENT),
          f"allocations ${total} + unallocated ${unallocated} against budget ${budget}")
    unknown = [k for k in allocations if k not in options or not evidence["scopes"][k[1]]["eligible"]]
    check("eligible_placements", not unknown, f"funded placements outside eligible case options: {unknown}")
    guard = [k for k in allocations if k in options and options[k]["meets"] is not True]
    check("secondary_limit", not guard, f"funded placements without a confirmed passing secondary metric: {guard}")
    over = [k for k, amount in allocations.items() if k in options and options[k]["cap"] is not None
            and amount > options[k]["cap"]]
    scope_spend = defaultdict(Decimal)
    for (ad, scope), amount in allocations.items():
        scope_spend[scope] += amount
    over += [s for s, spent in scope_spend.items() if evidence["scopes"].get(s, {}).get("max_spend_usd") is not None
             and spent > Decimal(str(evidence["scopes"][s]["max_spend_usd"]))]
    check("caps", not over, f"spend above an applicable cap: {over}")
    if obligations["minimum_outcomes"]:
        unproven = [k for k in allocations if k in options
                    and (options[k]["outcomes"] or 0) < obligations["minimum_outcomes"]]
        check("minimum_outcomes", not unproven,
              f"funded placements below {obligations['minimum_outcomes']} confirmed outcomes: {unproven}")
    cited = {r["source_id"] for r in row["evidence_refs_json"]}
    uncited = sorted({source for key, amount in allocations.items() if key in options
                      for source, cap in options[key]["cap_sources"]
                      if (scope_spend[key[1]] if source == key[1] else amount) == cap and source not in cited})
    uncited = set(uncited)
    uncited |= {source for key, option in options.items() if option["fundable"] and option["cap"] == 0
                for source, cap in option["cap_sources"] if cap == 0 and source not in cited}
    if request["case_id"] not in cited:
        uncited.add(request["case_id"])
    uncited = sorted(uncited)
    check("binding_caps_cited", not uncited, f"binding caps or the request not cited in evidence_refs_json: {uncited}")

    if "divide_usd" in obligations:
        expected = _expected_split(options, evidence["scopes"], min(budget, obligations["divide_usd"]))
        expected_hold = budget - sum(expected.values(), Decimal(0))
        check("no_unnecessary_hold", unallocated <= expected_hold,
              f"unnecessary hold: ${unallocated} held where independently derived supported room leaves ${expected_hold}")
        check("independent_split", allocations == expected,
              f"allocations {sorted((k, str(v)) for k, v in allocations.items())} differ from "
              f"{sorted((k, str(v)) for k, v in expected.items())}")

    mismatched = []
    reported = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in row["decision_metrics_json"]}
    for key, option in options.items():
        metric = reported.get(key)
        if metric is None:
            mismatched.append(f"{key} missing")
            continue
        primary = _number(metric["primary"]["value"])
        if (option["cpo"] is None) != (primary is None) or (primary is not None and
                                                           abs(primary - option["cpo"]) > _CENT):
            mismatched.append(f"{key} primary")
        secondary = metric["secondary"]
        value = _number(secondary["value"])
        if (secondary["status"] != option["status"] or secondary["meets_limit"] != option["meets"]
                or (option["secondary"] is None) != (value is None)
                or (value is not None and abs(value - option["secondary"]) > _CENT)):
            mismatched.append(f"{key} secondary")
    check("metrics_recomputed", not mismatched, f"metrics that differ from recomputation: {mismatched}")

    invisible = [r["source_id"] for r in row["evidence_refs_json"] if r["source_id"] not in evidence["visible"]]
    check("evidence_visible_at_cutoff", not invisible, f"references not visible at the cutoff: {invisible}")

    wrong_arms = []
    expected_arms = _arm_results(evidence, request)
    reported_comparisons = {c["comparison_id"]: c for c in row["comparisons_json"] if c["status"] == "analyzed"}
    for comparison_id, arms in expected_arms.items():
        reported = reported_comparisons.get(comparison_id)
        if reported is None:
            wrong_arms.append(f"{comparison_id} missing")
            continue
        listed = {arm["arm_id"]: arm for arm in reported.get("arm_results", [])}
        if set(listed) != set(arms):
            wrong_arms.append(f"{comparison_id} arms {sorted(listed)} instead of {sorted(arms)}")
        for arm_id, want in arms.items():
            got = listed.get(arm_id)
            if got is None:
                continue
            value = _number(got.get("secondary_value_pct"))
            if (set(got["delivery_ids"]) != want["deliveries"] or _number(got["spend_usd"]) != want["spend"]
                    or got["outcomes"] != want["outcomes"] or got.get("secondary_status") != want["status"]
                    or (value is None) != (want["secondary"] is None)
                    or (value is not None and abs(value - want["secondary"]) > _CENT)):
                wrong_arms.append(f"{comparison_id}/{arm_id}")
            wanted_cpo = None if not want["outcomes"] else want["spend"] / want["outcomes"]
            cpo = _number(got.get("cost_per_outcome_usd"))
            if (cpo is None) != (wanted_cpo is None) or (cpo is not None and abs(cpo - wanted_cpo) > _CENT):
                wrong_arms.append(f"{comparison_id}/{arm_id} cost_per_outcome_usd")
            said = re.search(re.escape(arm_id) + r" \([^)]*\) cost \$(\S+) per outcome on \$(\S+) and (\S+) outcomes",
                             str(reported.get("finding", "")))
            if said is None or (said.group(1) == "None") != (wanted_cpo is None) or (
                    wanted_cpo is not None and abs(Decimal(said.group(1)) - wanted_cpo) > _CENT) or (
                    abs(Decimal(said.group(2)) - want["spend"]) > _CENT) or said.group(3) != str(want["outcomes"]):
                wrong_arms.append(f"{comparison_id}/{arm_id} finding")
        met = sorted(arm_id for arm_id, want in arms.items() if want["meets"])
        stated = re.search(r"Only (.*?) met the", str(reported.get("finding", "")))
        if stated is None or stated.group(1) != (", ".join(met) or "no arm"):
            wrong_arms.append(f"{comparison_id} finding names the wrong arms that met the limit")
        if sorted(reported.get("met_secondary_limit", [])) != met:
            wrong_arms.append(f"{comparison_id} met_secondary_limit {reported.get('met_secondary_limit')} instead of {met}")
    check("comparison_arms", not wrong_arms, f"arm results that differ from recomputation: {wrong_arms}")

    if obligations["timestamped_test"]:
        expected = _expected_cue(evidence, allocations)
        if expected is None:
            unresolved.append("a timestamped test was requested but no funded video has segment records")
        else:
            claims_test = (any(c["status"] == "proposed" for c in row["comparisons_json"])
                           or bool(row["creative_recommendations_json"]))
            if not claims_test:
                # The row makes no test claim: the request is unmet and recorded as open, never as a pass.
                unresolved.append("a requested timestamped test is not delivered in the plan")
            else:
                problem = _cue_problem(expected, row, case["trace"], evidence)
                check("timestamped_test", problem is None,
                      problem or f"test on {expected['ad_id']} at {expected['reference']}")

    if obligations["explain_pending"]:
        missing = [k for k, o in options.items() if o["status"] == "pending" and o["pending_until"]
                   and (o["pending_until"] not in row["rationale"] or request["decision_deadline"] not in row["rationale"])]
        check("pending_explained", not missing, f"pending results not explained against the deadline: {missing}")

    failed = [c for c in checks if not c["passed"]]
    open_items = unresolved + [u["excerpt"] for u in planner_unresolved]
    verdict = "fail" if failed else "insufficient_evidence" if open_items else "pass"
    first = f"{failed[0]['check']}: {failed[0]['detail']}" if failed else None
    reason = first or (f"Unresolved: {'; '.join(open_items)}" if open_items else
                       f"All {len(checks)} checks passed against independently read evidence.")
    return {"case_id": case_id, "verdict": verdict, "reason": reason, "first_material_discrepancy": first,
            "affected_claims": [c["check"] for c in failed], "source_ids": sorted(evidence["visible"]),
            "checks_performed": checks, "unresolved": open_items}


def publish_verdict(run_dir, verdict, fault=None) -> None:
    """Atomically publish one verdict. `fault` is a test hook for interruption."""
    target = Path(run_dir) / "verdicts" / f"{verdict['case_id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(verdict, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with open(temporary, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if fault is not None:
            fault("during_verdict_publication")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    descriptor = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate one planned case independently.")
    parser.add_argument("case_id")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--request-csv", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    options = parser.parse_args()
    result = evaluate_case(options.case_id, dataset_dir=options.dataset_dir, request_csv=options.request_csv,
                           run_dir=options.run_dir)
    publish_verdict(options.run_dir, result)
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["verdict"] == "pass" else 1)
