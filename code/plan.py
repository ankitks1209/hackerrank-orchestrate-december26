"""Turn cutoff-visible evidence and validated rules into one plan row and its trace.

Pure computation: no I/O and no provider calls. Money uses Decimal.

* An option is one campaign ad in one eligible case scope with cutoff-visible
  deliveries. Cost per outcome pools the option's settled deliveries.
* The secondary metric must be confirmed and meet the request limit before an
  option can be funded. Pending or unavailable values are held, never guessed.
* Caps: the scope's `max_spend_usd` is shared by its ads. An ad limit applies
  when its effective date is on or before the decision date; one effective
  later cannot authorize spend today.
* For a `divide_budget` directive, the cheapest fundable options are filled
  first within every cap and the envelope; the remainder is held. Other
  directives hold the whole budget and stay unresolved.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from interpret import Rules

_CENT = Decimal("0.01")


def number(value):
    """JSON number: integer when whole, otherwise rounded to two decimals."""
    if value is None:
        return None
    value = Decimal(value).quantize(_CENT, rounding=ROUND_HALF_UP)
    return int(value) if value == value.to_integral_value() else float(value)


def _settled(row, cutoff):
    return row.get("settles_on") is None or date.fromisoformat(row["settles_on"]) <= cutoff


@dataclass
class Option:
    ad_id: str
    scope_id: str
    deliveries: list
    spend: Decimal
    outcomes: int | None
    primary_status: str
    secondary_value: Decimal | None
    secondary_status: str
    meets_limit: bool | None
    pending_until: str | None
    sources: list
    cap: Decimal | None = None
    cap_sources: tuple = ()
    hold_reason: str | None = None

    @property
    def cost_per_outcome(self):
        if self.primary_status != "confirmed" or not self.outcomes:
            return None
        return self.spend / self.outcomes


def _compare(value, operator, limit):
    return {"<=": value <= limit, "<": value < limit, ">=": value >= limit, ">": value > limit}[operator]


def build_options(evidence) -> list[Option]:
    request, records = evidence.request, evidence.records
    cutoff = date.fromisoformat(request["as_of"])
    scopes = {row["scope_id"]: row for row in records["case_scopes"]}
    ads = {row["ad_id"]: row for row in records["ads"]}
    outcomes = defaultdict(list)
    for row in records["outcome_reports"]:
        if row["event"] == request["success_event"] and row["stage"] == "outcome":
            outcomes[row["delivery_id"]].append(row)
    secondary = defaultdict(list)
    for row in records["secondary_reports"]:
        if row["metric"] == request["secondary_metric"]:
            secondary[row["delivery_id"]].append(row)
    grouped = defaultdict(list)
    for row in records["delivery_report"]:
        grouped[(row["ad_id"], row["scope_id"])].append(row)
    limit = Decimal(request["secondary_limit_pct"])
    operator = request["secondary_operator"]
    options = []
    for (ad_id, scope_id), deliveries in sorted(grouped.items()):
        ids = [row["delivery_id"] for row in deliveries]
        spend = sum((Decimal(str(row["spend_usd"])) for row in deliveries), Decimal(0))
        outcome_rows = [row for delivery in ids for row in outcomes[delivery]]
        sources = list(ids) + [row["report_id"] for row in outcome_rows]
        if len(outcome_rows) == len(ids) and all(r["count"] is not None and _settled(r, cutoff) for r in outcome_rows):
            count, primary_status = sum(r["count"] for r in outcome_rows), "confirmed"
        else:
            count, primary_status = None, "pending" if outcome_rows else "unavailable"
        secondary_rows = [row for delivery in ids for row in secondary[delivery]]
        sources += [row["report_id"] for row in secondary_rows]
        pending = [row for row in secondary_rows if row["numerator"] is None]
        value, status, meets, until = None, "unavailable", None, None
        if pending:
            status = "pending"
            until = max((row["settles_on"] for row in pending if row["settles_on"]), default=None)
        elif len(secondary_rows) == len(ids) and secondary_rows:
            numerator = sum(row["numerator"] for row in secondary_rows)
            denominator = sum(row["denominator"] or 0 for row in secondary_rows)
            if denominator:
                value = Decimal(numerator) * 100 / Decimal(denominator)
                status, meets = "confirmed", _compare(value, operator, limit)
        option = Option(ad_id, scope_id, ids, spend, count, primary_status, value, status, meets, until, sources)
        scope, ad = scopes.get(scope_id), ads.get(ad_id)
        if scope is None or not scope["eligible"]:
            option.hold_reason = "scope is not eligible"
        elif ad is None or ad["ad_source"] != "campaign":
            option.hold_reason = "ad is not a campaign ad"
        elif primary_status != "confirmed" or not count:
            option.hold_reason = f"primary metric is {primary_status}"
        elif status != "confirmed":
            option.hold_reason = f"secondary metric is {status}"
        elif not meets:
            option.hold_reason = "secondary metric misses the limit"
        options.append(option)
    _apply_caps(options, scopes, records["ad_limits"], cutoff)
    return options


def _apply_caps(options, scopes, limits, cutoff):
    for option in options:
        caps, sources = [], []
        scope_cap = scopes[option.scope_id]["max_spend_usd"] if option.scope_id in scopes else None
        if scope_cap is not None:
            caps.append(Decimal(str(scope_cap)))
            sources.append((option.scope_id, Decimal(str(scope_cap)),
                            f"{option.scope_id} caps the combined spend of its ads at ${number(scope_cap)}."))
        for limit in limits:
            if (limit["scope_id"], limit["ad_id"]) != (option.scope_id, option.ad_id) or limit["max_spend_usd"] is None:
                continue
            if date.fromisoformat(limit["effective_on"]) > cutoff:
                amount = Decimal(0)
                detail = (f"Limit for {option.ad_id} in {option.scope_id} takes effect on {limit['effective_on']}, "
                          f"after the cutoff, so it allows no spend.")
            else:
                amount = Decimal(str(limit["max_spend_usd"]))
                detail = f"Caps {option.ad_id} in {option.scope_id} at ${number(amount)}."
            caps.append(amount)
            sources.append((limit["limit_id"], amount, detail))
        option.cap = min(caps) if caps else None
        option.cap_sources = tuple(sources)


def allocate(options, budget: Decimal, rules: Rules, scopes, objective=None):
    """Return {(ad, scope): amount} and the unallocated remainder."""
    if rules.amount_kind not in {"divide_budget", "request_budget"} or objective == "net_value":
        return {}, budget
    envelope = min(budget, Decimal(str(rules.amount_usd))) if rules.amount_usd is not None else budget
    scope_left = {scope_id: Decimal(str(row["max_spend_usd"])) if row["max_spend_usd"] is not None else None
                  for scope_id, row in scopes.items()}
    fundable = sorted((o for o in options if o.hold_reason is None and o.cap is not None),
                      key=lambda o: (o.cost_per_outcome, o.scope_id, o.ad_id))
    allocations, left = {}, envelope
    for option in fundable:
        room = min(value for value in (option.cap, scope_left[option.scope_id], left) if value is not None)
        room = room.quantize(_CENT, rounding="ROUND_DOWN")
        if room <= 0:
            continue
        allocations[(option.ad_id, option.scope_id)] = room
        left -= room
        if scope_left[option.scope_id] is not None:
            scope_left[option.scope_id] -= room
    return allocations, budget - sum(allocations.values(), Decimal(0))


def _timestamp(ms):
    seconds = ms // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _arm_metrics(records, request, delivery_ids):
    """Spend, settled outcomes and pooled secondary metric of exactly these deliveries."""
    cutoff = date.fromisoformat(request["as_of"])
    deliveries = [d for d in records["delivery_report"] if d["delivery_id"] in delivery_ids]
    spend = sum((Decimal(str(d["spend_usd"])) for d in deliveries), Decimal(0))
    outcomes = [o for o in records["outcome_reports"] if o["delivery_id"] in delivery_ids
                and o["event"] == request["success_event"] and o["stage"] == "outcome"]
    count = (sum(o["count"] for o in outcomes)
             if len(outcomes) == len(deliveries) and all(o["count"] is not None and _settled(o, cutoff) for o in outcomes)
             else None)
    secondary = [s for s in records["secondary_reports"] if s["delivery_id"] in delivery_ids
                 and s["metric"] == request["secondary_metric"]]
    value, status, meets = None, "unavailable", None
    if any(s["numerator"] is None for s in secondary):
        status = "pending"
    elif len(secondary) == len(deliveries) and sum(s["denominator"] or 0 for s in secondary):
        value = Decimal(sum(s["numerator"] for s in secondary)) * 100 / sum(s["denominator"] for s in secondary)
        status = "confirmed"
        meets = _compare(value, request["secondary_operator"], Decimal(request["secondary_limit_pct"]))
    return {"spend": spend, "outcomes": count, "cpo": spend / count if count else None,
            "secondary": value, "status": status, "meets": meets, "ads": sorted({d["ad_id"] for d in deliveries})}


def _analyzed_comparisons(records, options, request):
    arms = defaultdict(lambda: defaultdict(list))
    for row in records["ab_tests"]:
        arms[row["comparison_id"]][row["arm_id"]].append(row)
    limit, operator = number(request["secondary_limit_pct"]), request["secondary_operator"]
    comparisons, refs = [], []
    for comparison_id, arm_rows in sorted(arms.items()):
        arm_results, met, pending, sentences, all_rows = [], [], [], [], []
        for arm_id, rows in sorted(arm_rows.items()):
            all_rows += rows
            ids = sorted({row["delivery_id"] for row in rows})
            m = _arm_metrics(records, request, set(ids))
            arm_results.append({"arm_id": arm_id, "delivery_ids": ids, "ad_variant_id": ",".join(m["ads"]),
                                "spend_usd": number(m["spend"]), "outcomes": m["outcomes"],
                                "cost_per_outcome_usd": number(m["cpo"]), "secondary_value_pct": number(m["secondary"]),
                                "secondary_status": m["status"]})
            if m["meets"]:
                met.append(arm_id)
            elif m["status"] == "pending":
                pending.append(arm_id)
            shown = f"{number(m['secondary'])}%" if m["secondary"] is not None else m["status"]
            sentences.append(f"{arm_id} ({','.join(m['ads'])}) cost ${number(m['cpo'])} per outcome on "
                             f"${number(m['spend'])} and {m['outcomes']} outcomes, with "
                             f"{request['secondary_metric']} {shown}")
        changed = sorted({s.strip().rstrip(".") for row in all_rows for s in row["changed_element"].split(". ")
                          if "changed from" in s})
        shared = all_rows[0]["held_fixed"].split("shared ", 1)[-1].split(".")[0]
        held = [part.strip() for part in shared.replace(" and ", ", ").split(",") if part.strip()]
        comparisons.append({
            "status": "analyzed", "comparison_id": comparison_id, "arms": sorted(arm_rows),
            "varied": [c.split("changed ", 1)[-1] for c in changed] or ["see assignment records"],
            "held_fixed": held, "arm_results": arm_results, "met_secondary_limit": met, "pending_arms": pending,
            "finding": "; ".join(sentences) + f". Only {', '.join(met) or 'no arm'} met the {operator} {limit}% limit."})
        refs.append({"source_id": comparison_id, "detail": f"Completed comparison with arms {', '.join(sorted(arm_rows))}."})
    return comparisons, refs


def _proposed_test(rules, records, options, allocations, shots, request, observed_ad_id):
    """One opening-shot test on a funded video option, grounded in segment engagement and shots."""
    if not (rules.test_requested and rules.test_element == "opening_shot"):
        return None
    segments = defaultdict(list)
    for row in records["video_segment_metrics"]:
        segments[row["delivery_id"]].append(row)
    # Prefer the best-funded video; a requested test still applies when nothing is funded yet.
    eligible = {row["scope_id"] for row in records["case_scopes"] if row["eligible"]}
    campaign_ads = {row["ad_id"] for row in records["ads"] if row["ad_source"] == "campaign"}
    # Shots describe one observed video; only that ad's options can use them.
    candidates = [o for o in options if o.scope_id in eligible and o.ad_id in campaign_ads
                  and o.ad_id == observed_ad_id]
    for option in sorted(candidates, key=lambda o: (-allocations.get((o.ad_id, o.scope_id), 0), o.scope_id, o.ad_id)):
        measured = sorted((s for d in option.deliveries for s in segments[d]), key=lambda s: s["segment_start_ms"])
        if len(measured) < 2 or not shots:
            continue
        later = measured[1:]
        best = max(later, key=lambda s: (s["cta_clicks"] / s["playbacks_at_start"] if s["playbacks_at_start"] else 0,
                                         -s["segment_start_ms"]))
        overlap = [shot for shot in shots if shot["start_ms"] < best["segment_end_ms"] and
                   shot["end_ms"] > best["segment_start_ms"]]
        if not overlap:
            continue
        shot = max(overlap, key=lambda s: min(s["end_ms"], best["segment_end_ms"]) - max(s["start_ms"], best["segment_start_ms"]))
        reference = f"{_timestamp(best['segment_start_ms'])}–{_timestamp(best['segment_end_ms'])}"
        label = shot["on_screen_text"] or shot["description"]
        scope = next(row for row in records["case_scopes"] if row["scope_id"] == option.scope_id)
        rate = best["cta_clicks"] / best["playbacks_at_start"] * 100
        creative = {"ad_variant_id": option.ad_id, "element": "video opening",
                    "proposed_change": f"Open with the {label} shot ({shot['description']}).",
                    "reference": reference}
        limit = number(request["secondary_limit_pct"])
        words = {"<=": "at or below", "<": "below", ">=": "at or above", ">": "above"}[request["secondary_operator"]]
        test = {"status": "proposed", "comparison_id": None,
                "arms": ["current opening", f"{label} shown first"], "varied": ["opening scene"],
                "held_fixed": [f"{scope['region']} audience", "copy", "CTA", "offer", "placement"],
                "decision_rule": (f"Switch if the edit lowers cost per {request['success_event'].replace('_', ' ')} "
                                  f"and {request['secondary_metric'].replace('_', ' ')} stays {words} {limit}% "
                                  "after both arms settle.")}
        refs = [{"source_id": best["segment_report_id"],
                 "detail": f"{reference} had {best['cta_clicks']} CTA clicks from {best['playbacks_at_start']} "
                           f"playbacks ({number(rate)}%), the highest rate after the opening."},
                {"source_id": measured[0]["segment_report_id"],
                 "detail": f"The opening {_timestamp(measured[0]['segment_start_ms'])}–"
                           f"{_timestamp(measured[0]['segment_end_ms'])} kept "
                           f"{measured[0]['playbacks_at_end']} of {measured[0]['playbacks_at_start']} playbacks."}]
        return creative, test, refs
    return None


def _remainder_reason(rules, options, allocations, unallocated, scopes, budget, objective=None):
    if unallocated <= 0:
        return None
    if objective == "net_value":
        return "the net_value objective needs per-ad contribution terms that are not applied yet"
    if rules.amount_kind not in {"divide_budget", "request_budget"}:
        return f"the amount directive {rules.amount_kind!r} is not applied yet"
    if rules.amount_usd is not None and Decimal(str(rules.amount_usd)) < budget:
        return f"the request divides only ${number(rules.amount_usd)}"
    held = [o for o in options if o.hold_reason is not None]
    if any(o.hold_reason is None and o.cap is None for o in options):
        return "an otherwise eligible option has no documented cap, so no amount is supported for it"
    return ("every eligible option is at its cap" + (" and the remaining options are held" if held else ""))


def build_plan(evidence, rules: Rules, shots=(), observed_ad_id=None) -> tuple[dict, dict]:
    request, records = evidence.request, evidence.records
    budget = Decimal(request["budget_usd"])
    scopes = {row["scope_id"]: row for row in records["case_scopes"]}
    options = build_options(evidence)
    if rules.minimum_outcomes:
        for o in options:
            if o.hold_reason is None and (o.outcomes or 0) < rules.minimum_outcomes:
                o.hold_reason = (f"it has fewer than {rules.minimum_outcomes} confirmed outcomes "
                                 f"({o.outcomes or 0}), the request's minimum before funding an unproven option")
    allocations, unallocated = allocate(options, budget, rules, scopes, request["objective"])
    limit, operator = number(request["secondary_limit_pct"]), request["secondary_operator"]

    metrics = [{
        "ad_variant_id": o.ad_id, "scope": {"scope_id": o.scope_id},
        "primary": {"name": request["objective"], "value": number(o.cost_per_outcome), "unit": "USD",
                    "status": o.primary_status},
        "secondary": {"name": request["secondary_metric"], "value": number(o.secondary_value), "unit": "percent",
                      "status": o.secondary_status, "operator": operator, "limit": limit,
                      "meets_limit": o.meets_limit}} for o in options]
    rows = [{"ad_variant_id": ad, "scope": {"scope_id": scope}, "allocation_usd": number(amount)}
            for (ad, scope), amount in sorted(allocations.items(), key=lambda item: -item[1])]

    comparisons, refs = _analyzed_comparisons(records, options, request)
    proposal = _proposed_test(rules, records, options, allocations, shots, request, observed_ad_id)
    creative = []
    if proposal:
        creative = [proposal[0]]
        comparisons.append(proposal[1])
        refs += proposal[2]

    for o in options:
        cpo = number(o.cost_per_outcome)
        refs += [{"source_id": d, "detail": f"{o.ad_id} in {o.scope_id}: ${number(o.spend)} spend"
                                            f"{f' and {o.outcomes} qualifying outcomes' if o.outcomes is not None else ''}."}
                 for d in o.deliveries]
        for source in o.sources[len(o.deliveries):]:
            refs.append({"source_id": source, "detail": f"{o.ad_id} in {o.scope_id}: "
                         + (f"cost per outcome ${cpo}" if source.startswith("outcome") else
                            f"{request['secondary_metric']} "
                            + (f"{number(o.secondary_value)}% ({'meets' if o.meets_limit else 'misses'} the limit)"
                               if o.secondary_status == "confirmed" else
                               f"{o.secondary_status}" + (f", settles {o.pending_until}" if o.pending_until else "")))
                         + "."})
        for source_id, _, detail in o.cap_sources:
            refs.append({"source_id": source_id, "detail": detail})
    refs.insert(0, {"source_id": request["case_id"],
                    "detail": f"Request: ${number(budget)} budget, objective {request['objective']}, "
                              f"{request['secondary_metric']} {operator} {limit}%, decision deadline "
                              f"{request['decision_deadline']}."})
    seen, unique_refs = set(), []
    for ref in refs:
        if ref["source_id"] not in seen:
            seen.add(ref["source_id"])
            unique_refs.append(ref)

    deadline = request["decision_deadline"]
    funded = [f"{ad} in {scope} gets ${number(amount)} at ${number(next(o.cost_per_outcome for o in options if (o.ad_id, o.scope_id) == (ad, scope)))} per outcome"
              for (ad, scope), amount in sorted(allocations.items(), key=lambda item: -item[1])]
    holds = []
    for o in options:
        if o.hold_reason is None:
            continue
        reason = o.hold_reason
        if o.secondary_status == "pending" and o.pending_until:
            timing = "after" if date.fromisoformat(o.pending_until) > date.fromisoformat(deadline) else "before"
            reason = (f"its {request['secondary_metric']} settles on {o.pending_until}, {timing} the "
                      f"{deadline} decision deadline, so it cannot change today's booking")
        elif o.meets_limit is False:
            reason = (f"its {request['secondary_metric']} of {number(o.secondary_value)}% misses the {operator} {limit}% "
                      f"limit even at ${number(o.cost_per_outcome)} per outcome")
        holds.append(f"{o.ad_id} in {o.scope_id} is held because {reason}")
    reason = _remainder_reason(rules, options, allocations, unallocated, scopes, budget, request["objective"])
    rationale = (f"Objective {request['objective']} within a ${number(budget)} budget. "
                 + ("; ".join(funded) + ". " if funded else "Nothing is funded. ")
                 + ("; ".join(holds) + ". " if holds else "")
                 + (f"${number(unallocated)} stays unallocated because {reason}." if reason else ""))
    unresolved = list(rules.unresolved)
    constraints = [u for u in unresolved if u["kind"] != "amount_directive"]
    if constraints:
        rationale += (" Request terms not yet applied, so no spend is withheld for them: "
                      + "; ".join(u["excerpt"] for u in constraints) + ".")

    row = {"case_id": request["case_id"], "allocations_json": rows, "unallocated_budget_usd": number(unallocated),
           "decision_metrics_json": metrics, "creative_recommendations_json": creative,
           "comparisons_json": comparisons, "evidence_refs_json": unique_refs, "rationale": rationale}
    trace = {"options": [{"ad_id": o.ad_id, "scope_id": o.scope_id, "deliveries": o.deliveries,
                          "cap": number(o.cap), "cap_sources": [source for source, _, _ in o.cap_sources],
                          "hold_reason": o.hold_reason}
                         for o in options],
             "amount_directive": {"kind": rules.amount_kind, "excerpt": rules.amount_excerpt},
             "unresolved": unresolved, "exclusions": [list(item) for item in evidence.exclusions]}
    return row, trace
