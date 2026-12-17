"""Pure mathematical contract verifier for M4 optimization preparation.

Validates M3->M4 `OptimizationProblem` schemas, laminar-vs-crossing constraint
topologies, exact rational guardrail comparisons, deterministic tie-break keys,
and exact `Decimal` budget conservation and constraint feasibility.

Contains zero production LP/MILP solver logic.
"""

from decimal import Decimal
from itertools import combinations


def evaluate_exact_guardrail(
    numerator: int | None,
    denominator: int | None,
    operator_symbol: str,
    limit_pct: Decimal,
) -> bool | None:
    """Evaluate a percentage guardrail via exact unrounded cross-multiplication.

    Returns `None` when the count is pending (`numerator is None`) or undefined
    (`denominator is None` or `denominator <= 0`).
    """
    if numerator is None or denominator is None or denominator <= 0:
        return None
    lhs = Decimal(numerator) * Decimal(100)
    rhs = Decimal(str(limit_pct)) * Decimal(denominator)
    if operator_symbol == "<=":
        return lhs <= rhs
    if operator_symbol == "<":
        return lhs < rhs
    if operator_symbol == ">=":
        return lhs >= rhs
    if operator_symbol == ">":
        return lhs > rhs
    if operator_symbol == "==":
        return lhs == rhs
    raise ValueError(f"Unsupported guardrail operator: {operator_symbol!r}")


def verify_tie_break_key(
    *,
    preference_rank: int,
    total_spend_usd: Decimal,
    scope_id: str,
    ad_id: str,
    reservation_id: str,
) -> tuple[int, Decimal, str, str, str]:
    """Canonical tie-break tuple (`design_draft.md` line 95):
    1. Explicit request preference (`preference_rank`, lower wins),
    2. Lower total spend when supported result and coverage are equal,
    3. Stable lexicographic `(scope_id, ad_id, reservation_id)` order.
    """
    return (
        int(preference_rank),
        Decimal(str(total_spend_usd)),
        str(scope_id),
        str(ad_id),
        str(reservation_id),
    )


def _is_exact_multiple(amount: Decimal, step: Decimal) -> bool:
    if step <= Decimal("0"):
        return False
    quotient = amount / step
    return quotient == quotient.to_integral_value()


def is_laminar_cap_family(problem: dict) -> bool:
    """Return True iff greedy allocation is mathematically valid for `problem`.

    Necessary and sufficient polymatroid conditions:
    1. No exclusivity groups and no whole-outcome floor rounding.
    2. If `amount_policy == 'rank_minimum_increment'`, a positive payable step or
       minimum block must exist.
    3. Every eligible option is divisible from zero (`min_spend_usd == 0`) with a
       common positive `step_usd`, and all caps/budget are integer multiples of `step_usd`.
    4. Active subset caps form a laminar family (every pair is disjoint or nested).
    """
    if problem.get("exclusivity_groups") or problem.get("whole_outcome_rounding"):
        return False

    eligible = [
        opt
        for opt in problem.get("options", [])
        if opt.get("eligible") and opt["option_id"] not in set(problem.get("unresolved_conflict_option_ids", []))
    ]
    if not eligible:
        return False

    steps = {Decimal(str(opt["step_usd"])) for opt in eligible}
    if len(steps) != 1:
        return False
    step = next(iter(steps))
    if step <= Decimal("0"):
        return False

    if not _is_exact_multiple(Decimal(str(problem["budget_usd"])), step):
        return False

    for opt in eligible:
        if Decimal(str(opt["min_spend_usd"])) > Decimal("0"):
            return False
        if not _is_exact_multiple(Decimal(str(opt["max_spend_usd"])), step):
            return False

    eligible_ids = {opt["option_id"] for opt in eligible}
    cap_sets: list[frozenset[str]] = []
    for cap in problem.get("linear_caps", []):
        if not _is_exact_multiple(Decimal(str(cap["max_spend_usd"])), step):
            return False
        members = frozenset(oid for oid in cap["option_ids"] if oid in eligible_ids)
        if len(members) >= 2:
            cap_sets.append(members)

    for set_a, set_b in combinations(cap_sets, 2):
        if not (set_a.isdisjoint(set_b) or set_a.issubset(set_b) or set_b.issubset(set_a)):
            return False

    return True


def _has_odd_step_pairwise_triangle(problem: dict) -> bool:
    """Detect a 3-cycle of pairwise caps whose LP relaxation extreme point falls on a half-step."""
    eligible = [opt for opt in problem.get("options", []) if opt.get("eligible")]
    if not eligible:
        return False
    steps = {Decimal(str(opt["step_usd"])) for opt in eligible}
    if len(steps) != 1:
        return True
    step = next(iter(steps))
    if step <= Decimal("0"):
        return True

    pair_caps: dict[frozenset[str], Decimal] = {}
    for cap in problem.get("linear_caps", []):
        members = frozenset(cap["option_ids"])
        if len(members) == 2:
            val = Decimal(str(cap["max_spend_usd"]))
            pair_caps[members] = min(pair_caps.get(members, val), val)

    nodes = sorted({oid for pair in pair_caps for oid in pair})
    for a, b, c in combinations(nodes, 3):
        edges = (frozenset((a, b)), frozenset((a, c)), frozenset((b, c)))
        if all(e in pair_caps for e in edges):
            total_steps = sum(pair_caps[e] / step for e in edges)
            if total_steps % 2 != 0:
                return True
    return False


def select_required_solver_regime(problem: dict, allocations: dict[str, str]) -> str:
    """Classify the solver regime required for `problem` and terminal `allocations`."""
    if not allocations:
        return "all_hold"
    if is_laminar_cap_family(problem):
        return "greedy_laminar"
    has_discrete = (
        bool(problem.get("exclusivity_groups"))
        or bool(problem.get("whole_outcome_rounding"))
        or any(Decimal(str(o["min_spend_usd"])) > Decimal("0") for o in problem.get("options", []))
        or _has_odd_step_pairwise_triangle(problem)
    )
    return "discrete_enumeration" if has_discrete else "lp_crossing"


def verify_allocation_against_problem(
    problem: dict,
    *,
    allocations: dict[str, str],
    unallocated_budget_usd: str,
) -> dict:
    """Verify feasibility, increment validity, budget conservation, and objective value."""
    errors: list[str] = []
    precision = Decimal(str(problem.get("payable_precision_usd", "0.01")))
    budget = Decimal(str(problem["budget_usd"]))
    unallocated = Decimal(str(unallocated_budget_usd))

    if unallocated < Decimal("0"):
        errors.append(f"Negative unallocated_budget_usd: {unallocated}")
    if not _is_exact_multiple(unallocated, precision):
        errors.append(f"unallocated_budget_usd {unallocated} violates payable precision {precision}")

    opt_by_id = {opt["option_id"]: opt for opt in problem["options"]}
    conflicts = set(problem.get("unresolved_conflict_option_ids", []))

    spend_by_id: dict[str, Decimal] = {}
    for oid, raw_amt in allocations.items():
        if oid not in opt_by_id:
            errors.append(f"Unknown funded option_id: {oid}")
            continue
        amt = Decimal(str(raw_amt))
        if amt <= Decimal("0"):
            errors.append(f"Funded option {oid} must have strictly positive spend, got {amt}")
            continue
        opt = opt_by_id[oid]
        if not opt.get("eligible") or oid in conflicts:
            errors.append(f"Ineligible or conflict-withheld option {oid} received funding")
        min_s = Decimal(str(opt["min_spend_usd"]))
        max_s = Decimal(str(opt["max_spend_usd"]))
        step_s = Decimal(str(opt["step_usd"]))
        if amt < min_s or amt > max_s:
            errors.append(f"Option {oid} spend {amt} outside [{min_s}, {max_s}]")
        if not _is_exact_multiple(amt, step_s) or not _is_exact_multiple(amt, precision):
            errors.append(f"Option {oid} spend {amt} violates step increment {step_s} / precision {precision}")
        spend_by_id[oid] = amt

    total_allocated = sum(spend_by_id.values(), Decimal("0"))
    if total_allocated + unallocated != budget:
        errors.append(
            f"Exact budget conservation failed: allocated {total_allocated} + unallocated {unallocated} != {budget}"
        )

    for cap in problem.get("linear_caps", []):
        group_spend = sum(spend_by_id.get(oid, Decimal("0")) for oid in cap["option_ids"])
        cap_max = Decimal(str(cap["max_spend_usd"]))
        if group_spend > cap_max:
            errors.append(f"Linear cap {cap['cap_id']} breached: {group_spend} > {cap_max}")

    for grp in problem.get("exclusivity_groups", []):
        selected_count = sum(1 for oid in grp["option_ids"] if spend_by_id.get(oid, Decimal("0")) > Decimal("0"))
        if selected_count > int(grp.get("max_selected", 1)):
            errors.append(
                f"Exclusivity group {grp['group_id']} breached: {selected_count} > {grp.get('max_selected', 1)}"
            )

    # Compute projected outcomes and objective value in exact Decimal
    whole_floor = bool(problem.get("whole_outcome_rounding"))
    total_outcomes = Decimal("0")
    total_net_value = Decimal("0")

    for oid, amt in spend_by_id.items():
        opt = opt_by_id[oid]
        h_spend = Decimal(str(opt["historical_spend_usd"]))
        h_out = Decimal(int(opt["historical_outcomes"]))
        proj_out = (amt * h_out) / h_spend
        if whole_floor:
            proj_out = Decimal(int(proj_out // Decimal("1")))
        total_outcomes += proj_out

        if problem["objective"] == "net_value":
            unit_val = Decimal(str(opt["unit_value_usd"]))
            unit_inc = Decimal(str(opt.get("unit_incentive_usd", "0")))
            option_nv = (unit_val - unit_inc) * proj_out - amt
            if option_nv <= Decimal("0"):
                errors.append(f"Option {oid} has nonpositive net value {option_nv} under net_value objective")
            total_net_value += option_nv

    if problem.get("amount_policy") == "volume_target" and problem.get("volume_target_outcomes") is not None:
        target = Decimal(str(problem["volume_target_outcomes"]))
        if total_allocated > Decimal("0") and not problem.get("allow_partial_on_shortfall", False):
            if total_outcomes < target:
                errors.append(
                    f"Partial rollout {total_outcomes} funded below infeasible volume target {target}"
                )

    obj_value = total_net_value if problem["objective"] == "net_value" else total_outcomes
    return {
        "errors": errors,
        "total_allocated_usd": total_allocated,
        "projected_outcomes": total_outcomes,
        "objective_value": obj_value,
    }
