"""Pure M4 allocation optimizer.

`solve(problem)` takes the M3->M4 `OptimizationProblem` (plain JSON-style data,
see `m2_acceptance/m4_preparation/OPTIMIZATION_CONTRACT.md` section 6) and
returns an `OptimizationResult` dictionary. It performs no I/O, reads no
dataset and calls no provider.

Algorithms (standard library only, exact `Fraction` arithmetic, no floats):

* `greedy_polymatroid`: descending marginal gain within residual caps. Used only
  when every eligible option is divisible from zero on one common payable step
  and the active caps are laminar (nested or disjoint), where greedy is exactly
  optimal.
* `exact_branch_and_bound`: every other case. Bland-rule simplex relaxations on
  the payable lattice with depth-first branching on fractional variables. It
  covers crossing linear caps, exclusive/indivisible bookings, minimum buys,
  volume targets and whole-outcome floor rounding on booking blocks.
* `rank_minimum_increment`: the rank-only policy (no amount rule beyond the
  smallest documented positive booking or payable increment).

Ties resolve through a lexicographic ladder of exact optimizations: the
objective, then explicit `preference_rank`, then lower total spend, then stable
`(preference_rank, scope_id, ad_id, reservation_id)` order. Every emitted plan is
rechecked against the original inputs before it is returned.

Result keys: case_id, solver_regime (contract classification), algorithm,
allocations, unallocated_budget_usd, objective_value, hold_explanations,
conservation_verified and optimality. Money is a decimal string at the payable
precision; measures use six decimal places.

Optimality semantics. `optimality.proven_optimal` is true only when branch and
bound (or the exact greedy/rank procedures) proved the objective. If a node
budget ends a search first, the best feasible plan is returned with
`proven_optimal` false, the objective name in `unproven_objective` and a rigorous
upper bound on the shortfall in `objective_gap`. `tie_break_proven` is false when
a canonical tie-break could not be proven within its small budget; the
objective stays proven. With no feasible plan found, SolverLimitError escalates.
Callers must not present a plan with `proven_optimal` false as optimal.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from itertools import combinations

OBJECTIVES = ("cost_per_outcome", "max_confirmed_outcomes", "net_value")
AMOUNT_POLICIES = ("divide_envelope", "fixed_spend", "volume_target", "rank_minimum_increment")
NODE_LIMIT = 2_000  # objective steps: at the limit the best feasible plan is kept with a rigorous gap
TIE_NODE_LIMIT = 300  # tie-break steps: at the limit the earlier plan is kept and the tie-break is flagged
OUTPUT_DECIMALS = Decimal("0.000001")


class OptimizerError(Exception):
    """Base class for optimizer failures."""


class OptimizerInputError(OptimizerError, ValueError):
    """The problem violates the M3->M4 interface contract."""


class UnsupportedProblem(OptimizerError):
    """A valid problem outside the approved solver scope; escalate rather than approximate."""


class SolverLimitError(OptimizerError):
    """The exact search exceeded its node limit."""


class OptimizerInvariantError(OptimizerError):
    """An emitted plan failed the independent recheck. This is a defect."""


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------


def _num(value, name: str, *, default=None) -> Fraction:
    if value is None:
        if default is not None:
            return Fraction(default)
        raise OptimizerInputError(f"{name} is required")
    if isinstance(value, bool) or isinstance(value, float):
        raise OptimizerInputError(f"{name} must be an exact number or decimal string, got {type(value).__name__}")
    try:
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        if isinstance(value, Decimal):
            if not value.is_finite():
                raise OptimizerInputError(f"{name} must be finite")
            return Fraction(value)
        if isinstance(value, str):
            parsed = Decimal(value.strip())
            if not parsed.is_finite():
                raise OptimizerInputError(f"{name} must be finite")
            return Fraction(parsed)
    except (InvalidOperation, ValueError) as error:
        raise OptimizerInputError(f"{name} is not a valid number: {value!r}") from error
    raise OptimizerInputError(f"{name} has unsupported type {type(value).__name__}")


def _lcm_fraction(a: Fraction, b: Fraction) -> Fraction:
    denominator = a.denominator * b.denominator
    return Fraction(math.lcm(a.numerator * b.denominator, b.numerator * a.denominator), denominator)


def _is_multiple(amount: Fraction, unit: Fraction) -> bool:
    return (amount / unit).denominator == 1


def _decimal_places(unit: Fraction) -> int:
    for places in range(0, 10):
        if (unit * 10**places).denominator == 1:
            return places
    raise OptimizerInputError("payable_precision_usd must be a decimal with at most 9 places")


def _to_decimal(value: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        return Decimal(value.numerator) / Decimal(value.denominator)


def _money(value: Fraction, places: int) -> str:
    quantum = Decimal(1).scaleb(-places)
    return str(_to_decimal(value).quantize(quantum, rounding=ROUND_HALF_EVEN))


def _measure(value: Fraction) -> str:
    return str(_to_decimal(value).quantize(OUTPUT_DECIMALS, rounding=ROUND_HALF_EVEN))


# --------------------------------------------------------------------------
# Exact simplex and branch and bound
# --------------------------------------------------------------------------

Row = tuple  # (dict[var_index, Fraction], sense, rhs)


def _simplex(c: list, rows: list):
    """Maximize c.x over x >= 0 for rows [(coeffs, sense, rhs)] with sense in <=, >=, =.

    Returns ("optimal", x, value) or ("infeasible", None, None). Bland's rule
    guarantees termination; the feasible region is bounded by caller-added rows.
    """
    n = len(c)
    m = len(rows)
    normalized = []
    for coeffs, sense, rhs in rows:
        dense = [Fraction(0)] * n
        for j, v in coeffs.items():
            dense[j] = Fraction(v)
        rhs = Fraction(rhs)
        if rhs < 0:
            dense = [-v for v in dense]
            rhs = -rhs
            sense = {"<=": ">=", ">=": "<=", "=": "="}[sense]
        normalized.append((dense, sense, rhs))

    slack_count = sum(1 for _, s, _ in normalized if s != "=")
    art_count = sum(1 for _, s, _ in normalized if s != "<=")
    total = n + slack_count + art_count
    art_start = n + slack_count
    tableau = []
    basis = []
    slack_at = n
    art_at = art_start
    for dense, sense, rhs in normalized:
        row = dense + [Fraction(0)] * (slack_count + art_count) + [rhs]
        if sense == "<=":
            row[slack_at] = Fraction(1)
            basis.append(slack_at)
            slack_at += 1
        elif sense == ">=":
            row[slack_at] = Fraction(-1)
            slack_at += 1
            row[art_at] = Fraction(1)
            basis.append(art_at)
            art_at += 1
        else:
            row[art_at] = Fraction(1)
            basis.append(art_at)
            art_at += 1
        tableau.append(row)

    def pivot(r: int, col: int) -> None:
        pivot_row = tableau[r]
        factor = pivot_row[col]
        if factor != 1:
            tableau[r] = pivot_row = [v / factor for v in pivot_row]
        for i in range(m):
            if i != r and tableau[i][col] != 0:
                f = tableau[i][col]
                tableau[i] = [a - f * b for a, b in zip(tableau[i], pivot_row)]
        basis[r] = col

    def run(cost: list, allowed: int) -> bool:
        """Maximize `cost`; return False if unbounded."""
        while True:
            cb = [cost[b] for b in basis]
            in_basis = set(basis)
            entering = None
            for j in range(allowed):
                if j in in_basis:
                    continue
                rc = cost[j] - sum(cb[i] * tableau[i][j] for i in range(m) if cb[i] != 0 and tableau[i][j] != 0)
                if rc > 0:
                    entering = j
                    break
            if entering is None:
                return True
            leaving = None
            best_ratio = None
            for i in range(m):
                a = tableau[i][entering]
                if a > 0:
                    ratio = tableau[i][-1] / a
                    if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[i] < basis[leaving]):
                        best_ratio, leaving = ratio, i
            if leaving is None:
                return False
            pivot(leaving, entering)

    if art_count:
        phase1 = [Fraction(0)] * art_start + [Fraction(-1)] * art_count + [Fraction(0)]
        run(phase1, total)
        if sum(tableau[i][-1] for i in range(m) if basis[i] >= art_start) > 0:
            return "infeasible", None, None
        for i in range(m):
            if basis[i] >= art_start:
                for j in range(art_start):
                    if tableau[i][j] != 0:
                        pivot(i, j)
                        break
    cost = list(c) + [Fraction(0)] * (total - n) + [Fraction(0)]
    if not run(cost, art_start):
        raise OptimizerInvariantError("LP relaxation unexpectedly unbounded")
    x = [Fraction(0)] * n
    for i, b in enumerate(basis):
        if b < n:
            x[b] = tableau[i][-1]
    return "optimal", x, sum((c[j] * x[j] for j in range(n)), Fraction(0))


def _lp_with_bounds(c: list, rows: list, lb: list, ub: list):
    """Solve the relaxation with per-variable bounds; fixed variables are eliminated."""
    n = len(c)
    for j in range(n):
        if ub[j] < lb[j]:
            return "infeasible", None, None
    free = [j for j in range(n) if ub[j] > lb[j]]
    position = {j: p for p, j in enumerate(free)}
    reduced_rows = []
    for coeffs, sense, rhs in rows:
        shifted = rhs - sum((v * lb[j] for j, v in coeffs.items()), Fraction(0))
        reduced = {position[j]: v for j, v in coeffs.items() if j in position}
        if not reduced:
            ok = {"<=": 0 <= shifted, ">=": 0 >= shifted, "=": shifted == 0}[sense]
            if not ok:
                return "infeasible", None, None
            continue
        reduced_rows.append((reduced, sense, shifted))
    for j in free:
        reduced_rows.append(({position[j]: Fraction(1)}, "<=", ub[j] - lb[j]))
    status, y, _ = _simplex([c[j] for j in free], reduced_rows)
    if status != "optimal":
        return status, None, None
    x = list(lb)
    for p, j in enumerate(free):
        x[j] += y[p]
    return "optimal", x, sum((c[j] * x[j] for j in range(n)), Fraction(0))


def _granularity(c: list) -> Fraction | None:
    nonzero = [v for v in c if v != 0]
    if not nonzero:
        return None
    common = math.lcm(*[v.denominator for v in nonzero])
    divisor = math.gcd(*[int(v * common) for v in nonzero])
    return Fraction(divisor, common) if divisor else None


def _ilp(c: list, rows: list, ub: list, incumbent: list | None = None, *, node_limit: int = NODE_LIMIT, branch_first: tuple = ()):
    """Maximize c.x over integer x in [0, ub] subject to rows.

    `incumbent` is an integer point the caller knows satisfies every row (the
    previous plan in a lexicographic ladder).

    Returns (status, x, value, root_integral, gap). Status is "optimal"
    (proven), "infeasible", or "limit": the node budget ran out, `x` is the best
    feasible plan found (None if none was found) and `gap` is a rigorous upper
    bound on how much better any plan could be (the best LP bound among open
    nodes minus the incumbent value; None when no bound was established).
    """
    n = len(c)
    granularity = _granularity(c)
    best_value, best_x = None, None
    if incumbent is not None:
        best_x = [int(v) for v in incumbent]
        best_value = sum((c[j] * best_x[j] for j in range(n)), Fraction(0))
    root_integral = None
    stack = [([Fraction(0)] * n, [Fraction(u) for u in ub], None)]
    nodes = 0
    while stack:
        nodes += 1
        if nodes > node_limit:
            open_bounds = [entry[2] for entry in stack]
            current = open_bounds  # the node about to be processed is still on the stack
            gap = None
            if best_value is not None and current and None not in current:
                gap = max(Fraction(0), max(current) - best_value)
            return "limit", (list(best_x) if best_x is not None else None), best_value, bool(root_integral), gap
        lb, upper, _parent_bound = stack.pop()
        status, x, value = _lp_with_bounds(c, rows, lb, upper)
        if status != "optimal":
            if root_integral is None:
                return "infeasible", None, None, True, None
            continue
        fractional = next((j for j in branch_first if x[j].denominator != 1), None)
        if fractional is None:
            fractional = next((j for j in range(n) if x[j].denominator != 1), None)
        if root_integral is None:
            root_integral = fractional is None
        bound = value if granularity is None else Fraction(math.floor(value / granularity)) * granularity
        if best_value is not None and bound <= best_value:
            continue
        if fractional is None:
            best_value, best_x = value, x
            continue
        floor_v = Fraction(math.floor(x[fractional]))
        up_lb, up_ub = list(lb), list(upper)
        up_lb[fractional] = floor_v + 1
        down_ub = list(upper)
        down_ub[fractional] = floor_v
        # Explore the rounded-up branch first (it tends to produce an incumbent quickly).
        stack.append((list(lb), down_ub, bound))
        stack.append((up_lb, up_ub, bound))
    if best_x is None:
        return "infeasible", None, None, bool(root_integral), None
    return "optimal", [int(v) for v in best_x], best_value, bool(root_integral), Fraction(0)


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------


class _Opt:
    """One fundable option on the payable lattice: amount = unit * k, k integer in [0, k_max]."""

    __slots__ = (
        "raw", "option_id", "canon", "yield_rate", "unit", "k_var", "z_var", "k_min", "k_max", "point",
        "outcomes_per_k", "net_per_k", "rank", "lo", "hi", "step", "margin",
    )


class _Model:
    pass


def _validate_and_build(problem: dict) -> _Model:
    if not isinstance(problem, dict):
        raise OptimizerInputError("problem must be a dictionary")
    model = _Model()
    model.case_id = str(problem.get("case_id", ""))
    model.objective = problem.get("objective")
    if model.objective not in OBJECTIVES:
        raise OptimizerInputError(f"unknown objective {model.objective!r}")
    model.policy = problem.get("amount_policy")
    if model.policy not in AMOUNT_POLICIES:
        raise OptimizerInputError(f"unknown amount_policy {model.policy!r}")
    if model.policy == "rank_minimum_increment" and model.objective != "cost_per_outcome":
        raise OptimizerInputError("rank_minimum_increment is defined only for cost_per_outcome requests")
    model.precision = _num(problem.get("payable_precision_usd"), "payable_precision_usd", default="0.01")
    if model.precision <= 0:
        raise OptimizerInputError("payable_precision_usd must be positive")
    model.places = _decimal_places(model.precision)
    model.budget = _num(problem.get("budget_usd"), "budget_usd")
    if model.budget < 0:
        raise OptimizerInputError("budget_usd must not be negative")
    if not _is_multiple(model.budget, model.precision):
        raise OptimizerInputError("budget_usd is not a multiple of payable_precision_usd")
    model.floor = bool(problem.get("whole_outcome_rounding", False))
    model.allow_partial = bool(problem.get("allow_partial_on_shortfall", False))
    model.target = None
    if model.policy == "volume_target":
        model.target = _num(problem.get("volume_target_outcomes"), "volume_target_outcomes")
        if model.target < 0:
            raise OptimizerInputError("volume_target_outcomes must not be negative")

    raw_options = list(problem.get("options") or [])
    seen = set()
    for raw in raw_options:
        oid = raw.get("option_id")
        if not isinstance(oid, str) or not oid:
            raise OptimizerInputError("every option needs a non-empty string option_id")
        if oid in seen:
            raise OptimizerInputError(f"duplicate option_id {oid!r}")
        seen.add(oid)
    conflicts = set(problem.get("unresolved_conflict_option_ids") or [])

    model.excluded = []  # (option_id, reason_code, detail)
    model.raw_options = {raw["option_id"]: raw for raw in raw_options}
    opts = []
    for raw in raw_options:
        oid = raw["option_id"]
        if not raw.get("eligible", False):
            reasons = raw.get("ineligibility_reasons") or []
            model.excluded.append((oid, "ineligible_option", "; ".join(str(r) for r in reasons) or "option is not eligible"))
            continue
        if oid in conflicts:
            model.excluded.append((oid, "unresolved_clause_conflict", "dependent spend withheld pending conflict resolution"))
            continue
        spend = _num(raw.get("historical_spend_usd"), f"{oid}.historical_spend_usd")
        outcomes = _num(raw.get("historical_outcomes"), f"{oid}.historical_outcomes")
        lo = _num(raw.get("min_spend_usd"), f"{oid}.min_spend_usd", default=0)
        hi = _num(raw.get("max_spend_usd"), f"{oid}.max_spend_usd")
        step = _num(raw.get("step_usd"), f"{oid}.step_usd", default=0)
        rank = _num(raw.get("preference_rank"), f"{oid}.preference_rank", default=0)
        if min(spend, outcomes, lo, hi, step) < 0:
            raise OptimizerInputError(f"{oid} has a negative historical, bound or step value")
        if rank.denominator != 1:
            raise OptimizerInputError(f"{oid}.preference_rank must be an integer")
        if spend == 0 or outcomes == 0:
            model.excluded.append((oid, "no_supported_yield", "no settled spend and qualifying outcomes to project a yield"))
            continue
        margin = None
        if model.objective == "net_value":
            if raw.get("unit_value_usd") is None:
                model.excluded.append((oid, "no_supported_value", "no supported unit value for net_value"))
                continue
            margin = _num(raw.get("unit_value_usd"), f"{oid}.unit_value_usd") - _num(
                raw.get("unit_incentive_usd"), f"{oid}.unit_incentive_usd", default=0
            )
        o = _Opt()
        o.raw, o.option_id, o.rank, o.lo, o.hi, o.step, o.margin = raw, oid, int(rank), lo, hi, step, margin
        o.canon = (int(rank), str(raw.get("scope_id", "")), str(raw.get("ad_id", "")), str(raw.get("reservation_id", "")), oid)
        o.yield_rate = outcomes / spend
        upper = min(hi, model.budget)
        if lo > 0 and lo == hi:
            if not _is_multiple(lo, model.precision) or lo > model.budget:
                model.excluded.append((oid, "no_payable_amount", "booking block is not payable within the budget and precision"))
                continue
            o.point, o.unit, o.k_min, o.k_max = True, lo, 1, 1
        else:
            unit = _lcm_fraction(step if step > 0 else model.precision, model.precision)
            k_max = math.floor(upper / unit)
            k_min = math.ceil(lo / unit) if lo > 0 else 0
            if k_max < max(k_min, 1):
                model.excluded.append((oid, "no_payable_amount", "no positive payable amount fits the option bounds and budget"))
                continue
            o.point, o.unit, o.k_min, o.k_max = False, unit, k_min, k_max
        if model.floor and not o.point:
            raise UnsupportedProblem(
                "whole-outcome floor rounding is approved only for indivisible booking blocks; escalate before widening solver scope"
            )
        raw_outcomes = o.yield_rate * o.unit
        o.outcomes_per_k = Fraction(math.floor(raw_outcomes)) if model.floor else raw_outcomes
        o.net_per_k = (margin * o.outcomes_per_k - o.unit) if margin is not None else None
        opts.append(o)
    opts.sort(key=lambda o: o.canon)
    model.opts = opts

    # Variables: one integer k per option plus an indicator z where selection must be tracked.
    group_specs = []
    for g in problem.get("exclusivity_groups") or []:
        selected = int(g.get("max_selected", 1))
        if selected < 0:
            raise OptimizerInputError("exclusivity max_selected must not be negative")
        group_specs.append((g, selected))
    grouped_ids = {i for g, _ in group_specs for i in g.get("option_ids", [])}
    n = 0
    ub = []
    for o in opts:
        o.k_var, n = n, n + 1
        ub.append(o.k_max)
        o.z_var = None
        if not o.point and (o.k_min > 0 or o.option_id in grouped_ids):
            o.z_var, n = n, n + 1
            ub.append(1)
    model.nvars, model.ub = n, ub
    model.selectors = tuple(o.z_var for o in opts if o.z_var is not None) + tuple(o.k_var for o in opts if o.point)
    by_id = {o.option_id: o for o in opts}
    rows: list = []
    rows.append(({o.k_var: o.unit for o in opts}, "<=", model.budget))
    model.cap_members = []
    for cap in problem.get("linear_caps") or []:
        limit = _num(cap.get("max_spend_usd"), f"{cap.get('cap_id')}.max_spend_usd")
        if limit < 0:
            raise OptimizerInputError("linear cap limits must not be negative")
        members = [by_id[i] for i in cap.get("option_ids", []) if i in by_id]
        model.cap_members.append((cap, limit, members))
        if members:
            rows.append(({o.k_var: o.unit for o in members}, "<=", limit))
    model.group_members = []
    for g, selected in group_specs:
        members = [by_id[i] for i in g.get("option_ids", []) if i in by_id]
        model.group_members.append((g, selected, members))
        if len(members) > selected:
            rows.append(({(o.k_var if o.point else o.z_var): Fraction(1) for o in members}, "<=", Fraction(selected)))
    for o in opts:
        if o.z_var is not None:
            if o.k_min > 0:
                rows.append(({o.k_var: Fraction(1), o.z_var: Fraction(-o.k_min)}, ">=", Fraction(0)))
            rows.append(({o.k_var: Fraction(1), o.z_var: Fraction(-o.k_max)}, "<=", Fraction(0)))
            rows.append(({o.z_var: Fraction(1), o.k_var: Fraction(-1)}, "<=", Fraction(0)))
    model.rows = rows
    return model


# --------------------------------------------------------------------------
# Vectors, laminar test and greedy
# --------------------------------------------------------------------------


def _vector(model: _Model, per_option) -> list:
    vec = [Fraction(0)] * model.nvars
    for o in model.opts:
        vec[o.k_var] = Fraction(per_option(o))
    return vec


def _spend_vec(model):
    return _vector(model, lambda o: o.unit / model.precision)


def _outcome_vec(model):
    return _vector(model, lambda o: o.outcomes_per_k)


def _net_vec(model):
    return _vector(model, lambda o: o.net_per_k)


def _rank_vec(model):
    return _vector(model, lambda o: o.rank * o.unit / model.precision)


def _amount_of(model, x, o) -> Fraction:
    return o.unit * x[o.k_var]


def _laminar_structure(model: _Model):
    """Return (common_unit, set_family) when greedy is exactly optimal, else None."""
    opts = model.opts
    if not opts or model.floor:
        return None
    if any(o.point or o.z_var is not None or o.k_min > 0 for o in opts):
        return None
    if any(len(members) > selected for _, selected, members in model.group_members):
        return None
    units = {o.unit for o in opts}
    if len(units) != 1:
        return None
    unit = next(iter(units))
    if not _is_multiple(model.budget, unit):
        return None
    family = []
    for _, limit, members in model.cap_members:
        if not members:
            continue
        if not _is_multiple(limit, unit):
            return None
        if len(members) >= 2:
            family.append((frozenset(o.option_id for o in members), limit))
    for (a, _), (b, _) in combinations(family, 2):
        if not (a.isdisjoint(b) or a <= b or b <= a):
            return None
    return unit, family


def _greedy(model: _Model, unit: Fraction, family: list, gain) -> list:
    x = [0] * model.nvars
    remaining_budget = model.budget / unit
    residual = [limit / unit for _, limit in family]
    single_caps = {}
    for _, limit, members in model.cap_members:
        if len(members) == 1:
            o = members[0]
            single_caps[o.option_id] = min(single_caps.get(o.option_id, limit), limit)
    ordered = sorted((o for o in model.opts if gain(o) > 0), key=lambda o: (-gain(o), o.canon))
    for o in ordered:
        take = min(Fraction(o.k_max), remaining_budget)
        if o.option_id in single_caps:
            take = min(take, math.floor(single_caps[o.option_id] / unit))
        for index, (members, _) in enumerate(family):
            if o.option_id in members:
                take = min(take, residual[index])
        take = max(Fraction(0), Fraction(math.floor(take)))
        x[o.k_var] = int(take)
        remaining_budget -= take
        for index, (members, _) in enumerate(family):
            if o.option_id in members:
                residual[index] -= take
    return x


# --------------------------------------------------------------------------
# Lexicographic exact optimization
# --------------------------------------------------------------------------


def _ladder(model: _Model, steps: list, ties: list, extra_rows: list | None = None):
    """Lexicographic exact optimization.

    `steps` are (name, sense, vector) objective steps. Each is solved by
    branch-and-bound; if the node budget runs out the best feasible plan is kept
    and a rigorous gap is recorded (`proof["proven_optimal"] = False`). With no
    feasible plan at all the solver escalates with SolverLimitError.
    `ties` are canonical tie-breaks (sense, vector) searched under a small node
    budget; an unprovable tie-break keeps the earlier plan and clears
    `proof["tie_break_proven"]`.

    Returns (x, root_integral, proof). x is None when the problem is infeasible.
    """
    rows = list(model.rows) + list(extra_rows or [])
    proof = {"proven_optimal": True, "tie_break_proven": True, "unproven_objective": None, "objective_gap": None}
    state = {"x": None, "root": None}

    def run(sense, vec, limit):
        objective = vec if sense == "max" else [-v for v in vec]
        status, candidate, value, integral, gap = _ilp(
            objective, rows, model.ub, incumbent=state["x"], node_limit=limit, branch_first=model.selectors
        )
        if state["root"] is None:
            state["root"] = integral
        if status == "infeasible":
            return "infeasible", None
        if candidate is None:
            raise SolverLimitError(f"no feasible plan found within {limit} nodes; escalate before widening solver scope")
        state["x"] = candidate
        value = value if sense == "max" else -value
        coeffs = {j: v for j, v in enumerate(vec) if v != 0}
        rows.append((coeffs, ">=" if sense == "max" else "<=", value))
        return status, gap

    for name, sense, vec in steps:
        if not any(vec):
            continue
        status, gap = run(sense, vec, NODE_LIMIT)
        if status == "infeasible":
            return None, state["root"], proof
        if status == "limit" and proof["proven_optimal"]:
            proof.update(proven_optimal=False, unproven_objective=name, objective_gap=gap)
    if state["x"] is None:
        status, x, _, integral, _ = _ilp([Fraction(0)] * model.nvars, rows, model.ub)
        state["x"] = x
        state["root"] = integral if state["root"] is None else state["root"]
        if status != "optimal":
            return None, state["root"], proof
    if not proof["proven_optimal"]:
        proof["tie_break_proven"] = False
        return state["x"], state["root"], proof
    for sense, vec in ties:
        if not any(vec):
            continue
        status, _ = run(sense, vec, TIE_NODE_LIMIT)
        if status == "limit":
            proof["tie_break_proven"] = False
            break
    return state["x"], state["root"], proof


def _tail_steps(model: _Model, *, include_min_spend: bool) -> list:
    steps = [("min", _rank_vec(model))]
    if include_min_spend:
        steps.append(("min", _spend_vec(model)))
    for o in model.opts:  # opts are already in canonical order
        vec = [Fraction(0)] * model.nvars
        vec[o.k_var] = o.unit / model.precision
        steps.append(("max", vec))
    return steps


# --------------------------------------------------------------------------
# Rank-only policy
# --------------------------------------------------------------------------


def _solve_rank_only(model: _Model):
    candidates = sorted(model.opts, key=lambda o: (1 / o.yield_rate, o.canon))
    for o in candidates:
        if o.lo > 0:
            amount = o.unit if o.point else o.unit * o.k_min
        elif o.step > 0:
            amount = o.unit
        else:
            continue
        if amount > min(o.hi, model.budget) or not _is_multiple(amount, model.precision):
            continue
        if any(o in members and amount > limit for _, limit, members in model.cap_members):
            continue
        x = [0] * model.nvars
        x[o.k_var] = 1 if o.point else int(amount / o.unit)
        return x
    return None


# --------------------------------------------------------------------------
# Result assembly, explanations and recheck
# --------------------------------------------------------------------------


def _plan_amounts(model, x):
    return {o.option_id: _amount_of(model, x, o) for o in model.opts if x[o.k_var] > 0}


def _outcomes(model, o, amount: Fraction) -> Fraction:
    projected = o.yield_rate * amount
    return Fraction(math.floor(projected)) if model.floor else projected


def _recheck(model: _Model, amounts: dict, unallocated: Fraction) -> None:
    """Independent recheck against the original inputs, in exact arithmetic."""
    total = sum(amounts.values(), Fraction(0))
    if total + unallocated != model.budget or unallocated < 0:
        raise OptimizerInvariantError("budget conservation failed")
    if not _is_multiple(unallocated, model.precision):
        raise OptimizerInvariantError("unallocated budget violates payable precision")
    by_id = {o.option_id: o for o in model.opts}
    for oid, amount in amounts.items():
        o = by_id.get(oid)
        if o is None or amount <= 0:
            raise OptimizerInvariantError(f"unsupported or non-positive allocation for {oid}")
        if amount < o.lo or amount > o.hi or not _is_multiple(amount, model.precision):
            raise OptimizerInvariantError(f"{oid} amount outside bounds or precision")
        if o.step > 0 and not o.point and not _is_multiple(amount, o.step):
            raise OptimizerInvariantError(f"{oid} amount violates its payable step")
    for cap, limit, members in model.cap_members:
        if sum((amounts.get(o.option_id, Fraction(0)) for o in members), Fraction(0)) > limit:
            raise OptimizerInvariantError(f"cap {cap.get('cap_id')} breached")
    for group, selected, members in model.group_members:
        if sum(1 for o in members if amounts.get(o.option_id, 0) > 0) > selected:
            raise OptimizerInvariantError(f"exclusivity group {group.get('group_id')} breached")
    if model.target is not None and amounts and not model.allow_partial:
        if sum((_outcomes(model, by_id[i], a) for i, a in amounts.items()), Fraction(0)) < model.target:
            raise OptimizerInvariantError("funded plan misses the volume target")


def _tight_source_ids(model, o, amount: Fraction, amounts: dict) -> list:
    sources = []
    if amount == o.hi or amount == o.lo:
        sources.extend(str(s) for s in (o.raw.get("source_ids") or []))
    for cap, limit, members in model.cap_members:
        if o in members and sum((amounts.get(m.option_id, Fraction(0)) for m in members), Fraction(0)) == limit:
            sources.append(str(cap.get("source_id") or cap.get("cap_id")))
    for group, selected, members in model.group_members:
        if o in members and len(members) > selected:
            sources.append(str(group.get("source_id") or group.get("group_id")))
    return sorted(set(sources))


def _can_increase(model: _Model, amounts: dict) -> bool:
    """True if some option could take any further payable amount without breaking a constraint."""
    spent = sum(amounts.values(), Fraction(0))
    for o in model.opts:
        current = amounts.get(o.option_id, Fraction(0))
        if o.point or o.k_min > 0:
            addition = (o.unit if o.point else o.unit * o.k_min) if current == 0 else (o.unit if current + o.unit <= o.hi else None)
        else:
            addition = o.unit if current + o.unit <= min(o.hi, model.budget) else None
        if addition is None:
            continue
        trial = dict(amounts)
        trial[o.option_id] = current + addition if (current > 0 and not o.point) else addition
        if spent - current + trial[o.option_id] > model.budget:
            continue
        if any(sum((trial.get(m.option_id, Fraction(0)) for m in members), Fraction(0)) > limit for _, limit, members in model.cap_members):
            continue
        if any(sum(1 for m in members if trial.get(m.option_id, 0) > 0) > selected for _, selected, members in model.group_members):
            continue
        return True
    return False


def _explain(model, amounts, unallocated, *, shortfall, rank_failed):
    holds = []
    for oid, code, detail in model.excluded:
        holds.append(
            {
                "reason_code": code,
                "detail": detail,
                "source_ids": sorted(str(s) for s in (model.raw_options[oid].get("source_ids") or [])),
                "option_ids": [oid],
                "shortfall_outcomes": None,
            }
        )
    if model.budget == 0:
        holds.append({"reason_code": "zero_budget", "detail": "request budget is zero", "source_ids": [], "option_ids": [], "shortfall_outcomes": None})
    if shortfall is not None and shortfall > 0:
        holds.append(
            {
                "reason_code": "infeasible_volume_target",
                "detail": "supported capacity cannot reach the volume target" + ("; partial rollout funded" if amounts else "; spend held"),
                "source_ids": [],
                "option_ids": [],
                "shortfall_outcomes": _measure(shortfall),
            }
        )
    if rank_failed:
        holds.append(
            {
                "reason_code": "no_supported_positive_buy",
                "detail": "no option has a documented positive booking or payable increment that fits its caps and the budget",
                "source_ids": [],
                "option_ids": [],
                "shortfall_outcomes": None,
            }
        )
    if unallocated > 0 and model.budget > 0 and not rank_failed and not (shortfall is not None and shortfall > 0):
        if model.policy == "rank_minimum_increment":
            code, detail = "rank_minimum_booking_only", "rank-only request funds only the smallest documented positive booking"
        elif model.policy == "volume_target":
            code, detail = "volume_target_met_below_budget", "least-spend plan reaches the volume target below the budget"
        elif not model.opts:
            code, detail = "no_supported_option", "no eligible option has supported yield and a payable amount"
        elif _can_increase(model, amounts):
            if model.objective == "net_value":
                code, detail = "nonpositive_net_value", "remaining payable amounts have nonpositive net value after required rounding and costs"
            else:
                code, detail = "unspent_by_objective", "the optimal plan leaves payable capacity unused"
        else:
            smallest = min((o.unit for o in model.opts), default=Fraction(0))
            if unallocated < smallest:
                code, detail = "indivisible_block_or_step_residual", "remaining budget is below the smallest payable booking or increment"
            else:
                code, detail = "binding_scope_ad_or_shared_cap", "remaining budget exceeds every eligible option's binding cap, capacity or exclusivity limit"
        sources = sorted({s for o in model.opts for s in _tight_source_ids(model, o, amounts.get(o.option_id, Fraction(0)), amounts)})
        holds.append({"reason_code": code, "detail": detail, "source_ids": sources, "option_ids": [], "shortfall_outcomes": None})
    return holds


def _classify(model, allocated: bool, root_integral) -> tuple:
    if not allocated:
        return "all_hold"
    if _laminar_structure(model) is not None:
        return "greedy_laminar"
    structural = model.floor or bool(model.group_members and any(len(m) > s for _, s, m in model.group_members))
    structural = structural or any(o.point or o.k_min > 0 for o in model.opts)
    if structural or root_integral is False:
        return "discrete_enumeration"
    return "lp_crossing"


def solve(problem: dict) -> dict:
    """Return the evidence-supported allocation for one `OptimizationProblem`."""
    model = _validate_and_build(problem)
    algorithm = "none"
    root_integral = None
    shortfall = None
    rank_failed = False
    proof = {"proven_optimal": True, "tie_break_proven": True, "unproven_objective": None, "objective_gap": None}
    x = None

    if not model.opts or model.budget == 0:
        x = [0] * model.nvars
    elif model.policy == "rank_minimum_increment":
        algorithm = "rank_minimum_increment"
        x = _solve_rank_only(model)
        rank_failed = x is None
        x = x if x is not None else [0] * model.nvars
    elif model.policy == "volume_target":
        algorithm = "exact_branch_and_bound"
        target_row = ({o.k_var: o.outcomes_per_k for o in model.opts}, ">=", model.target)
        x, root_integral, proof = _ladder(
            model,
            [("spend", "min", _spend_vec(model)), ("outcomes", "max", _outcome_vec(model))],
            _tail_steps(model, include_min_spend=False),
            [target_row],
        )
        if x is None:
            proof = dict(proof, proven_optimal=True, tie_break_proven=True)
            best, _, _ = _ladder(model, [("outcomes", "max", _outcome_vec(model))], [])
            reachable = sum((o.outcomes_per_k * best[o.k_var] for o in model.opts), Fraction(0)) if best else Fraction(0)
            shortfall = model.target - reachable
            if model.allow_partial:
                x, root_integral, proof = _ladder(
                    model,
                    [("outcomes", "max", _outcome_vec(model))],
                    [("min", _spend_vec(model))] + _tail_steps(model, include_min_spend=False),
                )
            else:
                x = [0] * model.nvars
    else:
        laminar = _laminar_structure(model)
        if model.objective == "net_value":
            gain = lambda o: o.net_per_k  # noqa: E731
            required = [("net_value", "max", _net_vec(model))]
            ties = _tail_steps(model, include_min_spend=True)
        elif model.objective == "cost_per_outcome":
            gain = lambda o: o.outcomes_per_k  # noqa: E731
            required = [("spend", "max", _spend_vec(model)), ("outcomes", "max", _outcome_vec(model))]
            ties = _tail_steps(model, include_min_spend=False)
        else:
            gain = lambda o: o.outcomes_per_k  # noqa: E731
            required = [("outcomes", "max", _outcome_vec(model))]
            ties = _tail_steps(model, include_min_spend=True)
        if laminar is not None:
            algorithm = "greedy_polymatroid"
            x = _greedy(model, laminar[0], laminar[1], gain)
        else:
            algorithm = "exact_branch_and_bound"
            x, root_integral, proof = _ladder(model, required, ties)

    if x is None:
        raise OptimizerInvariantError("no feasible plan found for a problem that always admits the all-hold plan")
    amounts = _plan_amounts(model, x)
    unallocated = model.budget - sum(amounts.values(), Fraction(0))
    _recheck(model, amounts, unallocated)

    by_id = {o.option_id: o for o in model.opts}
    funded = []
    total_outcomes = Fraction(0)
    total_net = Fraction(0)
    for oid in sorted(amounts, key=lambda i: (by_id[i].canon[1], by_id[i].canon[2], by_id[i].canon[3], i)):
        o, amount = by_id[oid], amounts[oid]
        outcomes = _outcomes(model, o, amount)
        net = None
        if o.margin is not None:
            net = o.margin * outcomes - amount
            total_net += net
        total_outcomes += outcomes
        funded.append(
            {
                "option_id": oid,
                "ad_variant_id": str(o.raw.get("ad_id", "")),
                "scope_id": str(o.raw.get("scope_id", "")),
                "reservation_id": str(o.raw.get("reservation_id", "")),
                "allocation_usd": _money(amount, model.places),
                "projected_outcomes": _measure(outcomes),
                "net_contribution_usd": _measure(net) if net is not None else None,
                "binding_source_ids": _tight_source_ids(model, o, amount, amounts),
            }
        )
    objective_value = total_net if model.objective == "net_value" else total_outcomes
    return {
        "case_id": model.case_id,
        "solver_regime": _classify(model, bool(amounts), root_integral),
        "algorithm": algorithm,
        "optimality": {
            "proven_optimal": proof["proven_optimal"],
            "tie_break_proven": proof["tie_break_proven"],
            "unproven_objective": proof["unproven_objective"],
            "objective_gap": _measure(proof["objective_gap"]) if proof["objective_gap"] is not None else None,
        },
        "allocations": funded,
        "unallocated_budget_usd": _money(unallocated, model.places),
        "objective_value": _measure(objective_value),
        "hold_explanations": _explain(model, amounts, unallocated, shortfall=shortfall, rank_failed=rank_failed),
        "conservation_verified": True,
    }
