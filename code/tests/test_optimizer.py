"""Focused tests for the pure M4 optimizer (`code/optimizer.py`).

Run: python3 -m unittest discover -s code/tests -p test_optimizer.py

The scenario fixtures and the feasibility verifier come from the committed
M4 preparation (commit facc453). The
brute-force reference below is written independently of `optimizer.py`: it
enumerates every payable-lattice allocation and ranks the feasible ones with
the tie-break ladder stated in `OPTIMIZATION_CONTRACT.md` section 2.4.
"""

import itertools
import json
import random
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(REPO_ROOT))

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "m4_adversarial_scenarios.json"


def _fixtures():
    if not FIXTURE_PATH.is_file():
        return {}
    bundle = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return {s["scenario_id"]: s for s in bundle["scenarios"]}


def _problem(budget="10.00", objective="max_confirmed_outcomes", amount_policy="divide_envelope", options=(), **extra):
    problem = {
        "case_id": "unit",
        "budget_usd": budget,
        "objective": objective,
        "amount_policy": amount_policy,
        "volume_target_outcomes": None,
        "allow_partial_on_shortfall": False,
        "whole_outcome_rounding": False,
        "payable_precision_usd": "0.01",
        "unresolved_conflict_option_ids": [],
        "options": list(options),
        "linear_caps": [],
        "exclusivity_groups": [],
    }
    problem.update(extra)
    return problem


def _option(option_id, spend="10.00", outcomes=10, max_spend="100.00", min_spend="0.00", step="0.01", **extra):
    scope, _, ad = option_id.partition(":")
    option = {
        "option_id": option_id,
        "scope_id": scope,
        "ad_id": ad or option_id,
        "reservation_id": "",
        "eligible": True,
        "historical_spend_usd": spend,
        "historical_outcomes": outcomes,
        "unit_value_usd": None,
        "unit_incentive_usd": "0",
        "min_spend_usd": min_spend,
        "max_spend_usd": max_spend,
        "step_usd": step,
        "preference_rank": 0,
    }
    option.update(extra)
    return option


def _amounts(result):
    return {a["option_id"]: Decimal(a["allocation_usd"]) for a in result["allocations"]}


# --------------------------------------------------------------------------
# Independent brute-force reference (does not import optimizer.py).
# --------------------------------------------------------------------------


def _lcm_fraction(a: Fraction, b: Fraction) -> Fraction:
    from math import lcm

    d = a.denominator * b.denominator
    return Fraction(lcm(a.numerator * b.denominator, b.numerator * a.denominator), d)


def brute_force(problem):
    """Return (allocation {option_id: Fraction}, outcomes, objective) of the ladder-best plan."""
    precision = Fraction(problem["payable_precision_usd"])
    budget = Fraction(problem["budget_usd"])
    conflicts = set(problem["unresolved_conflict_option_ids"])
    options = [
        o
        for o in problem["options"]
        if o["eligible"]
        and o["option_id"] not in conflicts
        and Fraction(o["historical_spend_usd"]) > 0
        and o["historical_outcomes"] > 0
    ]
    options.sort(key=lambda o: (o["preference_rank"], o["scope_id"], o["ad_id"], o["reservation_id"]))
    floor = problem["whole_outcome_rounding"]
    objective = problem["objective"]
    policy = problem["amount_policy"]

    domains = []
    for o in options:
        lo, hi = Fraction(o["min_spend_usd"]), Fraction(o["max_spend_usd"])
        step = Fraction(o["step_usd"])
        e = _lcm_fraction(step if step > 0 else precision, precision)
        values = {Fraction(0)}
        if lo > 0 and lo == hi:
            values.add(lo)
        else:
            n = int(min(hi, budget) / e)
            values.update(e * i for i in range(n + 1) if e * i >= lo)
        domains.append(sorted(values))

    def outcomes_of(o, x):
        y = Fraction(o["historical_outcomes"]) * x / Fraction(o["historical_spend_usd"])
        return Fraction(int(y // 1)) if floor else y

    def net_of(o, x):
        value = Fraction(o["unit_value_usd"]) - Fraction(o.get("unit_incentive_usd") or 0)
        return value * outcomes_of(o, x) - x

    plans = []
    for xs in itertools.product(*domains):
        spend = sum(xs, Fraction(0))
        if spend > budget:
            continue
        by_id = {o["option_id"]: x for o, x in zip(options, xs)}
        if any(sum(by_id.get(i, 0) for i in c["option_ids"]) > Fraction(c["max_spend_usd"]) for c in problem["linear_caps"]):
            continue
        if any(
            sum(1 for i in g["option_ids"] if by_id.get(i, 0) > 0) > g.get("max_selected", 1)
            for g in problem["exclusivity_groups"]
        ):
            continue
        out = sum((outcomes_of(o, x) for o, x in zip(options, xs)), Fraction(0))
        nv = sum((net_of(o, x) for o, x in zip(options, xs) if x > 0), Fraction(0)) if objective == "net_value" else 0
        rank_cost = sum((o["preference_rank"] * x for o, x in zip(options, xs)), Fraction(0))
        lex = tuple(-x for x in xs)
        plans.append((xs, spend, out, nv, rank_cost, lex))

    if policy == "volume_target":
        target = Fraction(problem["volume_target_outcomes"])
        feasible = [p for p in plans if p[2] >= target]
        if feasible:
            best = min(feasible, key=lambda p: (p[1], -p[2], p[4], p[5]))
        elif problem["allow_partial_on_shortfall"]:
            best = min(plans, key=lambda p: (-p[2], p[1], p[4], p[5]))
        else:
            best = None
    elif objective == "net_value":
        best = min(plans, key=lambda p: (-p[3], p[4], p[1], p[5]))
    elif objective == "cost_per_outcome":
        best = min(plans, key=lambda p: (-p[1], -p[2], p[4], p[5]))
    else:
        best = min(plans, key=lambda p: (-p[2], p[4], p[1], p[5]))
    if best is None:
        return {}, Fraction(0), Fraction(0)
    alloc = {o["option_id"]: x for o, x in zip(options, best[0]) if x > 0}
    value = best[3] if objective == "net_value" else best[2]
    if not alloc:
        value = Fraction(0)
    return alloc, best[2] if alloc else Fraction(0), value


def _random_problem(rng: random.Random):
    count = rng.randint(2, 4)
    options = []
    all_blocks = rng.random() < 0.25
    for i in range(count):
        kind = "block" if all_blocks else rng.choice(["div", "div", "minbuy", "block"])
        spend, outcomes = rng.choice([2, 3, 4, 5]), rng.choice([0, 1, 2, 3, 4, 5])
        common = dict(spend=str(spend), outcomes=outcomes, preference_rank=rng.choice([0, 0, 1]))
        common["unit_value_usd"] = str(rng.randint(2, 9))
        common["unit_incentive_usd"] = rng.choice(["0", "1"])
        oid = f"s{rng.randint(1, 2)}:a{i}"
        if kind == "div":
            options.append(_option(oid, max_spend=str(rng.randint(1, 5)), min_spend="0", step="1", **common))
        elif kind == "minbuy":
            lo = rng.randint(2, 3)
            options.append(_option(oid, max_spend=str(rng.randint(lo, 5)), min_spend=str(lo), step="1", **common))
        else:
            price = rng.randint(2, 4)
            options.append(_option(oid, max_spend=str(price), min_spend=str(price), step=str(price), **common))
    ids = [o["option_id"] for o in options]
    caps = []
    for n in range(rng.randint(0, 2)):
        members = rng.sample(ids, rng.randint(2, min(3, count)))
        caps.append({"cap_id": f"c{n}", "source_id": f"src{n}", "option_ids": members, "max_spend_usd": str(rng.randint(1, 6))})
    groups = []
    if rng.random() < 0.3:
        groups.append({"group_id": "g", "source_id": "gs", "option_ids": rng.sample(ids, 2), "max_selected": 1})
    objective = rng.choice(["max_confirmed_outcomes", "cost_per_outcome", "net_value", "cost_per_outcome"])
    policy = "divide_envelope"
    target, partial = None, False
    if objective == "cost_per_outcome" and rng.random() < 0.4:
        policy, target, partial = "volume_target", str(rng.randint(1, 6)), rng.random() < 0.3
    return _problem(
        budget=str(rng.randint(0, 8)),
        objective=objective,
        amount_policy=policy,
        options=options,
        volume_target_outcomes=target,
        allow_partial_on_shortfall=partial,
        whole_outcome_rounding=all_blocks and rng.random() < 0.5,
        payable_precision_usd="1",
        linear_caps=caps,
        exclusivity_groups=groups,
    )


class FixtureScenarioTests(unittest.TestCase):
    """The 12 independently verified acceptance scenarios (commit facc453)."""

    @classmethod
    def setUpClass(cls):
        cls.scenarios = _fixtures()
        if not cls.scenarios:
            raise unittest.SkipTest("M4 acceptance fixtures not present in this checkout")

    def test_optimizer_scenarios_match_verified_expectations(self):
        from contract_verifier import verify_allocation_against_problem
        from optimizer import solve

        self.assertGreaterEqual(len(self.scenarios), 12)
        for scenario_id, scenario in self.scenarios.items():
            with self.subTest(scenario=scenario_id):
                problem, expected = scenario["problem"], scenario["expected_result"]
                result = solve(problem)
                self.assertEqual(_amounts(result), {k: Decimal(v) for k, v in expected["allocations"].items()})
                self.assertEqual(Decimal(result["unallocated_budget_usd"]), Decimal(expected["unallocated_budget_usd"]))
                self.assertAlmostEqual(float(result["objective_value"]), float(Decimal(expected["objective_value"])), places=6)
                self.assertEqual(result["solver_regime"], expected["required_solver_regime"])
                self.assertTrue(result["conservation_verified"])
                check = verify_allocation_against_problem(
                    problem,
                    allocations={k: str(v) for k, v in _amounts(result).items()},
                    unallocated_budget_usd=result["unallocated_budget_usd"],
                )
                self.assertEqual(check["errors"], [])
                if "expected_hold_reason" in expected:
                    self.assertIn(expected["expected_hold_reason"], [h["reason_code"] for h in result["hold_explanations"]])

    def test_greedy_trap_scenarios_beat_the_documented_greedy_plan(self):
        from optimizer import solve

        for scenario_id in (
            "S01_crossing_triangle_divisible_subcent",
            "S03_crossing_star_greedy_trap",
        ):
            with self.subTest(scenario=scenario_id):
                scenario = self.scenarios[scenario_id]
                result = solve(scenario["problem"])
                self.assertGreater(
                    Decimal(result["objective_value"]),
                    Decimal(scenario["expected_result"]["suboptimal_greedy_objective"]),
                )

    def test_result_is_json_serializable_and_budget_conserves_exactly(self):
        from optimizer import solve

        for scenario in self.scenarios.values():
            problem = scenario["problem"]
            result = solve(problem)
            json.dumps(result)
            total = sum((Decimal(a["allocation_usd"]) for a in result["allocations"]), Decimal("0"))
            self.assertEqual(total + Decimal(result["unallocated_budget_usd"]), Decimal(problem["budget_usd"]))
            for a in result["allocations"]:
                self.assertGreater(Decimal(a["allocation_usd"]), 0)


class AmountPolicyTests(unittest.TestCase):
    def test_rank_only_request_funds_lowest_cost_option_at_smallest_documented_block(self):
        from optimizer import solve

        problem = _problem(
            budget="500.00",
            objective="cost_per_outcome",
            amount_policy="rank_minimum_increment",
            options=[
                _option("s1:dear", spend="100.00", outcomes=5, min_spend="40.00", max_spend="200.00"),
                _option("s2:cheap", spend="100.00", outcomes=20, min_spend="60.00", max_spend="300.00"),
                _option("s3:mid", spend="100.00", outcomes=10, min_spend="10.00", max_spend="300.00"),
            ],
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s2:cheap": Decimal("60.00")})
        self.assertEqual(result["unallocated_budget_usd"], "440.00")

    def test_rank_only_request_skips_best_option_whose_minimum_cannot_fit(self):
        from optimizer import solve

        problem = _problem(
            budget="50.00",
            objective="cost_per_outcome",
            amount_policy="rank_minimum_increment",
            options=[
                _option("s1:cheap", spend="100.00", outcomes=20, min_spend="60.00", max_spend="300.00"),
                _option("s2:fits", spend="100.00", outcomes=10, min_spend="0.00", max_spend="300.00", step="5.00"),
            ],
        )
        self.assertEqual(_amounts(solve(problem)), {"s2:fits": Decimal("5.00")})

    def test_rank_only_without_positive_amount_holds_everything(self):
        from optimizer import solve

        problem = _problem(
            budget="140.00",
            objective="cost_per_outcome",
            amount_policy="rank_minimum_increment",
            options=[_option("s1:ranked", spend="70.00", outcomes=10, step="0.00")],
        )
        result = solve(problem)
        self.assertEqual(result["allocations"], [])
        self.assertEqual(result["unallocated_budget_usd"], "140.00")
        self.assertIn("no_supported_positive_buy", [h["reason_code"] for h in result["hold_explanations"]])

    def test_volume_target_with_partial_rollout_funds_all_supported_outcomes(self):
        from optimizer import solve

        problem = _problem(
            budget="150.00",
            objective="cost_per_outcome",
            amount_policy="volume_target",
            options=[_option("s1:a", spend="60.00", outcomes=10, max_spend="84.00")],
            volume_target_outcomes="20",
            allow_partial_on_shortfall=True,
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s1:a": Decimal("84.00")})
        short = [h for h in result["hold_explanations"] if h["reason_code"] == "infeasible_volume_target"]
        self.assertEqual(Decimal(short[0]["shortfall_outcomes"]), Decimal("6.00"))

    def test_volume_target_met_below_budget_reports_remaining_hold(self):
        from optimizer import solve

        problem = _problem(
            budget="100.00",
            objective="cost_per_outcome",
            amount_policy="volume_target",
            options=[_option("s1:a", spend="60.00", outcomes=10, max_spend="100.00")],
            volume_target_outcomes="5",
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s1:a": Decimal("30.00")})
        self.assertEqual(result["unallocated_budget_usd"], "70.00")


class NetValueAndBookingTests(unittest.TestCase):
    def test_profitable_divisible_option_is_funded_to_its_cap_and_unprofitable_is_held(self):
        from optimizer import solve

        problem = _problem(
            budget="100.00",
            objective="net_value",
            options=[
                _option("s1:good", spend="10.00", outcomes=10, max_spend="40.00", unit_value_usd="3.00"),
                _option("s2:bad", spend="10.00", outcomes=10, max_spend="40.00", unit_value_usd="0.50"),
                _option("s3:even", spend="10.00", outcomes=10, max_spend="40.00", unit_value_usd="1.00"),
            ],
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s1:good": Decimal("40.00")})
        self.assertEqual(Decimal(result["objective_value"]), Decimal("80.00"))
        self.assertEqual(result["unallocated_budget_usd"], "60.00")

    def test_net_value_without_supported_unit_value_is_not_funded(self):
        from optimizer import solve

        problem = _problem(objective="net_value", options=[_option("s1:a")])
        result = solve(problem)
        self.assertEqual(result["allocations"], [])
        self.assertEqual(result["unallocated_budget_usd"], "10.00")

    def test_exclusive_reservations_choose_best_combination_not_best_single_block(self):
        from optimizer import solve

        problem = _problem(
            budget="20.00",
            options=[
                _option("s1:big", spend="12.00", outcomes=12, min_spend="12.00", max_spend="12.00", step="12.00"),
                _option("s1:small", spend="5.00", outcomes=6, min_spend="5.00", max_spend="5.00", step="5.00"),
                _option("s2:div", spend="10.00", outcomes=10, max_spend="15.00"),
            ],
            exclusivity_groups=[{"group_id": "g", "source_id": "r", "option_ids": ["s1:big", "s1:small"], "max_selected": 1}],
        )
        result = solve(problem)
        # big(12) + div(8) = 20 outcomes beats small(5, 6) + div(15) = 21? 6+15 = 21 -> small wins.
        self.assertEqual(_amounts(result), {"s1:small": Decimal("5.00"), "s2:div": Decimal("15.00")})
        self.assertEqual(Decimal(result["objective_value"]), Decimal("21"))

    def test_minimum_buy_range_is_all_or_at_least_minimum(self):
        from optimizer import solve

        options = [_option("s1:a", spend="10.00", outcomes=10, min_spend="50.00", max_spend="100.00")]
        self.assertEqual(solve(_problem(budget="30.00", options=options))["allocations"], [])
        self.assertEqual(_amounts(solve(_problem(budget="80.00", options=options))), {"s1:a": Decimal("80.00")})

    def test_unit_capacity_style_cap_limits_option_but_not_other_option(self):
        from optimizer import solve

        problem = _problem(
            budget="100.00",
            options=[
                _option("s1:a", spend="10.00", outcomes=10, max_spend="30.00"),
                _option("s1:b", spend="10.00", outcomes=8, max_spend="100.00"),
            ],
            linear_caps=[{"cap_id": "c", "source_id": "src", "option_ids": ["s1:a", "s1:b"], "max_spend_usd": "70.00"}],
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s1:a": Decimal("30.00"), "s1:b": Decimal("40.00")})
        self.assertIn("src", result["allocations"][0]["binding_source_ids"] + result["allocations"][1]["binding_source_ids"])


class DeterminismAndValidationTests(unittest.TestCase):
    def _tie_problem(self):
        return _problem(
            budget="50.00",
            objective="cost_per_outcome",
            options=[
                _option("s2:b", spend="10.00", outcomes=5, max_spend="40.00"),
                _option("s1:a", spend="10.00", outcomes=5, max_spend="40.00"),
            ],
            linear_caps=[{"cap_id": "c", "source_id": "src", "option_ids": ["s2:b", "s1:a"], "max_spend_usd": "50.00"}],
        )

    def test_ties_are_broken_by_stable_scope_ad_order_regardless_of_input_order(self):
        from optimizer import solve

        problem = self._tie_problem()
        flipped = dict(problem, options=list(reversed(problem["options"])))
        expected = {"s1:a": Decimal("40.00"), "s2:b": Decimal("10.00")}
        self.assertEqual(_amounts(solve(problem)), expected)
        self.assertEqual(_amounts(solve(flipped)), expected)
        self.assertEqual(solve(problem), solve(problem))

    def test_explicit_preference_rank_precedes_stable_order(self):
        from optimizer import solve

        problem = self._tie_problem()
        problem["options"][0]["preference_rank"] = -1  # s2:b preferred
        self.assertEqual(_amounts(solve(problem)), {"s2:b": Decimal("40.00"), "s1:a": Decimal("10.00")})

    def test_conflict_withheld_and_ineligible_options_never_receive_funds(self):
        from optimizer import solve

        problem = _problem(
            options=[
                _option("s1:a", eligible=False, ineligibility_reasons=["scope closed"]),
                _option("s2:b"),
                _option("s3:c"),
            ],
            unresolved_conflict_option_ids=["s3:c"],
        )
        result = solve(problem)
        self.assertEqual(_amounts(result), {"s2:b": Decimal("10.00")})
        codes = {h["reason_code"] for h in result["hold_explanations"]}
        self.assertIn("unresolved_clause_conflict", codes)
        self.assertIn("ineligible_option", codes)

    def test_invalid_inputs_are_rejected_not_guessed(self):
        from optimizer import OptimizerInputError, UnsupportedProblem, solve

        base = _problem(options=[_option("s1:a")])
        for label, change in (
            ("negative budget", {"budget_usd": "-1.00"}),
            ("unknown objective", {"objective": "profit"}),
            ("unknown policy", {"amount_policy": "whatever"}),
            ("sub-precision budget", {"budget_usd": "10.005"}),
            ("volume target missing", {"amount_policy": "volume_target"}),
            ("duplicate ids", {"options": [_option("s1:a"), _option("s1:a")]}),
        ):
            with self.subTest(label), self.assertRaises(OptimizerInputError):
                solve(dict(base, **change))
        floor_divisible = dict(base, whole_outcome_rounding=True)
        with self.assertRaises(UnsupportedProblem):
            solve(floor_divisible)

    def test_source_contains_no_fixture_specific_answers(self):
        source = (CODE_DIR / "optimizer.py").read_text(encoding="utf-8")
        for marker in ("scope_1", "scope_10", "ad_fast", "S01_", "case_59", "case_34"):
            self.assertNotIn(marker, source)


class IndependentReferenceTests(unittest.TestCase):
    """Compare the solver with exhaustive enumeration on seeded random instances."""

    def test_random_instances_match_exhaustive_reference_including_tie_breaks(self):
        from optimizer import solve

        rng = random.Random(20261213)
        algorithms = set()
        for index in range(400):
            problem = _random_problem(rng)
            expected_alloc, _expected_out, expected_value = brute_force(problem)
            result = solve(problem)
            algorithms.add(result["algorithm"])
            got = {k: Fraction(str(v)) for k, v in _amounts(result).items()}
            self.assertEqual(got, expected_alloc, msg=f"instance {index}: {json.dumps(problem)}")
            self.assertAlmostEqual(float(result["objective_value"]), float(expected_value), places=5, msg=f"instance {index}")
            total = sum((Decimal(a["allocation_usd"]) for a in result["allocations"]), Decimal("0"))
            self.assertEqual(total + Decimal(result["unallocated_budget_usd"]), Decimal(problem["budget_usd"]))
        self.assertIn("greedy_polymatroid", algorithms)
        self.assertIn("exact_branch_and_bound", algorithms)

    def test_perturbed_scenarios_stay_optimal(self):
        """Rescale fixture yields and caps so a hardcoded answer cannot pass."""
        scenarios = _fixtures()
        if not scenarios:
            self.skipTest("fixtures absent")
        from optimizer import solve

        problem = json.loads(json.dumps(scenarios["S03_crossing_star_greedy_trap"]["problem"]))
        problem["payable_precision_usd"] = "1"
        problem["budget_usd"] = "5"
        for option in problem["options"]:
            option["step_usd"] = "1"
            option["historical_spend_usd"] = "2"
            option["max_spend_usd"] = "3"
        for cap in problem["linear_caps"]:
            cap["max_spend_usd"] = "3"
        problem["options"][0]["historical_outcomes"] = 5
        problem["options"][1]["historical_outcomes"] = 4
        problem["options"][2]["historical_outcomes"] = 4
        expected_alloc, _out, expected_value = brute_force(problem)
        result = solve(problem)
        self.assertEqual({k: Fraction(str(v)) for k, v in _amounts(result).items()}, expected_alloc)
        self.assertAlmostEqual(float(result["objective_value"]), float(expected_value), places=6)


class OptimalityReportingTests(unittest.TestCase):
    """A plan is labelled optimal only when branch-and-bound proved it."""

    CASE_PATH = CODE_DIR / "tests" / "fixtures" / "optimizer_tie_search_case.json"

    @classmethod
    def setUpClass(cls):
        cls.case = json.loads(cls.CASE_PATH.read_text(encoding="utf-8"))

    def test_cent_lattice_case_with_exclusive_blocks_is_proven_and_matches_full_ladder(self):
        """Regression: this 8-option cent-lattice case took 63 s and 17k nodes before
        branching on selection variables first. Ground truth came from the unbudgeted ladder."""
        import time

        from optimizer import solve

        started = time.monotonic()
        result = solve(self.case["problem"])
        elapsed = time.monotonic() - started
        truth = self.case["full_ladder_result"]
        self.assertEqual({a["option_id"]: a["allocation_usd"] for a in result["allocations"]}, truth["allocations"])
        self.assertEqual(result["objective_value"], truth["objective_value"])
        self.assertEqual(result["unallocated_budget_usd"], truth["unallocated_budget_usd"])
        self.assertTrue(result["optimality"]["proven_optimal"])
        self.assertTrue(result["optimality"]["tie_break_proven"])
        self.assertLess(elapsed, 30.0)

    def test_every_acceptance_scenario_reports_proven_optimality(self):
        from optimizer import solve

        scenarios = _fixtures()
        if not scenarios:
            self.skipTest("fixtures absent")
        for scenario_id, scenario in scenarios.items():
            with self.subTest(scenario=scenario_id):
                optimality = solve(scenario["problem"])["optimality"]
                self.assertTrue(optimality["proven_optimal"])
                self.assertTrue(optimality["tie_break_proven"])
                self.assertIsNone(optimality["objective_gap"])

    def test_node_limit_never_labels_an_unproven_plan_optimal(self):
        import optimizer

        truth = Decimal(self.case["full_ladder_result"]["objective_value"])
        saw_unproven = False
        original = optimizer.NODE_LIMIT
        try:
            for limit in (1, 2, 3, 5, 8):
                optimizer.NODE_LIMIT = limit
                try:
                    result = optimizer.solve(self.case["problem"])
                except optimizer.SolverLimitError:
                    continue  # no feasible plan within the budget: escalation, never a guess
                optimality = result["optimality"]
                value = Decimal(result["objective_value"])
                if optimality["proven_optimal"]:
                    self.assertEqual(value, truth)
                    continue
                saw_unproven = True
                self.assertFalse(optimality["tie_break_proven"])
                self.assertEqual(optimality["unproven_objective"], "outcomes")
                if optimality["objective_gap"] is not None:
                    # the reported gap is a rigorous bound: value + gap must reach the true optimum
                    self.assertGreaterEqual(value + Decimal(optimality["objective_gap"]) + Decimal("0.000002"), truth)
                self.assertLessEqual(value, truth)
        finally:
            optimizer.NODE_LIMIT = original
        self.assertTrue(saw_unproven, "expected at least one limit small enough to leave the search unproven")

    def test_tie_break_budget_is_reported_when_exhausted(self):
        import optimizer

        original = optimizer.TIE_NODE_LIMIT
        try:
            optimizer.TIE_NODE_LIMIT = 1
            result = optimizer.solve(self.case["problem"])
        finally:
            optimizer.TIE_NODE_LIMIT = original
        truth = self.case["full_ladder_result"]
        self.assertEqual(result["objective_value"], truth["objective_value"])  # the objective stays proven
        self.assertTrue(result["optimality"]["proven_optimal"])
        self.assertFalse(result["optimality"]["tie_break_proven"])


if __name__ == "__main__":
    unittest.main()
