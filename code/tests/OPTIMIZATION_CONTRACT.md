# M4 Mathematical Optimization Contract & M3→M4 Interface Specification

- **Branch:** `parallel/antigravity-m2`
- **Scope:** Evidence-backed mathematical optimization contract, solver-regime selection conditions, exact-cent conservation rules, minimal M3→M4 interface, and adversarial benchmark specifications.
- **Status:** Preparation only. **Zero production optimization code has been implemented**; M4 implementation remains gated behind mandatory post-M2 go/no-go approval.

---

## 1. Empirical Dataset Grounding (500 Scored + 37 Sample Requests)

Read-only inspection of `dataset/marketing_requests.csv`, `dataset/sample_marketing_requests.csv`, `dataset/case_scopes.sqlite` (`1,239` rows), and `dataset/ad_limits.sqlite` (`792` rows) confirms the exact problem universe:

- **Three exhaustive `objective` values**:
  - `cost_per_outcome`: `418` scored / `34` sample requests.
  - `net_value`: `52` scored / `2` sample requests (`36` scored carry CSV `outcome_value_usd`; `16` supply per-ad signed contribution values in prose/notes; `10` carry non-empty `incentive_cost_usd`).
  - `max_confirmed_outcomes`: `30` scored / `1` sample request.
- **Two exhaustive `secondary_operator` values**: `<=` (`490` scored / `33` sample) and `>=` (`10` scored / `4` sample).
- **Constraint mechanisms present in data**:
  - Ineligible scopes (`468` of `1,239` `case_scopes` rows have `eligible = 0`) and unbounded scope caps (`593` rows have `max_spend_usd IS NULL`).
  - Ad-specific caps (`792` `ad_limits` rows, including `0.0` closures and non-transferable local `remaining_capacity` counts in `18` rows).
  - Prose/note constraints: shared multi-ad caps (`case_82`, `case_143`, `case_165`), minimum confirmed-outcome floors (`case_43`, `case_70`, `case_74`), indivisible full-block reservations (`ad-limit_707`, `ad-limit_709`, `case_54`, `case_59`, `case_63`), mutually exclusive slot choices, and explicit whole-outcome floor rounding.

---

## 2. Three Allocation Objective Formulations

For each cutoff-visible, settled, eligible option $i$ with compatible historical spend $S_i > 0$ and settled qualifying outcomes $Y_i > 0$, preserve exact rational `Decimal` ratios $c_i = S_i / Y_i$ (cost per outcome) and $y_i = Y_i / S_i = 1 / c_i$ (outcomes per dollar) prior to output rounding.

### 2.1 `cost_per_outcome` (Coupled with Request Amount Policy, `design_draft.md` line 94)
1. **Envelope / Divide-Budget Directive (`amount_policy = "divide_envelope"` or `"fixed_spend"`)**:
   - Maximize supported fulfillment within budget $B$ and all shared/ad/capacity caps, allocating to lowest-$c_i$ (highest-$y_i$) eligible options first; mathematically equivalent on divisible choices to maximizing $\sum_i y_i x_i$ (or lexicographically maximizing supported envelope spend first when directed, then $\sum_i y_i x_i$). Hold any residual exceeding eligible caps.
2. **Volume-Target Directive (`amount_policy = "volume_target"`)**:
   - Minimize total spend $\sum_i x_i$ subject to $\sum_i \text{ outcomes}_i(x_i) \ge N_{\text{target}}$ and all caps.
   - If $N_{\text{target}}$ is infeasible across the entire eligible domain and partial rollout is not authorized (`allow_partial_on_shortfall = False`), emit the **all-hold** baseline (`allocations = []`, `unallocated_budget_usd = B`) and report the outcome shortfall.
3. **Rank-Only Request (`amount_policy = "rank_minimum_increment"`)**:
   - When the request contains neither an envelope/fixed-spend directive nor a volume target, fund only the top-ranked lowest-$c_i$ option at its **smallest documented positive booking block or payable increment**. If no minimum block, fixed quote, or positive payable increment is documented in evidence, supported spend is `$0.00` (all-hold).

### 2.2 `max_confirmed_outcomes`
- Maximize total supported projected qualifying outcomes:
  - Standard continuous yield: $\max \sum_i \frac{Y_i}{S_i} x_i$.
  - Explicit whole-outcome floor rounding (`whole_outcome_rounding = True`, applied **only** when request/note language explicitly instructs rounding down, e.g. `case_54`, `case_63`): for discrete block $k$ at price $P_k$, $\text{outcomes}_k = \left\lfloor \frac{P_k Y_k}{S_k} \right\rfloor$.
- Any option with $Y_i = 0$ has zero yield and receives `$0.00`.

### 2.3 `net_value`
- Let $v_i$ be unit outcome value (`request.outcome_value_usd` or ad-specific signed contribution term) and $d_i \ge 0$ be unit incentive cost (`request.incentive_cost_usd`, or `0` when already netted in signed terms). Net margin per outcome before media spend is $m_i = v_i - d_i$.
- Maximize total net contribution with **`$0.00` incremental value for holding unallocated dollars**:
  - Divisible spend: $\max \sum_i \left(m_i \frac{Y_i}{S_i} - 1\right) x_i$.
  - Discrete floor-rounded block (`case_59` pattern): $\text{NV}_k = m_k \left\lfloor \frac{P_k Y_k}{S_k} \right\rfloor - P_k$.
- **Strict profitability gate (`design_draft.md` line 95)**: Any option or discrete block with nonpositive net return ($m_i y_i - 1 \le 0$ or $\text{NV}_k \le 0$) receives `$0.00` unless an explicit binding term requires it.

### 2.4 Deterministic Tie-Breaking (`design_draft.md` line 95)
Among feasible plans achieving identical optimal objective and requested coverage:
1. Explicit request preferences (`preference_rank` ascending),
2. **Lower total spend** $\sum_i x_i$,
3. Lexicographic `(scope_id, ad_id, reservation_id)` order.

---

## 3. Primary Metrics, Guardrails, and Constraint System

1. **Exact Unrounded Guardrail Enforcement**:
   - Evaluate `<=` and `>=` on exact cross-multiplied integers/decimals (`numerator * 100 <= limit_pct * denominator` or `>=`) **before** any display rounding (e.g., `1 / 30 = 3.3333…%` passes `<= 10.0%` but fails `<= 3.33%`; `47 / 50 = 94.0%` passes `>= 94.0%`).
   - Pending (`numerator is None`, `settles_on > as_of`), zero-denominator (`unavailable`), or ambiguous partial-window bounds yield `meets_limit = None` and **cannot** receive rollout funds.
2. **Minimum Historical Evidence & Creative Clearance Pre-Filters**:
   - Enforce `scope.eligible == 1`, `ad.ad_source == "campaign"`, minimum confirmed outcomes ($Y_i \ge N_{\min}$ when specified, e.g. `case_43`), and creative/placement clearance (`ad_limits.reason` SKU, copy-language, or slot-duration requirements) **before** optimization.
3. **Individual, Shared, Budget, and Unit-Capacity Bounds**:
   - Global request budget: $\sum_i x_i \le B$ (campaign brief totals never enlarge $B$).
   - Per-option ceiling: $x_i \le \min\left(B,\; U^{\text{scope}}_{s(i)},\; U^{\text{ad}}_i,\; K_i \cdot \frac{S_i}{Y_i}\right)$, where `NULL` caps denote $+\infty$ and local unit capacity $K_i$ (`ad_limits.remaining_capacity`) is never transferable across scopes or variants.
   - Shared / crossing linear caps: $\sum_{i \in G_m} x_i \le C_m$ for active effective-date-resolved subset caps $G_m$.
   - Never extrapolate yield beyond evidenced/capped ranges.
4. **Mutually Exclusive & Discrete Bookings**:
   - Indivisible block $r$: $x_r = P_r z_r$, $z_r \in \{0, 1\}$.
   - Payable increment / minimum buy: $x_i = \delta_i k_i$, $k_i \in \mathbb{Z}_{\ge 0}$, with $x_i = 0$ or $L_i \le x_i \le U_i$.
   - Exclusivity group $E$: $\sum_{r \in E} z_r \le m_E$ (normally $m_E = 1$, always permitting $0$ selected).

---

## 4. Solver-Regime Selection: Greedy vs. LP vs. Discrete Optimization

| Regime | Exact Mathematical Validity Conditions | Approved Algorithm (`design_draft.md` lines 96, 147, 177) |
| --- | --- | --- |
| **`all_hold`** | $B = 0$, zero eligible options, rate-only request with no positive increment, infeasible `at least` volume target without partial rollout, or all options have nonpositive `net_value`. | Emit `allocations = []`, `unallocated_budget_usd = B`. |
| **`greedy_laminar`** | (1) All eligible options have `min_spend_usd == 0` and share one uniform payable step $\delta > 0$; (2) $B$ and every cap are exact integer multiples of $\delta$; (3) additive linear objective with constant positive marginal gain and `whole_outcome_rounding == False`; (4) no exclusivity groups; (5) active subset caps $\{G_m\}$ are **laminar** ($\forall A, B:\; A \cap B = \emptyset \lor A \subseteq B \lor B \subseteq A$). | Polymatroid greedy fill in descending marginal gain (with canonical tie-break) within residual caps. Provably globally optimal. |
| **`lp_crossing`** | Divisible options (`min_spend_usd == 0`, `whole_outcome_rounding == False`, no exclusivity groups) with **crossing linear caps** ($A \cap B \neq \emptyset$ and neither contains the other) whose LP extreme optimum lies on the payable $\delta$ grid (e.g., bipartite star $A+B \le 1, A+C \le 1$, or even-step cycle). | Linear programming (`scipy.optimize.linprog` HiGHS, verified in M4 before pinning), followed by exact `Decimal` feasibility & optimality recheck. |
| **`discrete_enumeration`** | Any exclusivity group, indivisible block ($P_r$), minimum positive buy ($L_i > 0$), whole-outcome floor rounding, or crossing odd-cycle caps whose continuous LP optimum is fractional in units of payable step $\delta$ (e.g., 3-placement `$0.01` pairwise triangle at whole-cent `$\delta = 0.01` where LP gives `$0.005` each = `1.5` cents, while exact whole-cent optimum is `1` cent). | Finite enumeration over valid discrete/exclusive combinations (including empty booking), solving each combination's divisible remainder via greedy (if laminar) or LP + bounded integer-cent neighborhood search (if crossing). |

---

## 5. Exact-Cent Rounding, Budget Conservation, and Valid Hold Taxonomy

1. **Exact-Cent Conservation Identity**:
   $$\sum_{k=1}^{m} \text{allocation\_usd}_k + \text{unallocated\_budget\_usd} \equiv B \quad \text{at exact } \texttt{Decimal("0.01")}$$
   - Every emitted entry in `allocations_json` has `allocation_usd > 0`.
   - **Prohibition on naive coordinate-wise LP rounding**: Independently rounding $(0.005, 0.005, 0.005)$ to $(0.01, 0.01, 0.01)$ breaches all three `$0.01` pairwise caps (`$0.02 > $0.01`), while rounding down to $(0, 0, 0)$ forfeits the feasible `$0.01` optimum. Any float LP output must be projected onto feasible `step_usd` lattice points and re-verified in `Decimal` against every original cap and $B$.
   - Proposed test budgets belong only in `comparisons_json` and never reduce `unallocated_budget_usd`.

2. **Eleven Legitimate Reasons for `unallocated_budget_usd > 0`**:
   `zero_budget` (`case_34`) · `binding_scope_ad_or_shared_cap` (`case_01`, `case_82`) · `unit_capacity_exhausted` (`ad-limit_01` / 18 capacity rows) · `guardrail_failed` (`secondary-report_01`) · `pending_or_unavailable_evidence` (`case_13`, `case_19`, `case_24`) · `minimum_outcome_floor_unmet` (`case_43`) · `creative_clearance_mismatch` (trafficking handoff exclusions) · `nonpositive_net_value` (`case_59`) · `indivisible_block_or_step_residual` (`ad-limit_707`) · `volume_target_met_below_budget_or_infeasible_shortfall` · `unresolved_clause_conflict` (`design_draft.md` line 84).

---

## 6. Minimal M3 → M4 Input / Output Interface

Keep M3 (semantic clause binding) and M4 (deterministic solver) decoupled via plain immutable `Decimal`/`int`/`str`/`bool`/`tuple` data structures (JSON-serializable for trace audit and M6 independent evaluator replay):

- **Input (`OptimizationProblem`)**:
  - Case envelope: `case_id: str`, `budget_usd: Decimal`, `objective: str`, `amount_policy: str`, `volume_target_outcomes: Decimal | None`, `allow_partial_on_shortfall: bool`, `whole_outcome_rounding: bool`, `payable_precision_usd: Decimal` (default `Decimal("0.01")`), `unresolved_conflict_option_ids: tuple[str, ...]`.
  - `options: tuple[AllocationOption, ...]` — `option_id`, `scope_id`, `ad_id`, `reservation_id`, `eligible`, `ineligibility_reasons`, `source_ids`, `historical_spend_usd`, `historical_outcomes`, `unit_value_usd`, `unit_incentive_usd`, `min_spend_usd`, `max_spend_usd`, `step_usd`, `preference_rank`.
  - `linear_caps: tuple[SharedLinearCap, ...]` — `cap_id`, `source_id`, `option_ids`, `max_spend_usd`.
  - `exclusivity_groups: tuple[ExclusivityGroup, ...]` — `group_id`, `source_id`, `option_ids`, `max_selected`.
- **Output (`OptimizationResult`)**:
  - `solver_regime: str` (`all_hold` | `greedy_laminar` | `lp_crossing` | `discrete_enumeration`)
  - `allocations: tuple[FundedOption, ...]` (`option_id`, `ad_variant_id`, `scope_id`, `reservation_id`, `allocation_usd`, `projected_outcomes`, `net_contribution_usd`, `binding_source_ids`)
  - `unallocated_budget_usd: Decimal`
  - `objective_value: Decimal`
  - `hold_explanations: tuple[HoldExplanation, ...]` (`reason_code`, `detail`, `source_ids`, `shortfall_outcomes`)
  - `conservation_verified: bool`

---

## 7. Independently Derived Adversarial Scenarios (`fixtures/m4_adversarial_scenarios.json`)

- **`S01` & `S02` (Three-placement pairwise `$0.01` triangle)**: Proves `1.5` cents (`$0.015`) divisible optimum vs `1` cent (`$0.01`) whole-cent optimum (`design_draft.md` line 177) and rejects naive coordinate-wise rounding.
- **`S03` (Crossing star $A+B \le 1, A+C \le 1$ on `$2` budget)**: Proves LP (`$1` on $B$ + `$1` on $C$, yield `4.00`) beats greedy (`$1` on $A$, yield `3.00`, `design_draft.md` line 147).
- **`S04` (Equal rates, unequal amount evidence)**: Two `$8/order` ads in a `$100` shared scope with `$35` vs `$100` ad ceilings fill the full `$100` envelope (`$35 + $65`).
- **`S05` & `S06` (Volume targets)**: Least-spend fulfillment (`$66` of `$100` for `10` outcomes, holding `$34`) vs infeasible `20`-outcome target holding all `$150` with `infeasible_volume_target`.
- **`S07` (Rate-only request without positive increment)**: Emits all-hold (`$140` held) when `step_usd == 0` and no block/envelope directive exists.
- **`S08` (Discrete floor-rounded `net_value` trap, `case_59` pattern)**: Continuous `+5.04` return turns into `-4.95` loss after required whole-outcome floor rounding (`9` orders × `$14.45` − `$135`), requiring an all-hold (`$135` held).
- **`S09` (Mixed exclusive indivisible blocks + divisible remainder)**: Smaller `$62` exclusive block + `$114` divisible market (`32` outcomes, `$4` held) beats standalone `$131` block + `$49` remainder (`30.167` outcomes).
- **`S10` (Local unit-capacity ceiling + shared cap)**: `remaining_capacity = 7` at `$8/order` tightens `$90` nominal cap to `$56`, leaving `$44` under a `$100` shared cap and `$20` unallocated.
- **`S11` (Unresolved conflicting clauses)**: Two equally authoritative limits on `scope_1:ad_1:` (`$100` vs `$0`) place it in `unresolved_conflict_option_ids`. The dependent spend is withheld while clean `scope_2:ad_2:` takes its `$60` cap (`10` outcomes) and `$40` is held (`design_draft.md` line 84).
- **`S12` (Zero request budget)**: `case_34` pattern. `budget_usd = 0.00` yields an immediate `all_hold` with `$0.00` unallocated.

**Independent optimality check.** All twelve expected optima were reproduced by exhaustive grid enumeration written separately from `contract_verifier.py` (objective and total spend matched for every scenario). The enumeration script was a throwaway check and is not committed. `contract_verifier.py` verifies feasibility and recomputes the stated objective. It does not search for optimality, so the production M4 solver must be tested against these fixtures.
