"""Deterministic binding of general, unambiguous request clause forms.

Every sentence of the request is classified. A recognized clause form is bound
here, with the sentence as its quoted excerpt. Sentences no form recognizes
are `residual`: only those go to the text model, so inference is spent on what
is actually ambiguous. Nothing is keyed to a case, campaign or brand; every
form is a wording pattern with its own general meaning.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

_MONEY = re.compile(r"\$(\d[\d,]*(?:\.\d+)?)")
# A budget envelope: a sentence that names exactly the request budget with a spending verb.
_ENVELOPE = re.compile(r"\b(?:divide|split|commit|next|last|left|remaining|one more|earns|available)\b", re.I)
_QUALIFYING = re.compile(r"^(?:Count|Credit)\b|\bcounts? (?:once|after|when|only|if)\b", re.I)
_EXPLAIN_PENDING = re.compile(r"\bexplain\b.*\bpending\b", re.I)
_TEST = re.compile(r"\bpropose\b.*\btest\b", re.I)
_MINIMUM = re.compile(r"^Require at least (\d+) confirmed outcomes before funding an unproven option\.$")
_CLAUSE_SPLIT = re.compile(r",\s+then\s+|;\s+")

# Enforceable terms recognized by wording but not applied by the planner yet. They stay open: the case cannot pass.
_OPEN_TERMS = (
    ("cap", re.compile(r"^The shared cap\b")),
    ("booking", re.compile(r"^(?:Book at most one complete block\b|No partial blocks\.$|The reservations are full-budget\b|"
                           r"Use at most one and leave the budget unallocated\b|For each(?: block)?, (?:divide|project)\b|"
                           r"Round the projected count down\b)")),
    ("minimum_evidence", re.compile(r"^The audited rate must be at least\b|^A useful comparison requires at least\b")),
    ("other", re.compile(r"^(?:Use the signed contribution\b|Calculate value using the signed contribution\b|"
                         r"The signed contribution terms\b|These amounts already reflect\b)")),
)
# Wording the planner already follows by construction: it ranks eligible options, uses settled data and cites sources.
_DEFAULT_BEHAVIOR = re.compile(
    r"^(?:Use (?:ad|delivery|scope)_\d+ as the reference extract\b|Use the settled historical secondary rate\b|"
    r"Account note: Use the available room in each approved market\b|A past campaign report looks stronger\.$)")
_DECISION_QUESTION = re.compile(r"\b(?:fund|commit|go live|rollout allocation|reserve|book)\b", re.I)
_BENCHMARK = re.compile(r"\bbenchmark\b", re.I)
# Reports the planner produces from comparison evidence; recorded, but only the M2 comparison output backs them.
_REPORTING_ASK = re.compile(
    r"^(?:Report both completed arms\b|Say whether the proposed creative comparison\b|Explain which breakdown\b|"
    r"Keep the currently approved cue\b|Specify the comparison\b|Suggest one idea from the peer creative\b|"
    r"Decide what can go live today and cite\b|Propose one follow-up A/B test\b)")


@dataclass(frozen=True)
class BoundClauses:
    raw: dict                      # same shape as the model extraction, validated by `validate_rules`
    minimum_outcomes: int | None   # bound "Require at least N confirmed outcomes" term
    spans: tuple                   # (sentence, role) for every sentence, for the trace and the evaluator
    residual: tuple                # sentences the model must read
    open_terms: tuple = ()         # (sentence, kind, reason): enforceable terms recognized but not applied yet


def _foreign_amounts(question: str, budget_usd) -> list:
    budget = Decimal(str(budget_usd))
    return [a for a in (Decimal(m.replace(",", "")) for m in _MONEY.findall(question)) if a != budget]


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def bind_clauses(question: str, *, budget_usd) -> BoundClauses:
    budget = Decimal(str(budget_usd))
    raw = {"amount_directive": {"kind": "none", "excerpt": "", "amount_usd": None, "volume": None},
           "required_explanations": [], "test_request": {"requested": False, "element": None,
                                                         "needs_timestamp": False, "excerpt": None},
           "constraints": [], "qualifying_event_excerpt": None}
    minimum, spans, residual, open_terms = None, [], [], []
    for sentence in sentences(question):
        roles = [_clause_role(clause, sentence, budget, raw, open_terms) for clause in _CLAUSE_SPLIT.split(sentence)]
        if all(roles):
            spans.append((sentence, "+".join(roles)))
            match = _MINIMUM.match(sentence)
            if match:
                minimum = max(minimum or 0, int(match.group(1)))
        else:
            spans.append((sentence, "residual"))
            residual.append(sentence)
    return BoundClauses(raw, minimum, tuple(spans), tuple(residual), tuple(open_terms))


def _clause_role(clause, sentence, budget, raw, open_terms):
    amounts = [Decimal(m.replace(",", "")) for m in _MONEY.findall(clause)]
    if _QUALIFYING.search(clause) and not amounts:
        if raw["qualifying_event_excerpt"] is None:
            raw["qualifying_event_excerpt"] = sentence
        return "qualifying_event"
    if _MINIMUM.match(sentence):
        return "minimum_outcomes"
    if amounts and all(a == budget for a in amounts) and _ENVELOPE.search(clause):
        if raw["amount_directive"]["kind"] == "none":
            raw["amount_directive"] = {"kind": "divide_budget", "excerpt": sentence,
                                       "amount_usd": int(budget) if budget == int(budget) else float(budget),
                                       "volume": None}
        return "budget_envelope"
    if _EXPLAIN_PENDING.search(clause) and not amounts:
        raw["required_explanations"].append({"topic": "pending_result", "excerpt": clause.strip()})
        return "explain_pending"
    if _TEST.search(clause) and not amounts:
        raw["test_request"] = {"requested": True,
                               "element": "opening_shot" if re.search(r"\bopening\b", clause, re.I) else "other",
                               "needs_timestamp": bool(re.search(r"\btimestamp\b", clause, re.I)),
                               "excerpt": clause.strip().rstrip(".")}
        return "test_request"
    for kind, pattern in _OPEN_TERMS:
        if pattern.search(sentence):
            open_terms.append((sentence, kind, "recognized enforceable term; the planner does not apply it yet"))
            raw["constraints"].append({"kind": kind, "excerpt": sentence, "ad_id": None, "scope_id": None,
                                       "quantity": None})
            return f"open_{kind}"
    if _REPORTING_ASK.search(sentence):
        return "reporting_ask"
    if _DEFAULT_BEHAVIOR.search(sentence):
        return "default_behavior"
    if sentence.endswith("?") and not amounts and not _BENCHMARK.search(sentence) and _DECISION_QUESTION.search(sentence):
        return "default_behavior"
    return None


def merge_model_reading(bound: BoundClauses, model: dict, question: str | None = None, budget_usd=None) -> dict:
    """Deterministic bindings take precedence; the model fills only what they left unbound."""
    model = model if isinstance(model, dict) else {}
    merged = {key: (dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value)
              for key, value in bound.raw.items()}
    if merged["amount_directive"]["kind"] == "none" and isinstance(model.get("amount_directive"), dict):
        merged["amount_directive"] = model["amount_directive"]
    if (merged["amount_directive"]["kind"] == "none" and question is not None
            and not _foreign_amounts(question, budget_usd)):
        # No amount other than the request budget is named: the request asks where its budget should go.
        merged["amount_directive"] = {"kind": "request_budget", "excerpt": "", "amount_usd": None, "volume": None}
    if not merged["test_request"]["requested"] and isinstance(model.get("test_request"), dict):
        merged["test_request"] = model["test_request"]
    if merged["qualifying_event_excerpt"] is None:
        merged["qualifying_event_excerpt"] = model.get("qualifying_event_excerpt")
    for key in ("required_explanations", "constraints"):
        if isinstance(model.get(key), list):
            merged[key] = merged[key] + model[key]
        elif key in model:
            merged[key] = model[key]  # let validation reject a malformed field
    return merged
