"""Read cutoff-visible evidence from the published challenge inputs.

`load_case` returns the request, its brief and these record lists:

* `case_scopes`, `delivery_report`, `ad_limits`: the case's own scopes, their
  cutoff-visible deliveries and the current applicable limits.
* `referenced_deliveries`, `referenced_scopes`: evidence the request cites
  explicitly but the case does not own. They are evidence only and never
  allocation options.
* `ads`, `ab_tests`, `secondary_reports`, `video_segment_metrics`.
* `outcome_reports`: at most one current snapshot per delivery, event and stage.
* `outcome_revisions`: series whose visible snapshots use different measurement
  definitions. All snapshots are preserved in date order; choosing between them
  is interpretation and belongs to the planner.
* `citations`: one status per identifier cited in the request text:
  `owned` (a delivery, scope or ad used in the case's own scopes by the cutoff,
  or a comparison whose cutoff-visible arms are all the case's own deliveries),
  `owned_ineligible` (an owned scope marked ineligible), `peer` (a competitor
  ad of this campaign), `referenced` (same-campaign evidence the case does not
  own), or an exclusion reason: `unknown`, `other_campaign`,
  `unverified_campaign` or `after_cutoff`. Ownership is not funding
  eligibility; the planner decides eligibility from scopes and limits.

Campaign affiliation and comparison status use only records visible at the
cutoff, so later publications cannot change a historical decision.

`exclusions` lists `(table, id, reason)` for every record or citation left out.
"""

import csv
import re
import sqlite3
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

_TABLES = (
    "case_scopes", "delivery_report", "ads", "ad_limits", "outcome_reports",
    "secondary_reports", "ab_tests", "video_segment_metrics",
)
_CAMPAIGN_ID = re.compile(r"(?m)^- \*\*Campaign ID\*\* `([^\n`]+)`\s*$")
_CITATION_KINDS = {"delivery_": "delivery", "ad_": "ad", "scope_": "scope", "ab-test_": "comparison"}
_REFERENCES = re.compile(r"\b(?:scope_|ad_|delivery_|ab-test_)\d+\b")


@dataclass(frozen=True)
class CaseEvidence:
    request: dict[str, str]
    brief_path: Path
    brief: str
    records: dict[str, list[dict]]
    exclusions: tuple[tuple[str, str, str], ...]


@contextmanager
def read_database(dataset_dir: Path, table: str):
    """Open an existing challenge database in SQLite read-only mode."""
    if table not in _TABLES:
        raise ValueError(f"Unknown challenge table: {table}")
    path = (Path(dataset_dir) / f"{table}.sqlite").resolve()
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        yield connection
    finally:
        connection.close()


def _select(db, table, column, values):
    if not values:
        return []
    placeholders = ", ".join("?" for _ in values)
    return [dict(row) for row in db.execute(
        f"SELECT * FROM {table} WHERE {column} IN ({placeholders})", sorted(values)
    )]


def _visible(rows, date_field, cutoff, table, identity, exclusions):
    visible = []
    for row in rows:
        if date.fromisoformat(row[date_field]) <= cutoff:
            visible.append(row)
        else:
            exclusions.append((table, identity(row), "after_cutoff"))
    return visible


def _current(rows, fields, table, identity, exclusions):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    selected = []
    for group in groups.values():
        latest = max(row["reported_on"] for row in group)
        for row in group:
            if row["reported_on"] == latest:
                selected.append(row)
            else:
                exclusions.append((table, identity(row), "superseded"))
    return selected


def _separate_definition_changes(rows):
    """Split current outcome rows into single-definition rows and changed-definition series."""
    series = defaultdict(list)
    for row in rows:
        series[(row["delivery_id"], row["event"], row["stage"])].append(row)
    flat, revisions = [], []
    for (delivery_id, event, stage), group in series.items():
        if len({row["measurement_definition"] for row in group}) > 1:
            group = sorted(group, key=lambda row: (row["reported_on"], row["report_id"]))
            revisions.append({
                "delivery_id": delivery_id, "event": event, "stage": stage,
                "relation": "definition_changed",
                "report_ids": [row["report_id"] for row in group],
                "pending_report_ids": [row["report_id"] for row in group if row["count"] is None],
                "snapshots": group,
            })
        else:
            flat.extend(group)
    return flat, sorted(revisions, key=lambda item: item["report_ids"])


def _brief(dataset_dir, campaign_id):
    matches = []
    for path in sorted((dataset_dir / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = _CAMPAIGN_ID.search(text)
        if match and match.group(1) == campaign_id:
            matches.append((path, text))
    if len(matches) != 1:
        raise ValueError(f"Expected one brief for campaign {campaign_id}")
    return matches[0]


def _citations(question):
    cited = defaultdict(set)
    for ref in _REFERENCES.findall(question):
        prefix = ref[:ref.rindex("_") + 1]
        cited[_CITATION_KINDS[prefix]].add(ref)
    return cited


class _Resolver:
    """Resolve cited identifiers against campaign, cutoff and ownership rules."""

    def __init__(self, select, campaign_id, cutoff, exclusions):
        self.select = select
        self.campaign_id = campaign_id
        self.cutoff = cutoff
        self.exclusions = exclusions
        self.status = {}

    def mark(self, kind, ident, status, table):
        self.status[(kind, ident)] = status
        if status not in {"owned", "owned_ineligible", "peer", "referenced"}:
            self.exclusions.append((table, ident, status))

    def ad_campaigns(self, ad_ids):
        return {row["ad_id"]: row["campaign_id"] for row in self.select("ads", "ad_id", ad_ids)}

    def affiliation(self, ad_ids):
        """'same', 'other' or 'unverified' campaign for a set of delivered ads."""
        campaigns = set(self.ad_campaigns(ad_ids).values())
        if not campaigns:
            return "unverified"
        return "same" if campaigns == {self.campaign_id} else "other"

    def ads(self, cited, used):
        """`used` holds ads with cutoff-visible deliveries or limits in the case's scopes."""
        rows = {row["ad_id"]: row for row in self.select("ads", "ad_id", cited)}
        accepted = set()
        for ref in sorted(cited):
            row = rows.get(ref)
            if row is None:
                self.mark("ad", ref, "unknown", "ads")
            elif row["campaign_id"] != self.campaign_id:
                self.mark("ad", ref, "other_campaign", "ads")
            else:
                status = "peer" if row["ad_source"] == "peer" else "owned" if ref in used else "referenced"
                self.mark("ad", ref, status, "ads")
                accepted.add(ref)
        return accepted

    def scopes(self, cited, case_id, owned):
        """Accept cited scopes of other cases or peers when they belong to this campaign."""
        rows = {row["scope_id"]: row for row in self.select("case_scopes", "scope_id", cited)}
        accepted = set()
        for ref in sorted(cited):
            row = rows.get(ref)
            if row is None:
                self.mark("scope", ref, "unknown", "case_scopes")
                continue
            owner = row["case_id"]
            if owner == case_id:
                self.mark("scope", ref, "owned" if owned[ref]["eligible"] else "owned_ineligible",
                          "case_scopes")
                continue
            deliveries = self.select("delivery_report", "scope_id", {ref})
            visible = [d for d in deliveries if date.fromisoformat(d["delivery_date"]) <= self.cutoff]
            if deliveries and not visible:
                self.mark("scope", ref, "after_cutoff", "case_scopes")
                continue
            affiliation = self.affiliation({d["ad_id"] for d in visible})
            if affiliation == "same":
                self.mark("scope", ref, "referenced", "case_scopes")
                accepted.add(ref)
            else:
                self.mark("scope", ref, f"{affiliation}_campaign", "case_scopes")
        return accepted

    def comparisons(self, cited, owned_deliveries):
        """Accepted comparisons and their published assignments (`reported_on` at or before the cutoff)."""
        rows = defaultdict(list)
        for row in self.select("ab_tests", "comparison_id", cited):
            rows[row["comparison_id"]].append(row)
        accepted = {}
        for ref in sorted(cited):
            assignments = rows.get(ref)
            if not assignments:
                self.mark("comparison", ref, "unknown", "ab_tests")
                continue
            published = [row for row in assignments if date.fromisoformat(row["reported_on"]) <= self.cutoff]
            if not published:
                self.mark("comparison", ref, "after_cutoff", "ab_tests")
                continue
            deliveries = [row for row in self.select("delivery_report", "delivery_id",
                                                     {row["delivery_id"] for row in published})
                          if date.fromisoformat(row["delivery_date"]) <= self.cutoff]
            affiliation = self.affiliation({row["ad_id"] for row in deliveries})
            if affiliation != "same":
                self.mark("comparison", ref, f"{affiliation}_campaign", "ab_tests")
                continue
            visible_arms = {row["delivery_id"] for row in deliveries}
            self.mark("comparison", ref, "owned" if visible_arms <= owned_deliveries else "referenced", "ab_tests")
            accepted[ref] = published
        return accepted

    def deliveries(self, wanted, cited):
        """Cutoff-visible, same-campaign deliveries the case does not own, and why others are out."""
        rows = {row["delivery_id"]: row for row in self.select("delivery_report", "delivery_id", wanted)}
        campaigns = self.ad_campaigns({row["ad_id"] for row in rows.values()})
        visible, reasons = [], {}
        for ident in sorted(wanted):
            row = rows.get(ident)
            if row is None:
                reason = "unknown"
            elif date.fromisoformat(row["delivery_date"]) > self.cutoff:
                reason = "after_cutoff"
            elif campaigns.get(row["ad_id"]) != self.campaign_id:
                reason = "other_campaign"
            else:
                reason = None
                visible.append(row)
            if ident in cited:
                self.mark("delivery", ident, reason or "referenced", "delivery_report")
            elif reason is not None:
                self.exclusions.append(("delivery_report", ident, reason))
            if reason is not None:
                reasons[ident] = reason
        return visible, reasons


def load_case(case_id: str, *, dataset_dir: Path, request_csv: Path) -> CaseEvidence:
    dataset_dir = Path(dataset_dir)
    with Path(request_csv).open(encoding="utf-8", newline="") as file:
        matches = [row for row in csv.DictReader(file) if row["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one request for case {case_id}")
    request = matches[0]
    cutoff = date.fromisoformat(request["as_of"])
    brief_path, brief = _brief(dataset_dir, request["campaign_id"])
    cited = _citations(request["question"])
    exclusions = []
    records = {}

    with ExitStack() as stack:
        databases = {table: stack.enter_context(read_database(dataset_dir, table))
                     for table in _TABLES}

        def select(table, column, values):
            return _select(databases[table], table, column, values)

        resolver = _Resolver(select, request["campaign_id"], cutoff, exclusions)

        scopes = select("case_scopes", "case_id", {case_id})
        records["case_scopes"] = scopes
        scope_ids = {row["scope_id"] for row in scopes}
        deliveries = select("delivery_report", "scope_id", scope_ids)
        raw_ids = {row["delivery_id"] for row in deliveries}
        eligible = _visible(deliveries, "delivery_date", cutoff, "delivery_report",
                            lambda row: row["delivery_id"], exclusions)
        records["delivery_report"] = eligible
        delivery_ids = {row["delivery_id"] for row in eligible}
        for ref in sorted(cited["delivery"] & raw_ids):
            resolver.status[("delivery", ref)] = "owned" if ref in delivery_ids else "after_cutoff"

        # Cited scopes and comparisons outside the case contribute deliveries as evidence only.
        owned_scopes = {row["scope_id"]: row for row in scopes}
        extra_scopes = resolver.scopes(cited["scope"], case_id, owned_scopes)
        cited_comparisons = resolver.comparisons(cited["comparison"], delivery_ids)
        # Only assignments published by the cutoff may bring arm deliveries in as evidence.
        published_arms = {row["delivery_id"] for rows in cited_comparisons.values() for row in rows}
        wanted = (cited["delivery"]
                  | {row["delivery_id"] for row in select("delivery_report", "scope_id", extra_scopes)}
                  | published_arms) - raw_ids
        referenced, excluded_reasons = resolver.deliveries(wanted, cited["delivery"])
        records["referenced_deliveries"] = referenced
        records["referenced_scopes"] = select(
            "case_scopes", "scope_id", (extra_scopes | {row["scope_id"] for row in referenced}) - scope_ids)
        delivery_ids.update(row["delivery_id"] for row in referenced)

        limits = select("ad_limits", "scope_id", scope_ids)
        limit_id = lambda row: row["limit_id"]
        limits = _visible(limits, "reported_on", cutoff, "ad_limits", limit_id, exclusions)
        records["ad_limits"] = _current(limits, ("scope_id", "ad_id", "effective_on"),
                                        "ad_limits", limit_id, exclusions)
        ad_ids = {row["ad_id"] for row in eligible + limits + referenced}
        ad_ids.update(resolver.ads(cited["ad"], {row["ad_id"] for row in eligible + limits}))
        records["ads"] = select("ads", "ad_id", ad_ids)

        # Discover comparisons through every owned delivery; the assignment cutoff below
        # then records future assignments as exclusions.
        comparison_ids = {row["comparison_id"] for row in select("ab_tests", "delivery_id", raw_ids)}
        comparison_ids.update(cited_comparisons)
        assignments = select("ab_tests", "comparison_id", comparison_ids)

        def assignment_id(row):
            return ":".join(row[key] for key in ("comparison_id", "arm_id", "delivery_id"))

        assignments = _visible(assignments, "reported_on", cutoff, "ab_tests",
                               assignment_id, exclusions)
        visible_assignments = []
        for row in assignments:
            delivery = row["delivery_id"]
            if delivery in delivery_ids:
                visible_assignments.append(row)
            else:
                if delivery in excluded_reasons:
                    reason = f"{excluded_reasons[delivery]}_delivery"
                elif delivery in raw_ids:
                    reason = "after_cutoff_delivery"
                else:
                    reason = "out_of_scope_delivery"
                exclusions.append(("ab_tests", assignment_id(row), reason))
        records["ab_tests"] = _current(visible_assignments,
                                       ("comparison_id", "arm_id", "delivery_id"),
                                       "ab_tests", assignment_id, exclusions)

        groups = {
            "outcome_reports": ("report_id", ("delivery_id", "event", "stage", "measurement_definition")),
            "secondary_reports": ("report_id", ("delivery_id", "metric", "window_days")),
            "video_segment_metrics": (
                "segment_report_id", ("delivery_id", "segment_start_ms", "segment_end_ms")
            ),
        }
        for table, (id_field, keys) in groups.items():
            def identity(row, field=id_field):
                return row[field]

            rows = select(table, "delivery_id", delivery_ids)
            rows = _visible(rows, "reported_on", cutoff, table, identity, exclusions)
            records[table] = _current(rows, keys, table, identity, exclusions)
        records["outcome_reports"], records["outcome_revisions"] = _separate_definition_changes(
            records["outcome_reports"])

    records["citations"] = [{"kind": kind, "id": ident, "status": status}
                            for (kind, ident), status in sorted(resolver.status.items(),
                                                                key=lambda item: item[0][1])]
    return CaseEvidence(request, brief_path, brief, records, tuple(sorted(set(exclusions))))
