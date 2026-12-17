# Campaign budget agent

Plans a budget split for each marketing request through one case API, checks every plan with an independent evaluator, and
publishes `output.csv`, `evaluation/evaluation.md` and `evaluation/usage_report.md` from the run's own records. Standard
library only (Python 3.13 or 3.14). Runtime inference budget is zero: only free-tier routes are used.

## What it does
1. `evidence.py` retrieves the brief and every record visible at the request's cutoff, and lists what it excluded.
2. `clauses.py` binds recurring, unambiguous request wording deterministically (budget envelope, minimum-outcomes term,
   pending-result explanation, timestamped test, qualifying event). Sentences it does not recognize are the only text sent to
   the model (`prompts/extract_rules.txt`). Recognized terms the planner cannot apply yet (shared caps, whole-block booking,
   audited-rate minimums, signed-contribution terms) stay open and are reported; the case cannot return `pass`.
3. `interpret.py` validates the model's reading: every excerpt must be quoted from the request, and amounts must be dollar
   figures that appear in their excerpt.
4. `plan.py` computes metrics from the records, applies eligibility, the secondary limit, caps and pending results, and
   allocates cheapest-first within caps. A video opening test is built only from an observation of the original video
   (`prompts/observe_media.txt`); observations are cached by file hash. Unsupported spend is held with a case-specific reason.
5. `evaluation/main.py` reads the original SQLite files itself, freezes its obligations from the request, recomputes the
   decision and returns `pass`, `fail` (with the first discrepancy) or `insufficient_evidence`.
6. `runner.py` loops over the requests, reuses every checkpoint, and writes the CSV and both reports. A case that could not be
   planned is listed as incomplete with its reason and has no row. Nothing is filled in.

`optimizer.py` is the exact allocation solver (simplex and branch-and-bound, standard library) with its own tests. It is not
yet called by the planner; `net_value` requests and the open booking and cap terms are held until it is.

## Configuration
Set environment variables (names only; never commit values):
`ORCHESTRATE_TEXT_ROUTE`, `ORCHESTRATE_TEXT_MODEL`, `ORCHESTRATE_TEXT_ACCOUNT`, `ORCHESTRATE_MEDIA_ROUTE`,
`ORCHESTRATE_MEDIA_MODEL`, `ORCHESTRATE_MEDIA_ACCOUNT`, `GROQ_API_KEY`, `GEMINI_API_KEY`. The account values are labels for the
local quota ledger. See `.env.example`.

Each `--text-ceiling` and `--media-ceiling` declares the remaining free allowance you verified on the provider dashboard, as
`KIND,LIMIT,PERIOD` (for example `tokens,190000,24h`). The local ledger reserves before every call, debits the measured total,
keeps the full reservation when usage is unknown, and stops dispatch when a window is exhausted. Each run directory has its own
ledger, so subtract anything used elsewhere from the ceilings.

## Commands
Sample slice (one worked request, writes `<run-dir>/output.csv`):
```sh
python3 code/main.py --dataset-dir dataset --sample-case case_01 --run-dir .runs/sample-01 --confirm-free <ceilings>
```
Scored run over all of `dataset/marketing_requests.csv` (add `--limit N` for a bounded qualification prefix; add `--resume` to
continue the same run directory):
```sh
python3 code/main.py --dataset-dir dataset --run-dir .runs/scored --confirm-free <ceilings> \
  --output-csv output.csv --report-dir code/evaluation
```
Exit code 0 means every request was planned; 2 means some are incomplete (listed in `evaluation.md`).

## Artifacts
`.runs/<run>/manifest.json` (input, code, prompt and route fingerprints), `attempts.jsonl` and `quota.jsonl` (append-only,
fsynced), `results/` (saved provider responses), `cases/<case_id>.json` (row and trace), `verdicts/<case_id>.json`,
`output.csv`, and the two reports. Resume rejects a run directory whose fingerprints differ.

## Tests
```sh
cd code && python3 -m unittest discover -s tests
```
The tests use controlled provider responses and local copies of the data; none calls a provider.

## Limits
- The evaluator does not inventory every sentence of every request and does not re-observe media; a `pass` covers the checks
  listed in that case's verdict file.
- Only requests whose terms the planner can apply are decided; the rest hold spend and say why.
- Results depend on the model's reading of the unbound sentences, which only a live run measures.
