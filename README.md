# Campaign budget agent

A Python solution to [Are the Campaigns Working?](problem_statement.md) from HackerRank Orchestrate, December 2026.

For each request, the agent decides how much of a campaign’s remaining budget to allocate and how much to hold. It uses only records available at the decision date. A separate evaluator reads the SQLite databases again to check the recommendation.

## Run without API keys

Use Python 3.13 or 3.14 from the repository root. The dataset is included and the application uses only the standard library.

```sh
python3 code/main.py --dataset-dir dataset --run-dir .runs/offline \
  --no-text-inference --no-media-inference --report-dir .runs/offline/reports
```

Open `.runs/offline/output.csv` locally after the run. The reports directory contains the evaluation and usage summaries. Add `--resume` to reuse checkpoints, or use a new run directory after changing inputs or code.

## Reproduced results

The offline run generated 500 rows across 30 campaigns and matched the original submission CSV byte for byte. These are internal evaluator verdicts. HackerRank scoring is separate.

| Verdict | Requests |
| --- | ---: |
| Pass | 30 |
| Insufficient evidence | 470 |
| Fail | 0 |

Offline mode leaves unrecognized instructions unresolved and skips video observations. A complete row can therefore describe a decision to hold funds. A pass covers only the checks recorded for that request.

## How a decision is made

1. [Retrieve evidence](code/evidence.py) from the campaign brief and historical records, excluding observations after the cutoff.
2. [Read the request](code/clauses.py) for budget limits, objectives and test requirements. Optional model calls can interpret remaining sentences.
3. [Allocate spend](code/plan.py) using eligibility, cost, performance limits and caps. The [exact optimizer](code/optimizer.py) has standalone tests but is not connected to this planner.
4. [Check the plan](code/evaluation/main.py) independently and [save progress](code/runner.py) so interrupted runs can resume.

See the [runtime guide](code/README.md) for optional provider setup, quota accounting and trace formats.

## Tests

```sh
cd code
python3 -m unittest discover -s tests
```

The suite uses local fixtures and simulated provider responses. Transport tests need permission to bind a loopback socket and use OpenSSL for temporary test certificates.
