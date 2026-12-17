# Are the Campaigns Working?

**HackerRank Orchestrate · December 2026**

[Global rank #19](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working/leaderboard?name=Ankit+Singh) out of 4,459 participants (top 0.43%) · **82.8/100**

The [challenge](problem_statement.md) asked where to spend each client’s remaining advertising budget. For each of 500 requests across 30 campaigns, the agent recommended which ads to fund, how much money to hold back and which creative changes to test. It could only use evidence available by the request’s decision date.

## Competition results

| HackerRank category | Score |
| --- | ---: |
| Chat transcript | 8.5 / 10 |
| AI interview | 26.1 / 30 |
| Output CSV | 22.1 / 30 |
| Code ZIP | 26.1 / 30 |
| **Final score** | **82.8 / 100** |

### Submitted agent

The competition submission used Claude Sonnet 5.5 to choose among 11 tools. Python computed metrics and budget limits from SQLite records. A verifier checked 22 hard rules and allowed up to two repair rounds before falling back to holding the full budget.

| Final run | Recorded result |
| --- | ---: |
| Requests completed | 500 / 500 |
| Runtime with 8 workers | About 13 minutes |
| Model calls | 1,929 |
| Estimated inference cost | $16.66 total · $0.0333 per request |
| Plans requiring one repair round | 8 |
| Fallback plans | 0 |

The submission’s independent evaluator recorded **417 passes (83.4%), 79 warnings (15.8%) and 4 failures (0.8%)**. All four failures concerned whether an A/B comparison isolated the effect of a single creative change. These checks measure plan consistency. HackerRank scored the submission separately.

## Running the code in this repository

This checkout contains an earlier Python implementation. The command below runs it offline. It cannot reproduce the submitted agent’s model calls or competition results.

Use Python 3.13 or 3.14 from the repository root. The dataset is included and the application uses only the standard library.

```sh
python3 code/main.py --dataset-dir dataset --run-dir .runs/offline \
  --no-text-inference --no-media-inference --report-dir .runs/offline/reports
```

Open `.runs/offline/output.csv` locally after the run. The reports directory contains the evaluation and usage summaries. Add `--resume` to reuse checkpoints, or use a new run directory after changing inputs or code.

The offline run produced 500 rows with zero provider calls. Its evaluator returned 30 passes, 470 cases with insufficient evidence and no failures. Offline mode leaves unrecognized instructions unresolved and skips video observations, so a completed row can recommend holding funds.

## How the checked-in planner works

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
