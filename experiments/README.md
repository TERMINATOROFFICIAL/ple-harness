# PLE Harness Experiments

This directory tracks experiments run against the PLE dev set.

## Experiment Ledger

See `ledger.csv` for the machine-readable experiment record.

## Columns

| Column | Description |
|--------|-------------|
| experiment_id | Unique identifier (e.g., exp-001) |
| timestamp | ISO 8601 timestamp |
| git_commit | Git commit SHA of the harness |
| model | Model used (e.g., gemini/gemini-3.8-flash) |
| judge_model | Judge model for rubric tasks |
| configuration | Key config settings |
| hypothesis | What we expected to happen |
| changes | What was changed |
| tasks_evaluated | Number of dev tasks run |
| mean_score | Mean score across tasks |
| discipline_scores | Per-discipline breakdown |
| completion_rate | Fraction of tasks completed |
| failure_rate | Fraction of tasks failed/zero |
| average_runtime | Average task runtime (seconds) |
| total_tokens | Total input + output tokens |
| estimated_cost | Estimated cost in USD |
| conclusion | What we learned |

## Baseline

The baseline is the `minimal` sample harness from google-research/ple.
