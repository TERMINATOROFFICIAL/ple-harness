# Harness development log

## Planner deadline and failure recovery

- Baseline `5345377` passed 115 local tests. The planner could exceed its
  10% allocation while running a tool, retrying a model call, or wrapping up.
  An exhausted planner API error could also terminate the task before the
  worker received the instruction.
- The planner now wraps up inside its allocation. A timeout or provider API
  error hands the original instruction to the worker, preserving any
  deliverable registrations the planner already completed.
- Local verification passed 117 tests, including forced planner timeout
  and provider failure. No dev tasks were scored for this change.
