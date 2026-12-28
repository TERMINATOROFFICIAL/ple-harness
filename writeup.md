# PLE Harness: Plan-Verify Architecture with Protected Engineering Facts

**Locally tested harness revision:** `ffe4a09`
**Repository:** https://github.com/TERMINATOROFFICIAL/ple-harness
**Model:** `google-cloud/gemini-4-hydrogen`

---

## Validation Status

- Local suite: **127 tests passed**, up from 115 at baseline `5345377`. The added regressions cover deadlines, provider failures, stream cleanup, missing deliverables, package integrity, context budgets, and spreadsheet extraction.
- The official kit validated `submission.yaml` and built the Docker image for `ffe4a09`. A WebSocket smoke test with a stub model passed against that image. The [README](README.md) records the test commands.
- Harbor and Docker passed the official preflight. Four official tasks are staged at dataset revision `a10b6d1b56534e2b029615b9df903e13d0a20ad7`, and the civil pilot task container started successfully.
- The live model check, scored baseline comparison, and full artifact export remain pending.

Verification runs as a separate role using the same model by default. Its status goes to the task log. The final answer summarizes the work and deliverables for the grader.

---

## Headline Finding

The local regressions show that the worker can proceed when planning stalls
and that verification can request a repair for a missing deliverable. The
effect on scored engineering tasks will be measured with the paired pilot
documented in the README.

---

## 1. Insight & Failure Analysis (25 pts)

*[To be filled with real dev-set failures after evaluation]*

### Key Findings
- [Finding 1 with measured impact]
- [Finding 2 with measured impact]
- [Failed approach and why it didn't work]

### Controlled Ablations
| Change | Baseline Score | New Score | Δ |
|--------|---------------|-----------|---|
| [Ablation 1] | [X] | [Y] | [±Z] |
| [Ablation 2] | [X] | [Y] | [±Z] |

---

## 2. Engineering Reasoning (25 pts)

*[To be filled with a real task walkthrough after evaluation]*

### Task Walkthrough: [Task ID]
- What an engineer would investigate
- What the agent investigated
- Files and tools that mattered
- Calculations performed
- Where the approach succeeded/failed

---

## 3. Cross-Model Generalizability (15 pts)

*[To be filled after multi-model evaluation]*

| Model | Score | Runtime | Tokens | Cost |
|-------|-------|---------|--------|------|
| [Model A] | [X] | [Y] | [Z] | [$] |
| [Model B] | [X] | [Y] | [Z] | [$] |

**Judge model used:** [To be documented]

---

## 4. Efficiency & Scaling (20 pts)

*[To be filled with score-vs-cost data]*

![Score vs Cost Plot](figures/score_vs_cost.png)

- Accuracy plateau at [X] tokens/calls
- Remaining headroom: [Y]

---

## 5. Clarity & Visuals (15 pts)

### Architecture Diagram

![Architecture](figures/architecture.png)

### Dev-Set Failure Breakdown

![Failure Breakdown](figures/failure_breakdown.png)

---

## Required Figures

1. [ ] Architecture diagram (`figures/architecture.png`)
2. [ ] Score-vs-cost plot (`figures/score_vs_cost.png`)
3. [ ] Dev-set failure breakdown (`figures/failure_breakdown.png`)
4. [ ] Media Gallery cover image

## Word Count

[To be confirmed: ≤ 2000 words]
