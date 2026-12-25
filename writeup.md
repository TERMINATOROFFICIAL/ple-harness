# PLE Harness: Plan-Verify Architecture with Protected Engineering Facts

**Harness code commit:** `057d08b77b8fda117a716967b76bf5cb77fdd052`
**Repository:** https://github.com/TERMINATOROFFICIAL/ple-harness
**Model:** `google-cloud/gemini-4-hydrogen`

---

## Validation Status

- Local tests: **107 unit + 8 integration passing** with mocked task-container operations, including PDF script compilation, 1,200-file scoped snapshots, short-task tool access, and verifier-warning fix rounds.
- `submission.yaml` validation and Docker image build: passing for this revision.
- Full `kit check` model probe, listen, smoke, MCP, and the 29-task evaluation: pending model and dataset credentials.

The earlier smoke-test report is historical and has not been independently reproduced for this revision.
Verification is a separate role by default, not an independent model or deterministic engineering oracle. Status is logged rather than appended to the graded final answer.

---

## Headline Finding

*[To be filled after baseline evaluation]*

A plan-verify architecture with protected engineering facts and deterministic
validation tools improves [X%] over a single-loop baseline on the PLE dev set.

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
