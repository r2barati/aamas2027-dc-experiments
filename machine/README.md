# Machine

**Question.** Does headroom foretell the gain in a second setting, in which paying for information changes what happens next?

**Set-up.** A machine wears out without showing it. At each of 30 steps the agent may buy an inspection, cheap and often wrong or dear and mostly right. Then it runs or repairs the machine. A worn machine may break down, which is seen and costs money. Costs, wear and quality of the inspections are drawn at random for 100 problems. Points are percent of what the machine would earn if it never wore out.

**Results**

| Known before training | Rank correlation with the gain |
|---|---|
| Exact headroom | 0.93 [0.88, 0.96] |
| Best cheaper forecast: gap to an agent that sees the wear | 0.37 |

Better training helps where there is headroom: selectors with more data and better settings reach 77% of it, where it is 0.5 points or more.

**Limits.** The machine is made up. The best plan is found by search, so it could be slightly too weak. A second search improved 31 of the first plans, by at most 0.91 points; all results use the better plan.

## Files

`run.py` entry point · `model.py` problems and exact solution · `plans.py` two searches for the best plan · `agents.py` simulation, selectors and simple rules · `results/machine.csv`

```bash
python -m machine.run report
python -m machine.run check               # simulation against exact solution, a minute
python -m machine.run test --problems 1   # the first problem, a few minutes
```

Without `--problems`, `test` runs all 100 problems, which takes hours.

**Seed:** 80,000,000.

**Columns:** `without_inspections` expected income without inspections; `ceiling`, `plan` what the best agent and the best plan add; `plan_first_search` the plan of the first search; `headroom`; `hindsight`, `one_inspection`, `uncertainty` cheaper forecasts; `gain` and `gain_margin` of the well-trained selector; `gain_small_selector` with less training; `gain_simple_rule` of a tuned rule; `gain_exact_best` of the best agent.
