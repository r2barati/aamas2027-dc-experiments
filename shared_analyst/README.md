# One analyst for many agents

**Question.** Many agents share one tool. How should they decide who may use it?

**Set-up.** Each of 10 or 30 agents runs one product of the stock problem and sees only its own sales. One analyst can write one or three reports a week for all of them. The agents work for the same team. The calculation that gives the ceiling charges each report; these charges can be posted as *prices*, one for each week, before the start. Points are percent of the team's return without reports.

**Results** (48 problems): share of the team's headroom that is reached

| Way of deciding | Share |
|---|---|
| A coordinator who knows everything | 92% [90, 94] |
| **Each agent alone, at these prices** | **79% [75, 83]** |
| Each agent alone, looking only at its own gain | 53% [45, 60] |
| Taking turns | −12% [−20, −4] |

With 30 agents and one report a week it is 62% with prices and 24% without. If more agents ask than reports can be written, chance decides.

**Limits.** Headroom here is the team's *ceiling* less the best joint plan; the true best return is not known. The agents want the same thing, and affect each other only through the analyst. Agents that compete or misreport were not tried. Demand is simulated.

## Files

`run.py` entry point · `team.py` ceiling, prices and simulation of a team · `results/shared.csv`

```bash
python -m shared_analyst.run report
python -m shared_analyst.run test --problems 1
python -m shared_analyst.run test                # all 48, minutes
```

**Seed:** 72,000,000. Demand: `data/stock_models.json`.

**Columns:** `agents`, `reports_a_week`, `holding`, `shortage` the problem; `ceiling`, `plan` what the ceiling and the best joint plan add to the return without reports; `headroom` their difference; `gain_…`, `gain_…_margin` the gain of each way of deciding; `time_used_…` the share of possible reports that it asked for.
