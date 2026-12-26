# Stock

**Question.** In problems that can be solved exactly, how close do trained selectors come to headroom? And do logs alone tell enough?

**Set-up.** One product, 20 weeks. Weekly demand follows a low or a high regime, which changes without being seen. Before each order the agent may buy a report on the regime: a cheap one that is often wrong, or a dear one that is mostly right. Unsold stock and missed sales cost money. The demand of each product was fitted to recorded sales. There are 120 products and four settings of costs and prices for each: 480 problems. Points are percent of the return without reports.

**Results**

| Known before training | Rank correlation with the gain | Best cheaper forecast |
|---|---|---|
| Exact headroom | 0.88 [0.83, 0.92] | 0.81 (worth of one report) |
| Guaranteed bound, 10,000 episodes | 0.74 [0.67, 0.80] | 0.81 |
| Approximate bound, 1,000 episodes | 0.87 [0.83, 0.91] | 0.81 |

- The guaranteed bound was never too low, but it ranks worse than a cheaper forecast.
- The *approximate* bound is the largest headroom of any model that the logs do not reject. It has no proof: it was too low in 12 of 480 problems.

**Limits.** Headroom is small here, 0.27 points on average. In one of the four settings there is almost none, and nothing ranks the gains. The model is known exactly in the first part, and the selectors did not learn from the logs that the bounds use. A simple rule ("buy when unsure"), once tuned, does as well as the selector.

## Files

`run.py` entry point · `model.py`, `weeks.c` exact solution · `agents.py` simulation, planner and selectors · `bound.py` guaranteed bound · `likelihood.py` approximate bound · `forecasts.py` cheaper forecasts · `results/exact.csv`, `results/from_logs.csv`

```bash
python -m stock.run report
python -m stock.run test --products 1     # one product (four problems), half a minute
python -m stock.run logs --products 1     # its bounds from logs, half a minute
```

Without `--products`, `test` and `logs` run all 120 products, about half an hour each.

**Seeds:** 1,000,000 (training), 500,000,000 (test), 760,000,000 (logs). Demand: `data/stock_models.json`; the first 20 products of a random order were used to build the experiment and are left out.

**Columns of `exact.csv`:** `holding`, `shortage`, `cheap_price`, `dear_price` the setting; `without_reports` expected return without reports; `ceiling` and `plan` what the best agent and the best plan add to it; `headroom` their difference; `hindsight`, `one_report`, `uncertainty` cheaper forecasts; `gain` and `gain_margin` of the selector; `gain_simple_rule`, `gain_exact_best` of the tuned rule and the best agent.

**Columns of `from_logs.csv`:** `episodes` size of the logs; `true_best`, `true_plan` exact values; `ceiling`, `floor` the two parts of the guaranteed bound, in money; `guaranteed`, `approximate`, `fitted` headroom in points; cheaper forecasts as above, under the fitted model.
