# Simulated tools

**Question.** Does headroom, bounded from logs alone, foretell what a trained selector gains?

**Set-up.** Each problem has 2 or 6 tools and 20 steps. A tool is good or bad, and this may change without being seen. At each step the agent may use one tool. It sees a reading and earns what the reading is worth, less the price. The bound and the selector use the *same* 3,000 logged episodes. The gain is measured on 12,000 new ones. Points are percent of what an agent that sees every quality earns.

**Results** (100 problems)

| Known before training | Rank correlation with the gain |
|---|---|
| Guaranteed bound on headroom | 0.72 [0.56, 0.84] |
| Headroom of the fitted model | 0.85 [0.74, 0.92] |
| Best cheaper forecast: gap to an agent that sees everything | 0.58 [0.39, 0.74] |

- From the lowest to the highest third by the bound, selectors gained 0.3, 4.6 and 32.3 points.
- In 28 problems the bound was 20 points or less. No selector gained more than 2.3 there.
- In the 60 problems with two tools the true headroom is known. The guaranteed bound was never too low. The fitted model was too low in 13 of 60. So use the fitted model to rank problems, and the guarantee to rule them out.

**Limits.** The bound is loose: true headroom is 17.6 on average, the bound 49.0, 35.5 and 28.3 after 1,000, 3,000 and 10,000 episodes. With six tools the true headroom is not known.

## Files

`run.py` entry point · `simulator.py` the problems, plans and exact values · `forecasts.py` everything computed before training · `selector.py` the trained selector · `results/tools.csv`

```bash
python -m tools.run report
python -m tools.run test --problems 2     # two problems of each size, a minute
python -m tools.run test                  # all 100, about 8 minutes
```

**Seed:** 74,000,000. Problems: `data/tool_problems.json`.

**Columns.** `seeing_all`, `plan`, `best`: exact returns of the agent that sees everything, of the best plan and (two tools) of the best agent; `ceiling`: upper limit for the best agent under the true model. Then, for logs of 1,000, 3,000 and 10,000 episodes: `guaranteed`, `fitted` (headroom), `ceiling_…`, `floor_…` and `seeing_all_…` (their parts), and the cheaper forecasts `hindsight` (gap to seeing everything under the fitted model), `results` (the same from recorded rewards), `one_use` (worth of a single use), `uncertainty` and `spread` (how much rewards vary). `gain_…`: measured gains with their margin (1.96 standard errors), for selectors trained on 1,000 and 3,000 episodes and for `look_ahead`, a planner that knows the true model.
