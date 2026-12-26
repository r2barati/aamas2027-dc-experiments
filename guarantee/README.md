# The guarantee

**Question.** Can logs alone put a limit on headroom that holds with a chosen probability?

**Answer.** Yes, if the tools are independent and the logs are complete. [`GUARANTEE.md`](GUARANTEE.md) has the statement and the proof. The idea, in four steps:

1. Every unknown chance, rate and average gets an interval from the logs. All intervals hold at once with probability 95%.
2. Allow the agent to use several tools at once, at a charge. This can only help it, and now each tool can be solved alone.
3. Take the most favourable model inside the intervals for each tool. The sum is a ceiling on what any agent can earn.
4. Subtract what a plan surely earns, measured on logs that were not used to choose it.

## Test

In problems with two tools, the best possible return V\* can be computed. So we can count how often a ceiling falls below it, which must not happen. Problems have 20 steps, nine levels of readings, and one of three kinds of truth (tools that break as often as they recover, more often, or less often).

| | Problems | Guaranteed ceiling below V\* | Ceiling of the fitted model below V\* |
|---|---|---|---|
| First test, 100 / 1,000 / 10,000 episodes | 120 | 0 / 0 / 0 | 52 / 37 / 24 |
| New problems | 120 | 0 / 0 / 0 | not computed |

**Limits.** With 100 episodes the guaranteed ceiling is safe but says next to nothing. In a fourth kind of truth the tools sometimes fail together. The guarantee does not cover this; it was not wrong there in 40 problems, but nothing is promised. With two tools, V\* is found on a fine grid when tools break as often as they recover; otherwise it is the simulated return of a nearly best agent, less 1.96 standard errors.

## Files

| File | What it does |
|---|---|
| `run.py` | Entry point |
| `bound.py`, `box.c` | Intervals, ceiling and floor |
| `two_tools.py` | Problems with a known best return |
| `checks.py` | Tests each step of the proof numerically |
| `assumptions.py` | For each assumption, a small case that breaks without it |
| `shared_causes.py` | Extension to tools that fail together (not used in the paper) |
| `results/two_tools.csv` | One line for each problem, kind of truth and size of logs |

```bash
python -m guarantee.run report        # seconds
python -m guarantee.run checks        # half a minute
python -m guarantee.assumptions       # seconds
python -m guarantee.run test          # all 840 lines again, about 5 minutes
```

**Seeds:** 60,000,000 for the first test, 62,000,000 for the second. Problems: `data/tool_problems.json`.

**Columns:** `truth` kind of switching; `covered` 1 if the guarantee applies; `episodes` size of the logs; `seeing_all` return of an agent that sees every quality; `best` V\*, with `best_standard_error` if simulated; `guaranteed` and `fitted` ceilings; `seeing_floor` what the logs prove an agent that sees everything can earn.
