# Recorded sales

**Question.** How good is the forecast when its model is only roughly right?

**Set-up.** The stock problem again, but demand is what really sold. A model with two regimes is fitted to past weeks. It gives headroom, a plan and a planner. Then they are compared on the weeks that followed. Points are percent of the expected return without reports, and products count by their size.

**Results**

1. **The first forecast failed** (883 products). The model was fitted once. The third with most headroom, 1.13 points, gained only 0.40 [−0.16, 0.81]. The model had gone out of date.
2. **Fitted again before each 20 weeks, it held** (1,584 other products, simulated reports). Thirds with 0.13, 0.44 and 1.11 points of headroom gained 0.15, 0.36 and 1.06.
3. **With recorded reports, trusting the model was not enough** (608 further products, nothing simulated). One report says whether the product sold well last week in other states; the other is a trained forecast. Their errors last for weeks, but the model takes each error as new.

| Agent | Over the best plan | The same, third with most headroom |
|---|---|---|
| Planner that trusts the model | 0.09 [−0.06, 0.25] | −0.05 [−0.49, 0.41] |
| Selector that learned how the model errs | 0.39 [0.24, 0.55] | 0.59 [0.19, 1.01] |
| Planner that is told that errors last | 0.42 [0.17, 0.67] | 0.44 [−0.24, 1.13] |

**Limits.** Gains are small, about 1% of the return. In the second test the products were chosen again after the first results were known, because the first choice had used later weeks. With a wrong model headroom is a forecast, not a limit.

## Files

`run.py` entry point · `data.py` reads the sales and chooses the products · `demand_model.py` fits the model · `simulated_reports.py` tests 1 and 2 · `forecaster.py`, `recorded_reports.py` test 3 · `results/`

```bash
python -m sales.run report
python -m sales.run simulated --products 20      # the rest needs the sales file: data/README.md
python -m sales.run first --products 20
python -m sales.run recorded                     # trains the forecaster and the selector again, an hour
python -m sales.run stock-models
```

**Seeds:** made from the product's number and the first week of each stretch. A list in square brackets in the code, such as `[number, q, 5]`, is a seed.

**Columns.** `product` number in the test; `item` the same number for the same item in another state; `weeks_before` recorded weeks before the stretch; `without_reports` expected return without reports; `headroom`; `gain` of the planner over the best plan. In `recorded_reports.csv`, `return_…` and `reports_…` are return and number of reports bought for each agent: `never` buys none, `plan` the best plan, `planner` trusts the model, `learned` the selector, `constant` corrects each report's worth by one number, `lasting` is told that errors last. The sales themselves are not included.
