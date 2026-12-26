# Data

| File | What it is | In this repository |
|---|---|---|
| `tool_problems.json` | The simulated tools of `guarantee/` and `tools/` | yes |
| `stock_models.json` | Weekly demand of 903 products as fitted laws, for `stock/` and `shared_analyst/` | yes |
| `sales_train_evaluation.csv` | Recorded sales (M5 competition), for running `sales/` again | no, see below |

The answers of the language models are in [`exams/answers/`](../exams/answers).

## `tool_problems.json`

Four lists of problems: `guarantee_1` and `guarantee_2` (40 each, two tools), `tools_2` (60) and `tools_6` (40). For each problem:

- `chance` [tool, quality, reading]: chance of each of nine readings when the tool is bad (0) or good (1)
- `reward` [tool, reading]: what each reading is worth, less the price of the tool
- `switch` [tool]: chance that the quality changes between two steps (0, 0.03 or 0.1)
- `start` [tool]: chance that the tool is good at the first step

**How they were drawn.** Each tool behaves like one of two real sources of information: the better one while it is good, the worse one while it is bad. How much the sources helped was measured with a language model in an earlier study of mine, which is not published yet. Only the tables above are derived from it; the recorded readings are not included. The price is drawn between 40 and 110. Problems in which even an agent that sees every quality would earn less than 200 were drawn again.

## `stock_models.json`

For each of 903 products, two laws of weekly demand (a low and a high regime, in lots of a quarter of the average week, at most 10 lots) and the weekly chances `rise` and `fall` of moving between them. They were fitted to the recorded sales described below, to products that sell at least five units a day. The sales themselves are not included. With the sales file, `python -m sales.run stock-models` fits them again and compares.

## Recorded sales

The M5 file holds daily sales of 3,049 items in 10 stores of three American states. It is free, but its rules do not allow passing it on, so it is not here. To get it:

1. Make a free account at [kaggle.com](https://www.kaggle.com) and accept the rules of the [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition. They allow non-commercial and academic use.
2. Download `sales_train_evaluation.csv` from its data page and put it into this folder.

The first run reads it and keeps a smaller copy, `m5.npz`. The first run with recorded reports also trains the forecaster and keeps its forecasts, `forecast.npy`. Git ignores all three files.
