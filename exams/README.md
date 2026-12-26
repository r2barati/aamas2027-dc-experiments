# Exams

**Question.** Does headroom still foretell the gain when the tools are real language models?

**Set-up.** The agent must answer multiple-choice exam questions. It may buy the answers of small language models one after another, then gives a letter or no answer. A right letter earns 1 point, a wrong one costs a penalty. Each problem draws two to five of the models, their prices and the penalty. The best plan is a fixed set of models to ask. Headroom comes from questions on 27 topics; gains are measured on questions that were not in these logs, on 18 other topics and 16 medical subjects. Points are net right answers in 100 questions.

**Results** (300 problems)

| Third by headroom | Headroom | Gain of the selector |
|---|---|---|
| lowest | 0.02 | −0.25 [−0.45, −0.07] |
| middle | 0.83 | −0.41 [−1.12, 0.26] |
| highest | 3.43 | 2.18 [1.05, 3.22] |

The rank correlation is 0.39 [0.23, 0.54]; the best cheaper forecast reaches 0.15.

**Limits.** The order is loose. A little headroom is not worth training for here. Problems were drawn so that small, middle and large headroom are equally common; another mix would give another correlation. The models are small, and one of them, `qwenmath`, usually gives the four letters together only 0.1% of its chance: its "answer" is the most likely of the four, not what it would write.

## Files

`run.py` entry point · `answers/` the recorded answers · `answers.py` reads them · `model.py` how the answers of the models go together, and the exact solution · `agents.py` the agents · `ask_models.py` asks the models again · `results/`

```bash
python -m exams.run report
python -m exams.run test --problems 3     # three problems, seconds
python -m exams.run test                  # all 300, a few minutes
```

**Seeds:** 73,500,000 for the problems; the split of the topics has its own seed in `answers.py`.

**Columns of `problems.csv`:** `tools`, `prices`, `penalty` the problem; `best_fixed_set` the best plan; `headroom`; `hindsight`, `one_purchase`, `uncertainty`, `average_price` cheaper forecasts. **Of `gains_by_topic.csv`:** the return of the `plan` on each topic, and the gains over it: `gain_trained` (the selector), `gain_planner` (follows the fitted model), `gain_fixed_order` (asks in a fixed order until sure), `gain_from_scratch` (120 logged questions, no help from the model). The columns of `answers/` are explained in `answers.py`.

## Asking the models again

This is not needed for any result: the answers are recorded. It is free and runs on an ordinary computer, but about 20,000 questions take many hours.

1. `pip install pyarrow==27.0.0 llama-cpp-python==0.3.38`
2. Put these files into one folder. The models are public on [huggingface.co](https://huggingface.co); each has its own licence.

| File | SHA-256 |
|---|---|
| `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370` |
| `Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf` | `9614a50f03c897028920ca0dc4365da570bf587f9ee7768261216fe370b37e8e` |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83` |
| `SmolLM2-1.7B-Instruct-Q4_K_M.gguf` | `77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7` |
| `gemma-2-2b-it-Q4_K_M.gguf` | `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787` |
| `mmlu_test.parquet` | MMLU, test part (Hendrycks et al., 2021), MIT licence |
| `medmcqa_validation.parquet` | MedMCQA, validation part (Pal et al., 2022), Apache 2.0 licence |

3. `python -m exams.ask_models <folder> qwen first`

The chat format of `llama` puts the day's date into the prompt, which changes some of its answers a little. `ask_models.py` sets the dates on which the recorded answers were given.
