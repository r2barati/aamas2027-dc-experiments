# When Should Autonomous Agents Pay for Additional Information and Computation?

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](requirements.txt)

Code, logs and results behind the experiments of my AAMAS 2027 Doctoral Consortium paper, *When is it worth learning to buy support?*

**Reza Barati** — Toronto Metropolitan University · [Homepage](https://r2barati.github.io/) · [OpenReview submission](https://openreview.net/forum?id=kSpP6J6EX6)

## Results at a glance

How well headroom, known before training, ranked problems by the gain a trained agent then achieved (rank correlation, with 95% intervals where the paper reports them):

| Study | Headroom used | Ranking |
|---|---|---|
| Stock control (480 problems, solved exactly) | exact | 0.88 [0.83, 0.92] |
| Machine upkeep (100 problems) | exact | 0.93 |
| Simulated tools (100 problems) | guaranteed from logs | 0.72 [0.56, 0.84] |
| Simulated tools (100 problems) | fitted to logs | 0.85 [0.74, 0.92] |
| Exam questions, five language models (300 problems) | fitted to logs | 0.39 [0.23, 0.54] |

The guaranteed bound was never too low in 240 problems whose answer is known, and agents sharing one tool at the bound's prices reached 79% of the headroom. [`RESULTS.md`](RESULTS.md) gives every prediction made before these tests, the missed ones included, and `python audit.py` recomputes the paper's Table 1 and Section 4 from the result files.

## The question

An agent can often pay for help before it acts: a report on demand, an inspection of a machine, the answer of another model. It could follow a *plan*, which fixes in advance when to pay. Or it could learn to *adapt*: to decide from what it has seen so far. Training such an agent costs time and data, and it often gains nothing. Can we know beforehand?

**Headroom** is the most that adapting can add to the best plan:

> headroom = return of the best possible agent that decides from its own history − return of the best plan

If headroom is small, no training can help much. The experiments ask three things:

1. Can recorded data (*logs*) put a limit on headroom that holds with a chosen probability?
2. Does headroom, known before training, foretell how much a trained agent then gains?
3. Can the same calculation help many agents that share one tool?

**Words used throughout.** A *tool* is anything the agent can pay for. A *reading* is what the tool shows. An *episode* is one run of a problem, for instance 20 weeks. A *selector* is an agent trained to decide when to pay. The *gain* is its return minus that of the best plan, on new episodes. *Seeing everything* means that the hidden state, such as the current quality of each tool, is known at every step.

## What each folder shows

| Folder | What it tests | Main result |
|---|---|---|
| [`guarantee/`](guarantee) | A bound on headroom from logs alone, with its proof | Never too low in 240 problems whose answer is known. A model simply fitted to 100 episodes was too low in 52 of 120 |
| [`tools/`](tools) | 100 problems with 2 or 6 simulated tools | The guaranteed bound foretells where selectors gain (rank correlation 0.72). It also shows where not to train |
| [`stock/`](stock) | 480 stock problems, small enough to solve exactly | Exact headroom foretells the gains closely (0.88) |
| [`machine/`](machine) | 100 problems with a machine that wears out unseen | The same (0.93). Cheaper forecasts fail here |
| [`exams/`](exams) | Five real language models as paid tools for exam questions, 300 problems | Headroom foretells the gains only loosely (0.39) |
| [`sales/`](sales) | Recorded sales of 1,584 and 608 products | The forecast works while its model stays right. Where reports err for weeks, trusting the model gains nothing |
| [`shared_analyst/`](shared_analyst) | 10 or 30 agents share one analyst, 48 problems | Agents that decide alone at the right prices reach 79% of the headroom |

[`RESULTS.md`](RESULTS.md) lists every prediction made before these tests, **the missed ones included**, and what was corrected on the way. Each folder has its own README with set-up, limits and columns of the result files.

## Run it

You need Python 3.13 and a C compiler (`gcc`). Everything runs on an ordinary computer, without a graphics card.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

| Command | What it does | Time |
|---|---|---|
| `python audit.py` | Recomputes each number of Table 1 and Section 4 from the result files and compares it with the paper | seconds |
| `python figure.py` | Draws Figure 1 | seconds |
| `python predictions.py` | Prints the tables of `RESULTS.md` | 1 minute |
| `python quick_check.py` | Runs a few problems of each study again and compares them with the saved results | 5 minutes |
| `python -m stock.run report` | The full tables of one study. The same for `guarantee`, `tools`, `machine`, `exams`, `sales` and `shared_analyst` | seconds |
| `python -m stock.run test` | Runs a whole study again (minutes to an hour). `python -m stock.run --help` shows the choices | see each folder |

Runs use four processes; set `WORKERS=8` to use eight. New tables are written next to the old ones as `*_rerun.csv` and never replace them.

**What needs extra files.** Only two things: running `sales/` again needs the public M5 sales file, and asking the language models again needs their model files. Both are free: see [`data/README.md`](data/README.md) and [`exams/README.md`](exams/README.md). All reports, the audit and the figure work without them.

**Seeds.** Every random draw has a fixed seed. The first seed of each study is a constant at the top of its `run.py`; the seeds for logs, training and test are derived from it and never overlap. On the same computer, repeated runs give the same numbers to at least nine digits. Two things can differ elsewhere: the selectors in `stock/` pay for their *measured* computing time (at most 0.01 points), and another processor may round the last digits differently.

## From the paper to the files

| Paper | Files | Command |
|---|---|---|
| Table 1, Stock, exact | `stock/results/exact.csv` | `python -m stock.run report` |
| Table 1, Stock, guaranteed (10,000 episodes) and approximate (1,000 episodes) | `stock/results/from_logs.csv` | `python -m stock.run report` |
| Table 1, Machine | `machine/results/machine.csv` | `python -m machine.run report` |
| Table 1, Tools, guaranteed and fitted | `tools/results/tools.csv` | `python -m tools.run report` |
| Table 1, Exams | `exams/results/` | `python -m exams.run report` |
| Eq. 2 and "The guarantee holds" | [`guarantee/GUARANTEE.md`](guarantee/GUARANTEE.md), `guarantee/results/two_tools.csv`, `tools/results/tools.csv` | `python -m guarantee.run report` |
| "Headroom foretells what training gains" | `tools/results/tools.csv`, `stock/results/from_logs.csv` | `python -m tools.run report` |
| "With language models it does so loosely" | `exams/results/` | `python -m exams.run report` |
| "The forecast is only as good as its model" | `sales/results/` | `python -m sales.run report` |
| "Prices coordinate agents that share a tool" | `shared_analyst/results/shared.csv` | `python -m shared_analyst.run report` |
| Figure 1 | all of the above | `python figure.py` |

`audit.py` checks 70 values. **One differs, by rounding:** the paper gives the interval of the gain in the exams' highest third as [1.1, 3.2]. Its lower end is 1.045, so it should read [1.0, 3.2]. Nothing else changes.

**Not covered.** The four completed studies and the five pilots of Section 2 are not part of this repository.

## Limits

- Tools, machine and stock are simulated. Only the exam answers and the sales are recorded.
- The guarantee needs tools that are independent of each other, and logs that record the quality and the reading of *every* tool, used or not. Such logs are rare.
- With few logs the guaranteed bound is far too high to be of use. The approximate bound is much closer but has no proof.
- Headroom limits the gain only if the model is right. On recorded sales it was not quite right, and a selector gained more than the model thought possible.
- Predictions were written down before each test, with the one exception named in the paper. This repository states them but cannot prove when they were written.

## Use of AI

The code and experiments are Reza Barati's own. Claude (Anthropic) was used to assist with the analysis and some experiment design and testing, with all work completed, audited, tested, and verified by the author.

## Citation

If this work is useful to you, please cite the paper:

```bibtex
@inproceedings{barati2027when,
  author    = {Reza Barati},
  title     = {When Should Autonomous Agents Pay for Additional Information and Computation?},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027), Doctoral Consortium},
  year      = {2027},
  url       = {https://openreview.net/forum?id=kSpP6J6EX6}
}
```

## Licence

[MIT](LICENSE), © 2026 Reza Barati. The recorded sales and exam questions belong to their owners and are not included.
