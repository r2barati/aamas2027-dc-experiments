# Predictions and results

Each study began with written predictions. The tables below give every prediction about the tests in this repository, and what came out. `python predictions.py` prints them from the result files.

"Gain" is the return of the trained selector minus that of the best plan, on new episodes. "±" is 1.96 standard errors, and square brackets are 95% intervals. Points are percent of what seeing everything earns (tools), of the return without reports (stock, sales, shared analyst), or of what the machine would earn if it never wore out. In exams they are net right answers in 100 questions.

**All studies were run again in full from the code in this repository.** The results were the same; only the selectors in `stock/`, which pay for their measured computing time, moved by less than 0.001 points.

**In short.** Five predictions of the tests below were missed, and each taught something:

- *Stock:* headroom ranked the gains at 0.88, not at 0.9 or more. More than half of these problems have almost no headroom, so their order is mostly chance.
- *Guarantee:* from logs alone, the bound shows less than predicted. It is safe but loose.
- *Sales, first forecast:* the products with most headroom did not gain more than those with least. The model was fitted once and went out of date. Fitted again before every 20 weeks, it held.
- *Sales, recorded reports (two misses):* the learned selector was not better than a planner that is told how reports err. So learning found the fault of the model, but a repaired model does as well.

### Guarantee (120 problems with two tools, then 120 new ones)

| Prediction | Outcome | |
|---|---|---|
| First test: guaranteed ceiling below V* in at most 6 of 120, for 100, 1,000 and 10,000 episodes | 0, 0, 0 | met |
| New problems: guaranteed ceiling below V* in at most 6 of 120, for 100, 1,000 and 10,000 episodes | 0, 0, 0 | met |
| Ceiling of the fitted model below V* in at least 10 of 120 with 100 episodes | 52 | met |
| Share of what no agent can reach, compared with seeing every quality, that is proved: under 10%, at least a third, at least two thirds for the three sizes of logs | 1%, 44%, 78% if the value of seeing is known; 0%, 16%, 62% from logs alone | **missed** |

### Simulated tools (100 problems)

| Prediction | Outcome | |
|---|---|---|
| Bound below the true headroom in at most 5% | 0, 0, 0 of 60 | met |
| Two tools: rank correlation of the bound with the gain at least 0.6, interval above 0.3 | 0.65 [0.41, 0.82] | met |
| Six tools: rank correlation of the bound with the gain at least 0.6, interval above 0.3 | 0.84 [0.64, 0.94] | met |
| Ahead of every cheaper forecast beyond chance | closest: hindsight, ahead by [0.03, 0.27] | met |
| Lowest third by the bound gains less than 2 points, highest third at least five times as much | 0.3, 4.6, 32.3 | met |

### Stock, known model (480 problems)

| Prediction | Outcome | |
|---|---|---|
| Rank correlation of headroom with the gain at least 0.9 | 0.88 | **missed** |
| Headroom of 1 or more: gain above zero in 90% of problems, and at least half the headroom in 80% | 100% and 100% of 36 | met |
| Headroom below 0.5: no gain reliably above 0.5 | 0 of 383 | met |
| Low costs: headroom below 0.5 in at least 90% | 100% of 240 | met |
| The selector does not beat a tuned "buy when unsure" rule: difference within 0.1 | +0.009 ± 0.007 | met |
| Headroom less the gain of the best agent at most 0.1 on median | 0.000 | met |

### Stock, from logs alone (the same 480 problems)

| Prediction | Outcome | |
|---|---|---|
| Guaranteed bound below exact headroom in at most 5%, for the three sizes of logs | 0, 0, 0 of 480 | met |
| Guaranteed bound, 10,000 episodes: rank correlation at least 0.6, interval above 0.4 | 0.74 [0.67, 0.80] | met |
| Guaranteed bound no better than the best cheaper forecast (one report) at any size | worse at each: differences [-0.19, -0.07], [-0.16, -0.04], [-0.13, -0.01] | met |
| Approximate bound, 1,000 episodes: at least 0.8 and better than every cheaper forecast | 0.87, ahead by [0.02, 0.12] | met |
| Approximate bound, 100 episodes: at least 0.8 | 0.85 | met |
| Approximate bound too low in at most 10% at each size | 10, 12, 18 of 480 | met |
| Lowest third by the approximate bound gains less than 0.05, highest at least ten times as much | 0.00, 0.05, 0.59 | met |

### Machine (100 problems)

| Prediction | Outcome | |
|---|---|---|
| Rank correlation of headroom with the gain at least 0.7 | 0.93 | met |
| Headroom of 0.5 or more: gain above zero in 75% of problems, 60% of the headroom reached | 95%, 77% | met |
| Headroom below 0.1: no gain above 0.2 | largest lower limit 0.02 | met |
| More training helps where headroom is 0.5 or more, and by less than 0.1 where it is below 0.1 | +0.29 ± 0.08; +0.08 ± 0.15 | met |
| The selector is at least as good as a tuned rule on the belief, where headroom is 0.5 or more | +0.20 ± 0.08 | met |

### Exams with language models (300 problems)

| Prediction | Outcome | |
|---|---|---|
| New questions of the same exam: rank correlation at least 0.25, interval above 0 | 0.42 [0.19, 0.55] | met |
| The medical exam: rank correlation at least 0.2, interval above 0 | 0.33 [0.18, 0.45] | met |
| Both: rank correlation at least 0.3, interval above 0.1 | 0.39 [0.23, 0.54] | met |
| Ahead of every cheaper forecast beyond chance | closest: hindsight, ahead by [0.07, 0.40] | met |
| Lowest third gains less than 0.5; highest third gains | -0.25; 2.18 (interval: `python -m exams.run report`) | met |

### Sales, first forecast, never refitted (883 products)

| Prediction | Outcome | |
|---|---|---|
| The agent beats the best plan | 0.33 [0.13, 0.50] | met |
| Highest third by headroom gains more than the lowest | by [-0.32, 0.70] | **missed** |
| Gain divided by headroom, on average between 0.5 and 2 | 0.58 | met |

### Sales, simulated reports, refitted (1,584 products chosen anew: the exception named in the paper)

| Prediction | Outcome | |
|---|---|---|
| Highest third by headroom gains more than the lowest | by [0.69, 1.10] | met |
| One more point of headroom brings 0.6 to 1.4 points of gain (a line through the thirds) | 0.93 | met |

### Sales, recorded reports (608 products)

| Prediction | Outcome | |
|---|---|---|
| The learned selector beats the planner that trusts the model | 0.30 [0.15, 0.46] | met |
| It beats the best plan | 0.39 [0.24, 0.55] | met |
| It beats a correction by one number for each report | 0.25 [0.10, 0.41] | met |
| Buying recorded reports pays | 1.22 [0.94, 1.52] | met |
| Third with most headroom: its lead over the plan is positive, and above that of the trusting planner | 0.59 [0.19, 1.01] against -0.05 [-0.49, 0.41] | met |
| It also beats a planner told that errors last | -0.03 [-0.23, 0.18] | **missed** |
| That planner beats the one that trusts the model | 0.33 [0.13, 0.53] | met |
| It closes less than two thirds of the gap to the learned selector | 109% | **missed** |

### Shared analyst (48 problems)

| Prediction | Outcome | |
|---|---|---|
| No way of deciding beats the ceiling, beyond chance | 1 of 192 comparisons | met |
| The coordinator reaches at least 80% of the headroom | 92% | met |
| Prices reach at least 65%, and more than selfish agents | 79% against 53% | met |
| Prices help more when reports are scarcer | by 38 points (30 agents, 1 report) and 15 (10 agents, 3 reports) | met |
| Rank correlation of headroom with the gain under prices at least 0.8 | 0.97 | met |

## What was corrected on the way

- **A leak in the simulated reports on sales.** They first judged a week partly by that week's own sales, which made gains look larger. In the test reported here, each report is drawn from the exact chance of the high regime.
- **Products chosen with later weeks in view.** The first choice of products for this test used all recorded weeks, the test weeks included. The products were then chosen again from the first 177 weeks alone, which gives the 1,584 used here. This happened after the first results were known. It is the exception that the paper names.
- **Plans that were too weak.** A second, harder search found better plans in 31 of the 100 machine problems, by at most 0.91 points. A weak plan makes headroom and gain look larger by the same amount. The results here use the better plans; the first ones are in the column `plan_first_search`.
- **Wrong answers that agree.** The first model of the language models' answers took their errors as unrelated. In truth they often pick the same wrong letter. This was found on topics used for development, before the test.
- **Intervals.** Those for exams draw problems and topics together; drawing topics alone gave intervals that were too narrow. In stock, the interval for the difference in Table 1 draws single problems. Drawing products, each with its four problems, gives [0.02, 0.12] instead of [0.03, 0.11].

## Read with care

- **One interval in the paper is rounded wrongly.** The gain in the exams' highest third has the interval [1.0, 3.2], not [1.1, 3.2]: its lower end is 1.045.
- "The rest, nothing" (exams) is slightly kind: in the lowest third the selectors lost a little, −0.25 [−0.45, −0.07].
- With recorded reports the learned selector gains *more* than the headroom of its model. With a wrong model, headroom is a forecast and not a limit.
- In the exams, problems were drawn so that small, middle and large headroom are equally common. Another mix would give another rank correlation.
- Further side tests are not in the paper and not in this repository. Some of their predictions were met, others missed.
