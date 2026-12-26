# The guarantee: statement and proof

The paper gives a bound on *headroom*, the most that adapting can add to the best plan fixed in advance. The bound comes from logs alone and holds with a chosen probability. This note states the result (Eq. 2 of the paper is Corollary 2b), proves it, and says what it needs. The code is in [`bound.py`](bound.py). [`checks.py`](checks.py) tests every step numerically; such checks can find an error, but they do not replace the proof.

**Contents:** [setting and assumptions](#setting) · [step 1, a set of models that contains the truth](#step-1-a-set-of-models-that-contains-the-truth) · [step 2, a ceiling for each model](#step-2-a-ceiling-for-each-model-at-any-charges) · [step 3, one number for all models in the set](#step-3-one-number-that-covers-every-model-in-the-set) · [results](#results) · [tools that fail together](#tools-that-fail-together) · [when no model is right](#when-no-model-in-the-family-is-right) · [few logs](#how-few-logs-are-enough) · [limits](#limits)

## Setting

- There are *K* tools and *T* steps. At each step a tool is good (1) or bad (0). Tool *k* recovers with rate *u_k*, breaks with rate *d_k*, and starts good with chance *π_k*.
- Using tool *k* gives a *reading* *y*, one of *Y* levels, with law *f_k(· | quality)*, and a reward *r_k(y)*.
- An agent uses at most one tool per step and sees only the readings it bought. *V\*(θ)* is the most that such an agent can earn on average when the true model is *θ = (f, u, d, π)*.
- *V_S(θ)* is the average return of an agent that is told every quality before each step and uses the best tool, or none.
- A *plan* names a tool, or none, for each step in advance. *P* is the average return of the best plan. **Headroom is *V\* − P*.**
- *θ* is unknown. There are *N* logged episodes. They record the quality and the reading of every tool at every step, used or not.

**The assumptions.** Each is needed. For each, `python -m guarantee.assumptions` works out a small case in which an agent passes the ceiling once the assumption is dropped.

| | Assumption | Used in |
|---|---|---|
| A1 | Tools are independent of each other | Step 2, part 3. Weakened in Theorem 2 |
| A2 | At most one tool is used per step | Step 2, part 1 |
| A3 | The agent sees only the readings it bought | Step 2, part 3; step 3, item 2 |
| A4 | Quality is good or bad and switches at fixed rates. The rates do not depend on the past, nor on which tools are used: using a tool only reveals its reading | Step 1, switching rates and start; step 3, item 1. Weakened in Corollary 4 |
| A5 | The logs and the future follow the same *θ* | All results |
| A6 | Logged episodes are independent of each other | Step 1; Corollaries 1b and 2b |
| A7 | Quality and reading of every tool are on record in every logged episode | Step 1; Corollaries 1b and 2b |
| A8 | A reading fixes its reward, the reward levels are known beforehand, and there are finitely many readings | Step 1, mean rewards; step 3, item 3 |

## Step 1. A set of models that contains the truth

Every unknown gets an interval, each with error *δ′ = δ / (K(2Y + 5))*.

| Unknown | Interval | Why it is valid |
|---|---|---|
| Each chance *f_k(y \| s)* | Clopper–Pearson | Given all qualities, the readings taken at quality *s* are independent draws from *f_k(· \| s)*, and their number is fixed |
| Mean reward at each quality | Betting against each possible mean | See "the bets" |
| Rates *u_k* and *d_k* | Beta mixture with Ville's inequality | How often a tool is seen bad depends on how it switched. So the number of trials is random, and an interval for a fixed number is not valid |
| Start *π_k* | Clopper–Pearson | *N* independent starts (A6) |

**Readings and mean rewards.** Let *S* be all qualities of all tools in all episodes. Given *S*, the number of readings of tool *k* taken at quality *s* is fixed. The readings are independent draws from *f_k(· | s)*: within an episode by the setting, across episodes by A6. So the interval misses with probability at most *δ′* given *S*, for every *S*, and hence also on average. Without any reading the interval is everything.

**The bets.** Rescale rewards to [0, 1]. The levels are known (A8), so the end points are too. To test a mean *m* from below, take 11 stakes *B* between 0.02 and 0.9, fixed beforehand. Set *λ = B / max(m, ½)*, and average the products *∏ᵢ (1 + λ(xᵢ − m))* over the stakes.
- *No factor is negative.* *xᵢ ≥ 0* and *λm ≤ B ≤ 0.9*, so every factor is at least 0.1.
- *The mean is 1.* At the true mean, given *S*, each factor has mean 1 and the factors are independent. *λ* depends on *m* only, not on the data. The average is looked at once, after all readings, so Markov's inequality is enough: it reaches *2/δ′* with probability at most *δ′/2*. The other side is the mirror image.
- *The end of the interval.* Each factor falls as *m* grows: for *m ≤ ½*, *λ* is constant; above, the factor is *1 + B(xᵢ/m − 1)*. So the rejected means form one stretch from 0 upwards. The code returns a rejected point, which can only widen the interval.

**Switching rates.** Put all episodes in a row (A6). Each time tool *k* is seen bad, it recovers with chance *u_k*, whatever came before. Take a beta mixture of likelihoods, divided by the likelihood at the true *u_k*. It starts at 1 and stays 1 on average (a positive martingale). By Ville's inequality it ever reaches *1/δ′* with probability at most *δ′*, so it does not matter that the number of trials is random. The same holds for *d_k*.

The errors add up to at most *δ*. So with probability at least *1 − δ*, the set *C* of all models inside all intervals contains the true *θ*.

## Step 2. A ceiling for each model, at any charges

Fix charges *ν₁, …, ν_T ≥ 0*. For every *θ*:

> V\*(θ) ≤ U_ν(θ) = Σ_t ν_t + Σ_k W_k(ν; θ_k),

where *W_k* is the most that can be earned with tool *k* alone when each use at step *t* costs an extra *ν_t*.

*Proof.*
1. Take any agent that uses at most one tool per step. Give it *Σ ν_t* and charge *ν_t* per use. It pays at most what it was given, so its total does not fall.
2. Drop the limit of one tool per step. Every old agent is still allowed, so the best total does not fall. Rewards and charges now add up over tools.
3. *The tools separate.* Everything random about tool *j*, its qualities and its readings, is a function of its own noise, and the noises of different tools are independent (A1). Fix the noise of all tools except *k*, and the agent's own coin flips. The agent sees only readings that it bought (A3), and what the other tools show is now fixed by when they are used. So, step by step, all it knows and does is a function of the readings it has bought from tool *k*. As far as tool *k* goes, it is an agent with tool *k* alone. Fixing the other noise does not change the law of tool *k*, so the agent earns at most *W_k* from it. This holds for every value of what was fixed, and hence on average. Add up over *k*. ∎

This is the usual relaxation of weakly coupled problems. What matters here is that it holds for *every ν*, so the charges may be chosen with the same data.

## Step 3. One number that covers every model in the set

Let *W_t(b; θ)* be the value of tool *k* from step *t* on, if it is good with chance *b*. It is convex in *b*, because the value of each policy is linear in *b*. We build convex functions *Z_t* with

> Z_t(b) ≥ W_t(b; θ) for all b and all θ in C.

Start with *Z_{T+1} = 0*. Given *Z_{t+1}*:

1. **After switching.** Let *S(b)* be the largest *Z_{t+1}(b(1 − d) + (1 − b)u)* over the four corners of the intervals for *u* and *d*. The argument is linear in *(u, d)* and *Z* is convex, so the corners give the largest value over the whole rectangle. *S* is convex in *b*.
2. **Not using the tool** is worth at most *S(b)*.
3. **Using it.** For laws *f₀, f₁* the value is *Σ_y h_y(f₀(y), f₁(y)) − ν_t*, with

   > h_y = m · [ r(y) + S(b f₁(y) / m) ] and m = b f₁(y) + (1 − b) f₀(y).

   For *m = 0* set *h_y = 0*, its limit. This has the form *m · g(v/m)* with *g* convex, so it is jointly convex in *(f₀(y), f₁(y))*. We need its largest value over all laws in the box whose chances add up to 1 and whose means lie in their intervals. For **any** *α₀, α₁* and any *β₀, β₁ ≥ 0* it is at most

   > −ν_t + α₀ + α₁ + β₀ḡ₀ + β₁ḡ₁ + Σ_y max [ h_y − (α₀ + β₀ r(y)) f₀(y) − (α₁ + β₁ r(y)) f₁(y) ],

   where *ḡ₀, ḡ₁* are the upper ends for the means, and each maximum runs over one rectangle. Each is a convex function on a rectangle, so its maximum is at a corner. The code searches for multipliers that make this small; a poor search makes the bound larger, never wrong.
4. **Grid.** The larger of items 2 and 3 is computed on a grid of beliefs **that contains 0 and 1**, and replaced by its lower convex envelope. Every belief in [0, 1] lies between grid points, and there the envelope is a weighted average of grid values. *W_t* is convex and lies below the grid values, hence below any such average, hence below the envelope. So *Z_t* is convex and still above *W_t*. ∎

**A second bound.** Let the agent be told the quality of tool *k* right after each use. It may ignore this, so its value *W′_t* is at least *W_t*. After a use the belief is 0 or 1, so

> W′_t(b) = max { W′_{t+1}(b(1 − d) + (1 − b)u), (1 − b)(g₀ + W′_{t+1}(u)) + b(g₁ + W′_{t+1}(1 − d)) − ν_t },

where *g₀, g₁* are the true mean rewards at bad and good quality. *W′_t* is convex for the same reason as *W_t*. Given a convex *Z′_{t+1} ≥ W′_{t+1}* for all models in *C*, replace *W′_{t+1}* by the largest value of *Z′_{t+1}* over the four corners of the rates, and the means by their upper ends. The weights *1 − b* and *b* are not negative, so the expression does not fall. Then apply the grid step. The result is convex and at least *W′_t ≥ W_t* for every model in *C*. ∎

The second bound needs only the means of the rewards, not the laws of the readings, and is better with little data. Both bounds hold on the same event. The code runs both to the first step, takes for each the largest value over the interval of *π_k* (at one of its ends, by convexity), and keeps the smaller of the two numbers for each tool. All *K(2Y + 5)* intervals count in the error, although the second bound uses only five per tool.

## Results

> **Theorem.** Let *Ū* be the smallest value found of *Σ_t ν_t + Σ_k max_π Z_1(π)*, with *π* in its interval. With probability at least *1 − δ* over the logs, *V\*(θ) ≤ Ū* for the true model: no agent that sees only its own history can earn more than *Ū* on average.

*Proof.* If *C* contains *θ* (step 1), steps 2 and 3 hold for all charges and all multipliers tried at once, because neither involves chance. ∎

**Corollary 2 (headroom, plan known).** Let *P* be the true average return of a plan. With probability at least *1 − δ* over the logs, no agent beats this plan by more than *Ū − P* on average.

**Corollary 2b (headroom from logs alone; Eq. 2 of the paper).** *P* need not be known. Use the first fifth of the episodes to pick a plan *q*: for each step, the tool (or none) with the highest average recorded reward. The logs record every tool's reward at every step (A7), and using a tool changes nothing (A4). So what *q* would have earned in each of the other episodes can be read off.

*Given the first fifth*, *q* is fixed, and these earnings are independent draws with mean *E(q)* (A5, A6). They lie between *T · min(0, r_min)* and *T · max(0, r_max)*, where *r_min* and *r_max* are the smallest and largest reward levels, known beforehand (A8) and not read off the data. Rescaled to [0, 1], they go into the one-sided bet of step 1. It gives a number *P̲* that lies above *E(q)* with probability at most *δ₂* given the first fifth, whatever that was; so the same holds without the condition. Since *q* is a plan, *E(q) ≤ P*. Using nothing is also a plan and earns exactly 0, so *max(P̲, 0) ≤ P* on the same event. Build *C* with error *δ₁*. The errors add up:

> **V\* − P ≤ Ū − max(P̲, 0) with probability at least 1 − δ₁ − δ₂**,

although neither *V\** nor *P* is known. The code uses *δ₁* = 4% and *δ₂* = 1% (`headroom_bound`). ∎

The bound holds for each problem and any number of episodes. If it is small, no selector can gain much, whatever it is trained on. If it is large, nothing follows with certainty; how well it then ranks problems is a question for experiments ([`tools/`](../tools)).

**Corollary 1 (what stays out of reach).** On the event of step 1, at least *V_S − Ū* of what an agent earns that sees every quality is out of reach for any agent that sees only its history. If *V_S* is unknown, a lower bound over *C* can replace it, at no further cost in error (`floor_from_boxes`).

*This floor assumes that each tool earns on average at least as much when good as when bad.* Take the lower ends of the means (for good quality, the larger of the two lower ends), of the starting chance and of *u_k*, and the upper end of *d_k*; if *u + d > 1*, lower *u* to *1 − d*. Under the assumption, each true mean is at least the one used. The chance of being good at the next step, *p(1 − d) + (1 − p)u*, falls with *d*, rises with *u*, and rises with *p* once *u + d ≤ 1*. So, step by step, each true chance is at least the one used. The best reward given the qualities rises when a tool goes from bad to good, so its average over independent tools rises with every chance. Hence the computed value is at most *V_S*. Without the assumption it can be too high, as the checks show. All 520 tools in `data/tool_problems.json` meet it. Neither the theorem nor Corollary 2b needs it. ∎

**Corollary 1b (a measured floor).** The logs also show directly what seeing would earn. Use the first fifth of the episodes to pick, for each combination of qualities, the tool (or none) with the highest recorded reward. This rule is fixed before the other episodes are looked at. As in Corollary 2b, what it would have earned in them gives a floor for its mean, which is at most *V_S*. With error *δ₁* for *C* and *δ₂* for the floor, *V_S − V\* ≥ floor − Ū* with probability at least *1 − δ₁ − δ₂*. ∎

**Is headroom well defined?** (i) *P* is the largest of finitely many numbers, so it exists, and headroom does not depend on which best plan is picked. (ii) A plan is an agent that ignores its readings, so headroom is never negative. (iii) If every reward and price is multiplied by *a > 0*, so is headroom; a payment that every agent receives whatever it does leaves it unchanged. So headroom ranks problems only after a common unit is chosen. (iv) If the search for the best plan misses it, *P* is too low and headroom too high. The error goes one way only.

**Stock.** Step 3 also covers problems with a visible physical state whose response to each reading is known, such as stock. *Z* then depends on the state as well, and the largest value over laws is taken after the action is chosen, which can only raise the bound. Corollary 2b carries over: the plan *and* the order rule are fitted to the first fifth of the logs and replayed on the rest. Demand, regime and reports are on record and no agent changes them, so the replay shows what this fixed rule would have earned. It is one of the agents that follow a plan, so its average is at most *P* ([`stock/bound.py`](../stock/bound.py)).

## Tools that fail together

The theorem needs independent tools. That fails when one cause hits several tools, such as an outage. A fitted model that assumes independence then gives a wrong ceiling, however many logs there are. The paper does not use the following extension; its code is in [`shared_causes.py`](shared_causes.py).

> **Theorem 2 (recorded common causes).** After the action of every step an event of one of several kinds *c* happens, independently of the past, with unknown chances *w*. It drives the switch to the next step. Given the kinds of all events, the tools switch independently of each other, tool *k* with rates *u_k(c), d_k(c)*. The logs record the kind of every event; the agent does not see it. Let *W_k(ν; θ)* be the most that can be earned with tool *k* alone, at charges *ν*, by an agent that **is told every event so far**. Then *V\*(θ) ≤ Σ_t ν_t + Σ_k W_k(ν; θ)* for every *ν ≥ 0*. With intervals for every rate, chance and law, total error *δ*, the largest value of the right side over the box is a valid ceiling with probability at least *1 − δ*.

*Proof.*
1. Tell the agent every event as it happens. It may ignore this, so its best total does not fall. As in step 2, give out *Σ ν_t*, charge *ν_t* per use, and drop the limit of one use per step.
2. *The tools separate, with the events left random.* Everything random about tool *j* is a function of the events and of its own noise. The noises are independent of each other and of the events. Fix the noise of all tools except *k*, and the agent's own coin flips, **but not the events**. What the other tools show up to step *t* is then fixed by when they are used and by the events so far. So all the agent knows and does at step *t* is a function of the events before *t* and of the readings it has bought from tool *k*. Using a tool changes neither qualities nor events (A4). As far as tool *k* goes, this is an agent with tool *k* alone that is told every event so far, which is exactly the agent in the definition of *W_k*. What was fixed is independent of the events and of tool *k*'s noise, so their laws are unchanged. Average over what was fixed, and add up over *k*.

   *The events may not be fixed as well.* That would bound tool *k* by an agent that knows the events to come, which can be worth more than *W_k*. Example: a first look at a tool costs 2.5 more than it earns; then, half of the time, an event scrambles the tool and the look was useless. Whoever knows only the past gains nothing by looking. Whoever knows the future looks only when it helps, and gains 1.25.
3. *Largest value over the set.* Events are independent of the past, so what matters for tool *k* is still its belief alone. The value after a step at belief *b* is *Σ_c w_c Z(b(1 − d_k(c)) + (1 − b)u_k(c))*. For each *c* the largest value over the rectangle of rates is at a corner and convex in *b*, as before. For given *b* the sum is linear in *w*. Its largest value over the box of *w* with *Σ w = 1* is reached by giving each kind its lower end and the rest to the best kinds, each up to its upper end. A maximum of convex functions with weights that are not negative is convex, so step 3 goes through unchanged. ∎

The agent in the bound knows the events, the real one does not. The more the events reveal, the looser the ceiling. Causes that nobody recorded, and events that depend on the past, are not covered.

## When no model in the family is right

Fix one model *θ*, known and not estimated. To each history of purchases and readings it assigns a belief by Bayes' rule. If *θ* calls a reading impossible, Bayes' rule says nothing; for such readings **fix any rule beforehand**, for instance "keep the belief from before the reading". So every history *h* has a belief *b(h)*, and with it *θ*'s chances for the next reading of every tool. Say that the truth is **within ε of θ** if, after every history and for every tool, the true chances of the next reading differ from these by at most *ε* in total variation (half the sum of the absolute differences). This allows any dependence between tools, any memory and any drift, as long as the next reading is predicted that well.

> **Corollary 4 (a slightly wrong model).** Let *V_t(b)* be the best value under *θ* from step *t* on at belief *b*, *D_t* the difference between its largest and smallest value over *b* (*D_{T+1} = 0*), and *R* the largest distance between two rewards of the same tool. If the truth is within *ε* of *θ*, then for every agent that sees only its history
>
> V_true ≤ V\*(θ) + ε Σ_t (R + D_{t+1}) ≤ U_ν(θ) + ε Σ_t (R + D_{t+1}),
>
> where *U_ν(θ)* is the ceiling of step 2 for this *θ*, at any charges *ν ≥ 0*.

*Proof.* Let *G_t(h)* be what an agent earns from step *t* on, after history *h*, under the truth. Claim: *G_t(h) ≤ V_t(b(h)) + ε Σ_{s≥t} (R + D_{s+1})*. It holds after the last step. Suppose it holds for *t + 1*. If the agent buys nothing, nothing is read, the belief moves as under *θ*, and the claim follows. If it buys from tool *k*, then *G_t(h) ≤ E_true[φ(y)] + ε Σ_{s>t} (R + D_{s+1})* with *φ(y) = r(y) + V_{t+1}(b(h, y))*. Whatever belief the rule assigns to a reading that *θ* calls impossible, *V_{t+1}* there lies between its smallest and largest value. So *φ* varies by at most *R + D_{t+1}* over **all** *y*. Changing the chances of *y* by at most *ε* in total variation changes the mean of *φ* by at most *ε* times that. Under *θ*, readings called impossible have weight zero, so the mean of *φ* is the value of buying from tool *k* at belief *b(h)*, which is at most *V_t(b(h))*. ∎

*The ceiling Ū from logs may not take the place of U_ν(θ).* If no model of the family is right, step 1 no longer says that any particular *θ* lies in *C*, and the theorem says nothing about *Ū*. The corollary is about one given model. Also, *ε* is not known; it can only be judged from logs.

## How few logs are enough?

The guaranteed ceiling shows little with few logs. Part of that lies in the data, not in the method.

> **Proposition 3 (what no method can show).** Let a method turn logs into a number that is at most *M(θ) = V_S(θ) − V\*(θ)* with probability at least 95%, for every model in the family. Let *θ′* be any rival to the true *θ*, and let *β* be the power, under *θ*, of the best 5% test of *θ′*. Then under *θ* the method's number is at most *M(θ′)* with probability at least *1 − β*.

*Proof.* "Reject *θ′* when the number exceeds *M(θ′)*" is a test of *θ′* with error at most 5%. By the Neyman–Pearson lemma it rejects under *θ* with probability at most *β*. ∎

**A sharper bound without a proof for few logs.** The *approximate* bound of the paper is the largest headroom among all models whose log-likelihood is within *1.645²/2* of the best fit ([`stock/likelihood.py`](../stock/likelihood.py)). By Wilks's theorem this is right about 95% of the time with many logs. It is **not** a guarantee for few logs, and the search may miss the largest value. Its error rate is measured in tests: in stock, 12 of 480 were too low with 1,000 episodes.

## Limits

- **It trusts the family.** If the tools fail together, step 2 breaks, and no amount of data repairs that. Theorem 2 covers common causes that are on record, not hidden ones.
- **It needs complete logs**, in which the quality of every tool became known afterwards, for example through audits.
- **It is cautious.** The bound lets every step and belief meet a different model of the set. So with finite data it lies above the smallest valid ceiling over *C*.
- **Its parts are standard:** Lagrangian relaxation, confidence sets and convex duality. What the paper adds is their combination into a ceiling for buying support that survives the estimation of the model.
