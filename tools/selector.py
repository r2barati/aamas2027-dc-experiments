"""The trained selector: it learns from logged episodes when a tool is worth its price.

The logs hold every tool's reading at every step, so each option can be tried on the same episode.
Two rounds. In the first, only the reward of the next use counts. In the second, the first selector
acts afterwards, so an option is also credited with what it makes possible later. Boosted trees
predict what each tool adds over using none.
"""

import lightgbm as lgb
import numpy as np

from tools.simulator import STEPS, AgentState, play

TREES = 60
SETTINGS = dict(
    objective="regression",
    num_leaves=15,
    learning_rate=0.1,
    min_data_in_leaf=100,
    num_threads=1,
    verbosity=-1,
    seed=0,
)


def train_selector(logs, count, seed):
    """Trains on the first `count` logged episodes, half of them for each round."""
    rule, tools = None, logs.problem.tools
    for part in range(2):
        episodes = logs.part(part * count // 2, (part + 1) * count // 2)
        n = episodes.count
        branches = episodes.repeated(tools + 1)
        random = np.random.default_rng(seed + part)
        state = AgentState(n, logs.problem)
        option = np.repeat(np.arange(tools + 1), n)
        wander = random.random(n) < 0.5  # half of the agents act at random, to visit more situations
        inputs, targets = [], []
        for t in range(STEPS):
            inputs.append(state.features())
            if rule is None:
                value = branches.reward[np.arange(branches.count), t, np.maximum(option - 1, 0)] * (
                    option > 0
                )
            else:
                value = play(branches, rule, state.repeated(tools + 1), t, option)
            value = value.reshape(tools + 1, n)
            targets.append((value[1:] - value[0]).T)
            anything = random.integers(0, tools + 1, n)
            action = anything if rule is None else np.where(wander, anything, rule(state, t))
            state.step(episodes, t, action)
        rule = fit_rule(np.concatenate(inputs), np.concatenate(targets))
    return rule


def fit_rule(inputs, targets):
    models = [lgb.train(SETTINGS, lgb.Dataset(inputs, targets[:, k]), TREES) for k in range(targets.shape[1])]

    def choose(state, t):
        features = state.features()
        worth = np.array([model.predict(features, num_threads=1) for model in models]).T
        return np.where(worth.max(1) > 0, worth.argmax(1) + 1, 0)

    return choose
