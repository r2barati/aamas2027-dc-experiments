"""Agents that decide which language model to ask next: a trained selector and a tuned rule."""

import itertools

import lightgbm as lgb
import numpy as np

SIZES = dict(small=(2, 40, 200), large=(8, 120, 60))  # leaves, trees, fewest cases in a leaf


class Selector:
    """Learns from logged questions how far the values of the fitted model are off.

    Every model answered every logged question, so every order of buying can be tried on it. First: how
    often is the leading letter right? Then: what is buying one more answer worth, if the choices already
    learned are made afterwards? from_scratch: without the values of the fitted model."""

    def __init__(self, solution, size="small", from_scratch=False):
        self.solution, self.price, self.penalty = solution, solution.price, solution.penalty
        self.from_scratch = from_scratch
        leaves, self.trees, fewest = SIZES[size]
        self.settings = dict(
            objective="regression",
            num_leaves=leaves,
            learning_rate=0.05,
            min_data_in_leaf=fewest,
            verbose=-1,
            seed=1,
            num_threads=1,
            lambda_l2=5.0,
        )

    def look(self, state):
        """Features, the leading letter, its chance, and the chance of the state."""
        chance = self.solution.chance[tuple(state.T)]
        total = chance.sum(1)
        chance = chance / total[:, None]
        leading, ordered = chance.argmax(1), np.sort(chance, 1)
        letter, band, seen = (state - 1) // 4, (state - 1) % 4, state > 0
        features = np.column_stack(
            [
                ordered[:, -1],
                ordered[:, -2],
                seen.sum(1),
                np.where(seen, band, -1),
                np.where(seen, np.where(letter == leading[:, None], 1, 0), -1),
            ]
        )
        return features, leading, chance.max(1), total

    def model_worth(self, state, k, leading_chance, total):
        """What the fitted model says that asking tool k is worth, compared with finishing now."""
        if self.from_scratch:
            return np.zeros(len(state))
        after = self.solution.value.take(range(1, 17), axis=k).sum(k)
        others = np.delete(state, k, 1)
        finish = np.maximum((1 + self.penalty) * leading_chance - self.penalty, 0)
        return after[tuple(others.T)] / total - self.price[k] - finish

    def finish_worth(self, features, leading_chance):
        """Worth of giving the leading letter, with its chance corrected."""
        chance = leading_chance + self.finish_model.predict(features, num_threads=1)
        return chance * (1 + self.penalty) - self.penalty

    def act(self, state):
        """For each state: the tool to ask (0: finish), and the letter to give (-1: leave out)."""
        features, leading, leading_chance, total = self.look(state)
        best, action = np.zeros(len(state)), np.zeros(len(state), int)
        for k in range(state.shape[1]):
            worth = np.full(len(state), -9.0)
            i = np.where(state[:, k] == 0)[0]
            if len(i):
                worth[i] = self.model_worth(state[i], k, leading_chance[i], total[i])
                if k in self.buy_models:
                    worth[i] += self.buy_models[k].predict(features[i], num_threads=1)
            better = worth > best + 1e-9
            best = np.where(better, worth, best)
            action = np.where(better, k + 1, action)
        return action, np.where(self.finish_worth(features, leading_chance) > 0, leading, -1)

    def play(self, symbols, right, state=None):
        """Returns on questions, from the start or from given states."""
        state = np.zeros_like(symbols) if state is None else state.copy()
        total, going = np.zeros(len(state)), np.ones(len(state), bool)
        for _ in range(state.shape[1] + 1):
            i = np.where(going)[0]
            if not len(i):
                break
            action, letter = self.act(state[i])
            ends = action == 0
            j, given = i[ends], letter[ends]
            total[j] += np.where(given < 0, 0, np.where(given == right[j], 1.0, -self.penalty))
            going[j] = False
            j, k = i[~ends], action[~ends] - 1
            state[j, k] = symbols[j, k]
            total[j] -= self.price[k]
        return total

    def fit(self, symbols, right, rounds=2):
        tools = symbols.shape[1]
        masks = np.array(list(itertools.product((0, 1), repeat=tools)))
        state = (masks[:, None] * symbols[None]).reshape(-1, tools)  # every set of answers to every question
        symbols, right = np.tile(symbols, (len(masks), 1)), np.tile(right, len(masks))
        features, leading, leading_chance, total = self.look(state)
        correct = leading == right
        self.finish_model = lgb.train(
            self.settings, lgb.Dataset(features, correct - leading_chance), self.trees
        )
        self.buy_models = {}
        worth = self.finish_worth(features, leading_chance)
        now = np.where(worth > 0, np.where(correct, 1.0, -self.penalty), 0.0)
        for _ in range(rounds):
            models = {}
            for k in range(tools):
                i = np.where(state[:, k] == 0)[0]
                asked = state[i].copy()
                asked[:, k] = symbols[i, k]
                gain = self.play(symbols[i], right[i], asked) - self.price[k] - now[i]
                expected = self.model_worth(state[i], k, leading_chance[i], total[i])
                models[k] = lgb.train(self.settings, lgb.Dataset(features[i], gain - expected), self.trees)
            self.buy_models = models
        return self


def ask_in_order(solution, order, symbols, right, high, low):
    """Ask the tools in a fixed order. Stop as soon as the chance of the leading letter reaches `high` or
    falls to `low`. Several pairs of limits at once: returns [pair, question]."""
    pairs, questions = len(high), len(right)
    state, result = np.zeros_like(symbols), np.zeros((pairs, questions))
    total, going = np.zeros((pairs, questions)), np.ones((pairs, questions), bool)
    chance = solution.letters(state)
    for asked in range(len(order) + 1):
        top = chance.max(1)
        reached = (top[None] >= high[:, None]) | (top[None] <= low[:, None])
        stop = (asked > 0) & reached | (asked == len(order))
        result = np.where(going & stop, solution.finish(chance, right)[None] + total, result)
        going &= ~stop
        if asked == len(order) or not going.any():
            break
        k = order[asked]
        state[:, k] = symbols[:, k]
        total = total - going * solution.price[k]
        chance = solution.letters(state)
    return result


def tune_order(solution, symbols, right):
    """The order, the number of tools and the two limits that earn most on the logged questions."""
    limits = np.array(
        [
            (high, low)
            for high in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 2.0)
            for low in (0.0, 0.3, 0.4, 0.5)
            if low < high
        ]
    )
    tools = symbols.shape[1]
    best, found = -9, None
    for size in range(tools + 1):
        for order in itertools.permutations(range(tools), size):
            mean = ask_in_order(solution, order, symbols, right, limits[:, 0], limits[:, 1]).mean(1)
            i = mean.argmax()
            if mean[i] > best + 1e-12:
                best, found = mean[i], (order, limits[i])
    return found
