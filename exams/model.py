"""A small model of the answers, fitted to the logs, in which the best agent can be solved exactly.

A question is of one of three hidden kinds, from easy to hard, and has one tempting wrong letter. Given
both, the language models answer independently: the right letter, the tempting one, or by habit. Their
confidence depends on the kind and on being right.

The agent buys answers one at a time. In the end it gives a letter (right: +1, wrong: minus a penalty) or
leaves the question out (0). It pays for every answer that it buys.
"""

import itertools

import numpy as np
from scipy.optimize import minimize

from exams.answers import LETTERS

KINDS = 3
SYMBOLS = 17  # not asked, or one of 4 letters with one of 4 bands of confidence


def letter_chances(weights, kinds, models):
    """Chance of each answer: [kind, model, right letter, tempting letter, answer]."""
    cells = kinds * models
    pull_right = weights[:cells].reshape(kinds, models)
    pull_tempting = weights[cells : 2 * cells].reshape(kinds, models)
    habit = weights[2 * cells :].reshape(models, LETTERS)
    same = np.eye(LETTERS)
    score = (
        pull_right[:, :, None, None, None] * same[None, None, :, None, :]
        + pull_tempting[:, :, None, None, None] * same[None, None, None, :, :]
        + habit[None, :, None, None, :]
    )
    chance = np.exp(score - score.max(4, keepdims=True))
    return chance / chance.sum(4, keepdims=True)


class AnswerModel:
    """kinds: chance of each kind. weights: see `letter_chances`. bands: [kind, model, right or not, band]."""

    def __init__(self, logs, rounds=40, seed=0):
        """Fitted by expectation and maximisation, with a weak prior."""
        answer, band, right = logs["answer"], logs["band"], logs["right"]
        questions, models = answer.shape
        random = np.random.default_rng(seed)
        cells = KINDS * models
        self.models = models
        self.weights = np.r_[random.uniform(0, 3, cells), random.uniform(0, 1, cells), np.zeros(4 * models)]
        self.kinds = np.full(KINDS, 1 / KINDS)
        self.bands = random.dirichlet(np.ones(4) * 5, (KINDS, models, 2))
        correct = (answer == right[:, None]).astype(int)
        for _ in range(rounds):
            share = self.hidden_shares(answer, band, right)
            of_kind = share.sum(2)
            self.kinds = (of_kind.sum(0) + 1) / (questions + KINDS)
            counts = np.zeros((KINDS, models, LETTERS, LETTERS, LETTERS))
            for k in range(models):
                for c in (0, 1):
                    here = [((correct[:, k] == c) & (band[:, k] == y))[:, None] for y in range(4)]
                    self.bands[:, k, c] = np.stack([(of_kind * h).sum(0) for h in here], 1) + 0.5
                for d in range(LETTERS):
                    np.add.at(counts[:, k, :, d].transpose(1, 2, 0), (right, answer[:, k]), share[:, :, d])
            self.bands /= self.bands.sum(3, keepdims=True)
            self.weights = self.fit_letters(counts)

    def hidden_shares(self, answer, band, right):
        """For every question: the chance of each kind and tempting letter, given the answers."""
        chance = letter_chances(self.weights, len(self.kinds), self.models)
        impossible = np.where(np.arange(LETTERS)[None, None, :] == right[:, None, None], -np.inf, 0.0)
        score = np.log(self.kinds)[None, :, None] - np.log(3) + impossible
        for k in range(self.models):
            of_letter = np.log(chance[:, k][:, right, :, answer[:, k]])
            score = score + of_letter.reshape(len(right), len(self.kinds), LETTERS)
            correct = (answer[:, k] == right).astype(int)
            score = score + np.log(self.bands[:, k, correct, band[:, k]]).T[:, :, None]
        share = np.exp(score - score.max((1, 2), keepdims=True))
        return share / share.sum((1, 2), keepdims=True)

    def fit_letters(self, counts):
        totals = counts.sum(4, keepdims=True)

        def loss(weights):
            chance = letter_chances(weights, KINDS, self.models)
            error = totals * chance - counts
            value = -(counts * np.log(chance + 1e-300)).sum() + 0.5 * (weights**2).sum() * 0.1
            slope = [
                np.einsum("hktdt->hk", error).ravel(),
                np.einsum("hktdd->hk", error).ravel(),
                error.sum((0, 2, 3)).ravel(),
            ]
            return value, np.concatenate(slope) + 0.1 * weights

        options = dict(maxiter=15)
        return minimize(loss, self.weights, jac=True, method="L-BFGS-B", options=options).x


class Solution:
    """The best agent and the best fixed set of purchases for one problem, exact in the fitted model.

    States are the cells of an array with one axis per tool. Chances are not divided by the chance of the
    state, so values can simply be added up.

    chance        [state, letter]: chance of the state with this right letter
    value         [state]: value of the best agent
    action        [state]: 0 to finish, or the number of the tool to ask next
    headroom      best agent minus best fixed set
    """

    def __init__(self, model, tools, price, penalty):
        self.price, self.penalty, self.tools = np.asarray(price), penalty, tools
        count = len(tools)
        self.chance = np.zeros((SYMBOLS,) * count + (LETTERS,))
        letters = letter_chances(model.weights, len(model.kinds), model.models)
        for kind in range(len(model.kinds)):
            for right in range(LETTERS):
                for tempting in range(LETTERS):
                    if tempting == right:
                        continue
                    joint = np.array(model.kinds[kind] / 12)
                    for k in tools:
                        symbol = np.empty(SYMBOLS)
                        symbol[0] = 1
                        symbol[1:] = np.concatenate(
                            [
                                letters[kind, k, right, tempting, letter]
                                * model.bands[kind, k, int(letter == right)]
                                for letter in range(LETTERS)
                            ]
                        )
                        joint = np.multiply.outer(joint, symbol)
                    self.chance[..., right] += joint
        total = self.chance.sum(-1)
        finish = np.maximum((1 + penalty) * self.chance.max(-1) - penalty * total, 0)
        self.value, self.action = finish.copy(), np.zeros(finish.shape, int)
        for _ in range(count):
            for k in range(count):
                not_asked, asked = [slice(None)] * count, [slice(None)] * count
                not_asked[k], asked[k] = 0, slice(1, None)
                not_asked, asked = tuple(not_asked), tuple(asked)
                worth = self.value[asked].sum(k) - price[k] * total[not_asked]
                better = worth > self.value[not_asked] + 1e-12
                self.value[not_asked] = np.where(better, worth, self.value[not_asked])
                self.action[not_asked] = np.where(better, k + 1, self.action[not_asked])
        self.best = self.value[(0,) * count]
        self.plan_value, self.plan = -1, ()
        for chosen in all_sets(count):
            cell = tuple(slice(1, None) if k in chosen else 0 for k in range(count))
            worth = finish[cell].sum() - sum(price[k] for k in chosen)
            if worth > self.plan_value + 1e-12:
                self.plan_value, self.plan = worth, chosen
        self.headroom = self.best - self.plan_value

    def letters(self, state):
        """Chance of each letter in the given states."""
        chance = self.chance[tuple(state.T)]
        return chance / chance.sum(1, keepdims=True)

    def finish(self, chance, right):
        """Give the most likely letter if that is worth it, else leave the question out."""
        letter = chance.argmax(1)
        answered = chance.max(1) * (1 + self.penalty) - self.penalty > 0
        return np.where(answered, np.where(letter == right, 1.0, -self.penalty), 0.0)

    def play_set(self, symbols, right, chosen):
        """Returns when a fixed set of tools is asked."""
        state = np.where(np.isin(np.arange(symbols.shape[1]), chosen), symbols, 0)
        return self.finish(self.letters(state), right) - sum(self.price[k] for k in chosen)

    def play_planner(self, symbols, right):
        """Returns of the agent that is best in the fitted model."""
        questions, tools = symbols.shape
        state, paid = np.zeros((questions, tools), int), np.zeros(questions)
        for _ in range(tools):
            action = self.action[tuple(state.T)]
            i = np.where(action > 0)[0]
            if not len(i):
                break
            state[i, action[i] - 1] = symbols[i, action[i] - 1]
            paid[i] += self.price[action[i] - 1]
        return self.finish(self.letters(state), right) - paid


def all_sets(count):
    """All sets of tools, small ones first."""
    return [s for size in range(count + 1) for s in itertools.combinations(range(count), size)]


def cheaper_forecasts(solution, logs, symbols):
    """Simple numbers from the same logs, in points per 100 questions."""
    sets = all_sets(symbols.shape[1])
    returns = np.array([solution.play_set(symbols, logs["right"], s) for s in sets])
    mean = returns.mean(1)
    correct = (logs["answer"] == logs["right"][:, None]).mean(0)[solution.tools]
    return dict(
        hindsight=100 * float(returns.max(0).mean() - mean.max()),
        one_purchase=100 * float(max(v for v, s in zip(mean, sets) if len(s) <= 1)),
        uncertainty=100 * float(((correct * (1 - correct)) ** 0.5).mean()),
        average_price=100 * float(solution.price.mean()),
    )
