"""Fits the stock problem to recorded weeks: a low and a high regime of demand that switch unseen."""

import numpy as np

from stock.model import DEMANDS

LEVELS = np.arange(DEMANDS)


def in_lots(weekly, week):
    """Sales in lots of a quarter of the average week of the year before `week`, at most 10 lots."""
    lot = weekly[week - 52 : week].mean() / 4
    return np.minimum(np.rint(weekly / lot), DEMANDS - 1).astype(int)


def switching(model):
    return np.array([[1 - model["rise"], model["rise"]], [model["fall"], 1 - model["fall"]]])


def fit(series, rounds=60):
    """Two regimes by expectation and maximisation, for many series of lots at once. Starts from weeks above
    and below the median of a nine-week average. Returns one model for each series."""
    count, weeks = series.shape
    window = np.ones(9) / 9
    smooth = np.stack([np.convolve(np.pad(y, 4, mode="edge"), window, "valid") for y in series])
    share = np.where(smooth > np.median(smooth, 1, keepdims=True), 0.9, 0.1)
    share = np.stack([1 - share, share], 2)  # [series, week, regime]: chance of each regime
    switch = np.tile([[0.95, 0.05], [0.05, 0.95]], (count, 1, 1))
    seen = np.eye(DEMANDS)[series]

    def laws(share):
        demand = np.einsum("pti,ptd->pid", share, seen) + 0.3
        return demand / demand.sum(2, keepdims=True)

    demand, rows = laws(share), np.arange(count)[:, None]
    for _ in range(rounds):
        likely = np.stack([demand[rows, 0, series], demand[rows, 1, series]], 2)
        forward, backward = np.zeros((count, weeks, 2)), np.ones((count, weeks, 2))
        scale = np.zeros((count, weeks))
        for t in range(weeks):
            before = np.full((count, 2), 0.5)
            if t:
                before = np.einsum("pi,pij->pj", forward[:, t - 1], switch)
            forward[:, t] = before * likely[:, t]
            scale[:, t] = forward[:, t].sum(1)
            forward[:, t] /= scale[:, t, None]
        for t in range(weeks - 2, -1, -1):
            later = np.einsum("pij,pj->pi", switch, likely[:, t + 1] * backward[:, t + 1])
            backward[:, t] = later / scale[:, t + 1, None]
        share = forward * backward
        after = likely[:, 1:] * backward[:, 1:] / scale[:, 1:, None]
        switch = np.einsum("pti,pij,ptj->pij", forward[:, :-1], switch, after) + 0.5
        switch /= switch.sum(2, keepdims=True)
        demand = laws(share)

    models = []
    for law, moves in zip(demand, switch):
        if law[0] @ LEVELS > law[1] @ LEVELS:  # regime 1 is the one with more demand
            law, moves = law[::-1], moves[::-1, ::-1]
        models.append(dict(demand=law, rise=moves[0, 1], fall=moves[1, 0]))
    return models


def chance_of_high(lots, model):
    """Chance that each week was in the high regime, judged from the whole series."""
    moves, weeks = switching(model), len(lots)
    likely = model["demand"][:, lots].T
    forward, backward = np.zeros((weeks, 2)), np.ones((weeks, 2))
    forward[0] = likely[0] / likely[0].sum()
    for t in range(1, weeks):
        forward[t] = (forward[t - 1] @ moves) * likely[t]
        forward[t] /= forward[t].sum()
    for t in range(weeks - 2, -1, -1):
        backward[t] = moves @ (likely[t + 1] * backward[t + 1])
        backward[t] /= backward[t].sum()
    share = forward * backward
    return share[:, 1] / share.sum(1)


def draw_regimes(lots, model, count, random):
    """Regimes of all weeks, drawn with their exact chance given all sales. If the model is right, drawn
    regimes and sales are related exactly as in the model. So a report on a drawn regime tells nothing about
    later sales that a report on the true regime would not tell."""
    moves, weeks = switching(model), len(lots)
    likely, forward = model["demand"][:, lots].T, np.zeros((weeks, 2))
    forward[0] = np.array([model["fall"], model["rise"]]) / (model["rise"] + model["fall"]) * likely[0]
    forward[0] /= forward[0].sum()
    for t in range(1, weeks):
        forward[t] = (forward[t - 1] @ moves) * likely[t]
        forward[t] /= forward[t].sum()
    regime = np.zeros((count, weeks), int)
    regime[:, -1] = random.random(count) < forward[-1, 1]
    for t in range(weeks - 2, -1, -1):
        share = forward[t][None] * moves[:, regime[:, t + 1]].T
        regime[:, t] = random.random(count) < share[:, 1] / share.sum(1)
    return regime
