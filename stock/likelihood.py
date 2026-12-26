"""The largest value of a quantity among all models that the logs do not reject.

Every unknown is a law with recorded counts. A model is kept if its log-likelihood is within
1.645^2 / 2 of the best fit. This gives about 95% confidence when there is much data; with little data
it is not guaranteed, which is why the results are checked against the truth.
"""

import numpy as np

ALLOWED_LOSS = 1.645**2 / 2


def largest_within_the_logs(counts, quantity, steps=6, small=1e-3):
    """counts: a list of count vectors, one for each unknown law. quantity: a function of the list of laws.
    Climbs along the slope of the quantity. Returns the largest value found and the value at the best fit."""
    counts = [np.asarray(c, float) + 1e-9 for c in counts]
    fitted = [c / c.sum() for c in counts]
    laws = [law.copy() for law in fitted]
    at_fit = best = quantity(fitted)

    def slopes(laws):
        base, found = quantity(laws), []
        for q, law in enumerate(laws):
            slope = np.zeros(len(law))
            for i in range(len(law)):
                moved = -small * law
                moved[i] += small
                changed = list(laws)
                changed[q] = law + moved
                slope[i] = (quantity(changed) - base) / small
            found.append(slope)
        return found

    def tilted(slope_list, strength):
        """The laws that raise a quantity with these slopes most, for a given loss of likelihood."""
        found = []
        for c, slope in zip(counts, slope_list):
            total, least = c.sum(), strength * slope.max()
            low, high = least + 1e-12, least + total + strength * (slope.max() - slope.min()) + 1e-9
            for _ in range(60):
                middle = (low + high) / 2
                if (c / (middle - strength * slope)).sum() > 1:
                    low = middle
                else:
                    high = middle
            law = c / (high - strength * slope)
            found.append(law / law.sum())
        return found

    def loss(laws):
        return sum(
            (c * (np.log(fit) - np.log(np.maximum(law, 1e-300)))).sum()
            for c, fit, law in zip(counts, fitted, laws)
        )

    for _ in range(steps):
        slope = slopes(laws)
        low, high = 0.0, 1.0
        while loss(tilted(slope, high)) < ALLOWED_LOSS and high < 1e9:
            high *= 4
        for _ in range(40):
            middle = (low + high) / 2
            if loss(tilted(slope, middle)) < ALLOWED_LOSS:
                low = middle
            else:
                high = middle
        laws = tilted(slope, low)
        value = quantity(laws)
        if value <= best:
            break
        gain, best = value - best, value
        if gain < 1e-3 * abs(best - at_fit):
            break
    return best, at_fit
