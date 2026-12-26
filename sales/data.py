"""Recorded weekly sales, and which products each test uses. The sales file is public but not ours to
share: data/README.md says how to get it for free. A copy in a faster format is kept in data/ (not in Git).
"""

import csv
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parents[1] / "data"
SALES, CACHE = FOLDER / "sales_train_evaluation.csv", FOLDER / "m5.npz"
WEEKS, KNOWN = 277, 177  # recorded weeks; weeks before the first one used in any test below


def read_sales():
    """Daily sales of each item, added up over the stores of a state."""
    total = {}
    with open(SALES) as file:
        lines = csv.reader(file)
        next(lines)
        for line in lines:
            key = (line[1], line[5])  # item, state
            total[key] = total.get(key, 0) + np.array(line[6:], np.float32)
    keys = sorted(total)
    daily = np.array([total[key] for key in keys], np.float32)
    np.savez(CACHE, X=daily, item=[item for item, _ in keys], state=[state for _, state in keys])


class Sales:
    """weekly [series, week]: one series for each item and state. item: a number for each item."""

    def __init__(self):
        if not CACHE.exists():
            if not SALES.exists():
                sys.exit(f"{SALES.name} is missing. See data/README.md.")
            read_sales()
        stored = np.load(CACHE)
        daily = stored["X"][:, -WEEKS * 7 :]
        self.weekly = daily.reshape(len(daily), WEEKS, 7).sum(2).astype(float)
        self.item_name, self.state = stored["item"], stored["state"]
        self.item = np.unique(self.item_name, return_inverse=True)[1]
        self.a_day = daily.mean(1)
        self.sells = (self.weekly > 0).mean(1) > 0.9  # in more than 90% of the weeks
        early = self.weekly[:, :KNOWN]
        self.early_a_day = early.mean(1) / 7
        self.early_sells = (early > 0).mean(1) > 0.9

    def exact_study(self):
        """903 products with at least 5 sales a day (stock/, shared_analyst/)."""
        return np.where(self.sells & (self.a_day >= 5))[0]

    def simulated_reports(self):
        """1,584 products with 1 to 5 sales a day in the known weeks. Also the number that sets the random
        numbers of each: the test was first run on products chosen by all weeks, later ones included. Those
        that the known weeks alone also choose kept their number; the others were added afterwards."""
        early = self.early_sells & (self.early_a_day >= 1) & (self.early_a_day < 5)
        first = np.where(self.sells & (self.a_day >= 1) & (self.a_day < 5))[0]
        added = np.where(early & ~(self.sells & (self.a_day >= 1)))[0]
        kept = np.where(early[first])[0]
        return np.r_[first[kept], added], np.r_[kept, np.arange(len(added))]

    def recorded_reports(self, test):
        """608 products for the test: at least half a sale a day in the known weeks, none of them used before.
        For training: the 2,586 products used in earlier tests."""
        used = self.sells & (self.a_day >= 1)
        fresh = self.early_sells & (self.early_a_day >= 0.5) & ~used
        return np.where(fresh if test else used)[0]

    def other_states(self, series):
        """The series of the same item in the other states."""
        return [other for other in np.where(self.item == self.item[series])[0] if other != series]
