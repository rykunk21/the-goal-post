"""Level 1 — Unit tests: Probability distributions.

Fast, isolated validation of market probability and model utilities.
"""
import numpy as np

from simulation.base.markets import over_under_probability, spread_cover_probability, moneyline_probability
from simulation.nfl.markets import over_under_probability as nfl_over_under
from simulation.nfl.markets import spread_cover_probability as nfl_spread
from simulation.nfl.markets import moneyline_probability as nfl_moneyline


def test_over_under_sums_to_one():
    dist = np.array([40, 42, 44, 45])
    probs = over_under_probability(dist, 42.5)
    assert abs(sum(probs.values()) - 1.0) < 1e-9


def test_spread_sums_to_one():
    dist = np.array([-3, 0, 3, 7])
    probs = spread_cover_probability(dist, 2.5)
    assert abs(sum(probs.values()) - 1.0) < 1e-9


def test_moneyline_sums_to_one():
    dist = np.array([-7, 0, 3, 14])
    probs = moneyline_probability(dist)
    assert abs(sum(probs.values()) - 1.0) < 1e-9


def test_nfl_over_under_probabilities_sum():
    dist = np.array([35, 38, 42, 45, 48])
    probs = nfl_over_under(dist, 42.5)
    assert abs(probs["over"] + probs["under"] + probs["push"] - 1.0) < 1e-9


def test_nfl_spread_probabilities_sum():
    dist = np.array([-7, -3, 0, 3, 7])
    probs = nfl_spread(dist, -2.5)
    assert abs(probs["home_covers"] + probs["away_covers"] + probs["push"] - 1.0) < 1e-9


def test_nfl_moneyline_probabilities_sum():
    dist = np.array([-14, -7, 0, 7, 14])
    probs = nfl_moneyline(dist)
    assert abs(probs["home_win"] + probs["away_win"] + probs["tie"] - 1.0) < 1e-9
