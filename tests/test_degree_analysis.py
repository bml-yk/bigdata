# -*- coding: utf-8 -*-
"""LiveJournal 度分布、精确 Top-K 与离散幂律拟合的离线测试。"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

spec = importlib.util.spec_from_file_location("degree_analysis", SRC / "02_degree.py")
degree = importlib.util.module_from_spec(spec)
spec.loader.exec_module(degree)


def test_hurwitz_zeta_matches_known_values():
    pi_squared_over_six = math.pi ** 2 / 6.0
    assert abs(degree.hurwitz_zeta(2, 1) - pi_squared_over_six) < 1e-10
    assert abs(degree.hurwitz_zeta(2, 2) - (pi_squared_over_six - 1.0)) < 1e-10
    assert abs(degree.hurwitz_zeta(3, 1) - 1.202056903159594) < 1e-10
    array_values = degree.hurwitz_zeta(2, np.array([1.0, 2.0]))
    assert np.allclose(array_values, [pi_squared_over_six, pi_squared_over_six - 1.0])


def test_discrete_mle_recovers_known_alpha():
    degrees = np.arange(1, 5001, dtype=float)
    counts = np.round(1e11 * degrees ** -2.5)
    alpha = degree.estimate_discrete_alpha(degrees, counts)
    assert abs(alpha - 2.5) < 0.005


def test_fit_power_law_returns_non_empty_tail_fit():
    degrees = np.arange(1, 501)
    counts = np.maximum(
        1, np.round(1e6 * np.arange(1, 501, dtype=float) ** -2.2)
    ).astype(int)
    result = degree.fit_power_law_discrete(zip(degrees, counts), min_tail_nodes=50)
    assert 1.5 < result["alpha"] < 3.0
    assert result["x_min"] >= 1
    assert 0.0 <= result["ks"] <= 1.0
    assert result["tail_nodes"] >= 50
    assert result["method"] == "discrete_mle_with_ks_xmin_selection"


def test_fitted_ccdf_matches_empirical_denominator_at_xmin():
    pdf = pd.DataFrame({
        "degree": [1, 2, 5, 10],
        "node_count": [100, 50, 20, 5],
    })
    fit = {"alpha": 2.0, "x_min": 5}
    empirical_degrees, empirical_survival = degree.empirical_ccdf(pdf)
    points, theoretical = degree.fitted_ccdf(pdf, fit, maximum=10)

    empirical_xmin = float(
        empirical_survival[np.where(empirical_degrees == 5)[0][0]]
    )
    assert points[0] == 5
    assert math.isclose(theoretical[0], empirical_xmin, rel_tol=1e-12)
    assert theoretical[0] < 1.0


def test_weighted_quantile_includes_zero_degree_nodes():
    pdf = pd.DataFrame({
        "degree": [0, 1, 3],
        "node_count": [50, 30, 20],
    })
    qs = degree.weighted_quantile(pdf, "node_count", [0.5, 0.9, 0.99])
    assert qs == [0.0, 3.0, 3.0]


def test_in_out_asymmetry_detects_different_distributions():
    in_pdf = pd.DataFrame({"degree": [0, 1, 2], "node_count": [2, 3, 1]})
    out_pdf = pd.DataFrame({"degree": [0, 1, 4], "node_count": [1, 2, 3]})
    result = degree.degree_distribution_asymmetry(
        in_pdf, out_pdf, n_nodes=6, max_in=2, max_out=4
    )
    assert result["identical_distribution"] is False
    assert result["max_out_over_max_in"] == 2.0
    assert result["ks_distance"] > 0
    assert "不完全对称" in result["conclusion"]

