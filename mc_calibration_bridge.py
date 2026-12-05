"""
Step 3A: Pipes Two-Stage LightGBM outputs (pred_minutes, sigma_minutes, pred_rate)
straight into SharpSlate v8.12's Monte Carlo + Logit Temperature Calibration Core
and Dynamic Quadrature Blowout Gate.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

# SharpSlate v8.12 Tightened Logit Temperature Map
TEMP_BY_STAT: Dict[str, float] = {
    "PTS": 1.26,
    "REB": 1.26,
    "AST": 1.26,
    "UNDER": 1.26,
    "PRA": 1.32,
    "R+A": 1.32,
    "P+A": 1.50,
    "P+R": 1.50,
    "3PM": 1.50,
}


def compute_dynamic_p_sit(
    model_spread_abs: float,
    coach_pull_mult: float = 1.0,
    vegas_total: float = 224.0,
    three_pa_asym: float = 0.0,
    bench_cliff: float = 2.0,
    inj_var: float = 2.0,
    is_nba_cup_fav: bool = False,
) -> float:
    """SharpSlate Dynamic Quadrature Margin Volatility -> 4Q White-Flag Sit Prob (P_sit)."""
    sigma_base = 11.5
    sigma_pace = min(3.5, max(0.0, (vegas_total - 220.0) * 0.25))
    sigma_3pa = min(6.5, max(0.0, three_pa_asym))
    sigma_bench = min(5.5, max(0.0, bench_cliff))
    sigma_inj = min(5.0, max(0.0, inj_var))
    sigma_game = math.sqrt(sigma_base**2 + sigma_pace**2 + sigma_3pa**2 + sigma_bench**2 + sigma_inj**2)

    m_thresh = 24.0 if is_nba_cup_fav else 18.0
    p_blowout = (
        1.0
        - norm.cdf((m_thresh - model_spread_abs) / sigma_game)
        + norm.cdf((-m_thresh - model_spread_abs) / sigma_game)
    )
    mult = coach_pull_mult * (0.42 if is_nba_cup_fav else 1.0)
    return float(min(0.65, max(0.0, p_blowout * mult)))


def calibrate_v812_prob(raw_prob: float, stat_type: str, side: str) -> float:
    """
    Applies v8.12 tightened logit temperature scaling + -4.0% top-end haircut
    at raw_prob >= 62.0%.
    """
    p = float(np.clip(raw_prob, 0.02, 0.98))
    key = "UNDER" if side.upper() == "UNDER" else stat_type.upper()
    temp = TEMP_BY_STAT.get(key, 1.32)
    cal = float(expit(logit(p) / temp))
    if raw_prob >= 0.62:
        cal = max(0.50, cal - 0.04)
    return float(np.clip(cal, 0.02, 0.95))


def recommend_clean_units(cal_prob: float, devig_sharp_prob: float, p_sit: float, side: str) -> float:
    """SharpSlate Clean Half-Unit Ladder: {0.0, 0.5, 1.0, 1.5, 2.0} with P_sit veto."""
    if side.upper() == "OVER" and p_sit >= 0.28:
        return 0.0  # Hold on 0.00u Bubble Watchlist
    if cal_prob < 0.58:
        return 0.0  # Sub-58% guardrail
    edge = cal_prob - devig_sharp_prob
    if edge >= 0.075 and cal_prob >= 0.62:
        return 1.5
    if edge >= 0.045:
        return 1.0
    if edge >= 0.025:
        return 0.5
    return 0.0


def simulate_lgbm_prop_mc(
    *,
    pred_minutes: float,
    sigma_minutes: float,
    pred_rate: float,
    rate_cv: float,
    line: float,
    stat_type: str,
    side: str,
    devig_sharp_prob: float,
    model_spread_abs: float = 4.5,
    vegas_total: float = 224.0,
    coach_pull_mult: float = 1.0,
    n_sims: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Two-Regime Bimodal Rotation-Cap Mixture + Overdispersed Gamma-Poisson Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    p_sit = compute_dynamic_p_sit(
        model_spread_abs=model_spread_abs,
        coach_pull_mult=coach_pull_mult,
        vegas_total=vegas_total,
    )

    # Regime A: Competitive game minutes; Regime B: 4Q white-flag sit cap (~74% of normal MPG)
    is_sit = rng.random(n_sims) < p_sit
    comp_mins = np.clip(rng.normal(pred_minutes, max(1.5, sigma_minutes), n_sims), 8.0, 44.0)
    sit_mins = np.clip(comp_mins * 0.74, 6.0, 31.0)
    sim_mins = np.where(is_sit, sit_mins, comp_mins)

    # Overdispersed Gamma-Poisson draw for discrete stat count
    mu_vec = np.clip(sim_mins * pred_rate, 0.15, None)
    var_vec = np.maximum(mu_vec * 1.05, (mu_vec * max(0.15, rate_cv)) ** 2)
    r_shape = (mu_vec ** 2) / np.maximum(var_vec - mu_vec, 0.05 * mu_vec)
    gamma_lam = rng.gamma(shape=r_shape, scale=mu_vec / r_shape)
    sim_stats = rng.poisson(gamma_lam)

    if side.upper() == "OVER":
        raw_prob = float(np.mean(sim_stats > line))
    else:
        raw_prob = float(np.mean(sim_stats < line))

    cal_prob = calibrate_v812_prob(raw_prob, stat_type=stat_type, side=side)
    units = recommend_clean_units(cal_prob, devig_sharp_prob, p_sit, side)

    return {
        "pred_minutes": round(float(pred_minutes), 2),
        "pred_rate": round(float(pred_rate), 4),
        "mc_mean": round(float(np.mean(sim_stats)), 2),
        "mc_median": round(float(np.median(sim_stats)), 2),
        "p_sit": round(p_sit, 4),
        "raw_prob": round(raw_prob, 4),
        "cal_prob": round(cal_prob, 4),
        "edge_vs_sharp": round(cal_prob - devig_sharp_prob, 4),
        "recommended_units": units,
    }
