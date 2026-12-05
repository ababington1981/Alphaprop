"""
Strictly Causal Two-Stage Feature Schema for SharpSlate LightGBM.
All rolling features use .shift(1) after sorting by (player_id, game_date) so
future games can NEVER leak into training or validation folds.
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd

SUPPORTED_STATS = ("PTS", "REB", "AST", "3PM", "PRA", "P+R", "P+A", "R+A")

# Stage 1: Minutes Prediction Features
MINUTES_FEATURES: List[str] = [
    "min_l3_mean",
    "min_l5_mean",
    "min_l10_mean",
    "min_l20_mean",
    "min_l10_std",
    "min_season_mean",
    "started_l5_rate",
    "pf_per36_l10",
    "rest_days",
    "is_b2b",
    "is_3in4",
    "is_home",
    "vegas_spread",
    "vegas_spread_abs",
    "vegas_total",
    "teammate_out_min",
    "coach_pull_mult",
    "days_since_long_absence",
]

# Stage 2: Per-Minute Stat Rate Features
RATE_FEATURES: List[str] = [
    "rate_l5_mean",
    "rate_l10_mean",
    "rate_l10_winsor_mean",
    "rate_l10_median",
    "rate_l10_cv",
    "rate_l20_mean",
    "rate_season_mean",
    "usage_l10_mean",
    "fga_per_min_l10",
    "fta_per_min_l10",
    "fg3a_per_min_l10",
    "shrunk_3p_pct",
    "teammate_out_usg",
    "teammate_out_min",
    "team_pace_l10",
    "opp_pace_l10",
    "opp_def_rating_l10",
    "vegas_total",
    "vegas_spread",
    "is_home",
    "is_b2b",
    "is_3in4",
    "rest_days",
]


def compute_stat_target(df: pd.DataFrame, stat_type: str) -> pd.Series:
    st = stat_type.upper()
    if st == "PTS":
        return df["pts"].astype(float)
    if st == "REB":
        return df["reb"].astype(float)
    if st == "AST":
        return df["ast"].astype(float)
    if st == "3PM":
        return df["fg3m"].astype(float)
    if st == "PRA":
        return (df["pts"] + df["reb"] + df["ast"]).astype(float)
    if st == "P+R":
        return (df["pts"] + df["reb"]).astype(float)
    if st == "P+A":
        return (df["pts"] + df["ast"]).astype(float)
    if st == "R+A":
        return (df["reb"] + df["ast"]).astype(float)
    raise ValueError(f"Unsupported stat_type: {stat_type}")


def _winsorized_mean_10(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.nan
    if len(valid) >= 4:
        # Drop single highest outlier (SharpSlate Consistency Index rule)
        s = np.sort(valid)
        return float(np.mean(s[:-1]))
    return float(np.mean(valid))


def build_causal_features(raw_df: pd.DataFrame, stat_type: str = "PTS") -> pd.DataFrame:
    """
    Transforms raw player game logs into leakage-free Stage-1 & Stage-2 feature tables.
    Requires columns from nba_player_game_logs.
    """
    df = raw_df.copy()
    df["game_date_dt"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["player_id", "game_date_dt", "game_id"]).reset_index(drop=True)

    df["target_stat"] = compute_stat_target(df, stat_type)
    safe_min = df["minutes"].clip(lower=1.0)
    df["target_rate"] = df["target_stat"] / safe_min
    df["pf_per36"] = (df["pf"] / safe_min) * 36.0
    df["fga_per_min"] = df["fga"] / safe_min
    df["fta_per_min"] = df["fta"] / safe_min
    df["fg3a_per_min"] = df["fg3a"] / safe_min

    # Schedule & rest features (strictly causal date diffs)
    prev_date = df.groupby("player_id")["game_date_dt"].shift(1)
    prev3_date = df.groupby("player_id")["game_date_dt"].shift(2)
    df["rest_days"] = (df["game_date_dt"] - prev_date).dt.days.fillna(3).clip(1, 10)
    df["is_b2b"] = (df["rest_days"] == 1).astype(int)
    df["is_3in4"] = ((df["game_date_dt"] - prev3_date).dt.days <= 3).fillna(False).astype(int)
    df["days_since_long_absence"] = (df["rest_days"] >= 10).astype(int)
    df["vegas_spread_abs"] = df["vegas_spread"].abs().fillna(4.5)

    g = df.groupby("player_id", group_keys=False)

    # Strictly shifted rolling minutes
    s_min = g["minutes"].shift(1)
    df["min_l3_mean"] = s_min.groupby(df["player_id"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["min_l5_mean"] = s_min.groupby(df["player_id"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["min_l10_mean"] = s_min.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).mean())
    df["min_l20_mean"] = s_min.groupby(df["player_id"]).transform(lambda s: s.rolling(20, min_periods=3).mean())
    df["min_l10_std"] = s_min.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(3.5)
    df["min_season_mean"] = s_min.groupby([df["player_id"], df["season"]]).transform(lambda s: s.expanding(min_periods=1).mean())

    s_start = g["started"].shift(1)
    df["started_l5_rate"] = s_start.groupby(df["player_id"]).transform(lambda s: s.rolling(5, min_periods=1).mean()).fillna(0.5)

    s_pf = g["pf_per36"].shift(1)
    df["pf_per36_l10"] = s_pf.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).mean()).fillna(2.5)

    # Strictly shifted rolling per-minute rates
    s_rate = g["target_rate"].shift(1)
    df["rate_l5_mean"] = s_rate.groupby(df["player_id"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["rate_l10_mean"] = s_rate.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).mean())
    df["rate_l10_median"] = s_rate.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).median())
    df["rate_l10_winsor_mean"] = s_rate.groupby(df["player_id"]).transform(
        lambda s: s.rolling(10, min_periods=2).apply(_winsorized_mean_10, raw=True)
    )
    rate_std = s_rate.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(0.15)
    df["rate_l10_cv"] = (rate_std / df["rate_l10_mean"].clip(lower=0.05)).clip(0.05, 1.5)
    df["rate_l20_mean"] = s_rate.groupby(df["player_id"]).transform(lambda s: s.rolling(20, min_periods=3).mean())
    df["rate_season_mean"] = s_rate.groupby([df["player_id"], df["season"]]).transform(lambda s: s.expanding(min_periods=1).mean())

    # Usage & shot-volume rates (shifted)
    for col, out_col in [
        ("usage_pct", "usage_l10_mean"),
        ("fga_per_min", "fga_per_min_l10"),
        ("fta_per_min", "fta_per_min_l10"),
        ("fg3a_per_min", "fg3a_per_min_l10"),
    ]:
        s_col = g[col].shift(1)
        df[out_col] = s_col.groupby(df["player_id"]).transform(lambda s: s.rolling(10, min_periods=2).mean())

    # Empirical Bayes shrunk 3P% (k = 360 prior, shifted)
    cum_3pm = g["fg3m"].shift(1).groupby(df["player_id"]).cumsum().fillna(0.0)
    cum_3pa = g["fg3a"].shift(1).groupby(df["player_id"]).cumsum().fillna(0.0)
    prior_3p = 0.355
    df["shrunk_3p_pct"] = (cum_3pm + 360.0 * prior_3p) / (cum_3pa + 360.0)

    # Team & opponent environment (already pre-game or shifted team rolling)
    df["team_pace_l10"] = df["team_pace"].fillna(99.0)
    df["opp_pace_l10"] = df["opp_pace"].fillna(99.0)
    df["opp_def_rating_l10"] = df["opp_def_rating"].fillna(113.5)

    # Drop cold-start rows with < 3 prior games
    df["prior_games"] = g.cumcount()
    df = df[df["prior_games"] >= 3].reset_index(drop=True)
    return df
