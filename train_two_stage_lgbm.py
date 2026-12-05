"""
Step 2B: Two-Stage LightGBM Trainer (Stage 1: Minutes, Stage 2: Per-Minute Rate)
with Strict Chronological Expanding-Window Purged Cross-Validation.
NEVER uses random K-Fold (which leaks future games into training).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd

from feature_schema import MINUTES_FEATURES, RATE_FEATURES, build_causal_features

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


@dataclass
class CVFoldMetrics:
    fold: int
    train_end_date: str
    val_start_date: str
    val_end_date: str
    minutes_mae: float
    rate_mae: float
    stat_mae: float


class ExpandingDateSplit:
    """
    Chronological expanding-window CV split by unique game_date with an embargo gap.
    Guarantees every validation game strictly post-dates all training games.
    """

    def __init__(self, n_splits: int = 5, embargo_days: int = 1, min_train_frac: float = 0.45):
        self.n_splits = n_splits
        self.embargo_days = embargo_days
        self.min_train_frac = min_train_frac

    def split(self, df: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        dates = np.sort(df["game_date_dt"].unique())
        n_dates = len(dates)
        if n_dates < self.n_splits + 2:
            raise ValueError(f"Not enough unique game dates ({n_dates}) for {self.n_splits} splits.")

        start_idx = max(1, int(n_dates * self.min_train_frac))
        val_span = max(1, (n_dates - start_idx) // self.n_splits)

        for fold in range(self.n_splits):
            train_end_idx = start_idx + fold * val_span
            val_start_idx = train_end_idx + self.embargo_days
            val_end_idx = min(n_dates, val_start_idx + val_span)
            if val_start_idx >= n_dates or val_start_idx >= val_end_idx:
                break

            train_cutoff = dates[train_end_idx - 1]
            val_start = dates[val_start_idx]
            val_end = dates[val_end_idx - 1]

            tr_mask = (df["game_date_dt"] <= train_cutoff).values
            va_mask = ((df["game_date_dt"] >= val_start) & (df["game_date_dt"] <= val_end)).values
            if tr_mask.sum() > 0 and va_mask.sum() > 0:
                yield np.where(tr_mask)[0], np.where(va_mask)[0]


class _RidgeFallbackRegressor:
    """Lightweight numpy Ridge fallback used ONLY if lightgbm is absent in offline smoke tests."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.w_: np.ndarray | None = None
        self.means_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None):
        Xv = X.to_numpy(dtype=float)
        self.means_ = np.nanmean(Xv, axis=0)
        self.means_ = np.where(np.isnan(self.means_), 0.0, self.means_)
        Xv = np.where(np.isnan(Xv), self.means_, Xv)
        Xb = np.column_stack([np.ones(len(Xv)), Xv])
        w = np.ones(len(Xv)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        W = w[:, None]
        reg = self.alpha * np.eye(Xb.shape[1])
        reg[0, 0] = 0.0
        self.w_ = np.linalg.solve((Xb * W).T @ Xb + reg, (Xb * W).T @ y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X.to_numpy(dtype=float)
        Xv = np.where(np.isnan(Xv), self.means_, Xv)
        Xb = np.column_stack([np.ones(len(Xv)), Xv])
        return Xb @ self.w_


def _make_lgbm_regressor(objective: str = "regression", alpha: float = 0.5):
    if HAS_LIGHTGBM:
        params = dict(
            objective=objective,
            n_estimators=450,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        if objective == "quantile":
            params["alpha"] = alpha
        return lgb.LGBMRegressor(**params)
    return _RidgeFallbackRegressor(alpha=15.0)


class TwoStagePropModel:
    """
    Stage 1: Predicts expected minutes (mean + residual sigma).
    Stage 2: Predicts expected per-minute stat rate weighted by actual_minutes.
    """

    def __init__(self, stat_type: str = "PTS"):
        self.stat_type = stat_type.upper()
        self.min_model = _make_lgbm_regressor("regression")
        self.rate_model = _make_lgbm_regressor("regression")
        self.min_residual_std: float = 4.2
        self.rate_cv_floor: float = 0.22

    def fit_with_timeseries_cv(
        self, df: pd.DataFrame, n_splits: int = 5, embargo_days: int = 1
    ) -> Tuple[List[CVFoldMetrics], pd.DataFrame]:
        splitter = ExpandingDateSplit(n_splits=n_splits, embargo_days=embargo_days)
        fold_metrics: List[CVFoldMetrics] = []
        oof_rows: List[pd.DataFrame] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(df), start=1):
            tr, va = df.iloc[tr_idx], df.iloc[va_idx]

            # Stage 1: Minutes
            m_model = _make_lgbm_regressor("regression")
            m_model.fit(tr[MINUTES_FEATURES], tr["minutes"].values)
            pred_min = np.clip(m_model.predict(va[MINUTES_FEATURES]), 6.0, 44.0)

            # Stage 2: Per-Minute Rate (weighted by actual minutes!)
            r_model = _make_lgbm_regressor("regression")
            r_model.fit(
                tr[RATE_FEATURES],
                tr["target_rate"].values,
                sample_weight=tr["minutes"].clip(lower=1.0).values,
            )
            pred_rate = np.clip(r_model.predict(va[RATE_FEATURES]), 0.01, None)
            pred_stat = pred_min * pred_rate

            min_mae = float(np.mean(np.abs(va["minutes"].values - pred_min)))
            rate_mae = float(np.mean(np.abs(va["target_rate"].values - pred_rate)))
            stat_mae = float(np.mean(np.abs(va["target_stat"].values - pred_stat)))

            fold_metrics.append(
                CVFoldMetrics(
                    fold=fold_idx,
                    train_end_date=str(tr["game_date"].max()),
                    val_start_date=str(va["game_date"].min()),
                    val_end_date=str(va["game_date"].max()),
                    minutes_mae=round(min_mae, 3),
                    rate_mae=round(rate_mae, 4),
                    stat_mae=round(stat_mae, 3),
                )
            )
            va_oof = va[["game_id", "game_date", "player_id", "player_name", "minutes", "target_stat"]].copy()
            va_oof["pred_minutes"] = pred_min
            va_oof["pred_rate"] = pred_rate
            va_oof["pred_stat"] = pred_stat
            va_oof["fold"] = fold_idx
            oof_rows.append(va_oof)

        oof_df = pd.concat(oof_rows, ignore_index=True)
        self.min_residual_std = float(np.std(oof_df["minutes"] - oof_df["pred_minutes"]))

        # Final production fit on full historical dataset
        self.min_model.fit(df[MINUTES_FEATURES], df["minutes"].values)
        self.rate_model.fit(
            df[RATE_FEATURES],
            df["target_rate"].values,
            sample_weight=df["minutes"].clip(lower=1.0).values,
        )
        return fold_metrics, oof_df

    def predict_components(self, X_row_or_df: pd.DataFrame) -> pd.DataFrame:
        pred_min = np.clip(self.min_model.predict(X_row_or_df[MINUTES_FEATURES]), 6.0, 44.0)
        pred_rate = np.clip(self.rate_model.predict(X_row_or_df[RATE_FEATURES]), 0.01, None)
        return pd.DataFrame({
            "pred_minutes": pred_min,
            "sigma_minutes": np.full(len(pred_min), self.min_residual_std),
            "pred_rate": pred_rate,
            "pred_stat_mean": pred_min * pred_rate,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Stage LightGBM NBA Prop Model.")
    parser.add_argument("--db", default="sharpslate_props.db")
    parser.add_argument("--stat", default="PTS")
    parser.add_argument("--out-dir", default="artifacts_lgbm")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    raw_df = pd.read_sql_query("SELECT * FROM nba_player_game_logs", conn)
    conn.close()

    feat_df = build_causal_features(raw_df, stat_type=args.stat)
    model = TwoStagePropModel(stat_type=args.stat)
    folds, oof_df = model.fit_with_timeseries_cv(feat_df, n_splits=5, embargo_days=1)

    os.makedirs(args.out_dir, exist_ok=True)
    oof_path = os.path.join(args.out_dir, f"oof_{args.stat.lower()}.csv")
    oof_df.to_csv(oof_path, index=False)

    summary = {
        "stat_type": args.stat.upper(),
        "engine": "lightgbm" if HAS_LIGHTGBM else "ridge_fallback",
        "rows_trained": len(feat_df),
        "min_residual_std": round(model.min_residual_std, 3),
        "folds": [f.__dict__ for f in folds],
    }
    with open(os.path.join(args.out_dir, f"cv_summary_{args.stat.lower()}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
