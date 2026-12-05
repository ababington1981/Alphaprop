"""
Step 3B: 2-3 Week Shadow-Test Evaluator (Brier Score, BSS & CLV Promotion Gate).
Compares Two-Stage LightGBM vs. Heuristic v8.12 rules on paired graded picks in
SQLite/Supabase before promoting LightGBM to live picks.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Dict, Any

import numpy as np
import pandas as pd


def evaluate_shadow_test(
    db_path: str = "sharpslate_props.db",
    min_days: int = 14,
    min_picks: int = 200,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """SELECT * FROM prop_market_log
           WHERE actual_hit IS NOT NULL
             AND heuristic_prob IS NOT NULL
             AND lgbm_cal_prob IS NOT NULL""",
        conn,
    )
    if df.empty:
        conn.close()
        return {"status": "NO_GRADED_SHADOW_ROWS", "verdict": "HOLD_SHADOW"}

    y = df["actual_hit"].astype(float).values
    p_h = df["heuristic_prob"].astype(float).values
    p_l = df["lgbm_cal_prob"].astype(float).values
    p_ref = df["close_devig_prob"].fillna(df["devig_sharp_prob"]).fillna(0.52).astype(float).values

    brier_h_arr = (p_h - y) ** 2
    brier_l_arr = (p_l - y) ** 2
    brier_ref_arr = (p_ref - y) ** 2

    brier_h = float(np.mean(brier_h_arr))
    brier_l = float(np.mean(brier_l_arr))
    brier_ref = float(np.mean(brier_ref_arr))

    bss_h = 1.0 - (brier_h / max(1e-6, brier_ref))
    bss_l = 1.0 - (brier_l / max(1e-6, brier_ref))

    # Paired bootstrap 95% CI on (Brier_Heuristic - Brier_LGBM); positive = LGBM is better
    rng = np.random.default_rng(seed)
    diffs = brier_h_arr - brier_l_arr
    boot_means = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(n_bootstrap)]
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    # CLV comparison on picks each model would actually bet (>= 58% cal prob)
    clv_series = df["clv_delta"].dropna()
    mean_clv_h = float(df.loc[df["heuristic_prob"] >= 0.58, "clv_delta"].mean()) if len(clv_series) else 0.0
    mean_clv_l = float(df.loc[df["lgbm_cal_prob"] >= 0.58, "clv_delta"].mean()) if len(clv_series) else 0.0
    if np.isnan(mean_clv_h):
        mean_clv_h = 0.0
    if np.isnan(mean_clv_l):
        mean_clv_l = 0.0

    dates = pd.to_datetime(df["game_date"])
    span_days = int((dates.max() - dates.min()).days) + 1
    n_graded = len(df)

    if n_graded < min_picks or span_days < min_days:
        verdict = "HOLD_SHADOW"
    elif brier_l < brier_h and ci_low > 0.0 and mean_clv_l >= mean_clv_h - 0.005:
        verdict = "PROMOTE"
    elif brier_l > brier_h + 0.015:
        verdict = "ROLLBACK"
    else:
        verdict = "HOLD_SHADOW"

    result = {
        "run_id": f"shadow_{uuid.uuid4().hex[:8]}",
        "eval_start_date": str(df["game_date"].min()),
        "eval_end_date": str(df["game_date"].max()),
        "span_days": span_days,
        "n_graded": n_graded,
        "brier_heuristic": round(brier_h, 5),
        "brier_lgbm": round(brier_l, 5),
        "brier_improvement": round(brier_h - brier_l, 5),
        "brier_diff_ci_low": round(ci_low, 5),
        "brier_diff_ci_high": round(ci_high, 5),
        "bss_heuristic": round(bss_h, 4),
        "bss_lgbm": round(bss_l, 4),
        "mean_clv_heuristic": round(mean_clv_h, 4),
        "mean_clv_lgbm": round(mean_clv_l, 4),
        "verdict": verdict,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    conn.execute(
        """INSERT INTO shadow_eval_runs
           (run_id, eval_start_date, eval_end_date, n_graded, brier_heuristic, brier_lgbm,
            brier_diff_ci_low, brier_diff_ci_high, bss_heuristic, bss_lgbm,
            mean_clv_heuristic, mean_clv_lgbm, verdict, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            result["run_id"], result["eval_start_date"], result["eval_end_date"],
            result["n_graded"], result["brier_heuristic"], result["brier_lgbm"],
            result["brier_diff_ci_low"], result["brier_diff_ci_high"],
            result["bss_heuristic"], result["bss_lgbm"],
            result["mean_clv_heuristic"], result["mean_clv_lgbm"],
            result["verdict"], result["created_at"],
        ),
    )
    conn.commit()
    conn.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2-3 week LightGBM shadow test.")
    parser.add_argument("--db", default="sharpslate_props.db")
    parser.add_argument("--min-days", type=int, default=14)
    parser.add_argument("--min-picks", type=int, default=200)
    args = parser.parse_args()
    res = evaluate_shadow_test(args.db, min_days=args.min_days, min_picks=args.min_picks)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
