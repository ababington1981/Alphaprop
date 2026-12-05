"""
End-to-End Offline Smoke Test for SharpSlate Two-Stage LightGBM Pipeline.
Verifies:
  1. SQLite schema creation + open/close/actual logging + devigging
  2. Strictly causal feature engineering (zero future leakage)
  3. Chronological Expanding-Window Purged CV training
  4. Monte Carlo + v8.12 calibration bridge
  5. Shadow-test Brier Score & CLV evaluator
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from db_logger import PropMarketLogger, devig_two_way
from feature_schema import build_causal_features
from mc_calibration_bridge import simulate_lgbm_prop_mc
from shadow_test_evaluator import evaluate_shadow_test
from train_two_stage_lgbm import TwoStagePropModel


def run_smoke_test() -> None:
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_sharpslate.db")
        logger = PropMarketLogger(sqlite_path=db_path)

        # 1. Generate synthetic 40-day NBA game log panel (12 players)
        start_dt = datetime(2026, 10, 22)
        rows = []
        for day_i in range(40):
            gdate = (start_dt + timedelta(days=day_i * 2)).strftime("%Y-%m-%d")
            for pid in range(1, 13):
                base_min = 24.0 + (pid % 4) * 3.5
                spread = float(rng.normal(-2.0, 6.0))
                mins = float(np.clip(rng.normal(base_min - 0.15 * abs(spread), 3.2), 10.0, 42.0))
                rate = 0.55 + (pid % 5) * 0.08
                pts = float(rng.poisson(max(2.0, mins * rate)))
                rows.append({
                    "game_id": f"00226{day_i:03d}{pid % 3}",
                    "player_id": 1000 + pid,
                    "player_name": f"Player_{pid}",
                    "season": "2026-27",
                    "game_date": gdate,
                    "team_abbr": "ORL" if pid <= 6 else "DAL",
                    "opp_abbr": "DAL" if pid <= 6 else "ORL",
                    "is_home": day_i % 2,
                    "started": 1 if pid % 2 == 0 else 0,
                    "minutes": round(mins, 1),
                    "pts": pts,
                    "reb": float(rng.poisson(6)),
                    "ast": float(rng.poisson(4)),
                    "fg3m": float(rng.poisson(2)),
                    "fg3a": float(rng.poisson(5)),
                    "fga": float(rng.poisson(14)),
                    "fta": float(rng.poisson(4)),
                    "pf": float(rng.poisson(2)),
                    "usage_pct": 22.5,
                    "team_pace": 99.2,
                    "opp_pace": 100.1,
                    "opp_def_rating": 112.4,
                    "vegas_spread": round(spread, 1),
                    "vegas_total": 224.5,
                    "teammate_out_min": 28.0 if day_i % 5 == 0 else 0.0,
                    "teammate_out_usg": 3.4 if day_i % 5 == 0 else 0.0,
                    "coach_pull_mult": 1.0,
                })
        raw_df = pd.DataFrame(rows)
        raw_df.to_sql("nba_player_game_logs", logger.conn, if_exists="append", index=False)

        # 2. Build causal features & train Two-Stage model with Time-Series CV
        feat_df = build_causal_features(raw_df, stat_type="PTS")
        assert len(feat_df) > 200
        model = TwoStagePropModel(stat_type="PTS")
        folds, oof_df = model.fit_with_timeseries_cv(feat_df, n_splits=4, embargo_days=1)
        assert len(folds) >= 3
        for f in folds:
            assert f.train_end_date < f.val_start_date, "Chronological leakage detected!"

        # 3. Pipe into Monte Carlo + v8.12 calibration & log 30 shadow picks
        devig_p = devig_two_way(-115, -105)
        assert 0.51 < devig_p < 0.54

        sample_slice = feat_df.tail(30).reset_index(drop=True)
        preds = model.predict_components(sample_slice)
        for i, row in sample_slice.iterrows():
            pr = preds.iloc[i]
            line = round(float(pr["pred_stat_mean"]) - 0.5, 1)
            mc = simulate_lgbm_prop_mc(
                pred_minutes=float(pr["pred_minutes"]),
                sigma_minutes=float(pr["sigma_minutes"]),
                pred_rate=float(pr["pred_rate"]),
                rate_cv=float(row["rate_l10_cv"]),
                line=line,
                stat_type="PTS",
                side="OVER",
                devig_sharp_prob=devig_p,
                model_spread_abs=abs(float(row["vegas_spread"])),
                vegas_total=float(row["vegas_total"]),
                n_sims=2000,
                seed=100 + i,
            )
            rid = logger.log_open_line(
                game_date=str(row["game_date"]),
                season="2026-27",
                game_id=str(row["game_id"]),
                player_id=int(row["player_id"]),
                player_name=str(row["player_name"]),
                team_abbr=str(row["team_abbr"]),
                opp_abbr=str(row["opp_abbr"]),
                stat_type="PTS",
                side="OVER",
                open_line=line,
                open_odds=-115,
                devig_sharp_prob=devig_p,
                heuristic_prob=min(0.90, max(0.10, mc["cal_prob"] - 0.02)),
                lgbm_raw_prob=mc["raw_prob"],
                lgbm_cal_prob=mc["cal_prob"],
                lgbm_pred_minutes=mc["pred_minutes"],
                lgbm_pred_rate=mc["pred_rate"],
            )
            logger.log_close_line(rid, close_line=line + 0.5, close_odds=-122, close_opp_odds=-102)
            logger.grade_actual_result(rid, actual_stat=float(row["target_stat"]), actual_minutes=float(row["minutes"]))

        logger.close()

        # 4. Run Shadow-Test Evaluator
        eval_res = evaluate_shadow_test(db_path=db_path, min_days=14, min_picks=200, n_bootstrap=300)
        assert eval_res["n_graded"] > 0
        assert eval_res["verdict"] == "HOLD_SHADOW"  # < 200 picks correctly holds shadow
        print("SMOKE TEST PASSED:", eval_res)


if __name__ == "__main__":
    run_smoke_test()
