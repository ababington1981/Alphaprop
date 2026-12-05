# SharpSlate Two-Stage LightGBM Prop Pipeline

Production scaffold for logging live prop markets, backfilling 3–5 seasons of NBA game logs, training a leakage-free Two-Stage LightGBM (Minutes + Per-Minute Rate) model, piping predictions into SharpSlate v8.12's Monte Carlo & calibration core, and shadow-testing against heuristic rules.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Initialize SQLite (or run schema.sql in Supabase SQL Editor) & run offline smoke test
python3 test_pipeline_smoke.py

# 2. Backfill 5 seasons of NBA game logs + causal teammate-out vacuums
python3 backfill_nba_data.py --seasons 2021-22 2022-23 2023-24 2024-25 2025-26 --db sharpslate_props.db

# 3. Train Two-Stage LightGBM with Chronological Expanding-Window Purged CV
python3 train_two_stage_lgbm.py --db sharpslate_props.db --stat PTS --out-dir artifacts_lgbm

# 4. Run 2–3 Week Shadow-Test Promotion Gate (Brier Score, BSS & CLV)
python3 shadow_test_evaluator.py --db sharpslate_props.db --min-days 14 --min-picks 200
```

## Plugging Into Your Render FastAPI Backend

1. Import `PropMarketLogger` from `db_logger.py` and set `SUPABASE_URL` + `SUPABASE_SERVICE_KEY` in Render environment variables.
2. On Pulse 1–3 generation, call `logger.log_open_line(...)` with both `heuristic_prob` and `lgbm_cal_prob` (from `mc_calibration_bridge.simulate_lgbm_prop_mc`).
3. At tip-off, call `logger.log_close_line(...)` with Pinnacle/Unabated closing two-way odds; after final box scores, call `logger.grade_actual_result(...)`.
4. Run `shadow_test_evaluator.py` weekly—promote LightGBM to live picks only when `verdict == "PROMOTE"` (`n >= 200`, `>= 14` days, strictly lower Brier Score with 95% CI > 0, and non-degraded CLV).
