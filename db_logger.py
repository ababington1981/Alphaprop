"""
Step 1: Unified SQLite + Supabase REST Logger for SharpSlate Prop Markets.
Logs open_line, devig_sharp_prob, close_line, actual_stat, actual_minutes,
and both heuristic vs. LightGBM probabilities for live shadow-testing.
"""
from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import requests


def american_to_implied(odds: int) -> float:
    if odds < 0:
        return (-odds) / ((-odds) + 100.0)
    return 100.0 / (odds + 100.0)


def devig_two_way(odds_side: int, odds_opp: int, method: str = "multiplicative") -> float:
    """
    Removes sportsbook vig from a sharp two-way market (e.g. Pinnacle/Circa).
    Supports multiplicative (default) and power devigging.
    """
    p1 = american_to_implied(odds_side)
    p2 = american_to_implied(odds_opp)
    overround = p1 + p2
    if overround <= 0:
        return 0.5
    if method == "power":
        # Solve p1^k + p2^k = 1 via binary search
        lo, hi = 0.5, 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if (p1 ** mid) + (p2 ** mid) > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        return float(p1 ** k)
    return float(p1 / overround)


class PropMarketLogger:
    """
    Writes prop market snapshots & graded actuals to local SQLite and optionally
    mirrors to Supabase PostgREST when SUPABASE_URL + SUPABASE_SERVICE_KEY are set.
    """

    def __init__(
        self,
        sqlite_path: str = "sharpslate_props.db",
        schema_sql_path: Optional[str] = None,
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
    ):
        self.sqlite_path = sqlite_path
        self.supabase_url = (supabase_url or os.getenv("SUPABASE_URL", "")).rstrip("/")
        self.supabase_key = supabase_key or os.getenv("SUPABASE_SERVICE_KEY", "")
        self.conn = sqlite3.connect(self.sqlite_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema(schema_sql_path)

    def _init_schema(self, schema_sql_path: Optional[str]) -> None:
        if schema_sql_path is None:
            schema_sql_path = str(Path(__file__).with_name("schema.sql"))
        if os.path.exists(schema_sql_path):
            with open(schema_sql_path, "r", encoding="utf-8") as f:
                self.conn.executescript(f.read())
            self.conn.commit()

    def _sync_supabase(self, table: str, payload: Dict[str, Any]) -> None:
        if not (self.supabase_url and self.supabase_key):
            return
        url = f"{self.supabase_url}/rest/v1/{table}"
        headers = {
            "apikey": self.supabase_key,
            "Authorization": f"Bearer {self.supabase_key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=10)
        resp.raise_for_status()

    def log_open_line(
        self,
        *,
        game_date: str,
        season: str,
        game_id: str,
        player_id: int,
        player_name: str,
        team_abbr: str,
        opp_abbr: str,
        stat_type: str,
        side: str,
        open_line: float,
        open_odds: int,
        sharp_side_odds: Optional[int] = None,
        sharp_opp_odds: Optional[int] = None,
        devig_sharp_prob: Optional[float] = None,
        heuristic_prob: Optional[float] = None,
        lgbm_raw_prob: Optional[float] = None,
        lgbm_cal_prob: Optional[float] = None,
        lgbm_pred_minutes: Optional[float] = None,
        lgbm_pred_rate: Optional[float] = None,
        model_version: str = "lgbm_2stage_v1",
        record_id: Optional[str] = None,
    ) -> str:
        rec_id = record_id or f"{game_date}_{player_id}_{stat_type}_{side}_{uuid.uuid4().hex[:6]}"
        if devig_sharp_prob is None and sharp_side_odds is not None and sharp_opp_odds is not None:
            devig_sharp_prob = devig_two_way(sharp_side_odds, sharp_opp_odds)

        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "id": rec_id,
            "game_date": game_date,
            "season": season,
            "game_id": game_id,
            "player_id": int(player_id),
            "player_name": player_name,
            "team_abbr": team_abbr,
            "opp_abbr": opp_abbr,
            "stat_type": stat_type.upper(),
            "side": side.upper(),
            "open_line": float(open_line),
            "open_odds": int(open_odds),
            "devig_sharp_prob": devig_sharp_prob,
            "heuristic_prob": heuristic_prob,
            "lgbm_raw_prob": lgbm_raw_prob,
            "lgbm_cal_prob": lgbm_cal_prob,
            "lgbm_pred_minutes": lgbm_pred_minutes,
            "lgbm_pred_rate": lgbm_pred_rate,
            "model_version": model_version,
            "created_at": now_iso,
        }
        cols = ", ".join(payload.keys())
        placeholders = ", ".join(["?"] * len(payload))
        self.conn.execute(
            f"INSERT OR REPLACE INTO prop_market_log ({cols}) VALUES ({placeholders})",
            list(payload.values()),
        )
        self.conn.commit()
        self._sync_supabase("prop_market_log", payload)
        return rec_id

    def log_close_line(
        self,
        record_id: str,
        close_line: float,
        close_odds: int,
        close_opp_odds: Optional[int] = None,
        close_devig_prob: Optional[float] = None,
    ) -> None:
        if close_devig_prob is None and close_opp_odds is not None:
            close_devig_prob = devig_two_way(close_odds, close_opp_odds)

        row = self.conn.execute(
            "SELECT devig_sharp_prob FROM prop_market_log WHERE id = ?", (record_id,)
        ).fetchone()
        clv_delta = None
        if row and row["devig_sharp_prob"] is not None and close_devig_prob is not None:
            clv_delta = float(close_devig_prob - row["devig_sharp_prob"])

        self.conn.execute(
            """UPDATE prop_market_log
               SET close_line = ?, close_odds = ?, close_devig_prob = ?, clv_delta = ?
               WHERE id = ?""",
            (float(close_line), int(close_odds), close_devig_prob, clv_delta, record_id),
        )
        self.conn.commit()

    def grade_actual_result(
        self,
        record_id: str,
        actual_stat: float,
        actual_minutes: float,
        is_dnp_void: bool = False,
    ) -> Dict[str, Any]:
        row = self.conn.execute(
            "SELECT open_line, side, heuristic_prob, lgbm_cal_prob FROM prop_market_log WHERE id = ?",
            (record_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Prop record not found: {record_id}")

        if is_dnp_void or actual_minutes <= 0:
            actual_hit = None
            brier_h = None
            brier_l = None
        else:
            line = float(row["open_line"])
            side = str(row["side"]).upper()
            if actual_stat == line:
                actual_hit = None  # Push
            else:
                actual_hit = int(actual_stat > line) if side == "OVER" else int(actual_stat < line)
            brier_h = (
                float((row["heuristic_prob"] - actual_hit) ** 2)
                if (actual_hit is not None and row["heuristic_prob"] is not None)
                else None
            )
            brier_l = (
                float((row["lgbm_cal_prob"] - actual_hit) ** 2)
                if (actual_hit is not None and row["lgbm_cal_prob"] is not None)
                else None
            )

        graded_at = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """UPDATE prop_market_log
               SET actual_stat = ?, actual_minutes = ?, actual_hit = ?,
                   brier_heuristic = ?, brier_lgbm = ?, graded_at = ?
               WHERE id = ?""",
            (float(actual_stat), float(actual_minutes), actual_hit, brier_h, brier_l, graded_at, record_id),
        )
        self.conn.commit()
        return {
            "id": record_id,
            "actual_hit": actual_hit,
            "brier_heuristic": brier_h,
            "brier_lgbm": brier_l,
        }

    def close(self) -> None:
        self.conn.close()
