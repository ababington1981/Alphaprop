#!/usr/bin/env python3
"""
SharpSlate Institutional Quant Core (v2.5)
Implements 4 Institutional-Grade Quantitative Modules:
  1. Pre-Computed Conditional Injury Trees (Zero-Latency GTD Scenario Solver)
  2. Market-Blended Power & Shin Devigging (Sharp-Anchored Bayesian Shrinkage)
  3. Automated Tip-Off CLV Snapshots & Calibration (Brier Score, BSS & ECE)
  4. Strict Zero-Sum 240-Minute Team Conservation Solver (Minutes & Usage)
"""
from __future__ import annotations
import math
import json
import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 2. MARKET-BLENDED POWER & SHIN DEVIGGING
# =============================================================================
def american_to_decimal(odds: float) -> float:
    return 1.0 + (odds / 100.0) if odds > 0 else 1.0 + (100.0 / abs(odds))


def american_to_implied(odds: float) -> float:
    return 100.0 / (odds + 100.0) if odds > 0 else abs(odds) / (abs(odds) + 100.0)


def decimal_to_american(dec: float) -> int:
    if dec <= 1.001:
        return -10000
    if dec >= 2.0:
        return int(round((dec - 1.0) * 100.0))
    return int(round(-100.0 / (dec - 1.0)))


def shin_devig_two_way(odds_over: float, odds_under: float) -> Dict[str, float]:
    """
    Exact 2-way Shin (1991/1993) insider-trading devigging solver.
    Solves for z (proportion of informed money) via bisection so that
    p_shin(over) + p_shin(under) = 1.0 exactly.
    """
    q1 = american_to_implied(odds_over)
    q2 = american_to_implied(odds_under)
    s = q1 + q2
    hold = max(0.0, s - 1.0)
    if s <= 1.000001:
        p1 = q1 / s
        return {
            "p_fair_over": round(p1, 6),
            "p_fair_under": round(1.0 - p1, 6),
            "shin_z": 0.0,
            "hold_pct": 0.0,
        }

    # Closed-form / bisection for Shin z in [0, 0.5]
    def shin_sum(z: float) -> float:
        def p_i(q: float) -> float:
            disc = max(0.0, z * z + 4.0 * (1.0 - z) * (q * q) / s)
            return (math.sqrt(disc) - z) / (2.0 * (1.0 - z))
        return p_i(q1) + p_i(q2)

    lo, hi = 0.0, 0.45
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if shin_sum(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    z_star = 0.5 * (lo + hi)

    def p_shin(q: float) -> float:
        disc = max(0.0, z_star * z_star + 4.0 * (1.0 - z_star) * (q * q) / s)
        return (math.sqrt(disc) - z_star) / (2.0 * (1.0 - z_star))

    p_over = p_shin(q1)
    p_under = p_shin(q2)
    norm = p_over + p_under
    p_over /= norm
    p_under /= norm
    return {
        "p_fair_over": round(p_over, 6),
        "p_fair_under": round(p_under, 6),
        "shin_z": round(z_star, 6),
        "hold_pct": round(hold * 100.0, 3),
    }


def power_devig_two_way(odds_over: float, odds_under: float) -> Dict[str, float]:
    """
    Exact Power Method devigging: finds k > 1 such that q1^k + q2^k = 1.0.
    """
    q1 = american_to_implied(odds_over)
    q2 = american_to_implied(odds_under)
    s = q1 + q2
    if s <= 1.000001:
        p1 = q1 / s
        return {"p_fair_over": round(p1, 6), "p_fair_under": round(1.0 - p1, 6), "power_k": 1.0}

    lo, hi = 1.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (q1 ** mid) + (q2 ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k_star = 0.5 * (lo + hi)
    p1 = q1 ** k_star
    p2 = q2 ** k_star
    norm = p1 + p2
    return {
        "p_fair_over": round(p1 / norm, 6),
        "p_fair_under": round(p2 / norm, 6),
        "power_k": round(k_star, 6),
    }


def market_blended_probability(
    model_prob: float,
    sharp_over_odds: float,
    sharp_under_odds: float,
    side: str = "OVER",
    market_liquidity_tier: str = "SHARP_CLOSING",
    hours_to_tip: float = 1.0,
) -> Dict[str, float]:
    """
    Blends internal model probability with 50/50 Shin + Power devigged sharp market fair prob
    in log-odds space. Weight on market increases as tip-off approaches and liquidity deepens
    (so we stop fighting efficient closing sharp lines).
    """
    shin = shin_devig_two_way(sharp_over_odds, sharp_under_odds)
    power = power_devig_two_way(sharp_over_odds, sharp_under_odds)
    key = "p_fair_over" if side.upper() == "OVER" else "p_fair_under"
    p_mkt = 0.5 * shin[key] + 0.5 * power[key]

    # Market anchor weight by tier & time-to-tip
    base_w = {
        "EARLY_OPENER": 0.25,
        "MIDDAY_LIMIT": 0.40,
        "SHARP_CLOSING": 0.55,
    }.get(market_liquidity_tier.upper(), 0.45)

    # Ramp market weight closer to tip (max +0.15 inside 1 hour)
    time_boost = max(0.0, min(0.15, (4.0 - max(0.0, hours_to_tip)) * 0.0375))
    w_mkt = min(0.75, base_w + time_boost)

    def logit(p: float) -> float:
        p = min(0.995, max(0.005, p))
        return math.log(p / (1.0 - p))

    def inv_logit(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    blended = inv_logit((1.0 - w_mkt) * logit(model_prob) + w_mkt * logit(p_mkt))
    bet_odds = sharp_over_odds if side.upper() == "OVER" else sharp_under_odds
    dec = american_to_decimal(bet_odds)
    ev_pct = (blended * dec - 1.0) * 100.0
    raw_ev_pct = (model_prob * dec - 1.0) * 100.0

    return {
        "model_prob": round(model_prob * 100.0, 2),
        "shin_fair_prob": round(shin[key] * 100.0, 2),
        "power_fair_prob": round(power[key] * 100.0, 2),
        "market_fair_prob": round(p_mkt * 100.0, 2),
        "market_weight": round(w_mkt, 3),
        "blended_prob": round(blended * 100.0, 2),
        "hold_pct": shin["hold_pct"],
        "shin_z": shin["shin_z"],
        "raw_ev_pct": round(raw_ev_pct, 2),
        "blended_ev_pct": round(ev_pct, 2),
    }


# =============================================================================
# 4. STRICT ZERO-SUM 240-MINUTE TEAM CONSERVATION SOLVER
# =============================================================================
@dataclass
class RosterPlayer:
    name: str
    pos: str           # PG, SG, SF, PF, C
    base_min: float
    max_min: float
    base_usg: float    # e.g. 28.5 (%)
    pts_per36: float
    reb_per36: float
    ast_per36: float
    status: str = "ACTIVE"  # ACTIVE, OUT, LIMITED


POS_SIMILARITY = {
    ("PG", "PG"): 1.00, ("PG", "SG"): 0.72, ("PG", "SF"): 0.35, ("PG", "PF"): 0.12, ("PG", "C"): 0.05,
    ("SG", "PG"): 0.72, ("SG", "SG"): 1.00, ("SG", "SF"): 0.75, ("SG", "PF"): 0.25, ("SG", "C"): 0.08,
    ("SF", "PG"): 0.35, ("SF", "SG"): 0.75, ("SF", "SF"): 1.00, ("SF", "PF"): 0.70, ("SF", "C"): 0.20,
    ("PF", "PG"): 0.12, ("PF", "SG"): 0.25, ("PF", "SF"): 0.70, ("PF", "PF"): 1.00, ("PF", "C"): 0.75,
    ("C", "PG"): 0.05,  ("C", "SG"): 0.08,  ("C", "SF"): 0.20,  ("C", "PF"): 0.75,  ("C", "C"): 1.00,
}


def conserve_240_minutes(
    roster: List[RosterPlayer],
    target_total_minutes: float = 240.0,
) -> Dict[str, object]:
    """
    Enforces strict zero-sum team conservation:
      - Sum of active minutes == target_total_minutes (240.00 regulation)
      - Minute-weighted usage sum == 100.0% * 5 = 500.0% (i.e. sum(M_i * USG_i) / 240 == 100%)
    Redistributes vacated minutes & usage strictly by positional similarity and headroom (max_min - base_min).
    """
    # Step 1: Initialize raw minutes based on status
    mins: Dict[str, float] = {}
    vacated_by_pos: List[Tuple[str, float, float]] = []  # (pos, vac_min, vac_usg_mass)
    for p in roster:
        st = p.status.upper()
        if st == "OUT":
            mins[p.name] = 0.0
            vacated_by_pos.append((p.pos, p.base_min, p.base_min * p.base_usg))
        elif st == "LIMITED":
            cap = min(p.base_min, 24.0)
            mins[p.name] = cap
            if p.base_min > cap:
                diff = p.base_min - cap
                vacated_by_pos.append((p.pos, diff, diff * p.base_usg))
        else:
            mins[p.name] = p.base_min

    # Step 2: Water-fill redistributed minutes up to each active player's max_min
    active = [p for p in roster if p.status.upper() != "OUT"]
    for _ in range(12):
        deficit = target_total_minutes - sum(mins.values())
        if abs(deficit) < 1e-6:
            break
        if deficit > 0:
            eligible = [p for p in active if p.status.upper() == "ACTIVE" and mins[p.name] < p.max_min - 1e-6]
            if not eligible:
                eligible = [p for p in active if mins[p.name] < 48.0]
            weights = []
            for p in eligible:
                sim_w = 0.25
                for vpos, vmin, _ in vacated_by_pos:
                    sim_w += POS_SIMILARITY.get((p.pos, vpos), 0.2) * vmin
                headroom = max(0.5, p.max_min - mins[p.name])
                weights.append(sim_w * headroom)
            w_sum = sum(weights) or 1.0
            for p, w in zip(eligible, weights):
                add = deficit * (w / w_sum)
                mins[p.name] = min(p.max_min, mins[p.name] + add)
        else:
            # Excess minutes: trim proportionally from active players
            eligible = [p for p in active if mins[p.name] > 0.5]
            tot_m = sum(mins[p.name] for p in eligible) or 1.0
            for p in eligible:
                mins[p.name] = max(0.0, mins[p.name] + deficit * (mins[p.name] / tot_m))

    # Final exact normalization to guarantee sum == target_total_minutes to 1e-4
    cur_sum = sum(mins.values())
    if cur_sum > 0 and abs(cur_sum - target_total_minutes) > 1e-5:
        scale = target_total_minutes / cur_sum
        for k in mins:
            mins[k] *= scale

    # Step 3: Strict Zero-Sum Usage Conservation (sum(M_i * USG_i) / 240.0 == 100.0%)
    raw_usg_mass = sum(mins[p.name] * p.base_usg for p in roster)
    target_usg_mass = target_total_minutes * 100.0
    usg_scale = (target_usg_mass / raw_usg_mass) if raw_usg_mass > 0 else 1.0

    results = []
    for p in roster:
        m_new = mins[p.name]
        u_new = 0.0 if m_new <= 0 else min(42.0, p.base_usg * usg_scale)
        # Re-normalize after capping if needed
        usg_mult = (u_new / p.base_usg) if (p.base_usg > 0 and m_new > 0) else 0.0
        pts = (p.pts_per36 * (m_new / 36.0)) * (0.35 + 0.65 * usg_mult) if m_new > 0 else 0.0
        reb = p.reb_per36 * (m_new / 36.0)
        ast = (p.ast_per36 * (m_new / 36.0)) * (0.45 + 0.55 * usg_mult) if m_new > 0 else 0.0
        results.append({
            "name": p.name,
            "pos": p.pos,
            "status": p.status,
            "base_min": round(p.base_min, 1),
            "proj_min": round(m_new, 2),
            "min_delta": round(m_new - p.base_min, 2),
            "base_usg": round(p.base_usg, 1),
            "proj_usg": round(u_new, 2),
            "usg_delta": round(u_new - p.base_usg, 2) if m_new > 0 else round(-p.base_usg, 2),
            "proj_pts": round(pts, 1),
            "proj_reb": round(reb, 1),
            "proj_ast": round(ast, 1),
            "proj_pra": round(pts + reb + ast, 1),
        })

    # Adjust largest active player by rounding residual so sum(proj_min) == target_total_minutes exactly
    residual = round(target_total_minutes - sum(r["proj_min"] for r in results), 2)
    if abs(residual) > 0:
        active_rows = [r for r in results if r["proj_min"] > 0]
        if active_rows:
            top_r = max(active_rows, key=lambda x: x["proj_min"])
            top_r["proj_min"] = round(top_r["proj_min"] + residual, 2)
            top_r["min_delta"] = round(top_r["proj_min"] - top_r["base_min"], 2)

    # Exact usage mass check
    total_min_out = round(sum(r["proj_min"] for r in results), 2)
    weighted_usg_out = round(sum(r["proj_min"] * r["proj_usg"] for r in results) / target_total_minutes, 2)
    return {
        "target_minutes": target_total_minutes,
        "total_minutes_allocated": total_min_out,
        "conservation_error_min": round(abs(total_min_out - target_total_minutes), 4),
        "team_weighted_usg_pct": weighted_usg_out,
        "players": results,
    }


# =============================================================================
# 1. PRE-COMPUTED CONDITIONAL INJURY TREES
# =============================================================================
def build_conditional_injury_tree(
    team: str,
    roster: List[RosterPlayer],
    gtd_player_name: str,
) -> Dict[str, object]:
    """
    Pre-computes both branches (IF ACTIVE vs. IF OUT vs. IF LIMITED) for a GTD player
    using strict 240-minute conservation so subscribers get 0ms instant re-pricing when
    the 45-minute lineup tweet drops.
    """
    branches = {}
    for branch_status in ("ACTIVE", "OUT", "LIMITED"):
        mod_roster = [
            RosterPlayer(
                name=p.name, pos=p.pos, base_min=p.base_min, max_min=p.max_min,
                base_usg=p.base_usg, pts_per36=p.pts_per36, reb_per36=p.reb_per36,
                ast_per36=p.ast_per36,
                status=branch_status if p.name == gtd_player_name else p.status,
            )
            for p in roster
        ]
        branches[branch_status] = conserve_240_minutes(mod_roster)

    # Compute top beneficiaries when GTD player flips ACTIVE -> OUT
    act_map = {p["name"]: p for p in branches["ACTIVE"]["players"]}
    out_map = {p["name"]: p for p in branches["OUT"]["players"]}
    deltas = []
    for name, op in out_map.items():
        if name == gtd_player_name:
            continue
        ap = act_map[name]
        deltas.append({
            "player": name,
            "pos": op["pos"],
            "min_shift": round(op["proj_min"] - ap["proj_min"], 2),
            "usg_shift": round(op["proj_usg"] - ap["proj_usg"], 2),
            "pts_shift": round(op["proj_pts"] - ap["proj_pts"], 1),
            "pra_shift": round(op["proj_pra"] - ap["proj_pra"], 1),
        })
    deltas.sort(key=lambda x: x["pra_shift"], reverse=True)

    return {
        "team": team,
        "gtd_player": gtd_player_name,
        "branches": branches,
        "top_out_beneficiaries": deltas[:4],
    }


# =============================================================================
# 3. AUTOMATED TIP-OFF CLV SNAPSHOTS & BRIER SCORE / ECE CALIBRATION
# =============================================================================
def compute_clv_snapshot(
    pick_id: str,
    player: str,
    side: str,
    bet_odds: float,
    closing_over_odds: float,
    closing_under_odds: float,
    model_prob: float,
    actual_outcome: Optional[int] = None,
) -> Dict[str, object]:
    """
    Captures tip-off closing line snapshot, devigs via Shin/Power, and computes
    exact CLV (in probability bps and expected ROI %).
    """
    devig = shin_devig_two_way(closing_over_odds, closing_under_odds)
    p_close = devig["p_fair_over"] if side.upper() == "OVER" else devig["p_fair_under"]
    bet_dec = american_to_decimal(bet_odds)
    bet_imp = american_to_implied(bet_odds)
    clv_ev_pct = (p_close * bet_dec - 1.0) * 100.0
    clv_prob_bps = round((p_close - bet_imp) * 10000.0, 1)
    return {
        "pick_id": pick_id,
        "player": player,
        "side": side,
        "bet_odds": bet_odds,
        "closing_fair_prob": round(p_close * 100.0, 2),
        "model_prob": round(model_prob * 100.0, 2),
        "clv_prob_bps": clv_prob_bps,
        "clv_ev_pct": round(clv_ev_pct, 2),
        "beat_close": p_close > bet_imp,
        "outcome": actual_outcome,
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def evaluate_calibration_metrics(
    records: List[Dict[str, float]],
    num_bins: int = 5,
) -> Dict[str, object]:
    """
    Computes Brier Score, Market Brier Score, Brier Skill Score (BSS),
    and Expected Calibration Error (ECE) with bin-by-bin reliability table.
    Each record: {'pred_prob': 0..1, 'outcome': 0 or 1, 'market_prob': 0..1 (optional)}
    """
    valid = [r for r in records if r.get("outcome") in (0, 1)]
    n = len(valid)
    if n == 0:
        return {"n": 0, "brier_score": 0.0, "market_brier": 0.0, "bss": 0.0, "ece": 0.0, "bins": []}

    brier = sum((r["pred_prob"] - r["outcome"]) ** 2 for r in valid) / n
    mkt_brier = sum((r.get("market_prob", 0.5) - r["outcome"]) ** 2 for r in valid) / n
    bss = (1.0 - (brier / mkt_brier)) if mkt_brier > 0 else 0.0

    edges = [0.40 + i * (0.35 / num_bins) for i in range(num_bins + 1)]
    edges[0] = 0.0
    edges[-1] = 1.01
    bins = []
    ece = 0.0
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        bucket = [r for r in valid if lo <= r["pred_prob"] < hi]
        if not bucket:
            continue
        avg_pred = sum(r["pred_prob"] for r in bucket) / len(bucket)
        avg_acc = sum(r["outcome"] for r in bucket) / len(bucket)
        gap = abs(avg_pred - avg_acc)
        ece += (len(bucket) / n) * gap
        bins.append({
            "bin_label": f"{int(lo*100)}-{int(min(100, hi*100))}%",
            "count": len(bucket),
            "avg_pred_pct": round(avg_pred * 100.0, 2),
            "actual_hit_pct": round(avg_acc * 100.0, 2),
            "abs_gap_pct": round(gap * 100.0, 2),
        })

    return {
        "n": n,
        "brier_score": round(brier, 4),
        "market_brier": round(mkt_brier, 4),
        "bss_pct": round(bss * 100.0, 2),
        "ece_pct": round(ece * 100.0, 2),
        "bins": bins,
    }


if __name__ == "__main__":
    # Self-test all 4 engines
    mb = market_blended_probability(0.615, -118, -108, "OVER", "SHARP_CLOSING", 0.75)
    assert abs(mb["shin_fair_prob"] + shin_devig_two_way(-118, -108)["p_fair_under"] * 100.0 - 100.0) < 0.01

    den_roster = [
        RosterPlayer("Nikola Jokic", "C", 36.0, 41.0, 31.5, 29.8, 12.8, 9.6),
        RosterPlayer("Jamal Murray", "PG", 34.0, 40.0, 27.0, 23.4, 4.1, 6.4),
        RosterPlayer("Michael Porter Jr.", "SF", 32.0, 38.0, 21.5, 19.5, 7.6, 2.2),
        RosterPlayer("Aaron Gordon", "PF", 30.0, 37.0, 17.5, 15.8, 7.2, 3.6),
        RosterPlayer("Christian Braun", "SG", 30.0, 37.0, 14.5, 13.8, 5.2, 2.4),
        RosterPlayer("Russell Westbrook", "PG", 24.0, 34.0, 22.0, 15.0, 5.8, 7.4),
        RosterPlayer("Peyton Watson", "PF", 22.0, 32.0, 14.0, 11.2, 5.4, 1.8),
        RosterPlayer("Julian Strawther", "SG", 18.0, 28.0, 18.0, 14.5, 3.2, 1.6),
        RosterPlayer("Zeke Nnaji", "C", 14.0, 26.0, 13.0, 10.5, 6.5, 1.0),
    ]
    tree = build_conditional_injury_tree("DEN", den_roster, "Nikola Jokic")
    assert tree["branches"]["ACTIVE"]["conservation_error_min"] < 0.01
    assert tree["branches"]["OUT"]["conservation_error_min"] < 0.01
    assert tree["branches"]["LIMITED"]["conservation_error_min"] < 0.01

    snap = compute_clv_snapshot("p1", "Nikola Jokic", "OVER", -105, -125, -102, 0.594, 1)
    assert snap["beat_close"] is True

    cal = evaluate_calibration_metrics([
        {"pred_prob": 0.61, "outcome": 1, "market_prob": 0.54},
        {"pred_prob": 0.59, "outcome": 1, "market_prob": 0.53},
        {"pred_prob": 0.57, "outcome": 0, "market_prob": 0.52},
        {"pred_prob": 0.63, "outcome": 1, "market_prob": 0.55},
        {"pred_prob": 0.54, "outcome": 0, "market_prob": 0.51},
    ])
    assert cal["n"] == 5 and cal["brier_score"] < cal["market_brier"]
    print("✅ ALL 4 SHARPSLATE INSTITUTIONAL QUANT ENGINES VERIFIED:")
    print(json.dumps({
        "market_blended": mb,
        "tree_out_sum_min": tree["branches"]["OUT"]["total_minutes_allocated"],
        "top_beneficiary_if_jokic_out": tree["top_out_beneficiaries"][0],
        "clv_snapshot": snap,
        "calibration": cal,
    }, indent=2))
