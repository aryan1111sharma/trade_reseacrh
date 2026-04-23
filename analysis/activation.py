# ═══════════════════════════════════════════════════════════════
#   analysis/activation.py
#   Maps the market's daily human activation cycle.
#   Finds power zones, dead zones, and post-activation behavior.
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (ACTIVATION_SMOOTHING, POWER_ZONE_TOP_N,
                    DEAD_ZONE_BOTTOM_N, LOGS_DIR)


# ───────────────────────────────────────────────────────────────
#  MAIN FUNCTION
# ───────────────────────────────────────────────────────────────

def compute_activation(df: pd.DataFrame,
                       metric: str = "volume") -> pd.DataFrame:
    """
    Computes activity score for every 15m slot of the day.

    metric options:
      'volume'      → raw traded volume per slot
      'aggression'  → taker buy ratio (who was aggressive)
      'range'       → high - low (pure price movement)
      'trades'      → number of trades (crowd participation)
      'composite'   → equal blend of all four

    Returns a DataFrame indexed by time_slot (0–95)
    with activity scores, normalized scores, and consistency.
    """

    df = df.copy()

    # Extract time components
    df["time_slot"]   = df.index.hour * 4 + df.index.minute // 15
    df["hour"]        = df.index.hour
    df["minute"]      = df.index.minute
    df["day_of_week"] = df.index.dayofweek
    df["date"]        = df.index.date

    # Compute the raw activity metric
    df["activity_raw"] = _compute_metric(df, metric)

    # -- Per-slot aggregation across all 60 days -------------────
    slot_stats = df.groupby("time_slot").agg(
        avg_activity   = ("activity_raw", "mean"),
        median_activity= ("activity_raw", "median"),
        std_activity   = ("activity_raw", "std"),
        max_activity   = ("activity_raw", "max"),
        count          = ("activity_raw", "count"),

        # Additional raw metrics always computed
        avg_volume     = ("volume",       "mean"),
        avg_range      = ("high",         lambda x: (x - df.loc[x.index, "low"]).mean()),
        avg_trades     = ("n_trades",     "mean"),
        avg_buy_ratio  = ("taker_buy_vol",lambda x: (x / df.loc[x.index, "volume"].replace(0, np.nan)).mean()),
    ).reset_index()

    # -- Consistency score ------------------------------------────
    # Low CV (coeff of variation) = consistently active
    # High CV = spikes randomly, not reliable
    slot_stats["cv"] = slot_stats["std_activity"] / (slot_stats["avg_activity"] + 1e-9)
    slot_stats["consistency"] = 1 - _rank_normalize(slot_stats["cv"])

    # -- Normalize activity to 0-100 -------------------------────
    slot_stats["activity_norm"] = (
        (slot_stats["avg_activity"] - slot_stats["avg_activity"].min()) /
        (slot_stats["avg_activity"].max() - slot_stats["avg_activity"].min()) * 100
    )

    # -- Smooth the curve ------------------------------------────
    slot_stats["activity_smooth"] = (
        slot_stats["activity_norm"]
        .rolling(ACTIVATION_SMOOTHING, center=True, min_periods=1)
        .mean()
    )

    # -- Add time labels --------------------------------------────
    slot_stats["time_label"] = slot_stats["time_slot"].apply(_slot_to_time)
    slot_stats["hour"]       = slot_stats["time_slot"] // 4

    return slot_stats


def get_power_zones(slot_stats: pd.DataFrame,
                    top_n: int = POWER_ZONE_TOP_N) -> pd.DataFrame:
    """
    Returns the top N most active time slots.
    These are the windows where humans are maximally aggressive.
    """
    zones = slot_stats.nlargest(top_n, "activity_norm").copy()
    zones["zone_type"] = "POWER"
    return zones[["time_slot","time_label","activity_norm",
                  "consistency","avg_volume","avg_trades",
                  "avg_buy_ratio","zone_type"]].reset_index(drop=True)


def get_dead_zones(slot_stats: pd.DataFrame,
                   bottom_n: int = DEAD_ZONE_BOTTOM_N) -> pd.DataFrame:
    """
    Returns the bottom N least active time slots.
    Avoid trading here — thin market, fake moves.
    """
    zones = slot_stats.nsmallest(bottom_n, "activity_norm").copy()
    zones["zone_type"] = "DEAD"
    return zones[["time_slot","time_label","activity_norm",
                  "consistency","avg_volume","avg_trades",
                  "avg_buy_ratio","zone_type"]].reset_index(drop=True)


def compute_post_activation_returns(df: pd.DataFrame,
                                    slot_stats: pd.DataFrame,
                                    lookahead: int = 4) -> pd.DataFrame:
    """
    For each time slot — what does price do in the next N candles?

    lookahead = 4 → 1 hour ahead (4 × 15m)

    Returns slot_stats with added columns:
      avg_forward_return : average price change after this slot
      win_rate           : % of times price went up after this slot
    """
    df = df.copy()
    df["time_slot"]      = df.index.hour * 4 + df.index.minute // 15
    df["forward_return"] = df["close"].shift(-lookahead) / df["close"] - 1

    forward = df.groupby("time_slot")["forward_return"].agg(
        avg_forward_return = "mean",
        win_rate           = lambda x: (x > 0).mean(),
    ).reset_index()

    return slot_stats.merge(forward, on="time_slot", how="left")


def compute_weekly_rhythm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average activity per (day_of_week, hour) — the full weekly heatmap.
    Returns pivot table ready for visualization.
    """
    df = df.copy()
    df["day_of_week"] = df.index.day_name()
    df["hour"]        = df.index.hour

    pivot = df.groupby(["day_of_week","hour"])["volume"].mean().unstack()
    day_order = ["Monday","Tuesday","Wednesday",
                 "Thursday","Friday","Saturday","Sunday"]
    return pivot.reindex(day_order)


def build_activation_features(df: pd.DataFrame,
                               slot_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Adds activation-based features to the main candle DataFrame.
    These become inputs to the Transformer model.

    Features added:
      activation_score  : normalized activity level of this time slot
      in_power_zone     : 1 if this slot is a power zone, else 0
      in_dead_zone      : 1 if this slot is a dead zone, else 0
      activation_rank   : percentile rank of this slot's activity (0-1)
      consistency       : how reliably active this slot is (0-1)
    """
    df = df.copy()
    df["time_slot"] = df.index.hour * 4 + df.index.minute // 15

    power_slots = set(slot_stats.nlargest(POWER_ZONE_TOP_N, "activity_norm")["time_slot"])
    dead_slots  = set(slot_stats.nsmallest(DEAD_ZONE_BOTTOM_N, "activity_norm")["time_slot"])

    slot_map = slot_stats.set_index("time_slot")[
        ["activity_norm","activity_smooth","consistency"]
    ]

    df["activation_score"] = df["time_slot"].map(slot_map["activity_smooth"]) / 100
    df["activation_rank"]  = df["time_slot"].map(
        slot_stats.set_index("time_slot")["activity_norm"].rank(pct=True)
    )
    df["consistency"]      = df["time_slot"].map(slot_map["consistency"])
    df["in_power_zone"]    = df["time_slot"].isin(power_slots).astype(float)
    df["in_dead_zone"]     = df["time_slot"].isin(dead_slots).astype(float)

    df.drop(columns=["time_slot"], inplace=True)
    return df


# ───────────────────────────────────────────────────────────────
#  INTERNAL HELPERS
# ───────────────────────────────────────────────────────────────

def _compute_metric(df: pd.DataFrame, metric: str) -> pd.Series:
    if metric == "volume":
        return df["volume"]
    elif metric == "aggression":
        return df["taker_buy_vol"] / (df["volume"] + 1e-9)
    elif metric == "range":
        return df["high"] - df["low"]
    elif metric == "trades":
        return df["n_trades"]
    elif metric == "composite":
        v = _norm(df["volume"])
        a = _norm(df["taker_buy_vol"] / (df["volume"] + 1e-9))
        r = _norm(df["high"] - df["low"])
        t = _norm(df["n_trades"])
        return (v + a + r + t) / 4
    else:
        raise ValueError(f"Unknown metric: {metric}. "
                         f"Choose: volume, aggression, range, trades, composite")


def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def _rank_normalize(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def _slot_to_time(slot: int) -> str:
    h = slot // 4
    m = (slot % 4) * 15
    return f"{h:02d}:{m:02d}"


# ───────────────────────────────────────────────────────────────
#  QUICK TEST
# ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from data.fetcher import fetch_or_load

    print("=" * 55)
    print("  ACTIVATION TEST")
    print("=" * 55)

    df         = fetch_or_load()
    slot_stats = compute_activation(df, metric="volume")
    slot_stats = compute_post_activation_returns(df, slot_stats)

    power = get_power_zones(slot_stats)
    dead  = get_dead_zones(slot_stats)

    print("\n  Power zones:")
    print(power[["time_label","activity_norm","consistency",
                 "avg_forward_return","win_rate"]].to_string(index=False))

    print("\n  Dead zones:")
    print(dead[["time_label","activity_norm","consistency"]].to_string(index=False))
