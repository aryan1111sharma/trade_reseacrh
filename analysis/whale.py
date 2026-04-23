# ═══════════════════════════════════════════════════════════════
#   analysis/operator.py
#   Detects sophisticated operator activity in market data.
#   Finds stealth accumulation, time preferences, pre-move patterns.
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (OPERATOR_VOL_MULTIPLIER, OPERATOR_PRICE_IMPACT,
                    OPERATOR_CLUSTER_HOURS, POWER_ZONE_TOP_N,
                    DEAD_ZONE_BOTTOM_N)


# ───────────────────────────────────────────────────────────────
#  MAIN FUNCTION
# ───────────────────────────────────────────────────────────────

def detect_operator(df: pd.DataFrame,
                    vol_multiplier: float = OPERATOR_VOL_MULTIPLIER,
                    price_impact:   float = OPERATOR_PRICE_IMPACT) -> pd.DataFrame:
    """
    Core detection engine. Runs all operator signals on the DataFrame.

    vol_multiplier : volume must be Nx above rolling average to flag
    price_impact   : max price move % allowed during stealth candle

    Returns enriched DataFrame with all operator columns added.
    """
    df = df.copy()

    # ── Rolling volume baseline (20-candle average) ──────────────
    df["vol_ma20"]      = df["volume"].rolling(20).mean()
    df["vol_ratio"]     = df["volume"] / (df["vol_ma20"] + 1e-9)

    # ── Price impact per candle ──────────────────────────────────
    df["price_impact"]  = (df["close"] - df["open"]).abs() / (df["open"] + 1e-9)

    # ── Buy pressure (taker aggression) ─────────────────────────
    df["buy_ratio"]     = df["taker_buy_vol"] / (df["volume"] + 1e-9)
    df["buy_ratio_ma"]  = df["buy_ratio"].rolling(20).mean()
    df["buy_divergence"]= df["buy_ratio"] - df["buy_ratio_ma"]

    # ── Stealth candle detection ─────────────────────────────────
    # High volume + low price impact = someone moving size quietly
    df["is_stealth"] = (
        (df["vol_ratio"]    >= vol_multiplier) &
        (df["price_impact"] <= price_impact)
    ).astype(int)

    # ── Accumulation signal ──────────────────────────────────────
    # Buy pressure rising while price stays flat
    price_flat     = df["price_impact"] < price_impact * 2
    buy_aggressive = df["buy_divergence"] > 0.05
    df["is_accumulation"] = (price_flat & buy_aggressive).astype(int)

    # ── Combined operator flag ───────────────────────────────────
    df["is_operator"] = (
        (df["is_stealth"] == 1) | (df["is_accumulation"] == 1)
    ).astype(int)

    # ── Time features ────────────────────────────────────────────
    df["time_slot"]   = df.index.hour * 4 + df.index.minute // 15
    df["hour"]        = df.index.hour
    df["day_of_week"] = df.index.day_name()
    df["date"]        = df.index.date

    # ── Operator score (continuous 0-1) ──────────────────────────
    df["operator_score"] = _build_operator_score(df)

    print(f"  Stealth candles detected    : {df['is_stealth'].sum()}")
    print(f"  Accumulation candles        : {df['is_accumulation'].sum()}")
    print(f"  Total operator candles      : {df['is_operator'].sum()}")
    print(f"  Operator activity rate      : "
          f"{df['is_operator'].mean()*100:.1f}% of all candles")

    return df


# ───────────────────────────────────────────────────────────────
#  ANALYSIS FUNCTIONS
# ───────────────────────────────────────────────────────────────

def get_operator_time_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    When does the operator prefer to operate?
    Returns per-slot frequency and intensity of operator activity.
    """
    op_candles = df[df["is_operator"] == 1].copy()

    if len(op_candles) == 0:
        print("  No operator candles found. Try loosening thresholds.")
        return pd.DataFrame()

    # Count operator appearances per time slot
    slot_freq = op_candles.groupby("time_slot").agg(
        operator_count  = ("is_operator",     "sum"),
        avg_vol_ratio   = ("vol_ratio",        "mean"),
        avg_buy_ratio   = ("buy_ratio",        "mean"),
        avg_score       = ("operator_score",   "mean"),
    ).reset_index()

    # Total candles per slot (for frequency normalization)
    total_per_slot = df.groupby("time_slot").size().reset_index(name="total")
    slot_freq = slot_freq.merge(total_per_slot, on="time_slot")

    slot_freq["operator_frequency"] = (
        slot_freq["operator_count"] / slot_freq["total"]
    )

    # Add time labels
    slot_freq["time_label"] = slot_freq["time_slot"].apply(_slot_to_time)
    slot_freq["hour"]       = slot_freq["time_slot"] // 4

    return slot_freq.sort_values("operator_frequency", ascending=False)


def get_premove_fingerprint(df: pd.DataFrame,
                            lookback: int = 8,
                            move_threshold: float = 0.015) -> pd.DataFrame:
    """
    What does operator activity look like in the N candles
    BEFORE a major price move?

    move_threshold : min price move to qualify as 'major' (1.5% default)
    lookback       : how many candles before the move to examine

    Returns average operator metrics in pre-move windows
    vs normal windows — the difference is the fingerprint.
    """
    df = df.copy()

    # Identify major moves
    df["forward_return"] = df["close"].shift(-1) / df["close"] - 1
    df["is_major_move"]  = (df["forward_return"].abs() >= move_threshold).astype(int)

    # For each major move — collect the preceding N candles
    major_indices = df.index[df["is_major_move"] == 1]

    pre_move_data  = []
    normal_data    = []

    for ts in major_indices:
        loc = df.index.get_loc(ts)
        if loc < lookback:
            continue
        window = df.iloc[loc - lookback : loc]
        pre_move_data.append({
            "avg_operator_score" : window["operator_score"].mean(),
            "avg_vol_ratio"      : window["vol_ratio"].mean(),
            "avg_buy_ratio"      : window["buy_ratio"].mean(),
            "operator_count"     : window["is_operator"].sum(),
            "stealth_count"      : window["is_stealth"].sum(),
            "move_direction"     : "UP" if df.loc[ts, "forward_return"] > 0 else "DOWN",
            "move_size"          : abs(df.loc[ts, "forward_return"]),
        })

    # Normal windows (random sample from non-move candles)
    normal_indices = df.index[df["is_major_move"] == 0]
    sample_size    = min(len(pre_move_data) * 3, len(normal_indices) - lookback)

    for ts in np.random.choice(normal_indices[lookback:], sample_size, replace=False):
        loc = df.index.get_loc(ts)
        window = df.iloc[loc - lookback : loc]
        normal_data.append({
            "avg_operator_score" : window["operator_score"].mean(),
            "avg_vol_ratio"      : window["vol_ratio"].mean(),
            "avg_buy_ratio"      : window["buy_ratio"].mean(),
            "operator_count"     : window["is_operator"].sum(),
            "stealth_count"      : window["is_stealth"].sum(),
        })

    pre_df    = pd.DataFrame(pre_move_data)
    normal_df = pd.DataFrame(normal_data)

    print(f"  Major moves found   : {len(pre_df)}")
    print(f"  Normal windows      : {len(normal_df)}")

    if len(pre_df) == 0:
        print("  No major moves found. Try lowering move_threshold.")
        return pd.DataFrame(), pd.DataFrame()

    return pre_df, normal_df


def compute_overlap_with_activation(df: pd.DataFrame,
                                    slot_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Where do operator activity and human activation coincide?

    This intersection = highest probability entry zones in the system.
    Both the crowd and the operator are active = real move incoming.
    """
    # Operator frequency per slot
    op_profile = get_operator_time_profile(df)

    if op_profile.empty:
        return pd.DataFrame()

    # Merge with activation stats
    overlap = slot_stats[["time_slot","time_label",
                           "activity_norm","consistency"]].merge(
        op_profile[["time_slot","operator_frequency","avg_score"]],
        on="time_slot", how="left"
    ).fillna(0)

    # Overlap score — both signals high = golden zone
    overlap["overlap_score"] = (
        _rank_normalize(overlap["activity_norm"]) * 0.5 +
        _rank_normalize(overlap["operator_frequency"]) * 0.5
    )

    overlap["time_label"] = overlap["time_slot"].apply(_slot_to_time)

    return overlap.sort_values("overlap_score", ascending=False)


def build_operator_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds operator-based features to candle DataFrame.
    These flow into the feature engineering module.

    Features:
      operator_score      : continuous 0-1 probability of operator presence
      is_stealth          : binary stealth candle flag
      is_accumulation     : binary accumulation flag
      vol_ratio           : current volume vs 20-candle average
      buy_divergence      : buy pressure deviation from baseline
    """
    keep = ["operator_score", "is_stealth", "is_accumulation",
            "is_operator", "vol_ratio", "buy_ratio", "buy_divergence"]

    available = [c for c in keep if c in df.columns]
    return df[available].copy()


# ───────────────────────────────────────────────────────────────
#  INTERNAL HELPERS
# ───────────────────────────────────────────────────────────────

def _build_operator_score(df: pd.DataFrame) -> pd.Series:
    """
    Continuous operator probability score per candle (0-1).
    Combines stealth signal, buy divergence, and volume ratio.
    """
    # Component 1: volume spike strength (capped at 1)
    vol_component = (df["vol_ratio"] / 5).clip(0, 1)

    # Component 2: stealth quality (high vol + low price impact)
    stealth_component = (
        df["is_stealth"] *
        (1 - df["price_impact"] / (OPERATOR_PRICE_IMPACT * 10 + 1e-9)).clip(0, 1)
    )

    # Component 3: buy pressure divergence (normalized)
    buy_component = df["buy_divergence"].clip(0, 0.5) / 0.5

    # Weighted combination
    score = (
        vol_component      * 0.40 +
        stealth_component  * 0.35 +
        buy_component      * 0.25
    )

    return score.clip(0, 1)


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
    print("  OPERATOR DETECTION TEST")
    print("=" * 55)

    df  = fetch_or_load()
    df  = detect_operator(df)

    profile = get_operator_time_profile(df)
    print("\n  Top 5 operator time slots:")
    print(profile.head()[["time_label","operator_count",
                           "operator_frequency","avg_vol_ratio"]].to_string(index=False))
