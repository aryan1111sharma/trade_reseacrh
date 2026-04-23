# ═══════════════════════════════════════════════════════════════
#   data/screener.py
#   Scans all Binance USDT pairs and scores them daily.
#   Outputs ranked list + recommended coin to trade.
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (SCREENER_TOP_N, SCREENER_MIN_VOL_USDT,
                    LOGS_DIR)
from data.fetcher import fetch_all_tickers


# ───────────────────────────────────────────────────────────────
#  COINS TO ALWAYS EXCLUDE
#  Stablecoins, wrapped tokens, leveraged tokens — no signal
# ───────────────────────────────────────────────────────────────

EXCLUDE_KEYWORDS = [
    "USDC", "BUSD", "TUSD", "USDP", "FDUSD", "DAI",   # stablecoins
    "WBTC", "WETH",                                      # wrapped
    "UP", "DOWN", "BULL", "BEAR",                        # leveraged
    "EUR", "GBP", "AUD", "BRL", "TRY",                  # fiat pairs
]


# ───────────────────────────────────────────────────────────────
#  MAIN FUNCTION
# ───────────────────────────────────────────────────────────────

def run_screener(top_n=SCREENER_TOP_N,
                 min_vol=SCREENER_MIN_VOL_USDT,
                 weights=None) -> pd.DataFrame:
    """
    Fetches all USDT tickers, scores them, returns ranked DataFrame.

    weights: dict with keys volatility, volume, momentum, range_score
             default is equal weight across all four
             pass your own weights from config Section 6 to customize
    """

    if weights is None:
        weights = {
            "volatility"  : 0.30,
            "volume"      : 0.30,
            "momentum"    : 0.20,
            "range_score" : 0.20,
        }

    print("  Fetching all Binance USDT tickers...")
    df = fetch_all_tickers()

    # ── Step 1: Filter ──────────────────────────────────────────
    df = _filter_coins(df, min_vol)
    print(f"  After filtering : {len(df)} coins remain")

    # ── Step 2: Score each dimension ───────────────────────────
    df = _score_dimensions(df)

    # ── Step 3: Combine into opportunity score ──────────────────
    df["opportunity_score"] = (
        df["volatility_norm"]  * weights["volatility"]  +
        df["volume_norm"]      * weights["volume"]       +
        df["momentum_norm"]    * weights["momentum"]     +
        df["range_norm"]       * weights["range_score"]
    ).round(4)

    # ── Step 4: Rank ────────────────────────────────────────────
    df = df.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    top = df.head(top_n)

    print(f"\n  Top {top_n} coins by opportunity score:")
    print(f"  {'Rank':<5} {'Symbol':<12} {'Score':<8} {'Vol%':<8} {'Volume(M)':<12} {'Volatility':<12}")
    print(f"  {'─'*55}")
    for _, row in top.iterrows():
        vol_m = row['quoteVolume'] / 1_000_000
        print(f"  {int(row['rank']):<5} {row['symbol']:<12} "
              f"{row['opportunity_score']:<8.4f} "
              f"{row['priceChangePercent']:>+.2f}%    "
              f"${vol_m:>8.1f}M    "
              f"{row['volatility_pct']:.2f}%")

    return top


def get_recommendation(scored_df: pd.DataFrame) -> str:
    """Returns the top-ranked coin symbol."""
    return scored_df.iloc[0]["symbol"]


def save_screener_log(scored_df: pd.DataFrame):
    """Save today's screener results to logs folder."""
    import datetime
    date_str = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M")
    path     = os.path.join(LOGS_DIR, f"screener_{date_str}.csv")
    scored_df.to_csv(path, index=False)
    print(f"  Screener log saved → {path}")


# ───────────────────────────────────────────────────────────────
#  INTERNAL — FILTER
# ───────────────────────────────────────────────────────────────

def _filter_coins(df: pd.DataFrame, min_vol: float) -> pd.DataFrame:
    """Remove stablecoins, low-volume, and excluded tokens."""

    # Remove excluded keywords
    mask = ~df["symbol"].apply(
        lambda s: any(kw in s for kw in EXCLUDE_KEYWORDS)
    )
    df = df[mask]

    # Minimum 24h volume
    df = df[df["quoteVolume"] >= min_vol]

    # Must have real price change data
    df = df[df["priceChangePercent"].notna()]
    df = df[df["lastPrice"] > 0]

    return df.copy()


# ───────────────────────────────────────────────────────────────
#  INTERNAL — SCORING
# ───────────────────────────────────────────────────────────────

def _score_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score 4 dimensions per coin. Each normalized to 0-1.

    volatility  : abs(priceChangePercent) — how much it moved
    volume      : quoteVolume — how much money flowed
    momentum    : priceChangePercent (directional — up is good)
    range_score : (high - low) / low — intraday swing potential
    """

    # Raw metrics
    df["volatility_pct"] = df["priceChangePercent"].abs()
    df["range_pct"]      = ((df["highPrice"] - df["lowPrice"]) /
                             df["lowPrice"] * 100)

    # Normalize each to 0-1 using rank-based normalization
    # Rank-based is more robust than min-max — outliers don't distort the scale
    df["volatility_norm"] = _rank_normalize(df["volatility_pct"])
    df["volume_norm"]     = _rank_normalize(df["quoteVolume"])
    df["range_norm"]      = _rank_normalize(df["range_pct"])

    # Momentum: reward upward movement, still score downward (can short later)
    # For now: treat absolute momentum as the score
    df["momentum_norm"]   = _rank_normalize(df["priceChangePercent"].abs())

    return df


def _rank_normalize(series: pd.Series) -> pd.Series:
    """Normalize a series to 0-1 using percentile rank."""
    return series.rank(pct=True)


# ───────────────────────────────────────────────────────────────
#  QUICK TEST
# ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  SCREENER TEST")
    print("=" * 55)
    results = run_screener()
    rec     = get_recommendation(results)
    print(f"\n  Recommendation : {rec}")
