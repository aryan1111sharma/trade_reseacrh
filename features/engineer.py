# ═══════════════════════════════════════════════════════════════
#   features/engineer.py
#   Builds the full feature matrix from raw OHLCV +
#   activation features + operator features.
#   Everything the Transformer reads comes from here.
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LOGS_DIR, DATA_DIR


# ───────────────────────────────────────────────────────────────
#  MAIN FUNCTION
# ───────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame,
                   slot_stats: pd.DataFrame = None,
                   operator_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    df          : raw OHLCV DataFrame from fetcher
    slot_stats  : activation slot stats from activation.py
    operator_df : enriched DataFrame from whale.py

    Returns feature DataFrame with target column.
    NaNs dropped (warm-up period for indicators).
    """
    f = df.copy()

    f = _price_features(f)
    f = _moving_averages(f)
    f = _bollinger_bands(f)
    f["rsi"]     = _rsi(f["close"], 14)
    f = _macd(f)
    f["atr"]     = _atr(f, 14)
    f["atr_pct"] = f["atr"] / (f["close"] + 1e-9)
    f = _volume_features(f)
    f = _candle_patterns(f)

    # Activation features (Module A)
    if slot_stats is not None:
        f = _merge_activation_features(f, slot_stats)
    else:
        f["activation_score"] = 0.5
        f["activation_rank"]  = 0.5
        f["consistency"]      = 0.5
        f["in_power_zone"]    = 0.0
        f["in_dead_zone"]     = 0.0

    # Operator features (Module B)
    if operator_df is not None:
        f = _merge_operator_features(f, operator_df)
    else:
        f["operator_score"]  = 0.0
        f["is_stealth"]      = 0.0
        f["is_accumulation"] = 0.0
        f["vol_ratio"]       = 1.0
        f["buy_divergence"]  = 0.0

    # Target — next candle direction
    f["target"] = (f["close"].shift(-1) > f["close"]).astype(int)

    before = len(f)
    f = f.dropna()
    after  = len(f)

    print(f"  Features built   : {len(get_feature_cols(f))} features")
    print(f"  Candles          : {after} (dropped {before - after} warm-up rows)")

    return f


def get_feature_cols(df: pd.DataFrame) -> list:
    """Returns feature column names — excludes raw OHLCV and target."""
    exclude = ["open", "high", "low", "close", "volume",
               "quote_vol", "taker_buy_vol", "n_trades", "target"]
    return [c for c in df.columns if c not in exclude]


def normalize(df: pd.DataFrame, feature_cols: list) -> tuple:
    """
    Z-score normalize all feature columns.
    Returns (normalized_df, mean, std).
    Save mean and std — needed for live inference.
    """
    mean = df[feature_cols].mean()
    std  = df[feature_cols].std().replace(0, 1e-9)
    df   = df.copy()
    df[feature_cols] = (df[feature_cols] - mean) / std
    return df, mean, std


def apply_normalization(df: pd.DataFrame, feature_cols: list,
                        mean: pd.Series, std: pd.Series) -> pd.DataFrame:
    """Apply saved mean/std to live data. Never refit on live data."""
    df = df.copy()
    df[feature_cols] = (df[feature_cols] - mean) / std
    return df


def save_feature_matrix(df: pd.DataFrame, symbol: str):
    path = os.path.join(DATA_DIR, f"features_{symbol}.parquet")
    df.to_parquet(path)
    print(f"  Saved → {path}")
    return path


def load_feature_matrix(symbol: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"features_{symbol}.parquet")
    return pd.read_parquet(path)


# ───────────────────────────────────────────────────────────────
#  FEATURE BUILDERS
# ───────────────────────────────────────────────────────────────

def _price_features(df):
    df["returns"]     = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
    df["hl_ratio"]    = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    df["oc_ratio"]    = (df["close"] - df["open"]) / (df["open"] + 1e-9)
    df["upper_wick"]  = (df["high"] - df[["open","close"]].max(axis=1)) / (df["close"] + 1e-9)
    df["lower_wick"]  = (df[["open","close"]].min(axis=1) - df["low"]) / (df["close"] + 1e-9)
    return df


def _moving_averages(df):
    for w in [7, 20, 50]:
        df[f"sma_{w}"]          = df["close"].rolling(w).mean()
        df[f"ema_{w}"]          = df["close"].ewm(span=w, adjust=False).mean()
        df[f"close_vs_sma_{w}"] = df["close"] / (df[f"sma_{w}"] + 1e-9) - 1
    return df


def _bollinger_bands(df):
    mid            = df["close"].rolling(20).mean()
    std            = df["close"].rolling(20).std()
    df["bb_upper"] = mid + 2 * std
    df["bb_lower"] = mid - 2 * std
    df["bb_pct"]   = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (mid + 1e-9)
    return df


def _macd(df):
    ema12             = df["close"].ewm(span=12, adjust=False).mean()
    ema26             = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]
    return df


def _volume_features(df):
    df["vol_sma20"]  = df["volume"].rolling(20).mean()
    df["vol_ratio2"] = df["volume"] / (df["vol_sma20"] + 1e-9)
    df["buy_ratio"]  = df["taker_buy_vol"] / (df["volume"] + 1e-9)
    df["vol_delta"]  = df["taker_buy_vol"] - (df["volume"] - df["taker_buy_vol"])
    return df


def _candle_patterns(df):
    body  = (df["close"] - df["open"]).abs()
    lower = df[["open","close"]].min(axis=1) - df["low"]
    upper = df["high"] - df[["open","close"]].max(axis=1)

    df["doji"]   = (body < df["close"] * 0.001).astype(float)
    df["hammer"] = ((lower > 2 * body) & (upper < body * 0.5) & (body > 0)).astype(float)

    prev_body = df["close"].shift() - df["open"].shift()
    curr_body = df["close"] - df["open"]
    bull_eng  = ((curr_body > 0) & (prev_body < 0) &
                 (df["close"] > df["open"].shift()) &
                 (df["open"]  < df["close"].shift()))
    bear_eng  = ((curr_body < 0) & (prev_body > 0) &
                 (df["close"] < df["open"].shift()) &
                 (df["open"]  > df["close"].shift()))
    df["engulfing"] = (bull_eng.astype(int) - bear_eng.astype(int)).astype(float)
    return df


def _merge_activation_features(df, slot_stats):
    from analysis.activation import build_activation_features
    return build_activation_features(df, slot_stats)


def _merge_operator_features(df, operator_df):
    op_cols   = ["operator_score","is_stealth","is_accumulation",
                 "vol_ratio","buy_divergence"]
    available = [c for c in op_cols if c in operator_df.columns]
    merged    = df.join(operator_df[available], how="left", rsuffix="_op")
    merged[available] = merged[available].fillna(0)
    return merged


# ───────────────────────────────────────────────────────────────
#  INDICATOR HELPERS
# ───────────────────────────────────────────────────────────────

def _rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _atr(df, period=14):
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"]  - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ───────────────────────────────────────────────────────────────
#  QUICK TEST
# ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, "..")
    from data.fetcher import fetch_or_load

    print("=" * 55)
    print("  FEATURE ENGINEER TEST")
    print("=" * 55)

    df      = fetch_or_load()
    feat_df = build_features(df)
    cols    = get_feature_cols(feat_df)

    print(f"\n  Feature columns ({len(cols)}):")
    for i, c in enumerate(cols):
        print(f"    {i+1:>2}. {c}")

    print(f"\n  Target distribution:")
    print(f"    Up   : {feat_df['target'].sum()} ({feat_df['target'].mean()*100:.1f}%)")
    print(f"    Down : {(1-feat_df['target']).sum()} ({(1-feat_df['target']).mean()*100:.1f}%)")
