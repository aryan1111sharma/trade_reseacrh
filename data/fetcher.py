# ═══════════════════════════════════════════════════════════════
#   data/fetcher.py
#   Pulls OHLCV candles from Binance public API.
#   No API key needed. Saves to SQLite for offline use.
# ═══════════════════════════════════════════════════════════════

import requests
import pandas as pd
import sqlite3
import time
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (BINANCE_BASE_URL, SYMBOL, INTERVAL,
                    LOOKBACK_DAYS, DATA_DIR)


# ───────────────────────────────────────────────────────────────
#  MAIN FUNCTIONS
# ───────────────────────────────────────────────────────────────

def fetch_historical(symbol=SYMBOL, interval=INTERVAL,
                     days=LOOKBACK_DAYS) -> pd.DataFrame:
    """
    Fetch last N days of OHLCV candles from Binance.
    Handles pagination automatically.
    Returns clean DataFrame indexed by datetime.
    """
    from datetime import datetime, timedelta

    end_ms   = int(time.time() * 1000)
    start_ms = int((datetime.utcnow() - timedelta(days=days)).timestamp() * 1000)

    url     = f"{BINANCE_BASE_URL}/api/v3/klines"
    candles = []
    cursor  = start_ms

    print(f"  Fetching {days} days of {symbol} {interval} candles...")

    while cursor < end_ms:
        params = {
            "symbol"   : symbol,
            "interval" : interval,
            "startTime": cursor,
            "endTime"  : end_ms,
            "limit"    : 1000,
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        batch = resp.json()

        if not batch:
            break

        candles.extend(batch)
        cursor = batch[-1][0] + 1
        time.sleep(0.1)

    df = _parse_candles(candles)
    print(f"  Done. Got {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    return df


def fetch_latest_candle(symbol=SYMBOL, interval=INTERVAL) -> pd.Series:
    """
    Fetch the most recent CLOSED candle.
    Used in the live trading loop every interval.
    """
    url    = f"{BINANCE_BASE_URL}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": 2}
    resp   = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return _parse_candles(resp.json()).iloc[-2]


def fetch_ticker_24h(symbol=SYMBOL) -> dict:
    """
    Fetch 24h price change, volume, high/low for a symbol.
    Used by the screener to score coins.
    """
    url    = f"{BINANCE_BASE_URL}/api/v3/ticker/24hr"
    params = {"symbol": symbol}
    resp   = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_all_tickers() -> pd.DataFrame:
    """
    Fetch 24h stats for ALL Binance USDT pairs at once.
    Used by screener to compare coins.
    """
    url  = f"{BINANCE_BASE_URL}/api/v3/ticker/24hr"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    all_tickers = resp.json()

    usdt = [t for t in all_tickers if t["symbol"].endswith("USDT")]
    df   = pd.DataFrame(usdt)

    numeric_cols = ["priceChangePercent", "weightedAvgPrice",
                    "lastPrice", "volume", "quoteVolume",
                    "highPrice", "lowPrice"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    return df


# ───────────────────────────────────────────────────────────────
#  STORAGE
# ───────────────────────────────────────────────────────────────

def save_to_db(df: pd.DataFrame, symbol=SYMBOL, interval=INTERVAL):
    """Save candles to local SQLite. Table = symbol_interval."""
    db_path    = os.path.join(DATA_DIR, "market.db")
    table_name = f"{symbol}_{interval}".lower()
    conn       = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=True)
    conn.close()
    print(f"  Saved {len(df)} rows -> {db_path} [{table_name}]")


def load_from_db(symbol=SYMBOL, interval=INTERVAL) -> pd.DataFrame:
    """Load previously saved candles from SQLite. Returns None if not found."""
    db_path    = os.path.join(DATA_DIR, "market.db")
    table_name = f"{symbol}_{interval}".lower()

    if not os.path.exists(db_path):
        return None

    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql(
            f"SELECT * FROM {table_name}", conn,
            index_col="datetime", parse_dates=["datetime"]
        )
        print(f"  Loaded {len(df)} rows from local DB [{table_name}]")
        return df
    except Exception:
        return None
    finally:
        conn.close()


def fetch_or_load(symbol=SYMBOL, interval=INTERVAL,
                  days=LOOKBACK_DAYS, force_fresh=False) -> pd.DataFrame:
    """
    Smart fetch — loads from local DB if available and recent.
    Set force_fresh=True to always pull fresh from Binance.
    This is the main function you call in notebooks.
    """
    if not force_fresh:
        df = load_from_db(symbol, interval)
        if df is not None:
            last_candle = df.index[-1]
            age_minutes = (pd.Timestamp.utcnow().tz_localize(None) - last_candle).seconds // 60
            if age_minutes < 30:
                print(f"  Using cached data (last candle {age_minutes}m ago)")
                return df

    df = fetch_historical(symbol, interval, days)
    save_to_db(df, symbol, interval)
    return df


# ───────────────────────────────────────────────────────────────
#  INTERNAL HELPERS
# ───────────────────────────────────────────────────────────────

def _parse_candles(raw: list) -> pd.DataFrame:
    """Convert raw Binance kline list into clean DataFrame."""
    cols = [
        "datetime", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades",
        "taker_buy_vol", "taker_buy_quote", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["datetime"] = pd.to_datetime(df["datetime"], unit="ms")
    df = df.set_index("datetime")

    numeric = ["open", "high", "low", "close", "volume",
               "quote_vol", "taker_buy_vol", "n_trades"]
    df[numeric] = df[numeric].astype(float)

    return df[["open", "high", "low", "close",
               "volume", "quote_vol", "taker_buy_vol", "n_trades"]]


# ───────────────────────────────────────────────────────────────
#  QUICK TEST
# ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  FETCHER TEST")
    print("=" * 50)
    df = fetch_or_load(force_fresh=True)
    print(df.tail(5))
    print(f"\n  Columns : {list(df.columns)}")
    print(f"  Shape   : {df.shape}")
    print(f"  From    : {df.index[0]}")
    print(f"  To      : {df.index[-1]}")
