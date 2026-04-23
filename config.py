# ═══════════════════════════════════════════════════════════════
#   CRYPTO TRADER — MASTER CONTROL PANEL
#   Change anything here. Everything downstream reads from here.
#   You never need to touch another file to change a setting.
# ═══════════════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────────────
#  SECTION 1 — COIN CONTROL
#  Change SYMBOL to switch the entire system to a different coin.
#  Everything — data, analysis, model, trading — follows this one line.
# ───────────────────────────────────────────────────────────────

SYMBOL               = "BTCUSDT"      # Trading pair → change this to switch coins
QUOTE                = "USDT"         # What we measure value in
BASE                 = "BTC"          # The coin itself

INTERVAL             = "15m"          # Candle size → 15m locked in for now
LOOKBACK_DAYS        = 60             # How many days back we learn from

# Screener — evaluates top coins daily for opportunity
SCREENER_TOP_N           = 10         # How many coins the screener compares
SCREENER_MIN_VOL_USDT    = 50_000_000 # Minimum 24h volume to consider a coin


# ───────────────────────────────────────────────────────────────
#  SECTION 2 — DATA PATHS
#  All outputs go here. Organized by type.
# ───────────────────────────────────────────────────────────────

import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))

DATA_DIR    = os.path.join(BASE_DIR, "outputs", "data")
CHARTS_DIR  = os.path.join(BASE_DIR, "outputs", "charts")
LOGS_DIR    = os.path.join(BASE_DIR, "outputs", "logs")
MODELS_DIR  = os.path.join(BASE_DIR, "outputs", "models")

# Auto-create all output directories on import
for _dir in [DATA_DIR, CHARTS_DIR, LOGS_DIR, MODELS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# Binance public API — no key needed for market data
BINANCE_BASE_URL = "https://api.binance.com"


# ───────────────────────────────────────────────────────────────
#  SECTION 3 — MODEL PARAMETERS
#  Controls the Transformer architecture and training behavior.
# ───────────────────────────────────────────────────────────────

SEQ_LEN     = 60      # Candles the model sees at once (60 × 15m = 15 hours of memory)
D_MODEL     = 64      # Transformer internal dimension
N_HEADS     = 4       # Attention heads → must divide D_MODEL evenly
N_LAYERS    = 2       # Transformer encoder layers
DROPOUT     = 0.1     # Regularization → higher = more conservative model

EPOCHS      = 50      # Training passes over data
BATCH_SIZE  = 32      # Candles per training step
LR          = 1e-4    # Learning rate → lower = slower but more stable
TRAIN_SPLIT = 0.8     # 80% train, 20% validation


# ───────────────────────────────────────────────────────────────
#  SECTION 4 — RISK PARAMETERS
#  Controls how aggressively the system trades.
#  These are the knobs you turn when you want more or less risk.
# ───────────────────────────────────────────────────────────────

PAPER_CASH           = 10_000    # Starting paper balance in USDT

MAX_POSITION_PCT     = 0.10      # Max 10% of portfolio per trade → never all in
STOP_LOSS_PCT        = 0.02      # Cut loss at 2% below entry
TAKE_PROFIT_PCT      = 0.04      # Take profit at 4% above entry

# Signal confidence thresholds
# Model outputs probability 0→1 of price going UP
# Below SELL threshold  →  SELL
# Above BUY threshold   →  BUY
# Between both          →  HOLD
CONFIDENCE_BUY       = 0.60      # 60%+ confidence to BUY
CONFIDENCE_SELL      = 0.40      # 40%- confidence to SELL


# ───────────────────────────────────────────────────────────────
#  SECTION 5 — ANALYSIS PARAMETERS
#  Controls Module A (Human Activation) and Module B (Operator Fingerprint)
# ───────────────────────────────────────────────────────────────

# Module A — Human Activation Cycle
ACTIVATION_SMOOTHING = 3         # Smooth the activation curve over N slots
POWER_ZONE_TOP_N     = 5         # Peak activity windows to identify
DEAD_ZONE_BOTTOM_N   = 5         # Quiet windows to identify

# Module B — Operator Fingerprint
OPERATOR_VOL_MULTIPLIER  = 2.5   # Volume must be Nx above average to flag operator
OPERATOR_PRICE_IMPACT    = 0.001  # Max price move (0.1%) during operator candle → stealth
OPERATOR_CLUSTER_HOURS   = 2     # Cluster operator activity within N-hour windows


# ───────────────────────────────────────────────────────────────
#  SECTION 6 — YOUR CUSTOM ZONE
#  Every custom parameter you add lives here with your label.
#  Nothing below is touched by the system until you define it.
#  As we build each custom feature, we come back here together.
# ───────────────────────────────────────────────────────────────

# Template — uncomment and fill as we build:
# MY_CUSTOM_THRESHOLD   = 0.75
# MY_ACTIVATION_FILTER  = "volume"   # options: "volume" | "aggression" | "range"
# MY_OPERATOR_DAYS      = 3          # operator must repeat N days to be confirmed
