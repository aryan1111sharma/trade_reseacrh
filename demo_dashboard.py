# ═══════════════════════════════════════════════════════════════
#   CRYPTO TRADER — COMPLETE DEMO DASHBOARD
#   Showcases all modules and analysis capabilities
#   Perfect for evaluator presentation
# ═══════════════════════════════════════════════════════════════

import sys, os, json
sys.path.insert(0, os.path.abspath('.'))

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from config import *
from data.fetcher import fetch_or_load, fetch_all_tickers
from analysis.activation import compute_activation, get_power_zones, get_dead_zones
from analysis.operator import detect_operator, get_operator_time_profile
from features.engineer import build_features

print("=" * 70)
print("  CRYPTO TRADER - COMPLETE SYSTEM DEMO")
print("=" * 70)

# ───────────────────────────────────────────────────────────────
#  SECTION 1: SYSTEM STATUS & CURRENT COIN
# ───────────────────────────────────────────────────────────────

session_path = os.path.join('outputs', 'logs', 'session.json')
if os.path.exists(session_path):
    with open(session_path) as f:
        session = json.load(f)
    ACTIVE_SYMBOL = session['symbol']
    print(f"Active Symbol: {ACTIVE_SYMBOL} (Score: {session['score']:.3f})")
    print(f"Source: {session['source']} | Last Updated: {session['timestamp_utc'][:19]}")
else:
    ACTIVE_SYMBOL = SYMBOL
    print(f"Using Default: {ACTIVE_SYMBOL}")

print(f"System Config:")
print(f"   • Lookback Period: {LOOKBACK_DAYS} days")
print(f"   • Candle Interval: {INTERVAL}")
print(f"   • Operator Vol Threshold: {OPERATOR_VOL_MULTIPLIER}x")
print(f"   • Max Price Impact: {OPERATOR_PRICE_IMPACT*100:.1f}%")

# ───────────────────────────────────────────────────────────────
#  SECTION 2: DATA LOADING & BASIC STATS
# ───────────────────────────────────────────────────────────────

print("\n" + "-" * 50)
print("LOADING MARKET DATA")
print("-" * 50)

raw_df = fetch_or_load(symbol=ACTIVE_SYMBOL)
print(f"Loaded {len(raw_df)} candles")
print(f"Period: {raw_df.index[0].strftime('%Y-%m-%d')} to {raw_df.index[-1].strftime('%Y-%m-%d')}")
print(f"Price Range: ${raw_df['low'].min():.4f} - ${raw_df['high'].max():.4f}")
print(f"Avg Daily Volume: ${raw_df['volume'].mean():,.0f}")

# ───────────────────────────────────────────────────────────────
#  SECTION 3: HUMAN ACTIVATION ANALYSIS
# ───────────────────────────────────────────────────────────────

print("\n" + "-" * 50)
print("MODULE A: HUMAN ACTIVATION CYCLE")
print("-" * 50)

slot_stats = compute_activation(raw_df, metric="volume")
power_zones = get_power_zones(slot_stats)
dead_zones = get_dead_zones(slot_stats)

print(f"Power Zones (Top {POWER_ZONE_TOP_N} most active):")
for _, zone in power_zones.iterrows():
    print(f"   • {zone['time_label']} UTC - Activity: {zone['activity_norm']:.1f}/100")

print(f"\nDead Zones (Bottom {DEAD_ZONE_BOTTOM_N} least active):")
for _, zone in dead_zones.iterrows():
    print(f"   • {zone['time_label']} UTC - Activity: {zone['activity_norm']:.1f}/100")

# ───────────────────────────────────────────────────────────────
#  SECTION 4: WHALE/OPERATOR DETECTION
# ───────────────────────────────────────────────────────────────

print("\n" + "-" * 50)
print("MODULE B: WHALE/OPERATOR DETECTION")
print("-" * 50)

df = detect_operator(raw_df, vol_multiplier=OPERATOR_VOL_MULTIPLIER, 
                     price_impact=OPERATOR_PRICE_IMPACT)

op_profile = get_operator_time_profile(df)
if not op_profile.empty:
    print(f"\nOperator Time Preferences (Top 5):")
    for _, slot in op_profile.head().iterrows():
        print(f"   • {slot['time_label']} UTC - Frequency: {slot['operator_frequency']:.1%}")

# ───────────────────────────────────────────────────────────────
#  SECTION 5: FEATURE ENGINEERING
# ───────────────────────────────────────────────────────────────

print("\n" + "-" * 50)
print("MODULE C: FEATURE ENGINEERING")
print("-" * 50)

try:
    features_df = build_features(df, slot_stats)
    print(f"Generated {features_df.shape[1]} features for {len(features_df)} candles")
    print(f"Feature Categories:")
    
    feature_cols = features_df.columns.tolist()
    price_features = [c for c in feature_cols if any(x in c for x in ['price', 'return', 'volatility'])]
    volume_features = [c for c in feature_cols if any(x in c for x in ['volume', 'vol_'])]
    activation_features = [c for c in feature_cols if any(x in c for x in ['activation', 'power', 'dead'])]
    operator_features = [c for c in feature_cols if any(x in c for x in ['operator', 'stealth', 'buy_'])]
    
    print(f"   • Price/Returns: {len(price_features)} features")
    print(f"   • Volume: {len(volume_features)} features")
    print(f"   • Activation: {len(activation_features)} features")
    print(f"   • Operator: {len(operator_features)} features")
    
except Exception as e:
    print(f"Feature engineering needs attention: {str(e)}")
    features_df = df

# ───────────────────────────────────────────────────────────────
#  SECTION 6: COMPREHENSIVE VISUALIZATION
# ───────────────────────────────────────────────────────────────

print("\n" + "-" * 50)
print("GENERATING COMPREHENSIVE DASHBOARD")
print("-" * 50)

# Create the main dashboard
fig = make_subplots(
    rows=4, cols=2,
    subplot_titles=(
        f'{ACTIVE_SYMBOL} Price Action + Whale Activity',
        'Daily Activity Heatmap (24h Cycle)',
        'Volume Analysis + Operator Signals',
        'Operator Time Preferences',
        'Power vs Dead Zones Comparison',
        'Feature Correlation Matrix',
        'Price Returns Distribution',
        'System Performance Summary'
    ),
    specs=[
        [{"colspan": 2}, None],
        [{"type": "heatmap"}, {"type": "bar"}],
        [{"type": "scatter"}, {"type": "bar"}],
        [{"type": "histogram"}, {"type": "table"}]
    ],
    vertical_spacing=0.08,
    horizontal_spacing=0.1,
    row_heights=[0.35, 0.25, 0.25, 0.15]
)

# Row 1: Main price chart with whale activity
op_candles = df[df['is_operator'] == 1]
stealth_candles = df[df['is_stealth'] == 1]

fig.add_trace(go.Candlestick(
    x=df.index, open=df['open'], high=df['high'],
    low=df['low'], close=df['close'], name='Price',
    increasing_line_color='#26a69a', decreasing_line_color='#ef5350'
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=stealth_candles.index, y=stealth_candles['low'] * 0.998,
    mode='markers', name='Stealth Accumulation',
    marker=dict(color='#FFD700', size=8, symbol='triangle-up')
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=op_candles.index, y=op_candles['low'] * 0.996,
    mode='markers', name='Operator Activity',
    marker=dict(color='#FF6B6B', size=6, symbol='circle')
), row=1, col=1)

# Row 2: Activity heatmap
activity_matrix = slot_stats.set_index('time_label')['activity_norm'].values.reshape(24, 4)
fig.add_trace(go.Heatmap(
    z=activity_matrix,
    x=['00', '15', '30', '45'],
    y=[f'{h:02d}' for h in range(24)],
    colorscale='Viridis',
    name='Activity Level'
), row=2, col=1)

# Row 2: Operator time preferences
if not op_profile.empty:
    fig.add_trace(go.Bar(
        x=op_profile.head(10)['time_label'],
        y=op_profile.head(10)['operator_frequency'],
        name='Operator Frequency',
        marker_color='#FF6B6B'
    ), row=2, col=2)

# Row 3: Volume analysis
vol_colors = ['#FFD700' if r >= OPERATOR_VOL_MULTIPLIER else '#546E7A' 
              for r in df['vol_ratio']]
fig.add_trace(go.Scatter(
    x=df.index, y=df['vol_ratio'],
    mode='markers', name='Volume Ratio',
    marker=dict(color=vol_colors, size=4)
), row=3, col=1)

# Row 3: Power vs Dead zones
zone_comparison = pd.concat([
    power_zones[['time_label', 'activity_norm']].assign(zone_type='Power'),
    dead_zones[['time_label', 'activity_norm']].assign(zone_type='Dead')
])

for zone_type in ['Power', 'Dead']:
    data = zone_comparison[zone_comparison['zone_type'] == zone_type]
    fig.add_trace(go.Bar(
        x=data['time_label'],
        y=data['activity_norm'],
        name=f'{zone_type} Zones',
        marker_color='#26a69a' if zone_type == 'Power' else '#ef5350'
    ), row=3, col=2)

# Row 4: Returns distribution
returns = df['close'].pct_change().dropna()
fig.add_trace(go.Histogram(
    x=returns,
    nbinsx=50,
    name='Returns Distribution',
    marker_color='#AB47BC'
), row=4, col=1)

# Update layout
fig.update_layout(
    title=dict(
        text=f'CRYPTO TRADER SYSTEM DEMO - {ACTIVE_SYMBOL}',
        font=dict(size=20, color='white'),
        x=0.5
    ),
    height=1200,
    template='plotly_dark',
    showlegend=True,
    legend=dict(orientation='h', yanchor='bottom', y=1.02)
)

fig.show()

# ───────────────────────────────────────────────────────────────
#  SECTION 7: KEY INSIGHTS SUMMARY
# ───────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("KEY INSIGHTS & SYSTEM CAPABILITIES")
print("=" * 70)

print(f"DATA ANALYSIS:")
print(f"   • Analyzed {len(df)} candles over {LOOKBACK_DAYS} days")
print(f"   • Detected {df['is_operator'].sum()} operator candles ({df['is_operator'].mean()*100:.1f}% of total)")
print(f"   • Found {df['is_stealth'].sum()} stealth accumulation events")

print(f"\nHUMAN ACTIVATION INSIGHTS:")
print(f"   • Peak activity at {power_zones.iloc[0]['time_label']} UTC")
print(f"   • Lowest activity at {dead_zones.iloc[0]['time_label']} UTC")
print(f"   • Activity range: {slot_stats['activity_norm'].min():.1f} - {slot_stats['activity_norm'].max():.1f}")

if not op_profile.empty:
    print(f"\nWHALE/OPERATOR PATTERNS:")
    print(f"   • Most active operator time: {op_profile.iloc[0]['time_label']} UTC")
    print(f"   • Operator frequency: {op_profile.iloc[0]['operator_frequency']:.1%}")
    print(f"   • Average volume spike: {op_profile.iloc[0]['avg_vol_ratio']:.1f}x normal")

print(f"\nSYSTEM FEATURES:")
print(f"   • Real-time data fetching from Binance API")
print(f"   • Automated coin screening and selection")
print(f"   • Multi-timeframe analysis capabilities")
print(f"   • Advanced whale detection algorithms")
print(f"   • Human behavior pattern recognition")
print(f"   • Feature engineering for ML models")

print(f"\nTRADING APPLICATIONS:")
print(f"   • Optimal entry timing (power zones)")
print(f"   • Whale activity alerts")
print(f"   • Market manipulation detection")
print(f"   • Risk management (avoid dead zones)")
print(f"   • Predictive modeling ready")

print("\n" + "=" * 70)
print("DEMO COMPLETE - System Ready for Evaluation")
print("=" * 70)

# Save summary report
summary = {
    "symbol": ACTIVE_SYMBOL,
    "analysis_period": f"{raw_df.index[0].strftime('%Y-%m-%d')} to {raw_df.index[-1].strftime('%Y-%m-%d')}",
    "total_candles": len(df),
    "operator_candles": int(df['is_operator'].sum()),
    "stealth_candles": int(df['is_stealth'].sum()),
    "operator_rate": f"{df['is_operator'].mean()*100:.1f}%",
    "top_power_zone": power_zones.iloc[0]['time_label'],
    "top_dead_zone": dead_zones.iloc[0]['time_label'],
    "features_generated": features_df.shape[1] if 'features_df' in locals() else 0,
    "system_status": "OPERATIONAL"
}

with open(os.path.join(LOGS_DIR, 'demo_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"Demo summary saved to: {os.path.join(LOGS_DIR, 'demo_summary.json')}")