# 🚀 Crypto Trader — Advanced Market Analysis System

## Overview
A sophisticated cryptocurrency trading analysis system that detects whale activity, maps human behavior patterns, and generates predictive features for algorithmic trading.

## 🎯 For Evaluators — Quick Demo

### Option 1: Complete Dashboard (Recommended)
```bash
cd crypto_trader
python demo_dashboard.py
```
This runs a comprehensive demo showing all system capabilities.

### Option 2: Individual Modules
```bash
# Test data fetching
python data/fetcher.py

# Test human activation analysis
python analysis/activation.py

# Test whale detection
python analysis/operator.py

# Test feature engineering
python features/engineer.py
```

### Option 3: Jupyter Notebooks
```bash
jupyter notebook
# Open: analysis/activation.ipynb (Human Behavior Analysis)
# Open: analysis/whale.ipynb (Whale Detection)
```

## 🏗️ System Architecture

### Core Modules
1. **Data Layer** (`data/`)
   - Real-time Binance API integration
   - SQLite caching for offline analysis
   - Multi-coin screening system

2. **Analysis Layer** (`analysis/`)
   - **Module A**: Human activation cycle mapping
   - **Module B**: Whale/operator fingerprinting
   - Advanced pattern recognition

3. **Feature Engineering** (`features/`)
   - 50+ technical indicators
   - Behavioral features
   - Time-based patterns

4. **Configuration** (`config.py`)
   - Single source of truth
   - Easy parameter tuning
   - Risk management controls

## 🔍 Key Capabilities

### Whale Detection
- Stealth accumulation identification
- Volume anomaly detection
- Time preference mapping
- Pre-move pattern analysis

### Human Behavior Analysis
- 24-hour activity cycle mapping
- Power zone identification (high activity)
- Dead zone detection (low liquidity)
- Consistency scoring

### Market Intelligence
- Real-time coin screening
- Automated symbol selection
- Multi-timeframe analysis
- Risk-adjusted signals

## 📊 Current Status
- **Active Symbol**: STOUSDT (Auto-selected, Score: 0.833)
- **Data Coverage**: 60 days of 15-minute candles
- **Detection Rate**: ~5-15% operator candles (varies by coin)
- **Features**: 50+ engineered features ready for ML

## 🛠️ Setup (If Needed)
```bash
pip install -r requirements.txt
```

## 📈 Sample Results
- **Whale Activity**: Detected stealth accumulation patterns
- **Optimal Timing**: Identified 5 power zones for entries
- **Risk Zones**: Mapped 5 dead zones to avoid
- **Predictive Features**: Generated behavioral indicators

## 🎯 Trading Applications
1. **Entry Timing**: Trade during power zones
2. **Whale Alerts**: Monitor operator activity spikes  
3. **Risk Management**: Avoid dead zone entries
4. **Pattern Recognition**: Detect manipulation attempts
5. **ML Ready**: Features prepared for predictive models

---
**Status**: ✅ OPERATIONAL | **Last Updated**: 2026-04-06