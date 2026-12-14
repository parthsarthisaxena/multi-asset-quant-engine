"""
Vectorized/Event-Driven Backtester & Live Paper-Log Evaluator
Mirrors the exact slot-based 5m mean-reversion + 1H EMA regime rules of paper_trader_v2.py.
"""
import argparse
import os
import sys
from pathlib import Path

# Allow running either via `python -m src.backtest` or `python src/backtest.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import yfinance as yf

from src.metrics import compute_metrics, print_tearsheet_table, save_tearsheet_chart

IST = "Asia/Kolkata"
SLOTS_IST = {"11:00", "13:00", "14:45", "18:00", "20:40"}
LOOKBACK_BARS = 3
ATR_PERIOD = 14
MIN_EXT_ATR = 1.0
EMA_PERIOD = 7
SL_ATR_MULT = 1.5
TP_ATR_MULT = 2.0
MAX_HOLD_BARS = 12

UNIVERSE = {
    "WTI":    {"symbol": "CL=F", "cost_pts": 0.08},
    "XAUUSD": {"symbol": "GC=F", "cost_pts": 0.54},
}


def fetch_5m_history(symbol: str, period: str = "60d") -> pd.DataFrame:
    df = yf.download(symbol, period=period, interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].dropna().astype(float)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df


def simulate_instrument(label: str, df5: pd.DataFrame, cost_pts: float) -> pd.DataFrame:
    df = df5.copy()
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()

    # Completed 1-hour bars -> 7-period EMA regime
    df1h = df.resample("1h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    df1h["ema7"] = df1h["close"].ewm(span=EMA_PERIOD, adjust=False).mean()
    df1h["reg_1h"] = np.where(df1h["close"] > df1h["ema7"], 1, -1)
    df1h["reg_1h_avail"] = df1h["reg_1h"].shift(1)
    df["reg_1h"] = df1h["reg_1h_avail"].reindex(df.index, method="ffill").fillna(0)

    trades = []
    i = max(ATR_PERIOD + 5, 20)
    n = len(df)

    while i < n - 1:
        bar_ts = df.index[i]
        slot_str = bar_ts.strftime("%H:%M")
        if slot_str not in SLOTS_IST:
            i += 1
            continue

        atr = float(df["atr"].iloc[i - 1])
        reg_1h = int(df["reg_1h"].iloc[i])
        if not np.isfinite(atr) or atr <= 0 or reg_1h == 0:
            i += 1
            continue

        prior_move = float(df["close"].iloc[i - 1] - df["close"].iloc[i - 1 - LOOKBACK_BARS])
        ext = abs(prior_move) / atr
        direction = -1 if prior_move > 0 else 1

        if ext < MIN_EXT_ATR or direction != reg_1h:
            i += 1
            continue

        entry = float(df["open"].iloc[i])
        sl_dist = SL_ATR_MULT * atr
        sl = entry - direction * sl_dist
        tp = entry + direction * TP_ATR_MULT * atr

        exit_price = float(df["close"].iloc[min(i + MAX_HOLD_BARS - 1, n - 1)])
        exit_idx = min(i + MAX_HOLD_BARS - 1, n - 1)
        reason = "TIME_EXIT"

        for j in range(i, min(i + MAX_HOLD_BARS, n)):
            bar = df.iloc[j]
            if direction == 1:
                if bar["low"] <= sl:
                    exit_price, exit_idx, reason = sl, j, "SL_HIT"
                    break
                if bar["high"] >= tp:
                    exit_price, exit_idx, reason = tp, j, "TP_HIT"
                    break
            else:
                if bar["high"] >= sl:
                    exit_price, exit_idx, reason = sl, j, "SL_HIT"
                    break
                if bar["low"] <= tp:
                    exit_price, exit_idx, reason = tp, j, "TP_HIT"
                    break

        gross = (exit_price - entry) * direction
        net = gross - cost_pts
        r_mult = net / sl_dist

        trades.append(
            {
                "label": label,
                "entry_time": bar_ts,
                "exit_time": df.index[exit_idx],
                "slot": slot_str,
                "dir": direction,
                "entry": round(entry, 4),
                "exit": round(exit_price, 4),
                "reason": reason,
                "net_pts": round(net, 4),
                "r_multiple": round(r_mult, 3),
            }
        )
        i = exit_idx + 1

    return pd.DataFrame(trades)


def load_live_events(csv_path: str = "paper_events.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found.")
    df = pd.read_csv(csv_path)
    exits = df[df["event"] == "EXIT"].copy()
    exits["exit_time"] = pd.to_datetime(exits["bar_time"])
    return exits[["label", "exit_time", "slot", "dir", "entry", "exit", "reason", "net_pts", "r_multiple"]]


def main():
    parser = argparse.ArgumentParser(description="Intraday Reversal Quant Backtester & Tearsheet")
    parser.add_argument("--mode", choices=["backtest", "live"], default="backtest")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--risk", type=float, default=0.01, help="Fraction of equity risked per trade (e.g. 0.01 = 1%%)")
    args = parser.parse_args()

    os.makedirs("assets", exist_ok=True)

    if args.mode == "live":
        trades = load_live_events()
    else:
        frames = []
        for label, cfg in UNIVERSE.items():
            df5 = fetch_5m_history(cfg["symbol"])
            tdf = simulate_instrument(label, df5, cfg["cost_pts"])
            if not tdf.empty:
                frames.append(tdf)
        trades = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if trades.empty:
        print("No trades generated.")
        return

    stats, daily, mc_paths = compute_metrics(trades, initial_capital=args.capital, risk_per_trade=args.risk)
    print_tearsheet_table(stats, initial_capital=args.capital)
    save_tearsheet_chart(trades, daily, mc_paths, stats, out_path="assets/tearsheet.png")


if __name__ == "__main__":
    main()