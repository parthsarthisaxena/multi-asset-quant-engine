"""
Multi-Asset Walk-Forward Seasonality Backtest -> Institutional Tearsheet (2009-2026)
Generates daily-marked CAGR, Sharpe, Sortino, Calmar, Ulcer Index, calendar-year
attribution, Monte Carlo drawdowns, and saves assets/capital_curve.png + assets/tearsheet.png.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import yfinance as yf

from src.metrics import (
    compute_annual_breakdown,
    compute_metrics,
    print_annual_table,
    print_tearsheet_table,
    save_capital_plot,
    save_tearsheet_chart,
)

ASSETS = {
    "XAUUSD":    {"symbol": "GC=F",     "cost_pts": 0.54, "mode": "v3", "lookback": 10, "hold_days": None, "require_mean": True},
    "WTI":       {"symbol": "CL=F",     "cost_pts": 0.08, "mode": "v1", "lookback": 8,  "hold_days": 15,   "require_mean": False},
    "NASDAQ":    {"symbol": "^NDX",     "cost_pts": 6.0,  "mode": "v3", "lookback": 10, "hold_days": None, "require_mean": True},
    "NIFTY50":   {"symbol": "^NSEI",    "cost_pts": 10.0, "mode": "v3", "lookback": 10, "hold_days": None, "require_mean": True},
    "BANKNIFTY": {"symbol": "^NSEBANK", "cost_pts": 25.0, "mode": "v3", "lookback": 10, "hold_days": None, "require_mean": True},
}

WIN_THRESH = 0.65
ATR_PERIOD = 14
SL_ATR_MULT = 2.0


def fetch_daily(symbol: str, start: str = "2000-01-01") -> pd.DataFrame:
    df = yf.download(symbol, start=start, interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].dropna().astype(float)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pc = out["close"].shift(1)
    tr = pd.concat(
        [out["high"] - out["low"], (out["high"] - pc).abs(), (out["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(ATR_PERIOD).mean()

    # 5-day rolling breakout channels (shifted so entry day uses prior 5 days)
    out["hi5"] = out["high"].rolling(5).max().shift(1)
    out["lo5"] = out["low"].rolling(5).min().shift(1)

    # 14-period ADX for WTI v1 filter
    up_move = out["high"].diff()
    dn_move = -out["low"].diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    tr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    return out


def backtest_asset(label: str, cfg: dict, variant: str = "raw") -> pd.DataFrame:
    df = add_indicators(fetch_daily(cfg["symbol"]))
    monthly_close = df["close"].resample("ME").last()
    monthly_ret = monthly_close.pct_change().dropna()

    hist_by_month: dict[int, list[tuple[pd.Timestamp, float]]] = {m: [] for m in range(1, 13)}
    for dt, ret in monthly_ret.items():
        hist_by_month[dt.month].append((dt, float(ret)))

    lookback = cfg["lookback"]
    hold_days = cfg["hold_days"]
    cost_pts = cfg["cost_pts"]
    mode = cfg["mode"]
    require_mean = cfg["require_mean"]

    trades = []
    df["ym"] = df.index.to_period("M")
    periods = sorted(df["ym"].unique())

    for ym in periods:
        m = ym.month
        yr = ym.year
        prior = [r for (dt, r) in hist_by_month[m] if dt.year < yr][-lookback:]
        if len(prior) < lookback:
            continue

        arr = np.array(prior, dtype=float)
        up_rate = float((arr > 0).mean())
        dn_rate = float((arr < 0).mean())
        mean_ret = float(arr.mean())

        direction = 0
        if up_rate >= WIN_THRESH and (not require_mean or mean_ret > 0):
            direction = 1
        elif dn_rate >= WIN_THRESH and (not require_mean or mean_ret < 0):
            direction = -1
        if direction == 0:
            continue

        m_bars = df[df["ym"] == ym]
        if len(m_bars) < 3:
            continue

        entry_idx = None
        if variant == "raw":
            entry_idx = 0
        else:
            if mode == "v3":
                for k in range(min(5, len(m_bars) - 1)):
                    row = m_bars.iloc[k]
                    if direction == 1 and row["close"] > row["hi5"]:
                        entry_idx = k
                        break
                    if direction == -1 and row["close"] < row["lo5"]:
                        entry_idx = k
                        break
            else:
                first = m_bars.iloc[0]
                if np.isfinite(first["adx"]) and first["adx"] >= 18.0:
                    entry_idx = 0

        if entry_idx is None or entry_idx >= len(m_bars) - 1:
            continue

        entry_bar = m_bars.iloc[entry_idx]
        atr = float(entry_bar["atr"])
        if not np.isfinite(atr) or atr <= 0:
            continue

        entry_price = float(entry_bar["close"])
        sl_dist = SL_ATR_MULT * atr
        sl_price = entry_price - direction * sl_dist

        end_idx = len(m_bars) - 1 if hold_days is None else min(entry_idx + hold_days, len(m_bars) - 1)
        exit_price = float(m_bars.iloc[end_idx]["close"])
        exit_time = m_bars.index[end_idx]
        reason = "TIME_EXIT"

        for j in range(entry_idx + 1, end_idx + 1):
            bar = m_bars.iloc[j]
            if direction == 1 and bar["low"] <= sl_price:
                exit_price = sl_price
                exit_time = m_bars.index[j]
                reason = "SL_HIT"
                break
            if direction == -1 and bar["high"] >= sl_price:
                exit_price = sl_price
                exit_time = m_bars.index[j]
                reason = "SL_HIT"
                break

        gross = (exit_price - entry_price) * direction
        net = gross - cost_pts
        r_mult = net / sl_dist

        trades.append(
            {
                "label": label,
                "entry_time": m_bars.index[entry_idx],
                "exit_time": exit_time,
                "dir": direction,
                "entry": round(entry_price, 4),
                "exit": round(exit_price, 4),
                "reason": reason,
                "net_pts": round(net, 4),
                "r_multiple": round(r_mult, 3),
            }
        )

    return pd.DataFrame(trades)


def main():
    parser = argparse.ArgumentParser(description="5-Asset Walk-Forward Seasonality Tearsheet (2009-2026)")
    parser.add_argument("--variant", choices=["raw", "filtered"], default="raw")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--risk", type=float, default=0.025, help="Risk per trade as decimal (e.g. 0.025 = 2.5%%)")
    parser.add_argument("--rf", type=float, default=0.0, help="Annual risk-free hurdle (0.0 for unfunded futures)")
    args = parser.parse_args()

    os.makedirs("assets", exist_ok=True)
    frames = []
    for label, cfg in ASSETS.items():
        print(f"Running {label} ({cfg['symbol']}) [{args.variant.upper()}]...")
        tdf = backtest_asset(label, cfg, variant=args.variant)
        if not tdf.empty:
            frames.append(tdf)

    if not frames:
        print("No trades generated.")
        return

    trades = pd.concat(frames, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    stats, daily, mc_paths = compute_metrics(
        trades, initial_capital=args.capital, risk_per_trade=args.risk, rf_annual=args.rf
    )
    annual_df = compute_annual_breakdown(daily, trades, initial_capital=args.capital)

    print_tearsheet_table(stats, initial_capital=args.capital)
    print_annual_table(annual_df)
    save_capital_plot(daily, annual_df, stats, initial_capital=args.capital, out_path="assets/capital_curve.png")
    save_tearsheet_chart(trades, daily, mc_paths, stats, out_path="assets/tearsheet.png")


if __name__ == "__main__":
    main()