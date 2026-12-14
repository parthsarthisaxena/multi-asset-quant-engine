import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyotp
import requests
from dotenv import load_dotenv
from SmartApi import SmartConnect

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


# ==========================================
# 1. CONFIGURATION
# ==========================================
@dataclass
class InstrumentConfig:
    symbol: str
    reversal_times: List[str]
    lot_size: float = 10.0              # GOLDM = 10 (₹10/pt), GOLD = 100 (₹100/pt)
    atr_period: int = 14
    atr_multiplier: float = 2.0         # Locked Row #2
    max_atr_pct: Optional[float] = 0.005  # 0.50% of price (scales automatically with ₹/10g)
    partial_weight: float = 0.50        # 50% at 1:1, 50% runner
    min_extension_atr: float = 1.0      # Prior 3-bar move >= 1.0x ATR
    use_trailing_runner: bool = True    # Trail runner by 1x ATR after T1
    use_1h_ema_filter: bool = True      # Hard filter: 1-hour 7 EMA
    ema_period: int = 7
    use_daily_ema_sizing: bool = True   # Sizing rule: 100% with Daily 20 EMA, 50% counter-trend
    daily_ema_period: int = 20
    counter_trend_size_mult: float = 0.5
    runner_rr: float = 3.0
    lookback_bars: int = 3
    eod_exit_time: str = "23:25"
    commission_per_order: float = 20.0
    slippage_points: float = 10.0       # ₹10 per 10g slippage assumption for MCX Gold


# ==========================================
# 2. ANGEL ONE SMARTAPI ADAPTER
# ==========================================
def _get_env(*names: str) -> Optional[str]:
    for name in names:
        val = os.getenv(name)
        if val and val.strip():
            return val.strip()
    return None


def get_mcx_future_token(symbol: str) -> str:
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    master = requests.get(url, timeout=15).json()
    candidates = [
        row for row in master
        if row.get("exch_seg") == "MCX"
        and row.get("instrumenttype") == "FUTCOM"
        and row.get("name") == symbol.upper()
    ]
    if not candidates:
        raise ValueError(f"No active MCX FUTCOM contract found for {symbol}.")
    candidates.sort(key=lambda x: datetime.strptime(x["expiry"], "%d%b%Y"))
    chosen = candidates[0]
    print(f"Using contract: {chosen['symbol']} (token: {chosen['token']}, expiry: {chosen['expiry']})")
    return chosen["token"]


def fetch_broker_ohlcv(
    symbol: str,
    start_date: str,
    end_date: str,
    timeframe: str = "FIVE_MINUTE",
) -> pd.DataFrame:
    api_key = _get_env("ANGEL_API_KEY", "API_KEY", "SMARTAPI_KEY")
    client_id = _get_env("ANGEL_CLIENT_ID", "CLIENT_ID", "CLIENT_CODE")
    pin = _get_env("ANGEL_PIN", "PIN", "MPIN", "PASSWORD")
    totp_secret = _get_env("ANGEL_TOTP_SECRET", "TOTP_SECRET", "TOTP_KEY", "TOTP")

    if not all([api_key, client_id, pin, totp_secret]):
        raise EnvironmentError(f"Missing ANGEL_* credentials in {ENV_PATH}")

    smart_api = SmartConnect(api_key=api_key)
    session = smart_api.generateSession(client_id, pin, pyotp.TOTP(totp_secret).now())
    if not session.get("status"):
        raise RuntimeError(f"Angel One login failed: {session.get('message')}")

    token = get_mcx_future_token(symbol)
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    all_rows = []

    curr_start = start_dt
    while curr_start < end_dt:
        curr_end = min(curr_start + timedelta(days=90), end_dt)
        params = {
            "exchange": "MCX",
            "symboltoken": token,
            "interval": timeframe,
            "fromdate": curr_start.strftime("%Y-%m-%d 09:00"),
            "todate": curr_end.strftime("%Y-%m-%d 23:30"),
        }
        resp = smart_api.getCandleData(params)
        if resp.get("status") and resp.get("data"):
            all_rows.extend(resp["data"])
        curr_start = curr_end + timedelta(days=1)
        time.sleep(0.5)

    if not all_rows:
        raise ValueError("No candle data returned from Angel One.")

    df = pd.DataFrame(all_rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").set_index("datetime")
    return df[["open", "high", "low", "close", "volume"]].astype(float)


# ==========================================
# 3. INDICATORS (ATR + 1H 7 EMA + DAILY 20 EMA)
# ==========================================
def add_indicators(
    df: pd.DataFrame,
    atr_period: int = 14,
    ema_period: int = 7,
    daily_ema_period: int = 20,
) -> pd.DataFrame:
    df = df.copy()
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(window=atr_period).mean()

    # 1-hour 7 EMA regime (shifted by 1 completed hour)
    h1 = df["close"].resample("1h").last().dropna().to_frame(name="close_1h")
    h1["ema_1h"] = h1["close_1h"].ewm(span=ema_period, adjust=False).mean()
    h1["regime_1h"] = np.where(h1["close_1h"] > h1["ema_1h"], 1, -1)
    h1["regime_1h"] = h1["regime_1h"].shift(1)
    df["regime_1h"] = h1["regime_1h"].reindex(df.index, method="ffill")

    # Daily 20 EMA regime (shifted by 1 completed day)
    d1 = df["close"].resample("1D").last().dropna().to_frame(name="close_1d")
    d1["ema_1d"] = d1["close_1d"].ewm(span=daily_ema_period, adjust=False).mean()
    d1["regime_1d"] = np.where(d1["close_1d"] > d1["ema_1d"], 1, -1)
    d1["regime_1d"] = d1["regime_1d"].shift(1)
    df["regime_1d"] = d1["regime_1d"].reindex(df.index, method="ffill")

    return df


# ==========================================
# 4. EVENT-DRIVEN BACKTEST ENGINE
# ==========================================
def run_backtest(
    df: pd.DataFrame,
    cfg: InstrumentConfig,
    initial_capital: float = 500_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trades = []
    equity_records = []

    capital = initial_capital
    active_trade: Optional[dict] = None
    runner_weight = 1.0 - cfg.partial_weight

    timestamps = df.index
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    regimes_1h = df["regime_1h"].values
    regimes_1d = df["regime_1d"].values

    for i in range(cfg.atr_period + cfg.lookback_bars, len(df)):
        ts = timestamps[i]
        time_str = ts.strftime("%H:%M")
        o, h, l, c, atr = opens[i], highs[i], lows[i], closes[i], atrs[i]

        # --- MANAGE ACTIVE TRADE ---
        if active_trade is not None:
            direction = active_trade["direction"]
            entry_price = active_trade["entry_price"]
            trade_lot_size = active_trade["lot_size"]
            sl = active_trade["sl"]
            t1 = active_trade["t1"]
            t2 = active_trade["t2"]

            sl_hit = (l <= sl) if direction == 1 else (h >= sl)
            if sl_hit:
                exit_price = sl - (cfg.slippage_points * direction)
                rem_w = active_trade["remaining_weight"]
                net_pnl = ((exit_price - entry_price) * direction * trade_lot_size * rem_w) - cfg.commission_per_order

                capital += net_pnl
                active_trade["realized_pnl"] += net_pnl
                active_trade["exit_time"] = ts
                active_trade["exit_price_final"] = round(exit_price, 2)
                active_trade["exit_reason"] = (
                    "INITIAL_SL" if not active_trade["t1_hit"]
                    else ("TRAIL_SL" if cfg.use_trailing_runner else "CTC_SL")
                )
                trades.append(active_trade)
                active_trade = None

            else:
                if not active_trade["t1_hit"]:
                    t1_hit = (h >= t1) if direction == 1 else (l <= t1)
                    if t1_hit:
                        t1_exit = t1 - (cfg.slippage_points * direction)
                        net_t1 = ((t1_exit - entry_price) * direction * trade_lot_size * cfg.partial_weight) - cfg.commission_per_order

                        capital += net_t1
                        active_trade["realized_pnl"] += net_t1
                        active_trade["t1_hit"] = True
                        active_trade["t1_time"] = ts
                        active_trade["remaining_weight"] = runner_weight
                        active_trade["sl"] = entry_price

                if active_trade is not None and active_trade["t1_hit"]:
                    if cfg.use_trailing_runner and not np.isnan(atr):
                        if direction == 1:
                            new_sl = c - atr
                            if new_sl > active_trade["sl"]:
                                active_trade["sl"] = new_sl
                        else:
                            new_sl = c + atr
                            if new_sl < active_trade["sl"]:
                                active_trade["sl"] = new_sl
                    else:
                        t2_hit = (h >= t2) if direction == 1 else (l <= t2)
                        if t2_hit:
                            t2_exit = t2 - (cfg.slippage_points * direction)
                            net_t2 = ((t2_exit - entry_price) * direction * trade_lot_size * runner_weight) - cfg.commission_per_order

                            capital += net_t2
                            active_trade["realized_pnl"] += net_t2
                            active_trade["exit_time"] = ts
                            active_trade["exit_price_final"] = round(t2_exit, 2)
                            active_trade["exit_reason"] = "RUNNER_TP"
                            trades.append(active_trade)
                            active_trade = None

            if active_trade is not None and time_str >= cfg.eod_exit_time:
                exit_price = c - (cfg.slippage_points * direction)
                rem_w = active_trade["remaining_weight"]
                net_pnl = ((exit_price - entry_price) * direction * trade_lot_size * rem_w) - cfg.commission_per_order

                capital += net_pnl
                active_trade["realized_pnl"] += net_pnl
                active_trade["exit_time"] = ts
                active_trade["exit_price_final"] = round(exit_price, 2)
                active_trade["exit_reason"] = "EOD_EXIT"
                trades.append(active_trade)
                active_trade = None

        # --- CHECK NEW ENTRY ---
        if active_trade is None and time_str in cfg.reversal_times and not np.isnan(atr):
            if cfg.max_atr_pct is not None and (atr / o) > cfg.max_atr_pct:
                equity_records.append({"datetime": ts, "equity": capital})
                continue

            prior_move = closes[i - 1] - closes[i - 1 - cfg.lookback_bars]
            if prior_move == 0 or abs(prior_move) < (cfg.min_extension_atr * atr):
                equity_records.append({"datetime": ts, "equity": capital})
                continue

            direction = -1 if prior_move > 0 else 1

            # Hard filter: 1-hour 7 EMA
            if cfg.use_1h_ema_filter:
                if np.isnan(regimes_1h[i]) or direction != regimes_1h[i]:
                    equity_records.append({"datetime": ts, "equity": capital})
                    continue

            # Dynamic position sizing: 100% with Daily 20 EMA, 50% counter-trend
            size_mult = 1.0
            if cfg.use_daily_ema_sizing and not np.isnan(regimes_1d[i]):
                if direction != regimes_1d[i]:
                    size_mult = cfg.counter_trend_size_mult

            entry_price = o + (cfg.slippage_points * direction)
            risk_points = atr * cfg.atr_multiplier
            if risk_points <= 0:
                equity_records.append({"datetime": ts, "equity": capital})
                continue

            sl_price = entry_price - (risk_points * direction)
            t1_price = entry_price + (risk_points * direction)
            t2_price = entry_price + (risk_points * cfg.runner_rr * direction)

            capital -= cfg.commission_per_order
            active_trade = {
                "symbol": cfg.symbol,
                "entry_time": ts,
                "trigger_slot": time_str,
                "direction": direction,
                "side": "LONG" if direction == 1 else "SHORT",
                "regime_1h": int(regimes_1h[i]) if not np.isnan(regimes_1h[i]) else None,
                "regime_1d": int(regimes_1d[i]) if not np.isnan(regimes_1d[i]) else None,
                "size_mult": size_mult,
                "lot_size": cfg.lot_size * size_mult,
                "entry_price": round(entry_price, 2),
                "atr_at_entry": round(atr, 2),
                "initial_sl": round(sl_price, 2),
                "sl": round(sl_price, 2),
                "t1": round(t1_price, 2),
                "t2": round(t2_price, 2),
                "t1_hit": False,
                "t1_time": None,
                "remaining_weight": 1.0,
                "realized_pnl": -cfg.commission_per_order,
                "exit_time": None,
                "exit_price_final": None,
                "exit_reason": None,
            }

        equity_records.append({"datetime": ts, "equity": capital})

    return pd.DataFrame(trades), pd.DataFrame(equity_records).set_index("datetime")


# ==========================================
# 5. METRICS & PLOTTING
# ==========================================
def calculate_metrics(trades_df: pd.DataFrame, equity_df: pd.DataFrame, initial_capital: float) -> dict:
    if trades_df.empty:
        return {"Total Trades": 0, "Net PnL": 0.0, "Profit Factor": 0.0, "Sharpe Ratio": 0.0, "Max Drawdown (%)": 0.0}

    pnl = trades_df["realized_pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]

    total_pnl = pnl.sum()
    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    rolling_max = equity_df["equity"].cummax()
    dd_pct = ((equity_df["equity"] - rolling_max) / rolling_max) * 100

    daily_eq = equity_df["equity"].resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0

    return {
        "Total Trades": len(trades_df),
        "Win Rate (%)": round(len(wins) / len(pnl) * 100, 2),
        "T1 Hit Rate (%)": round(trades_df["t1_hit"].mean() * 100, 2),
        "Net PnL": round(total_pnl, 2),
        "Return (%)": round((total_pnl / initial_capital) * 100, 2),
        "Profit Factor": round(profit_factor, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(dd_pct.min(), 2),
    }


def plot_performance(equity_df: pd.DataFrame, title: str, save_path: str):
    rolling_max = equity_df["equity"].cummax()
    dd_pct = ((equity_df["equity"] - rolling_max) / rolling_max) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(equity_df.index, equity_df["equity"], color="#d4af37", linewidth=1.5)
    ax1.set_title(title)
    ax1.set_ylabel("Equity (₹)")
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(equity_df.index, dd_pct, 0, color="#d62728", alpha=0.35)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==========================================
# 6. RUNNER
# ==========================================
if __name__ == "__main__":
    SYMBOL = "GOLDM"
    INITIAL_CAPITAL = 500_000.0

    cfg = InstrumentConfig(
        symbol=SYMBOL,
        reversal_times=[ "14:45", "18:00"],
        lot_size=10.0,
        atr_period=14,
        atr_multiplier=2.0,
        max_atr_pct=0.005,
        partial_weight=0.50,
        min_extension_atr=1.0,
        use_trailing_runner=True,
        use_1h_ema_filter=True,
        ema_period=7,
        use_daily_ema_sizing=True,
        daily_ema_period=20,
        counter_trend_size_mult=0.5,
    )

    raw_df = fetch_broker_ohlcv(
        SYMBOL,
        start_date="2026-09-01",
        end_date="2026-12-05",
        timeframe="FIVE_MINUTE",
    )
    df_ind = add_indicators(
        raw_df,
        atr_period=cfg.atr_period,
        ema_period=cfg.ema_period,
        daily_ema_period=cfg.daily_ema_period,
    )

    trades_df, equity_df = run_backtest(df_ind, cfg, initial_capital=INITIAL_CAPITAL)
    metrics = calculate_metrics(trades_df, equity_df, INITIAL_CAPITAL)

    print(f"\n=== {SYMBOL} BACKTEST SUMMARY (1H 7EMA + Daily 20EMA 50%/100% Sizing) ===")
    for k, v in metrics.items():
        print(f"{k:20s}: {v}")

    if not trades_df.empty:
        print("\n--- PnL by Time Slot ---")
        print(trades_df.groupby("trigger_slot")["realized_pnl"].agg(trades="count", net_pnl="sum", avg_pnl="mean").round(2))

        print("\n--- PnL by Side ---")
        print(trades_df.groupby("side")["realized_pnl"].agg(trades="count", net_pnl="sum", avg_pnl="mean").round(2))

        print("\n--- PnL by Size Multiplier (1.0 = With Daily Trend, 0.5 = Counter-Trend) ---")
        print(trades_df.groupby("size_mult")["realized_pnl"].agg(trades="count", net_pnl="sum", avg_pnl="mean").round(2))

        print("\n--- PnL by Exit Reason ---")
        print(trades_df.groupby("exit_reason")["realized_pnl"].agg(trades="count", net_pnl="sum", avg_pnl="mean").round(2))

        trades_df.to_csv("goldm_sized_trades.csv", index=False)
        plot_performance(
            equity_df,
            f"{SYMBOL} — 11:00/14:45/18:00/20:40 | 1H 7EMA + Daily 20EMA 50%/100% Sizing",
            "goldm_sized_equity.png",
        )
        print("\nSaved: goldm_sized_trades.csv & goldm_sized_equity.png")