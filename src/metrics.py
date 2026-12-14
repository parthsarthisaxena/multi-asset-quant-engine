"""
Institutional Quantitative Performance & Risk Attribution Engine
Computes daily-marked CAGR, Sharpe, Sortino, Calmar, Ulcer Index,
calendar-year attribution, Monte Carlo drawdowns, and capital plots.
"""
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


@dataclass
class TearsheetStats:
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    total_r: float
    cagr_pct: float
    ann_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_dd_pct: float
    max_dd_r: float
    ulcer_index: float
    recovery_factor: float
    mc_95_dd_pct: float
    terminal_equity: float
    rf_annual_pct: float


def build_daily_equity(
    trades: pd.DataFrame,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.025,
) -> pd.DataFrame:
    """Maps discrete trade R-multiples onto a continuous business-day equity curve."""
    if trades.empty:
        raise ValueError("No closed trades available to compute equity curve.")

    df = trades.copy()
    df["exit_dt"] = pd.to_datetime(df["exit_time"])
    df = df.sort_values("exit_dt").reset_index(drop=True)

    equity = initial_capital
    trade_equities = []
    for r in df["r_multiple"].astype(float):
        equity += equity * risk_per_trade * r
        trade_equities.append(equity)
    df["equity"] = trade_equities
    df["date"] = df["exit_dt"].dt.tz_localize(None).dt.normalize()

    daily_close = df.groupby("date")["equity"].last()
    start_day = daily_close.index.min() - pd.Timedelta(days=1)
    idx = pd.bdate_range(start=start_day, end=daily_close.index.max())

    eq_series = daily_close.reindex(idx).ffill().fillna(initial_capital)
    daily = pd.DataFrame({"equity": eq_series})
    daily["ret"] = daily["equity"].pct_change().fillna(0.0)
    daily["peak"] = daily["equity"].cummax()
    daily["dd_pct"] = (daily["equity"] / daily["peak"] - 1.0) * 100.0
    return daily


def compute_annual_breakdown(
    daily: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """Computes calendar-year return %, trade count, win rate, net R, and intra-year max DD."""
    t = trades.copy()
    t["year"] = pd.to_datetime(t["exit_time"]).dt.year
    d = daily.copy()
    d["year"] = d.index.year

    rows = []
    prev_end_eq = initial_capital
    for yr in sorted(d["year"].unique()):
        yr_daily = d[d["year"] == yr]
        end_eq = float(yr_daily["equity"].iloc[-1])
        yr_ret_pct = (end_eq / prev_end_eq - 1.0) * 100.0
        yr_peak = yr_daily["equity"].cummax()
        yr_dd_pct = float(((yr_daily["equity"] / yr_peak - 1.0) * 100.0).min())

        yr_trades = t[t["year"] == yr]
        n_tr = len(yr_trades)
        if n_tr > 0:
            r_vals = yr_trades["r_multiple"].astype(float)
            win_pct = float((r_vals > 0).mean() * 100.0)
            net_r = float(r_vals.sum())
        else:
            win_pct = 0.0
            net_r = 0.0

        rows.append(
            {
                "year": int(yr),
                "trades": n_tr,
                "win_pct": round(win_pct, 1),
                "net_r": round(net_r, 2),
                "return_pct": round(yr_ret_pct, 2),
                "max_dd_pct": round(yr_dd_pct, 2),
                "end_equity": round(end_eq, 2),
            }
        )
        prev_end_eq = end_eq

    return pd.DataFrame(rows)


def monte_carlo_drawdown(
    r_multiples: np.ndarray,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.025,
    n_sims: int = 1000,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_trades = len(r_multiples)
    sampled_r = rng.choice(r_multiples, size=(n_sims, n_trades), replace=True)
    step_mult = 1.0 + risk_per_trade * sampled_r
    paths = initial_capital * np.cumprod(step_mult, axis=1)
    peaks = np.maximum.accumulate(paths, axis=1)
    dds = (paths / peaks - 1.0) * 100.0
    mc_95_dd = float(np.percentile(dds.min(axis=1), 5))
    return mc_95_dd, paths


def compute_metrics(
    trades: pd.DataFrame,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.025,
    rf_annual: float = 0.0,
) -> tuple[TearsheetStats, pd.DataFrame, np.ndarray]:
    daily = build_daily_equity(trades, initial_capital, risk_per_trade)
    r_mult = trades["r_multiple"].astype(float).to_numpy()

    n_trades = len(r_mult)
    win_rate = float((r_mult > 0).mean() * 100.0)
    gross_win = float(r_mult[r_mult > 0].sum())
    gross_loss = float(abs(r_mult[r_mult <= 0].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    exp_r = float(r_mult.mean())
    total_r = float(r_mult.sum())
    cum_r = np.cumsum(r_mult)
    max_dd_r = float((cum_r - np.maximum.accumulate(cum_r)).min())

    n_days = max(len(daily) - 1, 1)
    years = max(n_days / 252.0, 1e-4)
    terminal_eq = float(daily["equity"].iloc[-1])
    cagr = ((terminal_eq / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    rets = daily["ret"].iloc[1:]
    ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0) * 100.0) if len(rets) > 1 else 0.0
    rf_daily = rf_annual / 252.0
    excess = rets - rf_daily
    sharpe = float((excess.mean() / excess.std(ddof=1)) * np.sqrt(252.0)) if excess.std(ddof=1) > 0 else 0.0

    downside_sq = np.minimum(excess, 0.0) ** 2
    down_std = float(np.sqrt(downside_sq.mean()))
    sortino = float((excess.mean() / down_std) * np.sqrt(252.0)) if down_std > 0 else 0.0
    max_dd_pct = float(daily["dd_pct"].min())
    calmar = float(cagr / abs(max_dd_pct)) if max_dd_pct < 0 else float("inf")
    ulcer = float(np.sqrt((daily["dd_pct"] ** 2).mean()))
    total_ret_pct = (terminal_eq / initial_capital - 1.0) * 100.0
    recovery = float(total_ret_pct / abs(max_dd_pct)) if max_dd_pct < 0 else float("inf")

    mc_95_dd, mc_paths = monte_carlo_drawdown(r_mult, initial_capital, risk_per_trade)

    stats = TearsheetStats(
        total_trades=n_trades,
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(pf, 2),
        expectancy_r=round(exp_r, 3),
        total_r=round(total_r, 2),
        cagr_pct=round(cagr, 2),
        ann_vol_pct=round(ann_vol, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        calmar_ratio=round(calmar, 2),
        max_dd_pct=round(max_dd_pct, 2),
        max_dd_r=round(max_dd_r, 2),
        ulcer_index=round(ulcer, 2),
        recovery_factor=round(recovery, 2),
        mc_95_dd_pct=round(mc_95_dd, 2),
        terminal_equity=round(terminal_eq, 2),
        rf_annual_pct=round(rf_annual * 100.0, 2),
    )
    return stats, daily, mc_paths


def print_tearsheet_table(stats: TearsheetStats, initial_capital: float = 100_000.0):
    rows = [
        ("Initial Capital", f"${initial_capital:,.2f}"),
        ("Terminal Equity", f"${stats.terminal_equity:,.2f}"),
        ("Total Trades", f"{stats.total_trades}"),
        ("Win Rate", f"{stats.win_rate_pct:.2f}%"),
        ("Profit Factor", f"{stats.profit_factor:.2f}"),
        ("Expectancy (Avg R)", f"{stats.expectancy_r:+.3f}R"),
        ("Cumulative R", f"{stats.total_r:+.2f}R"),
        ("CAGR", f"{stats.cagr_pct:+.2f}%"),
        ("Annualized Volatility", f"{stats.ann_vol_pct:.2f}%"),
        (f"Sharpe Ratio (Rf={stats.rf_annual_pct:.0f}%)", f"{stats.sharpe_ratio:.2f}"),
        ("Sortino Ratio", f"{stats.sortino_ratio:.2f}"),
        ("Calmar Ratio", f"{stats.calmar_ratio:.2f}"),
        ("Max Drawdown (%)", f"{stats.max_dd_pct:.2f}%"),
        ("Max Drawdown (R)", f"{stats.max_dd_r:+.2f}R"),
        ("Monte Carlo 95% DD", f"{stats.mc_95_dd_pct:.2f}%"),
        ("Ulcer Index", f"{stats.ulcer_index:.2f}"),
        ("Recovery Factor", f"{stats.recovery_factor:.2f}"),
    ]
    print("\n" + "=" * 54)
    print(f"{'QUANTITATIVE PERFORMANCE TEARSHEET':^54}")
    print("=" * 54)
    for k, v in rows:
        print(f"  {k:<28} | {v:>18}")
    print("=" * 54 + "\n")


def print_annual_table(annual_df: pd.DataFrame):
    print("=" * 72)
    print(f"{'CALENDAR-YEAR PERFORMANCE BREAKDOWN':^72}")
    print("=" * 72)
    print(f"{'Year':>6} | {'Trades':>6} | {'Win%':>6} | {'Net R':>8} | {'Return%':>9} | {'MaxDD%':>8} | {'End Equity':>13}")
    print("-" * 72)
    for _, r in annual_df.iterrows():
        flag = "  <-- NEG" if r["return_pct"] < 0 else ""
        print(
            f"{int(r['year']):>6} | {int(r['trades']):>6} | {r['win_pct']:>5.1f}% | "
            f"{r['net_r']:>+7.2f}R | {r['return_pct']:>+8.2f}% | {r['max_dd_pct']:>7.2f}% | "
            f"${r['end_equity']:>12,.2f}{flag}"
        )
    pos_yrs = int((annual_df["return_pct"] > 0).sum())
    neg_yrs = int((annual_df["return_pct"] < 0).sum())
    print("-" * 72)
    print(f"Positive Years: {pos_yrs} | Negative Years: {neg_yrs} | Win Year Rate: {100.0 * pos_yrs / max(len(annual_df), 1):.1f}%")
    print("=" * 72 + "\n")


def save_capital_plot(
    daily: pd.DataFrame,
    annual_df: pd.DataFrame,
    stats: TearsheetStats,
    initial_capital: float = 100_000.0,
    out_path: str = "assets/capital_curve.png",
):
    """Saves a dedicated 3-panel Capital Growth, Underwater Drawdown & Annual Returns chart."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13, 9.5), dpi=160, gridspec_kw={"height_ratios": [2.4, 1.0, 1.2]}
    )

    # Panel 1: Compounded Capital + High-Water Mark
    ax1.plot(daily.index, daily["equity"], color="#0f4c81", linewidth=2.0, label="Portfolio Capital ($)")
    ax1.plot(daily.index, daily["peak"], color="#6c757d", linewidth=1.0, linestyle="--", alpha=0.75, label="High-Water Mark")
    ax1.fill_between(daily.index, daily["equity"], daily["peak"], color="#d62728", alpha=0.10)
    ax1.axhline(initial_capital, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.set_title(
        f"Portfolio Capital Curve | Start: ${initial_capital:,.0f} -> End: ${stats.terminal_equity:,.0f} | "
        f"CAGR: {stats.cagr_pct:+.2f}% | Sharpe: {stats.sharpe_ratio:.2f} | Calmar: {stats.calmar_ratio:.2f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_ylabel("Capital ($)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Underwater Drawdown
    ax2.fill_between(daily.index, daily["dd_pct"], 0, color="#d62728", alpha=0.35)
    ax2.plot(daily.index, daily["dd_pct"], color="#b2182b", linewidth=1.1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title(f"Underwater Drawdown | Max DD: {stats.max_dd_pct:.2f}% ({stats.max_dd_r:+.2f}R) | Ulcer Index: {stats.ulcer_index:.2f}", fontsize=9.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Calendar-Year Returns Bar Chart
    years = annual_df["year"].astype(str).tolist()
    rets = annual_df["return_pct"].tolist()
    colors = ["#1b9e77" if v >= 0 else "#d95f02" for v in rets]
    bars = ax3.bar(years, rets, color=colors, width=0.62, alpha=0.88)
    ax3.axhline(0, color="black", linewidth=0.9)
    for bar, val in zip(bars, rets):
        y_pos = val + (1.2 if val >= 0 else -2.8)
        ax3.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{val:+.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax3.set_ylabel("Annual Return (%)")
    ax3.set_title("Calendar-Year Returns (%) — Green = Positive Year, Orange/Red = Negative Year", fontsize=9.5, fontweight="bold")
    ax3.tick_params(axis="x", rotation=45)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved capital curve chart -> {out_path}")


def save_tearsheet_chart(
    trades: pd.DataFrame,
    daily: pd.DataFrame,
    mc_paths: np.ndarray,
    stats: TearsheetStats,
    out_path: str = "assets/tearsheet.png",
):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=150)
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(daily.index, daily["equity"], color="#1f77b4", linewidth=2.0, label="Portfolio Equity")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.set_title(
        f"Equity Curve | CAGR: {stats.cagr_pct:+.1f}% | Sharpe: {stats.sharpe_ratio:.2f} | Calmar: {stats.calmar_ratio:.2f}",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_ylabel("Equity ($)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.fill_between(daily.index, daily["dd_pct"], 0, color="#d62728", alpha=0.35)
    ax2.plot(daily.index, daily["dd_pct"], color="#d62728", linewidth=1.2)
    ax2.set_title(f"Underwater Drawdown | Max DD: {stats.max_dd_pct:.2f}% | Ulcer: {stats.ulcer_index:.2f}", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, linestyle=":", alpha=0.5)

    x_trades = np.arange(1, mc_paths.shape[1] + 1)
    p5, p50, p95 = np.percentile(mc_paths, [5, 50, 95], axis=0)
    for sample_path in mc_paths[:40]:
        ax3.plot(x_trades, sample_path, color="gray", alpha=0.08, linewidth=0.8)
    ax3.plot(x_trades, p50, color="#2ca02c", linewidth=2.0, label="Median (50th pct)")
    ax3.fill_between(x_trades, p5, p95, color="#2ca02c", alpha=0.18, label="5th-95th Percentile Band")
    ax3.set_title(f"Monte Carlo Simulation (1,000 Runs) | 95% Worst DD: {stats.mc_95_dd_pct:.2f}%", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Trade Number")
    ax3.set_ylabel("Simulated Equity ($)")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="upper left", fontsize=8)

    for label, grp in trades.groupby("label"):
        grp_sorted = grp.sort_values("exit_time")
        ax4.plot(
            pd.to_datetime(grp_sorted["exit_time"]),
            grp_sorted["r_multiple"].astype(float).cumsum(),
            marker="o",
            markersize=3,
            linewidth=1.6,
            label=f"{label} ({grp_sorted['r_multiple'].astype(float).sum():+.1f}R)",
        )
    ax4.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax4.set_title("Cumulative R-Multiple Attribution by Instrument", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Cumulative R")
    ax4.grid(True, linestyle=":", alpha=0.5)
    ax4.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved tearsheet chart -> {out_path}")