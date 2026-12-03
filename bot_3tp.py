import argparse
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Config:
    symbol: str = "EURUSD"
    pip_size: float = 0.0001
    risk_pct: float = 1.0
    ema_fast: int = 50
    ema_slow: int = 200
    atr_period: int = 14
    rsi_period: int = 14
    swing_lookback: int = 8
    sl_buffer_atr: float = 0.15
    sl_min_atr: float = 0.8
    sl_max_atr: float = 2.5
    tp_rr: tuple = (1.0, 2.0, 3.0)
    tp_split: tuple = (0.5, 0.3, 0.2)
    cost_pips: float = 1.0
    max_spread_pips: float = 1.5
    session_utc: tuple = (7, 17)
    max_trades_day: int = 2
    daily_loss_r: float = 2.0
    magic: int = 330033


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def prepare(df, cfg):
    df = df.copy()
    df["ema_f"] = ema(df["close"], cfg.ema_fast)
    df["ema_s"] = ema(df["close"], cfg.ema_slow)
    df["atr"] = atr(df, cfg.atr_period)
    df["rsi"] = rsi(df["close"], cfg.rsi_period)
    df["swing_lo"] = df["low"].rolling(cfg.swing_lookback).min()
    df["swing_hi"] = df["high"].rolling(cfg.swing_lookback).max()
    return df


def signal_at(df, i, cfg):
    r, p = df.iloc[i], df.iloc[i - 1]
    a = r["atr"]
    if not np.isfinite(a) or not np.isfinite(r["ema_s"]) or a <= 0:
        return None
    zone = 0.3 * a
    if (r["close"] > r["ema_s"] and r["ema_f"] > r["ema_s"]
            and (p["low"] <= p["ema_f"] + zone or r["low"] <= r["ema_f"] + zone)
            and r["close"] > r["open"] and r["close"] > r["ema_f"]
            and 40 <= r["rsi"] <= 65):
        return 1, r["swing_lo"] - cfg.sl_buffer_atr * a
    if (r["close"] < r["ema_s"] and r["ema_f"] < r["ema_s"]
            and (p["high"] >= p["ema_f"] - zone or r["high"] >= r["ema_f"] - zone)
            and r["close"] < r["open"] and r["close"] < r["ema_f"]
            and 35 <= r["rsi"] <= 60):
        return -1, r["swing_hi"] + cfg.sl_buffer_atr * a
    return None


def build_trade(side, entry, raw_sl, a, cfg):
    dist = abs(entry - raw_sl)
    dist = min(max(dist, cfg.sl_min_atr * a), cfg.sl_max_atr * a)
    sl = entry - side * dist
    tps = [entry + side * dist * rr for rr in cfg.tp_rr]
    return {"side": side, "entry": entry, "sl": sl, "risk": dist, "tps": tps,
            "sl_pips": dist / cfg.pip_size,
            "tp_pips": [dist * rr / cfg.pip_size for rr in cfg.tp_rr]}


def backtest(df, cfg, start_equity=10_000.0, verbose=False):
    df = prepare(df.reset_index(drop=True), cfg)
    equity, peak, max_dd = start_equity, start_equity, 0.0
    trades, pos = [], None
    day, trades_today, r_today = None, 0, 0.0

    for i in range(cfg.ema_slow + 2, len(df)):
        bar = df.iloc[i]
        t = pd.to_datetime(bar["time"]) if "time" in df.columns else None
        d = t.date() if t is not None else i // 288
        if d != day:
            day, trades_today, r_today = d, 0, 0.0

        if pos is None and trades_today < cfg.max_trades_day and r_today > -cfg.daily_loss_r:
            hour_ok = True if t is None else cfg.session_utc[0] <= t.hour < cfg.session_utc[1]
            sig = signal_at(df, i - 1, cfg) if hour_ok else None
            if sig:
                side, raw_sl = sig
                tr = build_trade(side, bar["open"], raw_sl, df.iloc[i - 1]["atr"], cfg)
                tr.update(filled=[False] * 3, remaining=1.0, pnl_r=0.0, pnl_pips=0.0,
                          cur_sl=tr["sl"], open_i=i)
                pos, trades_today = tr, trades_today + 1

        if pos:
            s, hi, lo = pos["side"], bar["high"], bar["low"]
            hit_sl = lo <= pos["cur_sl"] if s == 1 else hi >= pos["cur_sl"]
            if hit_sl:
                _close(pos, pos["cur_sl"], pos["remaining"], cfg)
                pos["remaining"] = 0
            else:
                for k in range(3):
                    if pos["filled"][k]:
                        continue
                    hit = hi >= pos["tps"][k] if s == 1 else lo <= pos["tps"][k]
                    if hit:
                        frac = cfg.tp_split[k] if k < 2 else pos["remaining"]
                        _close(pos, pos["tps"][k], frac, cfg)
                        pos["remaining"] -= frac
                        pos["filled"][k] = True
                        if k == 0:
                            pos["cur_sl"] = pos["entry"]
                        elif k == 1:
                            pos["cur_sl"] = pos["tps"][0]
                if pos["filled"][2]:
                    pos["remaining"] = 0
            if pos["remaining"] <= 1e-9:
                cost_r = cfg.cost_pips * cfg.pip_size / pos["risk"]
                pos["pnl_r"] -= cost_r
                pos["pnl_pips"] -= cfg.cost_pips
                equity *= 1 + cfg.risk_pct / 100 * pos["pnl_r"]
                r_today += pos["pnl_r"]
                trades.append({"open_i": pos["open_i"], "side": pos["side"], "sl_pips": pos["sl_pips"],
                               "pnl_r": pos["pnl_r"], "pnl_pips": pos["pnl_pips"], "equity": equity})
                peak = max(peak, equity)
                max_dd = max(max_dd, (peak - equity) / peak)
                pos = None

    return _stats(trades, start_equity, equity, max_dd)


def _close(pos, price, frac, cfg):
    move = (price - pos["entry"]) * pos["side"]
    pos["pnl_r"] += frac * move / pos["risk"]
    pos["pnl_pips"] += frac * move / cfg.pip_size


def _stats(trades, start, end, max_dd):
    if not trades:
        return {"trades": 0}
    t = pd.DataFrame(trades)
    wins, losses = t[t.pnl_r > 0], t[t.pnl_r <= 0]
    pf = wins.pnl_r.sum() / abs(losses.pnl_r.sum()) if len(losses) and losses.pnl_r.sum() != 0 else float("inf")
    return {
        "trades": len(t),
        "winrate_%": round(100 * len(wins) / len(t), 1),
        "avg_R": round(t.pnl_r.mean(), 3),
        "total_R": round(t.pnl_r.sum(), 2),
        "total_pips": round(t.pnl_pips.sum(), 1),
        "avg_sl_pips": round(t.sl_pips.mean(), 1),
        "profit_factor": round(pf, 2),
        "max_drawdown_%": round(100 * max_dd, 2),
        "capital_final": round(end, 2),
        "rendement_%": round(100 * (end / start - 1), 2),
    }


def synthetic_data(n=20000, seed=7):
    rng = np.random.default_rng(seed)
    drift = np.sin(np.arange(n) / 1500) * 0.00002
    ret = drift + rng.normal(0, 0.0004, n)
    close = 1.10 + np.cumsum(ret)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.0002, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0002, n))
    t = pd.date_range("2025-01-01", periods=n, freq="15min")
    return pd.DataFrame({"time": t, "open": open_, "high": high, "low": low, "close": close})
