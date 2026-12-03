import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from bot_3tp import Config, backtest, build_trade, prepare, signal_at

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
INTERVAL = os.environ.get("TIMEFRAME", "15m")
SCAN_EVERY = 60
STATE_FILE = "bot_state.json"

PAIRS = {
    "EURUSD": ("EURUSD=X", 0.0001),
    "GBPUSD": ("GBPUSD=X", 0.0001),
    "AUDUSD": ("AUDUSD=X", 0.0001),
    "USDJPY": ("USDJPY=X", 0.01),
    "XAUUSD": ("GC=F", 0.1),
}
WATCHLIST = list(PAIRS)
INTERVAL_SEC = {"5m": 300, "15m": 900, "30m": 1800, "60m": 3600}
RANGE = {"5m": "5d", "15m": "30d", "30m": "30d", "60m": "60d"}


def tg(method, **params):
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{TOKEN}/{method}", data=data)
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())


def send(chat_id, text):
    try:
        tg("sendMessage", chat_id=chat_id, text=text, parse_mode="HTML")
    except Exception as e:
        print("send error:", e)


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"subs": {}, "offset": 0}


def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


def fetch(symbol, interval=INTERVAL):
    ticker, _ = PAIRS[symbol]
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?interval={interval}&range={RANGE[interval]}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        res = json.loads(r.read())["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "time": pd.to_datetime(res["timestamp"], unit="s"),
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]}).dropna()
    end = df["time"].iloc[-1] + pd.Timedelta(seconds=INTERVAL_SEC[interval])
    if end > pd.Timestamp.now(tz="UTC").tz_localize(None):
        df = df.iloc[:-1]
    return df.reset_index(drop=True)


def cfg_for(symbol, risk=1.0):
    return Config(symbol=symbol, pip_size=PAIRS[symbol][1], risk_pct=risk)


def find_signal(symbol, df=None):
    cfg = cfg_for(symbol)
    df = prepare(fetch(symbol) if df is None else df, cfg)
    i = len(df) - 1
    bar_time = df.iloc[i]["time"]
    if not (cfg.session_utc[0] <= bar_time.hour < cfg.session_utc[1]):
        return None, bar_time
    sig = signal_at(df, i, cfg)
    if not sig:
        return None, bar_time
    side, raw_sl = sig
    return build_trade(side, df.iloc[i]["close"], raw_sl, df.iloc[i]["atr"], cfg), bar_time


def pip_value_per_lot(symbol, price):
    if symbol == "USDJPY":
        return 1000 / price
    return 10.0


def fmt_signal(symbol, tr, balance, risk_pct):
    cfg = cfg_for(symbol)
    d = 5 if cfg.pip_size < 0.01 else (3 if cfg.pip_size == 0.01 else 2)
    f = lambda x: f"{x:.{d}f}"
    risk_money = balance * risk_pct / 100
    lots = risk_money / (tr["sl_pips"] * pip_value_per_lot(symbol, tr["entry"]))
    side = "🟢 ACHAT (BUY)" if tr["side"] == 1 else "🔴 VENTE (SELL)"
    lines = [
        f"<b>{side} {symbol}</b>  ({INTERVAL})",
        f"Entrée : <code>{f(tr['entry'])}</code>",
        f"🛑 SL : <code>{f(tr['sl'])}</code>  (-{tr['sl_pips']:.1f} pips)",
    ]
    for k, (tp, pips, rr, part) in enumerate(zip(tr["tps"], tr["tp_pips"], cfg.tp_rr, cfg.tp_split), 1):
        lines.append(f"🎯 TP{k} : <code>{f(tp)}</code>  (+{pips:.1f} pips | RR {rr:.0f}:1 | {int(part*100)}%)")
    lines += [
        "",
        f"💰 Risque {risk_pct}% de {balance:.0f}$ = {risk_money:.2f}$",
        f"📦 Lot total ≈ <b>{lots:.2f}
