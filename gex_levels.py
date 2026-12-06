#!/usr/bin/env python3
"""
gex_levels.py - compute gamma-exposure levels from the free Cboe delayed options chain
and print a single string you paste into the "GEX Levels" Pine indicator.

Levels produced (all expiries, plus "0DTE" = nearest live expiry):
  flip   Gamma Flip / Zero Gamma  (spot where net dealer gamma crosses zero)
  cw     Call Wall                (strike with the largest positive call GEX)  -> selling pressure
  pw     Put Wall                 (strike with the largest negative put GEX)   -> buying pressure
  flip0, cw0, pw0                 same three, using only the nearest expiry

Convention (same as SpotGamma-style tools): dealers are assumed long calls / short puts,
so call GEX is positive and put GEX is negative. GEX = gamma * OI * 100 * S^2 * 0.01
(dollars of delta dealers must trade per 1% move).

Usage examples
  python gex_levels.py --symbol NDX --target-price 25480          # NQ futures price -> maps levels to NQ
  python gex_levels.py --symbol QQQ --target-price 25480          # ETF proxy, ratio-mapped to NQ
  python gex_levels.py --symbol GLD --target-price 4100           # gold proxy, ratio-mapped to XAU
  python gex_levels.py --file chain.json --symbol NDX --target-price 25480   # offline / test

Requires: Python 3.9+, numpy (and yfinance for the Yahoo backup source).
Data: Cboe delayed chain https://cdn.cboe.com/api/global/delayed_quotes/options/<SYMBOL>.json
      (indexes use a leading underscore); if Cboe refuses the request, falls back to Yahoo Finance.
Open interest only updates once per day, so run this once before the session is enough.
"""
import argparse
import json
import re
import sys
import time as time_mod
from datetime import datetime, time
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
INDEXES = {"NDX", "SPX", "RUT", "VIX", "XSP"}
OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
MULT = 100.0
MIN_T = 2.0 / (365.0 * 24.0)  # floor time-to-expiry at 2 hours so 0DTE gamma doesn't explode


# --------------------------------------------------------------------------- data
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.cboe.com",
    "Referer": "https://www.cboe.com/",
}


def fetch_cboe(symbol: str, attempts: int = 3) -> dict:
    sym = "_" + symbol if symbol in INDEXES else symbol
    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json"
    last = None
    for i in range(attempts):
        try:
            req = Request(url, headers=BROWSER_HEADERS)
            with urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # HTTPError 403, timeouts, bad JSON ...
            last = e
            time_mod.sleep(2 * (i + 1))
    raise RuntimeError(f"Cboe download failed: {last}")


def fetch_yahoo(symbol: str, max_days: int = 120) -> dict:
    """Backup source: Yahoo Finance via the yfinance package, reshaped like the Cboe payload."""
    try:
        import yfinance as yf
    except ImportError:
        raise RuntimeError("yfinance is not installed (pip install yfinance)")
    ysym = "^" + symbol if symbol in INDEXES else symbol
    tk = yf.Ticker(ysym)
    hist = tk.history(period="5d")
    if hist is None or len(hist) == 0:
        raise RuntimeError(f"Yahoo returned no price history for {ysym}")
    spot = float(hist["Close"].iloc[-1])
    today = datetime.now(ET).date()
    options = []
    for exp in tk.options:
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        if (exp_date - today).days > max_days:
            continue
        try:
            chain = tk.option_chain(exp)
        except Exception:
            continue
        ymd = exp_date.strftime("%y%m%d")
        for df, cp in ((chain.calls, "C"), (chain.puts, "P")):
            for row in df.itertuples():
                oi = getattr(row, "openInterest", 0)
                iv = getattr(row, "impliedVolatility", 0)
                if oi != oi or iv != iv:  # NaN check
                    continue
                options.append({"option": f"{symbol}{ymd}{cp}{int(round(float(row.strike) * 1000)):08d}",
                                "open_interest": float(oi), "iv": float(iv)})
        time_mod.sleep(0.3)
    if not options:
        raise RuntimeError(f"Yahoo returned no option contracts for {ysym}")
    return {"timestamp": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S"),
            "data": {"current_price": spot, "options": options}}


def fetch_chain(symbol: str, source: str = "auto") -> dict:
    if source in ("auto", "cboe"):
        try:
            payload = fetch_cboe(symbol)
            print(f"[data] source: Cboe ({symbol})", file=sys.stderr)
            return payload
        except Exception as e:
            print(f"[data] {e}", file=sys.stderr)
            if source == "cboe":
                raise
            print("[data] falling back to Yahoo Finance", file=sys.stderr)
    payload = fetch_yahoo(symbol)
    print(f"[data] source: Yahoo Finance ({symbol})", file=sys.stderr)
    return payload


def parse_chain(payload: dict, now: datetime):
    data = payload["data"]
    spot = float(data["current_price"])
    rows = []
    for o in data["options"]:
        m = OCC.match(o.get("option", ""))
        if not m:
            continue
        _, ymd, cp, k = m.groups()
        oi = float(o.get("open_interest") or 0)
        iv = float(o.get("iv") or 0)
        if oi <= 0 or iv <= 0.01:
            continue
        exp_date = datetime.strptime(ymd, "%y%m%d").date()
        exp_dt = datetime.combine(exp_date, time(16, 0), tzinfo=ET)
        if exp_dt <= now:  # already expired (e.g. today's contracts after the close)
            continue
        T = max((exp_dt - now).total_seconds() / (365.0 * 24 * 3600), MIN_T)
        rows.append((exp_dt, 1.0 if cp == "C" else -1.0, int(k) / 1000.0, oi, iv, T))
    if not rows:
        sys.exit("No usable contracts found (check symbol / data).")
    exps = sorted({r[0] for r in rows})
    exp_idx = {e: i for i, e in enumerate(exps)}
    chain = {
        "spot": spot,
        "exp": np.array([exp_idx[r[0]] for r in rows]),
        "sign": np.array([r[1] for r in rows]),
        "K": np.array([r[2] for r in rows]),
        "oi": np.array([r[3] for r in rows]),
        "iv": np.array([r[4] for r in rows]),
        "T": np.array([r[5] for r in rows]),
        "nearest": exps[0],
        "asof": str(payload.get("timestamp", ""))[:10].replace("-", "") or now.strftime("%Y%m%d"),
    }
    return chain


# --------------------------------------------------------------------------- math
def bs_gamma(S, K, T, iv, r, q):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * iv ** 2) * T) / (iv * sqrtT)
    return np.exp(-q * T) * np.exp(-0.5 * d1 ** 2) / np.sqrt(2.0 * np.pi) / (S * iv * sqrtT)


def compute_levels(ch: dict, mask: np.ndarray, r: float, q: float, wall_range: float, sweep: float):
    spot = ch["spot"]
    K, sign, oi, iv, T = (ch[k][mask] for k in ("K", "sign", "oi", "iv", "T"))
    near = np.abs(K / spot - 1.0) <= max(sweep, wall_range) + 0.05
    K, sign, oi, iv, T = K[near], sign[near], oi[near], iv[near], T[near]
    if K.size == 0:
        return {"flip": None, "cw": None, "pw": None, "strikes": np.array([]), "call": np.array([]), "put": np.array([])}

    # --- GEX per strike at current spot
    gex = sign * bs_gamma(spot, K, T, iv, r, q) * oi * MULT * spot ** 2 * 0.01
    uniq, inv = np.unique(K, return_inverse=True)
    call = np.bincount(inv, weights=np.where(sign > 0, gex, 0.0), minlength=uniq.size)
    put = np.bincount(inv, weights=np.where(sign < 0, gex, 0.0), minlength=uniq.size)

    in_rng = np.abs(uniq / spot - 1.0) <= wall_range
    cw = pw = None
    if in_rng.any():
        cw = float(uniq[in_rng][np.argmax(call[in_rng])]) if call[in_rng].max() > 0 else None
        pw = float(uniq[in_rng][np.argmin(put[in_rng])]) if put[in_rng].min() < 0 else None

    # --- gamma flip: re-price gamma over a grid of spots, find where net GEX crosses zero
    grid = spot * np.linspace(1.0 - sweep, 1.0 + sweep, 361)
    w = sign * oi * MULT * 0.01
    net = np.empty(grid.size)
    for i in range(0, grid.size, 40):
        g = grid[i:i + 40][:, None]
        net[i:i + 40] = (bs_gamma(g, K[None, :], T[None, :], iv[None, :], r, q) * w[None, :] * g ** 2).sum(axis=1)
    s = np.sign(net)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    cands = [grid[i] - net[i] * (grid[i + 1] - grid[i]) / (net[i + 1] - net[i]) for i in idx]
    flip = float(min(cands, key=lambda x: abs(x - spot))) if cands else None
    return {"flip": flip, "cw": cw, "pw": pw, "strikes": uniq, "call": call, "put": put}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="NDX", help="NDX, QQQ, SPX, SPY, GLD ... (default NDX)")
    ap.add_argument("--target-price", type=float, default=None,
                    help="current price of the chart instrument (NQ, XAU...). Levels are mapped to it.")
    ap.add_argument("--map", choices=["auto", "offset", "ratio"], default="auto",
                    help="auto: offset for index symbols, ratio for ETFs (default)")
    ap.add_argument("--file", help="read a saved Cboe JSON instead of downloading")
    ap.add_argument("--source", choices=["auto", "cboe", "yahoo"], default="auto",
                    help="data source: auto tries Cboe first, then Yahoo Finance (default)")
    ap.add_argument("--rate", type=float, default=0.04, help="risk-free rate (default 0.04)")
    ap.add_argument("--div", type=float, default=0.0, help="dividend yield (default 0)")
    ap.add_argument("--wall-range", type=float, default=0.10, help="wall search window, +-fraction of spot")
    ap.add_argument("--sweep", type=float, default=0.12, help="flip search window, +-fraction of spot")
    ap.add_argument("--csv", help="write per-strike GEX (all expiries) to this CSV file")
    ap.add_argument("--out", help="write the one-line levels string to this text file")
    args = ap.parse_args()

    sym = args.symbol.upper()
    payload = json.load(open(args.file)) if args.file else fetch_chain(sym, args.source)
    now = datetime.now(ET)
    ch = parse_chain(payload, now)
    spot = ch["spot"]

    all_mask = np.ones(ch["K"].size, dtype=bool)
    near_mask = ch["exp"] == 0
    res_all = compute_levels(ch, all_mask, args.rate, args.div, args.wall_range, args.sweep)
    res_0 = compute_levels(ch, near_mask, args.rate, args.div, args.wall_range, args.sweep)

    # --- map proxy levels onto the chart instrument
    mode = args.map
    if mode == "auto":
        mode = "offset" if sym in INDEXES else "ratio"
    if args.target_price:
        if mode == "offset":
            f = lambda x: None if x is None else x + (args.target_price - spot)
        else:
            f = lambda x: None if x is None else x * (args.target_price / spot)
    else:
        f = lambda x: x

    keys = [("flip", res_all["flip"]), ("cw", res_all["cw"]), ("pw", res_all["pw"]),
            ("flip0", res_0["flip"]), ("cw0", res_0["cw"]), ("pw0", res_0["pw"])]
    mapped = [(k, f(v)) for k, v in keys]

    net_gex = float((res_all["call"] + res_all["put"]).sum())
    print(f"\n{sym} spot {spot:.2f}   data date {ch['asof']}   nearest expiry {ch['nearest']:%Y-%m-%d}")
    print(f"Net GEX (all expiries, per 1% move): {net_gex / 1e9:+.2f} B$  ->  "
          f"{'POSITIVE gamma (dealers dampen moves)' if net_gex > 0 else 'NEGATIVE gamma (dealers amplify moves)'}")
    if args.target_price:
        print(f"Mapped to chart price {args.target_price} using '{mode}' mapping")
    print("\nLevel          proxy        chart")
    names = {"flip": "Gamma Flip", "cw": "Call Wall", "pw": "Put Wall",
             "flip0": "Gamma Flip 0DTE", "cw0": "Call Wall 0DTE", "pw0": "Put Wall 0DTE"}
    for (k, raw), (_, m) in zip(keys, mapped):
        print(f"{names[k]:<16}{'-' if raw is None else f'{raw:,.2f}':>10}   {'-' if m is None else f'{m:,.2f}':>10}")

    parts = [f"asof={ch['asof']}"] + [f"{k}={v:.2f}" for k, v in mapped if v is not None]
    line = ",".join(parts)
    print("\nPaste this into the Pine indicator's 'Levels string' input:\n")
    print(line)
    print()
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(line + "\n")
        print(f"Levels string written to {args.out}")

    if args.csv:
        with open(args.csv, "w") as fh:
            fh.write("strike,call_gex,put_gex,net_gex\n")
            for k, c, p in zip(res_all["strikes"], res_all["call"], res_all["put"]):
                fh.write(f"{k},{c:.0f},{p:.0f},{c + p:.0f}\n")
        print(f"Per-strike GEX written to {args.csv}")


if __name__ == "__main__":
    main()
