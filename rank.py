#!/usr/bin/env python3
"""Temarankning: hamtar kurser, rankar teman, bygger docs/index.html och (valfritt) skickar Telegram.
Kor:  python rank.py          (riktig data via Yahoo Finance)
      python rank.py --demo   (slumpdata, for att testa layouten)
"""
import datetime as dt
import html
import json
import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DEMO = "--demo" in sys.argv
PERIODS = {"1W": 5, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}  # handelsdagar


def load_json(name, default):
    p = os.path.join(ROOT, name)
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def save_json(name, data):
    with open(os.path.join(ROOT, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


CFG = load_json("themes.json", None)
if CFG is None:
    sys.exit("themes.json saknas eller ar trasig")
W = CFG["weights"]
BENCH = CFG["benchmarks"]
THEMES = CFG["themes"]
RADAR = CFG["radar"]


# ---------- data ----------
def fetch_prices(tickers):
    if DEMO:
        idx = pd.bdate_range(end=dt.date.today(), periods=300)
        rng = np.random.default_rng(7)
        data = {t: 100 * np.cumprod(1 + rng.normal(0.0004, 0.02, len(idx))) for t in tickers}
        df = pd.DataFrame(data, index=idx)
        df["ARXS"] = df["ARXS"].where(df.index > idx[-90])  # simulera ny IPO
        return df
    import yfinance as yf
    df = yf.download(tickers, period="15mo", auto_adjust=True, progress=False, threads=True)
    close = df["Close"] if "Close" in df else df
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.dropna(how="all")


def get_names(tickers):
    names = load_json("names.json", {})
    missing = [t for t in tickers if not names.get(t)]
    if DEMO:
        for t in missing:
            names[t] = t + " Inc."
        return names

    import yfinance as yf

    def one(t):
        try:
            i = yf.Ticker(t).get_info()
            return t, i.get("shortName") or i.get("longName") or ""
        except Exception:
            return t, ""

    with ThreadPoolExecutor(6) as ex:
        for t, n in ex.map(one, missing):
            names[t] = n
    save_json("names.json", names)
    return names


# ---------- berakningar ----------
def perfs(s):
    s = s.dropna()
    out = {}
    for k, n in PERIODS.items():
        out[k] = float((s.iloc[-1] / s.iloc[-1 - n] - 1) * 100) if len(s) > n else None
    return out


def score(p):
    if any(p.get(k) is None for k in W):
        return None
    return sum(p[k] * w for k, w in W.items())


def trend(s):
    s = s.dropna()
    last = s.iloc[-1]
    return bool(last > s.tail(50).mean()), bool(last > s.tail(200).mean())


# ---------- formatering ----------
def fmt(v):
    if v is None:
        return "–"
    return f"{v:+.1f}".replace(".", ",").replace("-", "−") + " %"


def cc(v):
    if v is None:
        return ""
    a = min(abs(v) / 30, 1) * 0.55 + 0.08
    c = "46,204,140" if v >= 0 else "240,98,98"
    return f"background:rgba({c},{a:.2f})"


def esc(x):
    return html.escape(str(x))


CSS = """
:root{--bg:#0b1020;--card:#121a30;--line:#222c4a;--txt:#e6ebf8;--mut:#8592b5;--g:#2ecc8c;--r:#f06262;--y:#f5c542}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.4 system-ui,sans-serif;padding:16px}
h1{font-size:26px;margin:4px 0}h2{font-size:15px;margin:0 0 10px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
.sub{color:var(--mut);font-size:12px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin:14px 0}
.bench{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.b{background:#0e1630;border:1px solid var(--line);border-radius:10px;padding:10px}.b .t{font-weight:700}.b .s{font-size:12px;color:var(--mut)}
.b .p{display:flex;gap:8px;font-size:11px;margin-top:6px;flex-wrap:wrap}.pos{color:var(--g)}.neg{color:var(--r)}
.wrap{overflow-x:auto}.grid{display:grid;grid-template-columns:30px 44px minmax(170px,1.6fr) repeat(5,70px) minmax(120px,1fr) 56px;gap:4px;align-items:center;min-width:820px}
.hd{color:var(--mut);font-size:11px;padding:4px 0}.c{text-align:center;border-radius:5px;padding:3px 0;font-size:12px}
details{border-bottom:1px solid var(--line);padding:3px 0}summary{cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}
.bar{height:6px;border-radius:3px;background:#1b2542;position:relative}.bar i{position:absolute;top:0;height:6px;border-radius:3px}
.dots{color:var(--y);letter-spacing:2px;text-align:right}.chg{font-size:11px}.nm{font-weight:600}.sm{color:var(--mut);font-size:11px}
table{border-collapse:collapse;width:100%;min-width:760px;margin:6px 0 10px}td,th{padding:3px 6px;font-size:12px;text-align:center}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}th{color:var(--mut);font-weight:500}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#1b2542;margin:2px 4px 2px 0}
"""


def main():
    now = dt.datetime.now(ZoneInfo("Europe/Stockholm"))
    today = now.strftime("%Y-%m-%d")
    all_theme_t = sorted({t for ts in THEMES.values() for t in ts})
    tickers = sorted(set(all_theme_t) | set(BENCH) | set(RADAR))
    prices = fetch_prices(tickers)
    names = get_names(all_theme_t + list(BENCH))

    tp = {}
    for t in tickers:
        if t in prices.columns and prices[t].notna().sum() > 1:
            tp[t] = perfs(prices[t])
    missing = [t for t in all_theme_t if t not in tp]

    # benchmarks
    bscore = {b: score(tp[b]) for b in BENCH if b in tp}
    spy_q = [trend(prices[b]) for b in ("SPY", "QQQ") if b in prices.columns]
    m_ok = bool(spy_q) and all(a and b for a, b in spy_q)
    m_text = "🟢 Uptrend (SPY & QQQ över 50d och 200d)" if m_ok else "🟡 Blandat/svagt (minst ett index under 50d eller 200d)"

    # teman
    rows = []
    for name, ts in THEMES.items():
        plist = [tp[t] for t in ts if t in tp]
        per = {}
        for k in PERIODS:
            vals = [p[k] for p in plist if p[k] is not None]
            per[k] = float(np.median(vals)) if vals else None
        sc = score(per)
        beats = sum(1 for b in bscore if sc is not None and bscore[b] is not None and sc > bscore[b])
        stocks = []
        for t in ts:
            if t in tp:
                stocks.append((t, tp[t], score(tp[t])))
        stocks.sort(key=lambda x: (x[2] is None, -(x[2] or 0)))
        rows.append({"name": name, "n": len(ts), "have": len(plist), "per": per, "score": sc, "beats": beats, "stocks": stocks})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    # historik / rankforandring
    history = load_json("history.json", [])
    ranks = {r["name"]: i + 1 for i, r in enumerate(rows)}
    prev = None
    for h in history:
        if h["date"] < today:
            prev = h
    for r in rows:
        r["rank"] = ranks[r["name"]]
        r["chg"] = (prev["ranks"].get(r["name"]) - r["rank"]) if prev and r["name"] in prev["ranks"] else None
    if not DEMO:
        history = [h for h in history if h["date"] != today] + [{"date": today, "ranks": ranks}]
        save_json("history.json", history[-120:])

    # radar
    radar = []
    for e, label in RADAR.items():
        if e in tp:
            s = score(tp[e])
            if s is None:
                continue
            beats_all = all(s > v for v in bscore.values() if v is not None)
            beats_q = "QQQ" in bscore and s > bscore["QQQ"]
            flag = "🟢 SCREEN THIS" if beats_all and tp[e]["1M"] > 0 and tp[e]["3M"] > 0 else ("🟡 WATCH" if beats_q else "")
            radar.append((e, label, tp[e], s, flag))
    radar.sort(key=lambda x: -x[3])

    # ---------- HTML ----------
    mx = max([abs(r["score"]) for r in rows if r["score"] is not None] + [1])
    h = [f"<!doctype html><html lang='sv'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>Temarankning</title><style>{CSS}</style></head><body>",
         "<div class='sub'>TEMARANKING</div><h1>Var finns styrkan just nu?</h1>",
         f"<div class='sub'>Uppdaterad {now.strftime('%Y-%m-%d %H:%M')} · Poäng = " + " + ".join(f"{int(v*100)} % {k}" for k, v in W.items()) + " · temats värde = median av bolagen · data: Yahoo Finance</div>",
         f"<div class='card'><h2>Marknad (M)</h2><div style='margin-bottom:10px'>{esc(m_text)}</div><div class='bench'>"]
    for b in BENCH:
        if b not in tp:
            continue
        up50, up200 = trend(prices[b])
        pp = "".join(f"<span>{k} <span class='{'pos' if (tp[b][k] or 0) >= 0 else 'neg'}'>{fmt(tp[b][k])}</span></span>" for k in PERIODS)
        h.append(f"<div class='b'><div class='t'>{b}</div><div class='s'>{'över' if up50 else 'under'} 50d · {'över' if up200 else 'under'} 200d</div><div class='p'>{pp}</div></div>")
    h.append("</div></div>")

    h.append("<div class='card'><h2>Teman</h2><div class='wrap'><div class='grid hd'><span>#</span><span>Rörelse</span><span>Tema</span>"
             + "".join(f"<span style='text-align:center'>{k}</span>" for k in PERIODS) + "<span>Poäng</span><span style='text-align:right'>Slår SPY/QQQ/IWM</span></div>")
    for r in rows:
        chg = r["chg"]
        ch = "" if chg is None else (f"<span class='pos'>▲{chg}</span>" if chg > 0 else (f"<span class='neg'>▼{-chg}</span>" if chg < 0 else "<span class='sm'>–</span>"))
        cells = "".join(f"<span class='c' style='{cc(r['per'][k])}'>{fmt(r['per'][k])}</span>" for k in PERIODS)
        sc = r["score"]
        if sc is None:
            bar = "<span class='sm'>för lite data</span>"
        else:
            w = min(abs(sc) / mx * 50, 50)
            col = "var(--g)" if sc >= 0 else "var(--r)"
            left = 50 if sc >= 0 else 50 - w
            bar = f"<div class='bar'><i style='left:{left}%;width:{w}%;background:{col}'></i></div><div class='sm'>{fmt(sc)}</div>"
        dots = "●" * r["beats"] + "○" * (3 - r["beats"])
        h.append(f"<details><summary><div class='grid'><span class='sm'>{r['rank']}</span><span class='chg'>{ch}</span>"
                 f"<span><span class='nm'>{esc(r['name'])}</span><br><span class='sm'>{r['have']}/{r['n']} bolag</span></span>{cells}<span>{bar}</span><span class='dots'>{dots}</span></div></summary>")
        h.append("<table><tr><th>Ticker</th><th>Bolag</th>" + "".join(f"<th>{k}</th>" for k in PERIODS) + "<th>Poäng</th></tr>")
        for t, p, s in r["stocks"]:
            tds = "".join(f"<td><span class='c' style='{cc(p[k])};display:block'>{fmt(p[k])}</span></td>" for k in PERIODS)
            h.append(f"<tr><td><b>{esc(t)}</b></td><td class='sm'>{esc(names.get(t, ''))}</td>{tds}<td>{fmt(s)}</td></tr>")
        h.append("</table></details>")
    h.append("</div></div>")

    h.append("<div class='card'><h2>🔭 Market Radar</h2><div class='sm' style='margin-bottom:8px'>Sektor- och tema-ETF:er rangordnade på samma poäng. 🟢 = slår alla tre index med positiv 1M och 3M. 🟡 = slår QQQ.</div><div class='wrap'><table><tr><th>ETF</th><th>Område</th>"
             + "".join(f"<th>{k}</th>" for k in PERIODS) + "<th>Poäng</th><th>Flagga</th></tr>")
    for e, label, p, s, flag in radar:
        tds = "".join(f"<td><span class='c' style='{cc(p[k])};display:block'>{fmt(p[k])}</span></td>" for k in PERIODS)
        h.append(f"<tr><td><b>{e}</b></td><td>{esc(label)}</td>{tds}<td>{fmt(s)}</td><td>{flag}</td></tr>")
    h.append("</table></div></div>")

    if missing:
        h.append("<div class='card'><h2>Ingen data hittades</h2><div class='sm' style='margin-bottom:6px'>Kontrollera tickersymbolen (Yahoo kan använda annat format än TradingView).</div>"
                 + "".join(f"<span class='tag'>{esc(t)}</span>" for t in missing) + "</div>")
    h.append("</body></html>")
    out = os.path.join(ROOT, "docs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write("".join(h))

    # ---------- sammanfattning ----------
    L = [f"📊 Temarankning {today}", f"M: {m_text}", ""]
    for r in rows[:5]:
        arrow = "" if r["chg"] in (None, 0) else (f" ▲{r['chg']}" if r["chg"] > 0 else f" ▼{-r['chg']}")
        L.append(f"{r['rank']}. {r['name']} {fmt(r['score'])}{arrow}")
    L.append("…")
    for r in rows[-2:]:
        L.append(f"{r['rank']}. {r['name']} {fmt(r['score'])}")
    flagged = [f"{f} {e} ({lab})" for e, lab, p, s, f in radar if f][:6]
    if flagged:
        L += ["", "🔭 Radar:"] + flagged
    if missing:
        L += ["", "Ingen data: " + ", ".join(missing)]
    summary = "\n".join(L)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)

    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat and not DEMO:
        try:
            data = urllib.parse.urlencode({"chat_id": chat, "text": summary}).encode()
            urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data, timeout=20)
        except Exception as e:
            print("Telegram misslyckades:", e)


if __name__ == "__main__":
    main()
