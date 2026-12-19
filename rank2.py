#!/usr/bin/env python3
"""Temarankning v2: hamtar kurser, rankar sektorer och teman, screenar aktier, bygger docs/index.html.
Kor:  python rank.py          (riktig data via Yahoo Finance)
      python rank.py --demo   (slumpdata, for att testa layouten)
"""
import datetime as dt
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
SCREEN_KEYS = ("1M", "3M", "6M")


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
SECTORS = CFG["sectors"]
RADAR = CFG["radar"]
MODES = CFG["modes"]
MIN_PASS = CFG.get("min_pass", 2)


# ---------- data ----------
def fetch_prices(tickers):
    if DEMO:
        idx = pd.bdate_range(end=dt.date.today(), periods=300)
        rng = np.random.default_rng(11)
        close, vol = {}, {}
        for t in tickers:
            mu = rng.normal(0.0020, 0.0030)
            close[t] = 100 * np.cumprod(1 + rng.normal(mu, 0.025, len(idx)))
            vol[t] = rng.integers(800_000, 3_000_000, len(idx)).astype(float)
        c = pd.DataFrame(close, index=idx)
        v = pd.DataFrame(vol, index=idx)
        if "ARXS" in c.columns:
            c["ARXS"] = c["ARXS"].where(c.index > idx[-90])  # simulera ny IPO
        return c, v
    import yfinance as yf
    df = yf.download(tickers, period="15mo", auto_adjust=True, progress=False, threads=True)
    close = df["Close"]
    vol = df["Volume"]
    return close.dropna(how="all"), vol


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


def get_fundamentals(tickers, today):
    """Grov indikation fran Yahoo for C (EPS/sales senaste kvartalet) och I (institutionellt agande).
    Visas pa sidan som 'ej verifierad' tills det kontrollerats."""
    fund = load_json("fundamentals.json", {})
    limit = (dt.date.fromisoformat(today) - dt.timedelta(days=7)).isoformat()
    need = [t for t in tickers if t not in fund or fund[t].get("date", "") < limit]
    if DEMO:
        rng = np.random.default_rng(5)
        return {t: {"eps": float(rng.normal(30, 40)), "rev": float(rng.normal(25, 20)), "inst": float(rng.uniform(30, 95))} for t in tickers}
    import yfinance as yf

    def one(t):
        try:
            i = yf.Ticker(t).get_info()
            f = lambda k: (round(i[k] * 100, 1) if i.get(k) is not None else None)
            return t, {"date": today, "eps": f("earningsQuarterlyGrowth"), "rev": f("revenueGrowth"), "inst": f("heldPercentInstitutions")}
        except Exception:
            return t, {"date": today, "eps": None, "rev": None, "inst": None}

    with ThreadPoolExecutor(4) as ex:
        for t, d in ex.map(one, need):
            fund[t] = d
    save_json("fundamentals.json", fund)
    return {t: fund.get(t, {}) for t in tickers}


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


def sample(v, step=3):
    v = list(v)
    idx = list(range(0, len(v), step))
    if idx[-1] != len(v) - 1:
        idx.append(len(v) - 1)
    return [round(float(v[i]), 1) for i in idx]


def norm_series(s, n=126):
    s = s.dropna().tail(n + 1)
    if len(s) < n + 1:
        return None
    return sample(s / s.iloc[0] * 100)


def passn(per, th):
    return sum(1 for k in SCREEN_KEYS if per.get(k) is not None and per[k] >= th[k])


def fmt(v):
    if v is None:
        return "–"
    return f"{v:+.1f}".replace(".", ",").replace("-", "−") + " %"


def main():
    now = dt.datetime.now(ZoneInfo("Europe/Stockholm"))
    today = now.strftime("%Y-%m-%d")
    all_theme_t = sorted({t for ts in THEMES.values() for t in ts})
    tickers = sorted(set(all_theme_t) | set(BENCH) | set(SECTORS) | set(RADAR))
    close, vol = fetch_prices(tickers)
    names = get_names(all_theme_t)

    tp = {t: perfs(close[t]) for t in tickers if t in close.columns and close[t].notna().sum() > 1}
    missing = [t for t in all_theme_t if t not in tp]
    bscore = {b: score(tp[b]) for b in BENCH if b in tp}

    # ----- marknad -----
    market = []
    for b in BENCH:
        if b in tp:
            up50, up200 = trend(close[b])
            market.append({"t": b, "per": tp[b], "up50": up50, "up200": up200})
    spy_q = [trend(close[b]) for b in ("SPY", "QQQ") if b in close.columns]
    m_ok = bool(spy_q) and all(a and b for a, b in spy_q)
    m_text = "🟢 Uptrend: SPY och QQQ över 50d och 200d" if m_ok else "🟡 Blandat eller svagt: minst ett av SPY/QQQ under 50d eller 200d"
    spy_series = norm_series(close["SPY"]) if "SPY" in close.columns else None
    qqq_series = norm_series(close["QQQ"]) if "QQQ" in close.columns else None

    # ----- teman -----
    rows = []
    for name, ts in THEMES.items():
        have = [t for t in ts if t in tp]
        per = {}
        for k in PERIODS:
            vals = [tp[t][k] for t in have if tp[t][k] is not None]
            per[k] = float(np.median(vals)) if vals else None
        members = [{"t": t, "name": names.get(t, ""), "per": tp[t], "score": score(tp[t])} for t in have]
        members.sort(key=lambda m: (m["score"] is None, -(m["score"] or 0)))
        cols = []
        for t in have:
            s = close[t].dropna().tail(127)
            if len(s) == 127:
                cols.append((s / s.iloc[0] * 100).reset_index(drop=True))
        series = sample(pd.concat(cols, axis=1).median(axis=1)) if cols else None
        rows.append({"name": name, "n": len(ts), "per": per, "score": score(per), "members": members, "series": series})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    # ----- sektorer -----
    srows = []
    for e, label in SECTORS.items():
        if e in tp:
            srows.append({"etf": e, "label": label, "per": tp[e], "score": score(tp[e]), "series": norm_series(close[e])})
    srows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    # ----- rankforandring -----
    history = load_json("history.json", [])
    ranks = {r["name"]: i + 1 for i, r in enumerate(rows)}
    sranks = {r["etf"]: i + 1 for i, r in enumerate(srows)}
    prev = None
    for h in history:
        if h["date"] < today:
            prev = h
    for r in rows:
        r["rank"] = ranks[r["name"]]
        r["chg"] = (prev["ranks"].get(r["name"]) - r["rank"]) if prev and r["name"] in prev.get("ranks", {}) else None
    for r in srows:
        r["rank"] = sranks[r["etf"]]
        r["chg"] = (prev["sectors"].get(r["etf"]) - r["rank"]) if prev and r["etf"] in prev.get("sectors", {}) else None
    if not DEMO:
        history = [h for h in history if h["date"] != today] + [{"date": today, "ranks": ranks, "sectors": sranks}]
        save_json("history.json", history[-120:])

    # ----- aktiekandidater (klarar minst MIN_PASS av tre i det mildaste laget) -----
    loose = {k: min(m[k] for m in MODES.values()) for k in SCREEN_KEYS}
    themes_of, rank_in_theme = {}, {}
    for r in rows:
        for i, m in enumerate(r["members"]):
            themes_of.setdefault(m["t"], []).append(r["name"])
            rank_in_theme.setdefault(m["t"], i + 1)
    cand = [t for t in all_theme_t if t in tp and passn(tp[t], loose) >= MIN_PASS and score(tp[t]) is not None]
    cand.sort(key=lambda t: -score(tp[t]))
    cand = cand[:40]
    fund = get_fundamentals(cand, today)
    spy6 = tp.get("SPY", {}).get("6M")
    spy3 = tp.get("SPY", {}).get("3M")
    stocks = []
    for t in cand:
        s = close[t].dropna()
        near = float((s.iloc[-1] / s.tail(252).max() - 1) * 100)
        v = vol[t].dropna() if t in vol.columns else pd.Series(dtype=float)
        volx = float(v.tail(10).mean() / v.tail(50).mean()) if len(v) >= 50 and v.tail(50).mean() > 0 else None
        leader = (spy3 is not None and spy6 is not None and tp[t]["3M"] is not None and tp[t]["6M"] is not None
                  and tp[t]["3M"] > spy3 and tp[t]["6M"] > spy6 and rank_in_theme.get(t, 99) <= 3)
        stocks.append({
            "t": t, "name": names.get(t, ""), "themes": themes_of.get(t, []), "per": tp[t], "score": score(tp[t]),
            "near": round(near, 1), "volx": None if volx is None else round(volx, 2),
            "N": "g" if near >= -10 else "y",
            "S": "g" if (volx is not None and volx >= 1.2) else "y",
            "L": "g" if leader else "y",
            "eps": fund.get(t, {}).get("eps"), "rev": fund.get(t, {}).get("rev"), "inst": fund.get(t, {}).get("inst"),
            "spark": sample(s.tail(61) / s.tail(61).iloc[0] * 100, 2),
        })

    # ----- radar (tema-ETF:er, topp 3) -----
    radar = []
    for e, label in RADAR.items():
        if e in tp and score(tp[e]) is not None:
            s = score(tp[e])
            beats_all = all(s > v for v in bscore.values() if v is not None)
            beats_q = "QQQ" in bscore and s > bscore["QQQ"]
            flag = "🟢 SCREEN THIS" if beats_all and tp[e]["1M"] > 0 and tp[e]["3M"] > 0 else ("🟡 WATCH" if beats_q else "")
            radar.append({"etf": e, "label": label, "per": tp[e], "score": s, "flag": flag})
    radar.sort(key=lambda r: -r["score"])

    top_t = rows[: CFG.get("top_themes", 5)]
    top_s = srows[: CFG.get("top_sectors", 5)]
    data = {
        "date": now.strftime("%Y-%m-%d %H:%M"), "weights": W, "modes": MODES, "min_pass": MIN_PASS,
        "top_stocks": CFG.get("top_stocks", 10), "m_text": m_text, "market": market,
        "spy_series": spy_series, "qqq_series": qqq_series,
        "sectors": top_s, "themes": top_t, "stocks": stocks, "radar": radar[:3], "missing": missing,
    }
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__CSS__", CSS).replace("__DATA__", blob)
    out = os.path.join(ROOT, "docs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)

    # ----- sammanfattning (Telegram) -----
    nth = MODES.get("NEUTRAL", list(MODES.values())[0])
    L = [f"📊 Temarankning {today}", m_text, "", "Sektorer:"]
    for r in top_s:
        L.append(f"{r['rank']}. {r['label']} ({r['etf']}) {fmt(r['score'])}" + arrow(r["chg"]))
    L += ["", "Teman:"]
    for r in top_t:
        L.append(f"{r['rank']}. {r['name']} {fmt(r['score'])}" + arrow(r["chg"]))
    pick = sorted([s for s in stocks if passn(s["per"], nth) >= MIN_PASS], key=lambda s: (-passn(s["per"], nth), -s["score"]))[:5]
    if pick:
        L += ["", "Aktier (Neutral-läge): " + ", ".join(s["t"] for s in pick)]
    if radar:
        L += ["", "Radar: " + ", ".join(f"{r['etf']} {r['flag']}".strip() for r in radar[:3])]
    if missing:
        L += ["", "Ingen data: " + ", ".join(missing)]
    summary = "\n".join(L)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)

    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat and not DEMO:
        try:
            body = urllib.parse.urlencode({"chat_id": chat, "text": summary}).encode()
            urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", body, timeout=20)
        except Exception as e:
            print("Telegram misslyckades:", e)


def arrow(c):
    return "" if c in (None, 0) else (f" ▲{c}" if c > 0 else f" ▼{-c}")


CSS = r"""
:root{--bg:#0b1020;--card:#121a30;--line:#222c4a;--txt:#e6ebf8;--mut:#8592b5;--g:#2ecc8c;--r:#f06262;--y:#f5c542;--b:#378ADD}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 system-ui,sans-serif;padding:0 16px 40px}
a{color:inherit}.sm{color:var(--mut);font-size:11px}.pos{color:var(--g)}.neg{color:var(--r)}
header{padding:16px 0 8px}h1{font-size:26px;margin:2px 0}h2{font-size:13px;margin:26px 0 10px;color:var(--mut);text-transform:uppercase;letter-spacing:.07em}
.pager{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:12px;align-items:center}
.nav{background:var(--card);border:1px solid var(--line);color:var(--txt);border-radius:10px;width:44px;height:44px;font-size:18px;cursor:pointer}
.nav:hover{border-color:var(--b)}.mid{min-width:200px;text-align:center}.mn{font-size:22px;font-weight:700;letter-spacing:.08em}.ms{font-size:11px;color:var(--mut)}
.dots3{display:flex;gap:6px;justify-content:center;margin-top:4px}.dots3 i{width:7px;height:7px;border-radius:50%;background:var(--line)}.dots3 i.on{background:var(--b)}
.thr{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-left:auto}.thr label{font-size:12px;color:var(--mut)}
.thr input{width:58px;background:var(--card);border:1px solid var(--line);color:var(--txt);border-radius:6px;padding:4px 6px;font-size:13px}
.rs{background:none;border:1px solid var(--line);color:var(--mut);border-radius:6px;padding:4px 10px;cursor:pointer;font-size:12px}
.bench{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.b{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px}.b .t{font-weight:700}.b .s{font-size:12px;color:var(--mut)}
.b .p{display:flex;gap:8px;font-size:11px;margin-top:6px;flex-wrap:wrap}.mst{margin-bottom:10px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.ch1{display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap}.rk{color:var(--mut);font-size:13px}.nm{font-size:15px;font-weight:600}
.sc{margin-left:auto;font-size:12px;color:var(--mut)}.sc b{color:var(--txt)}.up{color:var(--g);font-size:12px}.dn{color:var(--r);font-size:12px}
.chips{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin-bottom:10px}.chip{border-radius:6px;padding:4px 0;text-align:center;font-size:12px}.chip span{display:block;font-size:10px;color:var(--mut)}
.ch{width:100%;height:64px;display:block;margin-bottom:4px}.leg{font-size:10px;color:var(--mut);margin-bottom:10px}
.ld{display:grid;grid-template-columns:50px 1fr 120px;gap:8px;align-items:center;font-size:12px;margin-bottom:5px}.bar{height:7px;border-radius:4px;background:#1b2542}.bar i{display:block;height:7px;border-radius:4px}
.fg{background:var(--g)}.fy{background:var(--y)}.fn{background:#4a5578}.dd{border-top:1px solid var(--line);margin-top:10px;padding-top:8px;font-size:12px;color:var(--mut)}.dd b{color:var(--txt)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:980px}th,td{padding:5px 6px;font-size:12px;text-align:center;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500;font-size:11px}td.l,th.l{text-align:left}.pc{display:block;border-radius:5px;padding:3px 0}.pc.ok{outline:1px solid var(--g)}
.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600}.pg{background:rgba(46,204,140,.2);color:var(--g)}.py{background:rgba(245,197,66,.2);color:var(--y)}
.tk{font-weight:700;text-decoration:none}.tk:hover{text-decoration:underline}.btn{background:var(--card);border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:6px 12px;cursor:pointer;font-size:12px;margin-bottom:8px}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#1b2542;margin:2px 4px 2px 0}.fn2{font-size:11px;color:var(--mut);margin-top:8px}
.empty{padding:18px;color:var(--mut);text-align:center}
"""

TEMPLATE = r"""<!doctype html><html lang="sv"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Temarankning</title><style>__CSS__</style></head><body>
<header><div class="sm">TEMARANKNING</div><h1>Var finns styrkan just nu?</h1><div class="sm" id="meta"></div></header>
<div class="pager" id="pager"></div>
<section id="market"></section><section id="sectors"></section><section id="themes"></section><section id="stocks"></section><section id="radar"></section><section id="missing"></section>
<noscript>Sidan behöver JavaScript.</noscript>
<script type="application/json" id="data">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const MODES=['BULL','NEUTRAL','BEAR'];
const NAMES={BULL:'BULL',NEUTRAL:'NEUTRAL',BEAR:'BEAR'};
const SUB={BULL:'Stark marknad, höga krav',NEUTRAL:'Mellanläge',BEAR:'Svag marknad, lägre krav för fler alternativ'};
const PER=['1W','1M','3M','6M'];
const KEYS=['1M','3M','6M'];
let mode=0;
let thr=JSON.parse(JSON.stringify(D.modes));
try{const s=JSON.parse(localStorage.getItem('thr_v1')||'null');if(s){MODES.forEach(m=>{if(s[m])thr[m]=s[m]})}}catch(e){}
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=v=>v==null?'–':((v>=0?'+':'−')+Math.abs(v).toFixed(1).replace('.',',')+' %');
const fmt0=v=>v==null?'?':((v>=0?'+':'−')+Math.abs(v).toFixed(0)+' %');
const heat=v=>{if(v==null)return'';const a=Math.min(Math.abs(v)/30,1)*.55+.08;return 'background:rgba('+(v>=0?'46,204,140':'240,98,98')+','+a.toFixed(2)+')'};
const dot=x=>x==='g'?'🟢':'🟡';
function passN(per,th){let n=0;KEYS.forEach(k=>{if(per[k]!=null&&per[k]>=th[k])n++});return n}
function chg(c){return c==null?'':(c>0?'<span class="up">▲'+c+'</span>':(c<0?'<span class="dn">▼'+(-c)+'</span>':'<span class="sm">–</span>'))}
function chips(per){return '<div class="chips">'+PER.map(k=>'<div class="chip" style="'+heat(per[k])+'"><span>'+k+'</span>'+fmt(per[k])+'</div>').join('')+'</div>'}
function chart(a,b,lab){
  if(!a)return '<div class="sm" style="margin-bottom:10px">Ingen kurva (för lite data)</div>';
  const all=a.concat(b||[]);const lo=Math.min.apply(null,all),hi=Math.max.apply(null,all);const W=300,H=64;
  const p=s=>s.map((v,i)=>(i/(s.length-1)*W).toFixed(1)+','+(H-4-(v-lo)/((hi-lo)||1)*(H-8)).toFixed(1)).join(' ');
  return '<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" class="ch">'+(b?'<polyline points="'+p(b)+'" fill="none" stroke="#878787" stroke-width="1.5" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>':'')+'<polyline points="'+p(a)+'" fill="none" stroke="#378ADD" stroke-width="2" vector-effect="non-scaling-stroke"/></svg><div class="leg">blå = '+esc(lab)+(b?' · grå = '+esc(b===D.spy_series?'SPY':'QQQ'):'')+' · 6 månader</div>';
}
function tvl(t){return 'https://www.tradingview.com/chart/?symbol='+encodeURIComponent(t)}

function renderStatic(){
  $('#meta').textContent='Uppdaterad '+D.date+' · temats värde = median av bolagen · poäng = '+KEYS.map(k=>Math.round(D.weights[k]*100)+' % '+k).join(' + ')+' · data: Yahoo Finance';
  let h='<h2>Marknad (M)</h2><div class="mst">'+esc(D.m_text)+'</div><div class="bench">';
  D.market.forEach(b=>{h+='<div class="b"><div class="t">'+b.t+'</div><div class="s">'+(b.up50?'över':'under')+' 50d · '+(b.up200?'över':'under')+' 200d</div><div class="p">'+PER.map(k=>'<span>'+k+' <span class="'+((b.per[k]||0)>=0?'pos':'neg')+'">'+fmt(b.per[k])+'</span></span>').join('')+'</div></div>'});
  $('#market').innerHTML=h+'</div>';
  h='<h2>Sektorer · topp '+D.sectors.length+'</h2><div class="cards">';
  D.sectors.forEach(s=>{h+='<div class="card"><div class="ch1"><span class="rk">#'+s.rank+'</span><span class="nm">'+esc(s.label)+'</span>'+chg(s.chg)+'<span class="sc"><a href="'+tvl(s.etf)+'" target="_blank" rel="noopener">'+s.etf+'</a> · poäng <b>'+fmt(s.score)+'</b></span></div>'+chips(s.per)+chart(s.series,D.spy_series,s.etf)+'</div>'});
  $('#sectors').innerHTML=h+'</div>';
  h='<h2>Radar · topp 3 tema-ETF:er utanför dina teman</h2><div class="wrap"><table style="min-width:560px"><tr><th class="l">ETF</th><th class="l">Område</th>'+PER.map(k=>'<th>'+k+'</th>').join('')+'<th>Flagga</th></tr>';
  D.radar.forEach(r=>{h+='<tr><td class="l"><a class="tk" href="'+tvl(r.etf)+'" target="_blank" rel="noopener">'+r.etf+'</a></td><td class="l">'+esc(r.label)+'</td>'+PER.map(k=>'<td><span class="pc" style="'+heat(r.per[k])+'">'+fmt(r.per[k])+'</span></td>').join('')+'<td>'+esc(r.flag)+'</td></tr>'});
  $('#radar').innerHTML=h+'</table></div><div class="fn2">🟢 SCREEN THIS = slår SPY, QQQ och IWM med positiv 1M och 3M. 🟡 WATCH = slår QQQ.</div>';
  if(D.missing.length){$('#missing').innerHTML='<h2>Ingen data hittades</h2><div class="sm" style="margin-bottom:6px">Kontrollera tickersymbolen (Yahoo kan använda annat format än TradingView).</div>'+D.missing.map(t=>'<span class="tag">'+esc(t)+'</span>').join('')}
}

function renderPager(){
  const m=MODES[mode],th=thr[m];
  $('#pager').innerHTML='<button class="nav" onclick="go(-1)" aria-label="Föregående sida">◀</button><div class="mid"><div class="mn">'+NAMES[m]+'</div><div class="ms">Sida '+(mode+1)+' av 3 · '+SUB[m]+'</div><div class="dots3">'+MODES.map((x,i)=>'<i class="'+(i==mode?'on':'')+'"></i>').join('')+'</div></div><button class="nav" onclick="go(1)" aria-label="Nästa sida">▶</button><div class="thr">'+KEYS.map(k=>'<label>'+k+' ≥ <input type="number" id="th'+k+'" value="'+th[k]+'" min="0" step="5"> %</label>').join('')+'<button class="rs" onclick="resetThr()">Återställ</button></div>';
  KEYS.forEach(k=>{document.getElementById('th'+k).addEventListener('input',e=>{const v=parseFloat(e.target.value);if(!isNaN(v)){thr[MODES[mode]][k]=v;saveThr();renderBody()}})});
}
function saveThr(){try{localStorage.setItem('thr_v1',JSON.stringify(thr))}catch(e){}}
function go(d){mode=(mode+d+3)%3;renderPager();renderBody()}
function resetThr(){thr=JSON.parse(JSON.stringify(D.modes));saveThr();renderPager();renderBody()}
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(e.key==='ArrowLeft')go(-1);if(e.key==='ArrowRight')go(1)});

function themeCard(t,th,wt){
  const mem=t.members.map(m=>passN(m.per,th));
  const all3=mem.filter(n=>n>=3).length,two=mem.filter(n=>n>=D.min_pass).length;
  let lead='';
  t.members.slice(0,3).forEach(m=>{
    const n=passN(m.per,th);const c=n>=3?'fg':(n==2?'fy':'fn');
    const pct=m.score==null?4:Math.max(4,Math.min(100,m.score/wt*100));
    lead+='<div class="ld"><a class="tk" href="'+tvl(m.t)+'" target="_blank" rel="noopener">'+esc(m.t)+'</a><div class="bar"><i class="'+c+'" style="width:'+pct.toFixed(0)+'%"></i></div><span class="sm" style="text-align:right">'+KEYS.map(k=>fmt0(m.per[k]).replace(' %','')).join(' · ')+' %</span></div>';
  });
  return '<div class="card"><div class="ch1"><span class="rk">#'+t.rank+'</span><span class="nm">'+esc(t.name)+'</span>'+chg(t.chg)+'<span class="sc">poäng <b>'+fmt(t.score)+'</b></span></div>'+chips(t.per)+chart(t.series,D.qqq_series,'temat')+lead+'<div class="sm" style="margin:2px 0 0">Staplar: grön = klarar alla tre gränser, gul = klarar två, grå = färre. Siffror: 1M · 3M · 6M.</div><div class="dd"><b>'+all3+'</b> av '+t.members.length+' klarar alla tre · <b>'+two+'</b> klarar minst '+D.min_pass+'</div></div>';
}

function stockRow(s,th,i){
  const n=passN(s.per,th);
  const cell=k=>{const ok=s.per[k]!=null&&s.per[k]>=th[k];return '<td><span class="pc'+(ok?' ok':'')+'" style="'+heat(s.per[k])+'">'+fmt0(s.per[k])+'</span></td>'};
  const sp=s.spark||[];const lo=Math.min.apply(null,sp),hi=Math.max.apply(null,sp);
  const spk=sp.length?'<svg viewBox="0 0 70 22" width="70" height="22"><polyline fill="none" stroke="#378ADD" stroke-width="1.5" points="'+sp.map((v,j)=>(j/(sp.length-1)*70).toFixed(1)+','+(20-(v-lo)/((hi-lo)||1)*18).toFixed(1)).join(' ')+'"/></svg>':'';
  return '<tr><td class="sm">'+(i+1)+'</td><td class="l"><a class="tk" href="'+tvl(s.t)+'" target="_blank" rel="noopener">'+esc(s.t)+'</a><div class="sm">'+esc(s.name)+'</div></td><td class="l sm">'+esc(s.themes.join(', '))+'</td>'+cell('1M')+cell('3M')+cell('6M')+
    '<td><span class="pill '+(n>=3?'pg':'py')+'">'+n+' av 3</span></td><td>'+fmt(s.near)+'</td><td>'+(s.volx==null?'–':'×'+String(s.volx).replace('.',','))+'</td>'+
    '<td title="EPS och sales senaste kvartalet från Yahoo, ej verifierad">🟡<div class="sm">'+fmt0(s.eps)+' / '+fmt0(s.rev)+'</div></td><td title="Årlig tillväxt, ej verifierad">🟡</td><td>'+dot(s.N)+'</td><td>'+dot(s.S)+'</td><td>'+dot(s.L)+'</td>'+
    '<td title="Institutionellt ägande från Yahoo, ej verifierad">🟡<div class="sm">'+(s.inst==null?'?':Math.round(s.inst)+' %')+'</div></td><td>'+spk+'</td></tr>';
}

function renderBody(){
  const m=MODES[mode],th=thr[m];
  const wt=KEYS.reduce((a,k)=>a+D.weights[k]*th[k],0);
  let h='<h2>Teman · topp '+D.themes.length+' · '+NAMES[m]+'</h2><div class="cards">';
  D.themes.forEach(t=>{h+=themeCard(t,th,wt)});
  $('#themes').innerHTML=h+'</div>';
  const list=D.stocks.map(s=>({s:s,n:passN(s.per,th)})).filter(x=>x.n>=D.min_pass).sort((a,b)=>b.n-a.n||(b.s.score-a.s.score)).slice(0,D.top_stocks);
  h='<h2>Aktier · klarar minst '+D.min_pass+' av 3 gränser · '+NAMES[m]+'</h2>';
  if(!list.length){h+='<div class="card empty">Inga aktier klarar gränserna i det här läget. Bläddra till nästa sida (Neutral eller Bear) för fler alternativ.</div>'}
  else{
    h+='<button class="btn" onclick="copyList()">Kopiera tickers för research i chatten</button><div class="wrap"><table><tr><th>#</th><th class="l">Aktie</th><th class="l">Tema</th><th>1M</th><th>3M</th><th>6M</th><th>Klarar</th><th>Från 52v-high</th><th>Volym</th><th>C</th><th>A</th><th>N</th><th>S</th><th>L</th><th>I</th><th>60d</th></tr>';
    list.forEach((x,i)=>{h+=stockRow(x.s,th,i)});
    h+='</table></div><div class="fn2">N 🟢 = högst 10 % under 52-veckorshögsta · S 🟢 = volym senaste 10 dagarna minst 1,2× 50-dagarssnittet · L 🟢 = slår SPY på 3M och 6M och är topp 3 i sitt tema. C, A och I är alltid 🟡 här eftersom de inte är verifierade: siffrorna från Yahoo är bara en grov indikation. Kopiera tickers, klistra in i chatten och skriv GO för research.</div>';
  }
  $('#stocks').innerHTML=h;
  window._list=list.map(x=>x.s.t);
}
function copyList(){
  const txt='GO\n'+(window._list||[]).join(', ');
  try{navigator.clipboard.writeText(txt).then(()=>{alert('Kopierat: '+txt.replace('\n',' '))},()=>{prompt('Kopiera:',txt)})}catch(e){prompt('Kopiera:',txt)}
}
renderStatic();renderPager();renderBody();
</script></body></html>
"""

if __name__ == "__main__":
    main()
