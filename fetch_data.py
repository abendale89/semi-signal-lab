import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf


def clamp(val, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, val)))


def fetch_fred_hy_spread():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2"
    df = pd.read_csv(url)
    df.columns = ["DATE", "HY"]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["HY"] = pd.to_numeric(df["HY"], errors="coerce")
    return df.dropna().set_index("DATE")["HY"]


def fetch_crypto_fng():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=8)
        d = r.json()["data"][0]
        return {"value": int(d["value"]), "label": d["value_classification"]}
    except Exception:
        return {"value": 50, "label": "Neutral"}


def score_hy(level, chg_5d):
    return clamp((100.0 - (level - 2.6) * 35.0) - chg_5d * 40.0)


def score_vix(level, chg_5d):
    if level <= 13:
        base = 75.0
    elif level <= 20:
        base = 90.0 - (level - 13.0) * 2.0
    elif level <= 30:
        base = 76.0 - (level - 20.0) * 4.5
    else:
        base = 31.0 - (level - 30.0) * 1.5
    return clamp(base - chg_5d * 2.5)


def score_us10y(level, chg_5d):
    return clamp((95.0 - (level - 3.5) * 45.0) - chg_5d * 35.0)


def score_wti(level, chg_5d):
    if 65 <= level <= 82:
        base = 88.0 - abs(level - 73.5) * 0.8
    elif level > 82:
        base = 81.0 - (level - 82.0) * 2.4
    else:
        base = 81.0 - (65.0 - level) * 2.5
    adj = -chg_5d * 1.5 if level >= 75 else chg_5d * 1.0
    return clamp(base + adj)


def score_sox_momentum(dev_20d, rsi_14):
    if -5.0 <= dev_20d <= 5.0:
        dev_score = 78.0 - abs(dev_20d) * 2.0
    elif dev_20d > 5.0:
        dev_score = 68.0 - (dev_20d - 5.0) * 3.5
    else:
        dev_score = 68.0 + min(15.0, abs(dev_20d + 5.0) * 1.5)

    if 35 <= rsi_14 <= 60:
        rsi_score = 82.0
    elif rsi_14 < 35:
        rsi_score = 85.0 - (35.0 - rsi_14) * 1.2
    else:
        rsi_score = 82.0 - (rsi_14 - 60.0) * 2.2
    return clamp(dev_score * 0.55 + rsi_score * 0.45)


def score_rel_strength(rs_chg_20d):
    return clamp(55.0 + rs_chg_20d * 4.5)


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def get_verdict(score):
    if score >= 75:
        return {"label": "적극 분할매수", "tier": "buy", "desc": "신용·유가·변동성이 우호적이며 반도체 추세 매력도가 높습니다."}
    if score >= 60:
        return {"label": "선별 분할매수", "tier": "accumulate", "desc": "공포가 진정되며 진입 메리트가 형성 중입니다. 주도주 중심 분할 대응이 유효합니다."}
    if score >= 45:
        return {"label": "관망 · 숨 고르기", "tier": "neutral", "desc": "호재와 거시 부담이 혼재되어 있습니다. 추격 매수보다 방향성 확인이 우선입니다."}
    return {"label": "보수적 대응", "tier": "caution", "desc": "신용·금리·변동성 압박이 큽니다. 현금 비중을 유지하며 저점을 확인하세요."}


def build_ticker_board(closes):
    items = [
        {"sym": "SOXL", "name": "속쓸 (3x)", "sub": "SOXL", "cat": "semi", "fmt": "usd"},
        {"sym": "SOXS", "name": "속쓰 (-3x)", "sub": "SOXS", "cat": "semi", "fmt": "usd"},
        {"sym": "NVDA", "name": "엔비디아", "sub": "NVDA", "cat": "semi", "fmt": "usd"},
        {"sym": "005930.KS", "name": "삼성전자", "sub": "SAMSUNG", "cat": "semi", "fmt": "krw"},
        {"sym": "000660.KS", "name": "SK하이닉스", "sub": "SKHYNIX", "cat": "semi", "fmt": "krw"},
        {"sym": "NQ=F", "name": "나스닥100 선물", "sub": "NQ=F", "cat": "index", "fmt": "num"},
        {"sym": "^KS200", "name": "코스피200", "sub": "KR200", "cat": "index", "fmt": "num"},
        {"sym": "TQQQ", "name": "TQQQ (3x)", "sub": "TQQQ", "cat": "index", "fmt": "usd"},
        {"sym": "TSLA", "name": "테슬라", "sub": "TSLA", "cat": "index", "fmt": "usd"},
        {"sym": "EWY", "name": "한국 ETF", "sub": "EWY", "cat": "index", "fmt": "usd"},
        {"sym": "CL=F", "name": "WTI 유가", "sub": "WTI", "cat": "macro", "fmt": "usd"},
        {"sym": "GC=F", "name": "금 선물", "sub": "GOLD", "cat": "macro", "fmt": "usd"},
        {"sym": "KRW=X", "name": "원/달러 환율", "sub": "USD/KRW", "cat": "macro", "fmt": "krw"},
        {"sym": "BTC-USD", "name": "비트코인", "sub": "BTC", "cat": "macro", "fmt": "usd"},
    ]

    board = []
    for it in items:
        s = closes[it["sym"]].dropna()
        if len(s) < 2:
            continue
        cur = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        diff = cur - prev
        pct = (diff / prev) * 100.0 if prev != 0 else 0.0
        spark = [round(float(v), 2) for v in s.tail(15).tolist()]
        board.append({
            **it,
            "price": round(cur, 2),
            "diff": round(diff, 2),
            "pct": round(pct, 2),
            "spark": spark,
        })
    return board


def main():
    tickers = [
        "^SOX", "^GSPC", "^IXIC", "^VIX", "^TNX", "CL=F",
        "SOXL", "SOXS", "NVDA", "005930.KS", "000660.KS",
        "NQ=F", "^KS200", "TQQQ", "TSLA", "EWY", "GC=F", "KRW=X", "BTC-USD"
    ]
    raw = yf.download(tickers, period="8mo", auto_adjust=True, progress=False)
    closes = raw["Close"].copy()
    closes.index = pd.to_datetime(closes.index).tz_localize(None)

    hy = fetch_fred_hy_spread()
    df = closes[["^SOX", "^GSPC", "^IXIC", "^VIX", "^TNX", "CL=F"]].copy()
    df["HY"] = hy.reindex(df.index).ffill()
    df = df.ffill().dropna()

    df["SOX_MA20"] = df["^SOX"].rolling(20).mean()
    df["SOX_DEV20"] = (df["^SOX"] / df["SOX_MA20"] - 1.0) * 100.0
    df["SOX_RSI14"] = compute_rsi(df["^SOX"], 14)
    df["RS_RATIO"] = df["^SOX"] / df["^GSPC"]
    df["RS_CHG20"] = (df["RS_RATIO"] / df["RS_RATIO"].shift(20) - 1.0) * 100.0

    df["HY_CHG5"] = df["HY"] - df["HY"].shift(5)
    df["VIX_CHG5"] = df["^VIX"] - df["^VIX"].shift(5)
    df["TNX_CHG5"] = df["^TNX"] - df["^TNX"].shift(5)
    df["WTI_CHG5"] = df["CL=F"] - df["CL=F"].shift(5)
    df = df.dropna().tail(90)

    weights = {"hy": 0.25, "vix": 0.15, "us10y": 0.15, "wti": 0.15, "sox_mom": 0.15, "rel_str": 0.15}
    history = []
    for dt, row in df.iterrows():
        s_hy = score_hy(row["HY"], row["HY_CHG5"])
        s_vix = score_vix(row["^VIX"], row["VIX_CHG5"])
        s_10y = score_us10y(row["^TNX"], row["TNX_CHG5"])
        s_wti = score_wti(row["CL=F"], row["WTI_CHG5"])
        s_mom = score_sox_momentum(row["SOX_DEV20"], row["SOX_RSI14"])
        s_rel = score_rel_strength(row["RS_CHG20"])

        total = (
            s_hy * weights["hy"] + s_vix * weights["vix"] + s_10y * weights["us10y"]
            + s_wti * weights["wti"] + s_mom * weights["sox_mom"] + s_rel * weights["rel_str"]
        )
        history.append({
            "date": dt.strftime("%Y-%m-%d"),
            "total_score": round(total, 1),
            "verdict": get_verdict(total),
            "metrics": {
                "sox": round(float(row["^SOX"]), 2),
                "sp500": round(float(row["^GSPC"]), 2),
                "nasdaq": round(float(row["^IXIC"]), 2),
                "hy": round(float(row["HY"]), 2),
                "hy_chg5": round(float(row["HY_CHG5"]), 2),
                "vix": round(float(row["^VIX"]), 2),
                "us10y": round(float(row["^TNX"]), 2),
                "wti": round(float(row["CL=F"]), 2),
                "sox_dev20": round(float(row["SOX_DEV20"]), 2),
                "sox_rsi14": round(float(row["SOX_RSI14"]), 1),
                "rs_chg20": round(float(row["RS_CHG20"]), 2),
            },
            "scores": {
                "hy": round(s_hy, 1), "vix": round(s_vix, 1), "us10y": round(s_10y, 1),
                "wti": round(s_wti, 1), "sox_mom": round(s_mom, 1), "rel_str": round(s_rel, 1),
            },
        })

    latest_s = history[-1]["scores"]
    us_fng_val = int(round((latest_s["vix"] * 0.45 + latest_s["hy"] * 0.35 + latest_s["sox_mom"] * 0.20)))
    us_fng_lbl = "극단적 공포" if us_fng_val < 25 else "공포" if us_fng_val < 45 else "중립" if us_fng_val < 56 else "탐욕" if us_fng_val < 75 else "극단적 탐욕"

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "sentiment": {
            "us_fng": {"value": us_fng_val, "label": us_fng_lbl},
            "crypto_fng": fetch_crypto_fng(),
        },
        "ticker_board": build_ticker_board(closes),
        "latest": history[-1],
        "history": history,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Updated v3 data.json | {history[-1]['date']} | Score: {history[-1]['total_score']}")


if __name__ == "__main__":
    main()
