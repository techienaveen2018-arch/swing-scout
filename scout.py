import inspect
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import feedparser
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEEN_ALERTS_FILE = os.path.join(BASE_DIR, "seen_alerts.json")

# --- User Price, Momentum, Liquidity & Score Settings ---
MAX_PRICE_INR = 500.0           # Strictly considers stocks trading below ₹500
MIN_AVG_VOL = 150_000.0         # Minimum 20-day average volume (shares)
MIN_TURNOVER_INR = 2_00_00_000.0  # Minimum ₹2 Cr average daily traded value
MIN_CANDLE_STRENGTH = 0.65      # Close must be in top 35% of the day's High-Low range
MIN_SCORE = 5                   # Minimum Gemini catalyst score (1-10)
FEED_TIMEOUT_SEC = 10           # Prevents a slow portal from hanging the script

# Optional remapping for renamed or demerged tickers that Gemini may output
SYMBOL_ALIASES = {
    "TATAMOTORS": "TMCV",
}

# Ensure feedparser uses a standard browser/client User-Agent
feedparser.USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SwingScout/1.0"


class StockCatalyst(BaseModel):
    symbol: str = Field(
        description="Exact uppercase NSE ticker symbol with NO spaces and NO .NS suffix, e.g. BEL, NBCC, IRFC, NHPC"
    )
    score: int = Field(description="1-10 conviction score for a 1-to-3 week bullish swing move")
    reason: str = Field(description="Max 12-word catalyst summary without asterisks or markdown symbols")


class NewsBatchAnalysis(BaseModel):
    picks: list[StockCatalyst]


RSS_FEEDS = [
    # Economic Times
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021.cms",
    "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms",
    # Moneycontrol
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.moneycontrol.com/rss/business.xml",
    "https://www.moneycontrol.com/rss/buzzingstocks.xml",
    # LiveMint
    "https://www.livemint.com/rss/markets",
    "https://www.livemint.com/rss/companies",
    "https://www.livemint.com/rss/industry",
    # Business Standard
    "https://www.business-standard.com/rss/markets-106.rss",
    "https://www.business-standard.com/rss/companies-101.rss",
]


def today_ist_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")


def load_seen_alerts() -> dict[str, list[str]]:
    if not os.path.exists(SEEN_ALERTS_FILE):
        return {}
    try:
        with open(SEEN_ALERTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {k: list(v) for k, v in data.items() if isinstance(v, list)}
    except Exception as exc:
        print(f"[Warn] Could not read {SEEN_ALERTS_FILE}: {exc}")
    return {}


def save_seen_alerts(seen: dict[str, list[str]]) -> None:
    recent_dates = sorted(seen.keys())[-7:]
    pruned = {d: sorted(list(set(seen[d]))) for d in recent_dates}
    with open(SEEN_ALERTS_FILE, "w", encoding="utf-8") as f:
        json.dump(pruned, f, indent=2)


def fetch_headlines(limit_per_feed: int = 8) -> list[str]:
    headlines = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    for url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=FEED_TIMEOUT_SEC)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:limit_per_feed]:
                title = str(entry.get("title", "")).strip()
                if title and title not in headlines:
                    headlines.append(title)
        except Exception as exc:
            print(f"[Warn] Failed feed {url}: {exc}")
    return headlines


def analyze_with_gemini(headlines: list[str], max_retries: int = 3) -> list[StockCatalyst]:
    if not headlines:
        return []

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        "You are an Indian equity swing analyst (1-to-3 week horizon). "
        "Extract ONLY NSE-listed stocks with bullish or constructive catalysts "
        "(order wins, earnings beats, approvals, capacity/contract expansions, strong rallies). "
        "CRITICAL: Output exact NSE trading symbols ONLY with zero spaces and no .NS suffix "
        "(e.g., BEL, NBCC, IRFC, SUZLON, NHPC — NEVER full company names). "
        "Ignore index commentary, routine chatter, or weak news. Return up to 8 picks.\n\n"
        "Headlines:\n" + "\n".join(f"- {h}" for h in headlines)
    )

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=NewsBatchAnalysis,
                    temperature=0.1,
                    max_output_tokens=500,
                ),
            )

            usage = response.usage_metadata
            if usage:
                print(f"[Tokens] Input: {usage.prompt_token_count} | Output: {usage.candidates_token_count}")

            parsed = json.loads(response.text)
            return [StockCatalyst(**item) for item in parsed.get("picks", [])]

        except genai_errors.APIError as exc:
            is_transient = (
                getattr(exc, "code", None) in (429, 500, 502, 503, 504)
                or "503" in str(exc)
                or "UNAVAILABLE" in str(exc)
            )
            if is_transient and attempt < max_retries:
                wait_sec = 15 * attempt
                print(
                    f"[Warn] Gemini transient error (attempt {attempt}/{max_retries}): {exc}. "
                    f"Retrying in {wait_sec}s..."
                )
                time.sleep(wait_sec)
                continue
            if is_transient:
                print(
                    f"[Warn] Gemini still unavailable after {max_retries} attempts: {exc}. "
                    "Skipping AI picks for this run."
                )
                return []
            raise

    return []


def normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper().replace(" ", "").replace(".NS", "")
    return SYMBOL_ALIASES.get(cleaned, cleaned)


def download_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    kwargs: dict = {
        "period": period,
        "interval": "1d",
        "progress": False,
        "timeout": 15,
    }
    if "show_errors" in inspect.signature(yf.download).parameters:
        kwargs["show_errors"] = False
    return yf.download(ticker, **kwargs)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    return rsi


def get_nifty_20d_return() -> float | None:
    try:
        df = download_history("^NSEI", period="3mo")
    except Exception as exc:
        print(f"[Warn] Failed Nifty 20D download: {exc}")
        return None

    if df.empty or len(df) < 22:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close_now = float(df["Close"].iloc[-1])
    close_20d_ago = float(df["Close"].iloc[-21])
    if close_20d_ago <= 0:
        return None
    return ((close_now - close_20d_ago) / close_20d_ago) * 100.0


def determine_horizon(ext_pct: float, vol_ratio: float) -> str:
    if vol_ratio >= 2.0 and ext_pct >= 2.5:
        return "Few Days (3-7D)"
    return "1-3 Weeks"


def evaluate_stock(
    symbol: str,
    nifty_20d_ret: float | None = None,
    max_price: float = MAX_PRICE_INR,
    min_vol_ratio: float = 1.1,
    max_extension_pct: float = 7.0,
    rsi_min: float = 50.0,
    rsi_max: float = 72.0,
    min_avg_vol: float = MIN_AVG_VOL,
    min_turnover_inr: float = MIN_TURNOVER_INR,
    min_candle_strength: float = MIN_CANDLE_STRENGTH,
) -> tuple[dict | None, str, str, dict | None]:
    clean_symbol = normalize_symbol(symbol)
    if not clean_symbol:
        return None, "Invalid symbol", "Invalid symbol", None

    ticker = f"{clean_symbol}.NS"
    try:
        df = download_history(ticker, period="3mo")
    except Exception as exc:
        return None, f"Download error: {exc}", "Data fetch error", None

    if df.empty or len(df) < 55:
        return None, "Insufficient/no Yahoo Finance history", "No chart history", None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["VolAvg20"] = df["Volume"].rolling(window=20).mean()
    df["RSI14"] = compute_rsi(df["Close"], period=14)

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(window=14).mean()

    latest = df.iloc[-1]
    close = float(latest["Close"])
    high = float(latest["High"])
    low = float(latest["Low"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])
    vol_avg20 = float(latest["VolAvg20"])
    rsi = float(latest["RSI14"])
    atr = float(latest["ATR14"])

    levels = None
    if close > 0 and not pd.isna(atr) and atr > 0:
        levels = {
            "close": round(close, 2),
            "sl": round(close - (1.5 * atr), 2),
            "target": round(close + (3.0 * atr), 2),
        }

    if close <= 0 or close >= max_price:
        msg = f"Price ₹{round(close, 1)} >= ₹{int(max_price)}"
        return None, msg, msg, levels

    if any(pd.isna(x) for x in [ema20, ema50, vol_avg20, rsi, atr]) or ema20 <= 0 or vol_avg20 <= 0:
        return None, "Missing indicator values", "Missing indicators", levels

    vol_ratio = float(latest["Volume"]) / vol_avg20
    extension_pct = ((close - ema20) / ema20) * 100.0
    turnover_inr = close * vol_avg20
    candle_range = high - low
    candle_strength = ((close - low) / candle_range) if candle_range > 0 else 0.5

    stock_20d_ret = None
    rs_ok = True
    if len(df) >= 21:
        close_20d_ago = float(df["Close"].iloc[-21])
        if close_20d_ago > 0:
            stock_20d_ret = ((close - close_20d_ago) / close_20d_ago) * 100.0
            if nifty_20d_ret is not None:
                rs_ok = stock_20d_ret > nifty_20d_ret

    detailed = []
    short_tags = []

    if not (close > ema20 and close > ema50 and ema20 > ema50):
        detailed.append(f"EMA weak (CMP ₹{round(close, 1)}, 20E ₹{round(ema20, 1)}, 50E ₹{round(ema50, 1)})")
        short_tags.append("Below EMA")
    if extension_pct > max_extension_pct:
        detailed.append(f"Extended +{round(extension_pct, 1)}% > {max_extension_pct}%")
        short_tags.append(f"Extended +{round(extension_pct, 1)}%")
    if not (rsi_min <= rsi <= rsi_max):
        detailed.append(f"RSI {round(rsi, 1)} outside {int(rsi_min)}-{int(rsi_max)}")
        short_tags.append(f"RSI {round(rsi, 1)}")
    if vol_ratio < min_vol_ratio:
        detailed.append(f"Vol {round(vol_ratio, 2)}x < {min_vol_ratio}x")
        short_tags.append(f"Vol {round(vol_ratio, 2)}x")
    if vol_avg20 < min_avg_vol or turnover_inr < min_turnover_inr:
        detailed.append(f"Liquidity ₹{round(turnover_inr / 1e7, 2)}Cr low")
        short_tags.append("Low Liquidity")
    if candle_strength < min_candle_strength:
        detailed.append(f"Weak close {round(candle_strength, 2)} < {min_candle_strength}")
        short_tags.append("Weak Close")
    if not rs_ok and stock_20d_ret is not None and nifty_20d_ret is not None:
        detailed.append(f"20D RS {round(stock_20d_ret, 1)}% < Nifty {round(nifty_20d_ret, 1)}%")
        short_tags.append(f"Lags Nifty ({round(stock_20d_ret, 1)}%)")

    if detailed:
        header = f"₹{round(close, 1)} | " + ", ".join(short_tags)
        return None, "; ".join(detailed), header, levels

    ext_rounded = round(extension_pct, 1)
    vol_rounded = round(vol_ratio, 2)
    return {
        "symbol": clean_symbol,
        "horizon": determine_horizon(ext_rounded, vol_rounded),
        "close": round(close, 2),
        "ema20": round(ema20, 2),
        "vol_ratio": vol_rounded,
        "stop_loss": round(close - (1.5 * atr), 2),
        "target": round(close + (3.0 * atr), 2),
    }, "PASS", "PASS", levels


def send_telegram(message: str) -> None:
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    payload = {"chat_id": TG_CHAT_ID, "text": message, "parse_mode": "Markdown"}
    resp = requests.post(url, json=payload, timeout=10)
    resp.raise_for_status()


def main() -> None:
    if not all([GEMINI_API_KEY, TG_TOKEN, TG_CHAT_ID]):
        raise RuntimeError(
            "Missing one or more values in .env (GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)."
        )

    today_str = today_ist_str()
    seen_alerts = load_seen_alerts()
    already_sent_today = set(seen_alerts.get(today_str, []))

    headlines = fetch_headlines()
    print(f"Fetched {len(headlines)} headlines.")

    picks = analyze_with_gemini(headlines)
    clean_symbols = [normalize_symbol(p.symbol) for p in picks]
    print(f"Gemini flagged {len(picks)} stocks: {clean_symbols}")

    nifty_20d_ret = get_nifty_20d_return()

    alerts = []
    newly_alerted_symbols = []
    review_cards = []

    for pick in picks:
        sym = normalize_symbol(pick.symbol)
        if not sym or pick.score < MIN_SCORE:
            print(f"[Skip] {sym}: Score {pick.score}/10 < {MIN_SCORE}")
            continue
        if sym in already_sent_today:
            print(f"[Skip] {sym}: Already alerted today ({today_str}).")
            continue

        tech, detailed_status, short_status, levels = evaluate_stock(sym, nifty_20d_ret=nifty_20d_ret)
        print(f"[Check] {sym} (Score {pick.score}/10) -> {detailed_status}")

        if tech:
            alerts.append(
                f"*{tech['symbol']}* | Horizon: {tech['horizon']}\n"
                f"CMP: ₹{tech['close']} | 20-EMA: ₹{tech['ema20']} | Vol: {tech['vol_ratio']}x\n"
                f"SL: ₹{tech['stop_loss']} | Target: ₹{tech['target']}\n"
                f"News: {pick.reason}"
            )
            newly_alerted_symbols.append(sym)
        else:
            levels_line = (
                f"\n• SL: ₹{levels['sl']} | Target: ₹{levels['target']}"
                if levels
                else ""
            )
            review_cards.append(
                f"*{sym}* (Score {pick.score}/10)\n"
                f"• {short_status}{levels_line}\n"
                f"• _{pick.reason}_"
            )

    if alerts:
        send_telegram("📈 *Swing Scout Alerts*\n\n" + "\n\n---\n\n".join(alerts))
        seen_alerts.setdefault(today_str, []).extend(newly_alerted_symbols)
        save_seen_alerts(seen_alerts)
        print(f"Sent Telegram alert for: {newly_alerted_symbols}")
    else:
        body = "\n\n".join(review_cards[:6]) if review_cards else "No stocks met minimum news score."
        send_telegram(
            "📊 *Swing Scout Summary (0 Strict Matches)*\n\n" + body
        )
        print("Sent Telegram run summary (0 strict matches).")


if __name__ == "__main__":
    main()
