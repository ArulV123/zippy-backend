from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq, RateLimitError, APIStatusError
import requests
import os
import re
import json
import time
import math
import random
import threading
import xml.etree.ElementTree as ET
from html import unescape
from urllib.parse import urlparse
from contextlib import asynccontextmanager
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone, timedelta

# ─────────────────────────────────────────────────────────────────────
#  DATE HELPERS
# ─────────────────────────────────────────────────────────────────────
_START_TS   = time.time()
_START_DATE = datetime.fromtimestamp(_START_TS, tz=timezone.utc)

def _utc_now() -> datetime:
    return _START_DATE + timedelta(seconds=time.time() - _START_TS)

def today_str() -> str:
    return _utc_now().strftime("%A, %d %B %Y")

def now_utc_str() -> str:
    return _utc_now().strftime("%d %b %Y %H:%M UTC")

def current_year() -> int:
    return _utc_now().year


# ─────────────────────────────────────────────────────────────────────
#  API KEY POOL
#  Reads keys from environment variables:
#    GROQ_API_KEY  → key slot 0  (your original key)
#    GROQ_KEY_1    → key slot 1
#    GROQ_KEY_2    → key slot 2
#
#  Logic:
#  • Try every model on key 0 first
#  • If all models on key 0 are rate-limited → silently move to key 1
#  • If all models on key 1 are rate-limited → silently move to key 2
#  • If all keys exhausted → wait for soonest recovery or return friendly error
# ─────────────────────────────────────────────────────────────────────

def _load_keys() -> list[str]:
    """Load all API keys from environment, deduplicated, no blanks."""
    raw = [
        os.environ.get("GROQ_API_KEY", ""),
        os.environ.get("GROQ_KEY_1",   ""),
        os.environ.get("GROQ_KEY_2",   ""),
    ]
    seen = set()
    keys = []
    for k in raw:
        k = k.strip()
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys

API_KEYS: list[str] = _load_keys()

if not API_KEYS:
    raise RuntimeError(
        "No API keys found. Set GROQ_API_KEY, GROQ_KEY_1, GROQ_KEY_2 "
        "in Render environment variables."
    )

print(f"[keys] Loaded {len(API_KEYS)} key(s)")

# One Groq client per key
_clients: list[Groq] = [Groq(api_key=k) for k in API_KEYS]


# ─────────────────────────────────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────────────────────────────────
CHAT_MODELS = [
    {"id": "openai/gpt-oss-120b",      "name": "Model A"},
    {"id": "qwen/qwen3.6-27b",        "name": "Model B"},
    {"id": "llama-3.1-8b-instant",    "name": "Model C"},
    {"id": "gemma2-9b-it",            "name": "Model D"},
    {"id": "llama3-70b-8192",         "name": "Model E"},
    {"id": "llama3-8b-8192",          "name": "Model F"},
]

THINK_MODELS = [
    {"id": "qwen/qwen3.6-27b",        "name": "Model A"},
    {"id": "llama-3.1-8b-instant",    "name": "Model B"},
    {"id": "gemma2-9b-it",            "name": "Model C"},
    {"id": "llama3-8b-8192",          "name": "Model D"},
]


# ─────────────────────────────────────────────────────────────────────
#  COOLDOWN TRACKER
#  Tracks when each (key_index, model_id) pair becomes available again.
# ─────────────────────────────────────────────────────────────────────

# cooldown[(key_idx, model_id)] = unix timestamp when available again
cooldown: dict[tuple[int, str], float] = {}

def _is_available(key_idx: int, mid: str) -> bool:
    return time.time() >= cooldown.get((key_idx, mid), 0)

def _mark_limited(key_idx: int, mid: str, wait_sec: float):
    cooldown[(key_idx, mid)] = time.time() + wait_sec
    print(f"[rl] key{key_idx} / {mid} blocked {wait_sec:.0f}s")

def _parse_wait(exc: Exception) -> float:
    """Extract retry-after seconds from Groq rate limit error message."""
    try:
        msg = str(exc)
        m = re.search(r'(?:try again in|retry after)\s*([\d.]+)s', msg, re.IGNORECASE)
        if m: return float(m.group(1)) + 2
        m = re.search(r'(\d+)m(\d+)s', msg)
        if m: return int(m.group(1)) * 60 + int(m.group(2)) + 2
        m = re.search(r'(\d+)m', msg)
        if m: return int(m.group(1)) * 60 + 2
    except Exception:
        pass
    return 62.0

def _soonest_recovery(models: list[dict]) -> float:
    """Seconds until any (key, model) pair becomes available. 0 if any is free now."""
    now = time.time()
    waits = []
    for ki in range(len(API_KEYS)):
        for m in models:
            until = cooldown.get((ki, m["id"]), 0)
            waits.append(max(0.0, until - now))
    return min(waits) if waits else 0.0

def fmt_wait(s: float) -> str:
    if s < 5:  return "a few seconds"
    if s < 90: return f"{math.ceil(s)} seconds"
    return f"{math.ceil(s/60)} minute{'s' if math.ceil(s/60) != 1 else ''}"


# ─────────────────────────────────────────────────────────────────────
#  CORE CALLER
#  For each key (0 → 1 → 2), tries every model in order.
#  Moves to the next key only when ALL models on the current key fail.
#  Errors are logged internally; the caller never sees model/key names.
# ─────────────────────────────────────────────────────────────────────

def call_models(
    messages: list[dict],
    models: list[dict],
    max_tokens: int = 700,
    temperature: float = 0.65,
    top_p: float = 0.9,
) -> tuple[str, str]:
    """
    Try every model on every key.
    Returns (reply_text, internal_model_id).
    Raises RuntimeError with QUOTA_EXCEEDED prefix if everything fails.
    """
    for ki, client in enumerate(_clients):
        for m in models:
            mid = m["id"]
            if not _is_available(ki, mid):
                continue   # this (key, model) is cooling — skip silently
            try:
                r = client.chat.completions.create(
                    model=mid,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                print(f"[ok] key{ki} / {mid}")
                return r.choices[0].message.content.strip(), mid

            except RateLimitError as e:
                wait = _parse_wait(e)
                _mark_limited(ki, mid, wait)
                # continue to next model on same key

            except APIStatusError as e:
                _mark_limited(ki, mid, 15)
                print(f"[api-err] key{ki} / {mid} → status {e.status_code}")
                # continue to next model on same key

            except Exception as e:
                print(f"[err] key{ki} / {mid} → {type(e).__name__}: {e}")
                # continue to next model on same key

    # Everything exhausted
    soonest = _soonest_recovery(models)
    raise RuntimeError(f"QUOTA_EXCEEDED|{fmt_wait(soonest)}")


def call_patient(
    messages: list[dict],
    models: list[dict],
    max_tokens: int = 700,
    temperature: float = 0.65,
    top_p: float = 0.9,
    max_wait: float = 50.0,
) -> tuple[str, str]:
    """
    Same as call_models but if everything is rate-limited,
    waits up to max_wait seconds for the soonest slot and retries once.
    """
    try:
        return call_models(messages, models, max_tokens, temperature, top_p)
    except RuntimeError as e:
        if "QUOTA_EXCEEDED" not in str(e):
            raise
        soonest = _soonest_recovery(models)
        if 0 < soonest <= max_wait:
            print(f"[patient] waiting {soonest:.0f}s for any slot to free up…")
            time.sleep(soonest + 1)
            return call_models(messages, models, max_tokens, temperature, top_p)
        raise


# ─────────────────────────────────────────────────────────────────────
#  WARM-UP
# ─────────────────────────────────────────────────────────────────────
def _warm_up():
    time.sleep(2)
    for ki, client in enumerate(_clients):
        try:
            client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
            print(f"[warmup] ✓ key{ki} ready")
            return   # one successful warm-up is enough
        except Exception as e:
            print(f"[warmup] key{ki}: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────
#  THINKING PROMPT
# ─────────────────────────────────────────────────────────────────────
def make_think_prompt() -> str:
    return f"""You are the search decision engine for Zippy AI.
TODAY IS EXACTLY: {today_str()}
CURRENT YEAR: {current_year()}

Read the user message and decide: does answering it need LIVE internet data?

Output ONLY raw JSON:
{{
  "needs_search": true or false,
  "search_query": "short optimised query, empty if false",
  "reasoning": "one sentence"
}}

SEARCH NEEDED (needs_search: true):
• Any price: crypto, stocks, gold, silver, platinum, oil
• Petrol / diesel / fuel prices anywhere
• Currency exchange rates (USD/INR, dollar, forex)
• Weather or forecast for any city
• Sports scores, match results, tournament winners
• Recent or breaking news, current events
• Elections, government changes, political events
• "Who is the current X" — any active role
• Software releases: "latest version", "new update"
• Questions mentioning today / now / currently / latest / this week / 2024 / 2025 / 2026
• Any ongoing situation or event from 2023–{current_year()}

NO SEARCH NEEDED (needs_search: false):
• Normal conversation: greetings, jokes, small talk
• Pure coding: syntax, algorithms, how to write code
• Math problems and calculations
• Science theory (concepts that don't change)
• History before 2023
• Creative writing: poems, essays, stories
• Definitions of stable concepts
• Grammar and translation

When in doubt → search.

JSON ONLY:"""


def run_thinking(user_input: str, timeout: float = 9.0) -> dict:
    box: list[dict] = []

    def _call():
        try:
            raw, _ = call_models(
                [{"role": "system", "content": make_think_prompt()},
                 {"role": "user",   "content": user_input}],
                THINK_MODELS, max_tokens=130, temperature=0.0, top_p=1.0,
            )
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            match = re.search(r'\{.*?\}', raw, re.DOTALL)
            if match:
                p = json.loads(match.group(0))
                if isinstance(p.get("needs_search"), bool):
                    box.append(p)
        except Exception as e:
            print(f"[think] err: {e}")

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if box:
        r = box[0]
        print(f"[think] search={r['needs_search']} q='{r.get('search_query','')}'")
        return r
    print("[think] timed out — default: no search")
    return {"needs_search": False, "search_query": "", "reasoning": "Timed out."}


# ─────────────────────────────────────────────────────────────────────
#  SEARCH SOURCES
# ─────────────────────────────────────────────────────────────────────
BASE_H = {
    "User-Agent": "Mozilla/5.0 (compatible; ZippyAI/2.0)",
    "Accept":     "application/json, text/html, */*",
}

_URL_RE = re.compile(
    r'(?i)\b((?:https?://|www\.)[\w\-._~:/?#\[\]@!$&\'()*+,;=%]+)'
)

_fx: dict = {"rate": None, "ts": 0.0}

def _normalize_url(raw: str) -> str | None:
    raw = (raw or "").strip().strip('"\'`<>[](){}')
    if not raw:
        return None
    if raw.startswith("www."):
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return raw
    if "." in raw and " " not in raw and "/" in raw:
        return "https://" + raw
    return None

def _extract_urls_from_text(text: str) -> list[str]:
    found = []
    for m in _URL_RE.finditer(text or ""):
        u = _normalize_url(m.group(1))
        if u:
            found.append(u)
    return list(dict.fromkeys(found))

def _strip_html_for_preview(html_text: str) -> str:
    html_text = re.sub(r'(?is)<(script|style|noscript).*?>.*?</\1>', ' ', html_text)
    html_text = re.sub(r'(?is)<!--.*?-->', ' ', html_text)
    html_text = re.sub(r'(?s)<[^>]+>', ' ', html_text)
    html_text = unescape(html_text)
    html_text = re.sub(r'\s+', ' ', html_text).strip()
    return html_text

def _extract_meta(content: str, name: str) -> str:
    patterns = [
        rf'(?is)<meta[^>]+property=["\']{re.escape(name)}["\'][^>]+content=["\'](.*?)["\']',
        rf'(?is)<meta[^>]+content=["\'](.*?)["\'][^>]+property=["\']{re.escape(name)}["\']',
        rf'(?is)<meta[^>]+name=["\']{re.escape(name)}["\'][^>]+content=["\'](.*?)["\']',
        rf'(?is)<meta[^>]+content=["\'](.*?)["\'][^>]+name=["\']{re.escape(name)}["\']',
    ]
    for pat in patterns:
        m = re.search(pat, content)
        if m:
            txt = unescape(re.sub(r'\s+', ' ', m.group(1))).strip()
            if txt:
                return txt
    return ""

def _preview_url(url: str, max_chars: int = 560) -> dict | None:
    url = _normalize_url(url)
    if not url:
        return None
    try:
        r = requests.get(
            url,
            headers={**BASE_H, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
            timeout=10,
            allow_redirects=True,
        )
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").lower()
        final_url = r.url or url

        if "html" in ctype or "<html" in ((r.text or "")[:500].lower()):
            raw = r.text or ""
            title = ""
            m = re.search(r'(?is)<title[^>]*>(.*?)</title>', raw)
            if m:
                title = unescape(re.sub(r'\s+', ' ', m.group(1))).strip()
            og_title = _extract_meta(raw, "og:title")
            og_desc  = _extract_meta(raw, "og:description")
            desc     = _extract_meta(raw, "description")
            h1s = re.findall(r'(?is)<h1[^>]*>(.*?)</h1>', raw)
            h2s = re.findall(r'(?is)<h2[^>]*>(.*?)</h2>', raw)
            heading_bits = []
            for h in h1s[:1] + h2s[:2]:
                txt = re.sub(r'(?is)<[^>]+>', ' ', h)
                txt = unescape(re.sub(r'\s+', ' ', txt)).strip()
                if txt:
                    heading_bits.append(txt)
            visible = _strip_html_for_preview(raw)[:max_chars]
            snippets = []
            if title:
                snippets.append(f"Title: {title}")
            if og_title and og_title != title:
                snippets.append(f"OG Title: {og_title}")
            if og_desc:
                snippets.append(f"Description: {og_desc[:220]}")
            elif desc:
                snippets.append(f"Description: {desc[:220]}")
            if heading_bits:
                snippets.append("Headings: " + " | ".join(heading_bits[:3]))
            if visible:
                snippets.append("Glimpse: " + visible)
            content = "\n".join(snippets).strip()
            if not content:
                content = f"Opened page at {final_url}."
            return {
                "source": "URL preview (live)",
                "title": title or og_title or "Web page preview",
                "url": final_url,
                "content": content,
            }

        text = (r.text or "")[:max_chars] if hasattr(r, "text") else ""
        text = re.sub(r'\s+', ' ', text).strip()
        title = final_url.rsplit("/", 1)[-1] or "Web resource"
        content = f"Content type: {ctype or 'unknown'}\nGlimpse: {text[:max_chars]}" if text else f"Content type: {ctype or 'unknown'}"
        return {
            "source": "URL preview (live)",
            "title": title[:90],
            "url": final_url,
            "content": content,
        }
    except Exception as e:
        print(f"[url-preview] {url}: {e}")
        return {
            "source": "URL preview (failed)",
            "title": "Web page preview",
            "url": url,
            "content": f"Could not fetch preview for this URL. {type(e).__name__}",
        }

def _collect_url_previews(user_input: str, source_links: list[str] | None = None) -> list[dict]:
    urls = []
    urls.extend(_extract_urls_from_text(user_input or ""))
    for u in (source_links or []):
        nu = _normalize_url(u)
        if nu:
            urls.append(nu)
    urls = list(dict.fromkeys(urls))
    previews = []
    for u in urls[:5]:
        p = _preview_url(u)
        if p:
            previews.append(p)
    return previews


def get_usd_inr() -> float:
    if time.time() - _fx["ts"] < 300 and _fx["rate"]:
        return _fx["rate"]
    try:
        r = requests.get("https://open.er-api.com/v6/latest/USD",
                         headers=BASE_H, timeout=6)
        r.raise_for_status()
        rate = float(r.json()["rates"]["INR"])
        _fx.update({"rate": rate, "ts": time.time()})
        return rate
    except Exception as e:
        print(f"[fx] {e}")
        return _fx.get("rate") or 83.5


def _f(val, pre="$", dp=2) -> str:
    if not isinstance(val, (int, float)): return "N/A"
    return f"{pre}{val:,.{dp}f}" if val >= 0.01 else f"{pre}{val:.6f}"


# ── CRYPTO ────────────────────────────────────────────────────────────
CRYPTO_CG = {
    "bitcoin":"bitcoin","btc":"bitcoin","ethereum":"ethereum","eth":"ethereum",
    "dogecoin":"dogecoin","doge":"dogecoin","solana":"solana","sol":"solana",
    "bnb":"binancecoin","xrp":"ripple","ripple":"ripple","cardano":"cardano",
    "ada":"cardano","litecoin":"litecoin","ltc":"litecoin","polkadot":"polkadot",
    "dot":"polkadot","shib":"shiba-inu","shiba":"shiba-inu","tron":"tron",
    "trx":"tron","avax":"avalanche-2","avalanche":"avalanche-2",
    "matic":"matic-network","polygon":"matic-network","pepe":"pepe",
}
CRYPTO_CC = {
    "bitcoin":"BTC","btc":"BTC","ethereum":"ETH","eth":"ETH",
    "dogecoin":"DOGE","doge":"DOGE","solana":"SOL","sol":"SOL",
    "bnb":"BNB","xrp":"XRP","ripple":"XRP","cardano":"ADA","ada":"ADA",
    "litecoin":"LTC","ltc":"LTC","polkadot":"DOT","dot":"DOT",
    "shib":"SHIB","shiba":"SHIB","tron":"TRX","trx":"TRX",
    "avax":"AVAX","avalanche":"AVAX","matic":"MATIC","polygon":"MATIC",
}

def search_crypto(q: str) -> dict | None:
    lo = q.lower()
    cg = list({v for k, v in CRYPTO_CG.items() if k in lo})
    cc = list({v for k, v in CRYPTO_CC.items() if k in lo})
    if not cg: return None
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": ",".join(cg), "vs_currencies": "usd,inr",
                    "include_24hr_change": "true", "include_market_cap": "true",
                    "include_24hr_vol": "true"},
            headers=BASE_H, timeout=8)
        r.raise_for_status()
        data = r.json()
        if data:
            lines = []
            for cid, info in data.items():
                usd  = info.get("usd"); inr = info.get("inr")
                chg  = info.get("usd_24h_change")
                mcap = info.get("usd_market_cap"); vol = info.get("usd_24h_vol")
                lines.append(
                    f"• {cid.capitalize()} — {now_utc_str()}\n"
                    f"  Price:      {_f(usd)} USD  /  {_f(inr, '₹')} INR\n"
                    f"  24h Change: {f'{chg:+.2f}%' if chg is not None else 'N/A'}\n"
                    f"  Market Cap: {_f(mcap) if mcap else 'N/A'}\n"
                    f"  24h Volume: {_f(vol) if vol else 'N/A'}")
            print("[crypto] CoinGecko ✓")
            return {"source": "CoinGecko (live)", "title": "Live Crypto Prices",
                    "url": "https://www.coingecko.com", "content": "\n\n".join(lines)}
    except Exception as e:
        print(f"[crypto] CoinGecko: {e}")
    if cc:
        try:
            r = requests.get(
                "https://min-api.cryptocompare.com/data/pricemultifull",
                params={"fsyms": ",".join(cc), "tsyms": "USD,INR"},
                headers=BASE_H, timeout=8)
            r.raise_for_status()
            raw = r.json().get("RAW", {})
            if raw:
                lines = []
                for sym, mkt in raw.items():
                    u = mkt.get("USD", {}); n = mkt.get("INR", {})
                    pu = u.get("PRICE"); pi = n.get("PRICE")
                    chg = u.get("CHANGEPCT24HOUR")
                    lines.append(
                        f"• {sym} — {now_utc_str()}\n"
                        f"  Price:      {_f(pu)} USD  /  {_f(pi, '₹')} INR\n"
                        f"  24h Change: {f'{chg:+.2f}%' if isinstance(chg, (int, float)) else 'N/A'}")
                print("[crypto] CryptoCompare ✓")
                return {"source": "CryptoCompare (live)", "title": "Live Crypto Prices",
                        "url": "https://www.cryptocompare.com", "content": "\n\n".join(lines)}
        except Exception as e:
            print(f"[crypto] CryptoCompare: {e}")
    return None


# ── METALS ────────────────────────────────────────────────────────────
def search_metals(q: str) -> dict | None:
    lo = q.lower()
    metals = [m for m in ["gold", "silver", "platinum", "palladium"] if m in lo]
    if not metals: return None
    try:
        r = requests.get("https://api.metals.live/v1/spot", headers=BASE_H, timeout=8)
        r.raise_for_status()
        spot = r.json()
        if isinstance(spot, list) and spot: spot = spot[0]
        if not isinstance(spot, dict): return None
        usd_inr = get_usd_inr()
        TROY = 31.1035
        lines = []
        for metal in metals:
            oz = spot.get(metal)
            if oz is None: continue
            oz = float(oz)
            oz_inr    = oz * usd_inr
            per_g_inr = oz_inr / TROY
            lines.append(
                f"• {metal.capitalize()} — spot price {now_utc_str()}\n"
                f"  International: {_f(oz)} USD / troy oz  |  {_f(oz_inr, '₹')} INR / troy oz\n"
                f"  India — per gram:  {_f(per_g_inr, '₹')}\n"
                f"  India — per 10g:   {_f(per_g_inr * 10, '₹')}\n"
                f"  India — per 100g:  {_f(per_g_inr * 100, '₹')}\n"
                f"  India — per kg:    {_f(per_g_inr * 1000, '₹')}\n"
                f"  (Retail prices include making charges/GST — add 5–15%)\n"
                f"  (USD/INR rate used: {usd_inr:.2f})")
        if not lines: return None
        print(f"[metals] ✓ {metals}")
        return {"source": "metals.live + open.er-api.com (live)", "title": "Live Metal Prices",
                "url": "https://metals.live", "content": "\n\n".join(lines)}
    except Exception as e:
        print(f"[metals] {e}"); return None


# ── FOREX ─────────────────────────────────────────────────────────────
FX_NAMES = {
    "dollar": "USD", "usd": "USD", "us dollar": "USD", "american dollar": "USD",
    "rupee": "INR", "inr": "INR", "indian rupee": "INR",
    "euro": "EUR", "eur": "EUR",
    "pound": "GBP", "gbp": "GBP", "sterling": "GBP",
    "yen": "JPY", "jpy": "JPY", "japanese yen": "JPY",
    "yuan": "CNY", "cny": "CNY", "chinese yuan": "CNY",
    "aud": "AUD", "australian dollar": "AUD",
    "cad": "CAD", "canadian dollar": "CAD",
    "sgd": "SGD", "singapore dollar": "SGD",
    "aed": "AED", "dirham": "AED", "uae": "AED",
    "chf": "CHF", "swiss franc": "CHF",
}
FX_TRIGGER = {"forex", "exchange rate", "currency", "dollar", "rupee", "euro",
              "pound", "usd", "inr", "eur", "gbp", "jpy", "cny", "aud", "cad",
              "sgd", "aed", "to inr", "to usd", "to rupee", "conversion", "convert"}

def search_forex(q: str) -> dict | None:
    lo = q.lower()
    if not any(w in lo for w in FX_TRIGGER): return None
    frm = to = None
    m = re.search(r'(\w[\w\s]*?)\s+to\s+(\w[\w\s]*?)(?:\s+rate|\s+price|\s+exchange|\?|$)', lo)
    if m:
        frm = FX_NAMES.get(m.group(1).strip())
        to  = FX_NAMES.get(m.group(2).strip())
    if not frm:
        for name, code in FX_NAMES.items():
            if name in lo and code != "INR":
                frm = code; to = "INR"; break
    if not frm: frm = "USD"
    if not to:  to  = "INR"
    try:
        r = requests.get(f"https://open.er-api.com/v6/latest/{frm}",
                         headers=BASE_H, timeout=7)
        r.raise_for_status()
        data  = r.json()
        rates = data.get("rates", {})
        upd   = data.get("time_last_update_utc", now_utc_str())
        show  = [to] + [c for c in ["USD", "INR", "EUR", "GBP", "JPY", "AED"]
                        if c not in (frm, to)][:4]
        lines = [f"Currency: {frm} — as of {upd}"]
        for c in show:
            v = rates.get(c)
            if v: lines.append(f"  1 {frm} = {v:,.4f} {c}")
        print(f"[forex] ✓ {frm}")
        return {"source": "Open Exchange Rates (live)", "title": f"Rate: {frm}",
                "url": "https://open.er-api.com", "content": "\n".join(lines)}
    except Exception as e:
        print(f"[forex] {e}"); return None


# ── PETROL / DIESEL ───────────────────────────────────────────────────
FUEL_WORDS = {"petrol", "diesel", "fuel", "lpg", "cng", "gas price", "gasoline"}

def search_fuel(q: str) -> dict | None:
    if not any(w in q.lower() for w in FUEL_WORDS): return None
    content = (
        f"FUEL PRICE DATA — {now_utc_str()}\n\n"
        "IMPORTANT: No real-time API for Indian city-wise petrol/diesel prices.\n\n"
        "Tell the user:\n"
        "• Petrol prices in India vary by city and change on the 1st of each month.\n"
        "• Typical range (early 2026): ₹94–₹106/litre petrol, ₹87–₹95/litre diesel.\n"
        "• For the exact price in their city, check:\n"
        "  - Indian Oil: https://iocl.com\n"
        "  - HP Petrol: https://hindustanpetroleum.com\n"
        "  - Google: 'petrol price [city] today'\n\n"
        "DO NOT state any specific per-litre price as current fact."
    )
    print("[fuel] returning guidance notice")
    return {"source": "Guidance only — no live fuel API", "title": "Petrol/Diesel Prices",
            "url": "https://iocl.com", "content": content}


# ── WEATHER ───────────────────────────────────────────────────────────
def _city(q: str) -> str | None:
    lo = q.lower()
    if not any(w in lo for w in {"weather", "temperature", "forecast", "humidity",
                                  "rain", "wind", "climate", "hot", "cold", "sunny"}):
        return None
    for pat in [
        r'weather\s+(?:in|at|for|of)?\s*([A-Za-z][A-Za-z\s]{1,24})',
        r'([A-Za-z][A-Za-z\s]{1,24})\s+weather',
        r'(?:temperature|forecast)\s+(?:in|of|at)?\s*([A-Za-z][A-Za-z\s]{1,24})',
    ]:
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            c = re.sub(r'\b(today|now|currently|like|is|the|a|an)\b', '',
                       m.group(1), flags=re.IGNORECASE).strip()
            if len(c) > 1: return c
    return None

def search_weather(q: str) -> dict | None:
    city = _city(q)
    if not city: return None
    try:
        r = requests.get(f"https://wttr.in/{requests.utils.quote(city)}",
                         params={"format": "j1"},
                         headers={"User-Agent": "ZippyAI/2.0"}, timeout=8)
        r.raise_for_status()
        d        = r.json()
        cur      = d["current_condition"][0]
        desc     = cur.get("weatherDesc", [{}])[0].get("value", "N/A")
        temp_c   = cur.get("temp_C", "N/A"); temp_f = cur.get("temp_F", "N/A")
        feels    = cur.get("FeelsLikeC", "N/A"); humidity = cur.get("humidity", "N/A")
        wind     = cur.get("windspeedKmph", "N/A"); uv = cur.get("uvIndex", "N/A")
        fc = []
        for day in d.get("weather", [])[:3]:
            date  = day.get("date", "")
            maxc  = day.get("maxtempC", "N/A"); minc = day.get("mintempC", "N/A")
            desc2 = (day.get("hourly") or [{}])[4].get(
                "weatherDesc", [{}])[0].get("value", "N/A")
            fc.append(f"  {date}: {desc2}, {minc}°C – {maxc}°C")
        content = (
            f"Weather in {city} — {now_utc_str()}:\n"
            f"  Condition:   {desc}\n"
            f"  Temperature: {temp_c}°C ({temp_f}°F)\n"
            f"  Feels like:  {feels}°C\n"
            f"  Humidity:    {humidity}%\n"
            f"  Wind:        {wind} km/h\n"
            f"  UV Index:    {uv}\n\n"
            f"3-Day Forecast:\n" + "\n".join(fc))
        print(f"[weather] ✓ {city}")
        return {"source": "wttr.in (live)", "title": f"Weather in {city}",
                "url": f"https://wttr.in/{city}", "content": content}
    except Exception as e:
        print(f"[weather] {e}"); return None


# ── NEWS ──────────────────────────────────────────────────────────────
NEWS_MAX_AGE_DAYS = 7

def _article_age_days(pub_date_str: str) -> float:
    if not pub_date_str: return 999
    try:
        dt  = parsedate_to_datetime(pub_date_str).astimezone(timezone.utc)
        age = (_utc_now() - dt).total_seconds() / 86400
        return max(0.0, age)
    except Exception:
        return 999

def _fetch_rss(url: str, src: str, keywords: list[str], max_items: int = 20) -> list[dict]:
    try:
        r = requests.get(
            url,
            headers={**BASE_H, "Accept": "application/rss+xml,text/xml,*/*"},
            timeout=9)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        out  = []
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            link  = (item.findtext("link")  or "").strip()
            pub   = (item.findtext("pubDate") or "").strip()
            src_e = (item.findtext("source") or src).strip()
            desc  = re.sub(r'<[^>]+>', '', (item.findtext("description") or "")).strip()
            title_clean = re.sub(r'\s*-\s*[^-]{3,45}$', '', title).strip() or title
            age   = _article_age_days(pub)
            if age > NEWS_MAX_AGE_DAYS: continue
            score = sum(1 for kw in keywords if kw.lower() in (title + desc).lower())
            if title_clean:
                out.append({"title": title_clean, "desc": desc[:280],
                            "pub": pub, "source": src_e, "link": link,
                            "score": score, "age": age})
        return out
    except Exception as e:
        print(f"[rss] {src}: {e}"); return []

NEWS_FEEDS = [
    ("Google News",    "https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en&q={q}"),
    ("Times of India", "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"),
    ("The Hindu",      "https://www.thehindu.com/news/feeder/default.rss"),
    ("Al Jazeera",     "https://www.aljazeera.com/xml/rss/all.xml"),
    ("BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
]

def search_news(q: str, max_results: int = 6) -> dict | None:
    keywords = [w for w in re.split(r'\W+', q.lower()) if len(w) > 2]
    all_a: list[dict] = []
    for name, tmpl in NEWS_FEEDS:
        url  = tmpl.replace("{q}", requests.utils.quote(q))
        arts = _fetch_rss(url, name, keywords)
        print(f"[news] {name} → {len(arts)} recent articles")
        all_a.extend(arts)

    if not all_a:
        print("[news] no recent articles — retrying without age filter")
        for name, tmpl in NEWS_FEEDS[:2]:
            url = tmpl.replace("{q}", requests.utils.quote(q))
            try:
                r = requests.get(
                    url,
                    headers={**BASE_H, "Accept": "application/rss+xml,text/xml,*/*"},
                    timeout=9)
                r.raise_for_status()
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:10]:
                    title = re.sub(r'\s*-\s*[^-]{3,45}$', '',
                                   (item.findtext("title") or "").strip()).strip()
                    link  = (item.findtext("link") or "").strip()
                    pub   = (item.findtext("pubDate") or "").strip()
                    desc  = re.sub(r'<[^>]+>', '',
                                   (item.findtext("description") or "")).strip()
                    if title:
                        all_a.append({"title": title, "desc": desc[:280],
                                      "pub": pub, "source": name, "link": link,
                                      "score": 1, "age": 999})
            except Exception:
                pass

    if not all_a: return None

    seen: set[str] = set(); unique: list[dict] = []
    for a in all_a:
        key = re.sub(r'\W+', '', a["title"].lower())[:40]
        if key not in seen: seen.add(key); unique.append(a)
    unique.sort(key=lambda x: (-x["score"], x["age"]))
    top = unique[:max_results]

    header  = f"News for '{q}' — fetched {now_utc_str()}:\n"
    bullets = []
    for a in top:
        b = f"• **{a['title']}**"
        if a["desc"]: b += f"\n  {a['desc']}"
        b += f"\n  Source: {a['source']}"
        if a["pub"]:  b += f"  |  Published: {a['pub']}"
        if a["link"]: b += f"\n  {a['link']}"
        bullets.append(b)

    print(f"[news] ✓ {len(top)} articles returned")
    return {
        "source":  "Google News / TOI / The Hindu / Al Jazeera (live RSS)",
        "title":   f"News: {q}",
        "url":     f"https://news.google.com/search?q={requests.utils.quote(q)}",
        "content": header + "\n\n".join(bullets),
    }


# ── WIKIPEDIA ─────────────────────────────────────────────────────────
def search_wikipedia(q: str) -> dict | None:
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php",
                         params={"action": "query", "list": "search", "srsearch": q,
                                 "srlimit": 1, "format": "json", "origin": "*"},
                         headers=BASE_H, timeout=7)
        r.raise_for_status()
        res = r.json().get("query", {}).get("search", [])
        if not res: return None
        title = res[0]["title"]
    except Exception as e:
        print(f"[wiki] search: {e}"); return None
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php",
                         params={"action": "query", "prop": "extracts",
                                 "exintro": False, "explaintext": True,
                                 "titles": title, "format": "json",
                                 "origin": "*", "exchars": 3000},
                         headers=BASE_H, timeout=8)
        r.raise_for_status()
        for pg in r.json().get("query", {}).get("pages", {}).values():
            txt = pg.get("extract", "")
            if txt and len(txt) > 80:
                url = ("https://en.wikipedia.org/wiki/"
                       + requests.utils.quote(title.replace(' ', '_')))
                print(f"[wiki] ✓ '{title}'")
                return {"source": "Wikipedia", "title": title,
                        "url": url, "content": txt}
    except Exception as e:
        print(f"[wiki] extract: {e}")
    return None


# ── REST COUNTRIES ────────────────────────────────────────────────────
def search_country(q: str) -> dict | None:
    if not any(w in q.lower() for w in
               {"capital", "population", "currency", "language",
                "country", "nation", "area"}):
        return None
    m = re.search(
        r'(?:of|in|about|for|capital of|population of|currency of)\s+'
        r'([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)', q)
    if not m:
        m = re.search(r'\b([A-Z][a-z]{3,})\b', q)
    if not m: return None
    name = m.group(1).strip()
    try:
        r = requests.get(
            f"https://restcountries.com/v3.1/name/{requests.utils.quote(name)}",
            headers=BASE_H, timeout=7)
        r.raise_for_status()
        data = r.json()
        if not data or isinstance(data, dict): return None
        c      = data[0]
        common = c.get("name", {}).get("common", name)
        cur_list = [
            v.get("name", "") + " (" + v.get("symbol", "") + ")"
            for v in c.get("currencies", {}).values()
        ]
        content = (
            f"Country: {common}\n"
            f"  Capital:    {', '.join(c.get('capital', ['N/A']))}\n"
            f"  Population: {c.get('population', 0):,}\n"
            f"  Region:     {c.get('region', 'N/A')} ({c.get('subregion', 'N/A')})\n"
            f"  Area:       {c.get('area', 'N/A')} km\u00b2\n"
            f"  Currencies: {', '.join(cur_list) or 'N/A'}\n"
            f"  Languages:  {', '.join(c.get('languages', {}).values()) or 'N/A'}"
        )
        print(f"[country] ✓ {common}")
        return {"source": "REST Countries", "title": f"Country: {common}",
                "url": "https://restcountries.com", "content": content}
    except Exception as e:
        print(f"[country] {e}"); return None


# ── MASTER SEARCH ─────────────────────────────────────────────────────
def run_search(q: str) -> list[dict]:
    results: list[dict] = []; seen: set[str] = set()

    def add(item):
        if not item: return
        k = item.get("url") or item.get("title", "")
        if k and k not in seen: seen.add(k); results.append(item)

    add(search_crypto(q))
    add(search_metals(q))
    add(search_forex(q))
    add(search_fuel(q))
    add(search_weather(q))
    add(search_country(q))
    add(search_news(q))
    add(search_wikipedia(q))
    print(f"[search] {len(results)} sources")
    return results


def build_context(q: str, results: list[dict]) -> str:
    ts = now_utc_str()
    if not results:
        return (
            f"[SEARCH — {ts}]\nQuery: {q}\n"
            "Result: No live data found.\n"
            "Tell the user you searched but found nothing. "
            "Do NOT say 'I don't have real-time access'.")
    lines = [
        f"╔══ LIVE DATA ═══════════════════════════════",
        f"║  Fetched: {ts}",
        f"║  Query:   {q}",
        f"║  Sources: {len(results)}",
        f"╚═══════════════════════════════════════════",
        "",
    ]
    for i, r in enumerate(results, 1):
        lines += [f"── SOURCE {i}: {r['source']} ──",
                  f"Title: {r['title']}", f"URL:   {r['url']}", "",
                  r["content"], ""]
    lines += [
        "── END OF LIVE DATA ──", "",
        "⚠ MANDATORY: Use the data above to answer. Do NOT ignore it.",
        "⚠ MANDATORY: Do NOT say 'I don't have real-time access'.",
        "⚠ MANDATORY: Do NOT say 'I cannot provide current prices'.",
        "⚠ MANDATORY: State prices/values in your FIRST sentence.",
        "⚠ MANDATORY: For news, use bullet points.",
        f"⚠ MANDATORY: Today is {today_str()}. Use this date.",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
#  IMAGE DETECTION
# ─────────────────────────────────────────────────────────────────────
IMG_RE = re.compile(
    r'\b(generate|create|make|draw|paint|design|produce|render)\b.{0,25}'
    r'\b(image|picture|photo|illustration|artwork|graphic|wallpaper|logo|'
    r'poster|banner|sketch|portrait|thumbnail)\b|^/imagine\b',
    re.IGNORECASE)

IMG_DECLINE = (
    "I'm text-only — I can't generate images. 🙅\n\n"
    "Try these free tools:\n"
    "• **[Adobe Firefly](https://firefly.adobe.com)** — free, high quality\n"
    "• **[Microsoft Designer](https://designer.microsoft.com)** — free with account\n"
    "• **[Ideogram](https://ideogram.ai)** — great for text in images\n"
    "• **[Craiyon](https://www.craiyon.com)** — free, no account needed\n\n"
    "Want me to write a prompt for any of these? ✍️"
)


# ─────────────────────────────────────────────────────────────────────
#  SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────
def make_system(ctx: str = "") -> str:
    td = today_str(); tu = now_utc_str(); yr = current_year()
    date_block = (
        f"╔═══════════════════════════════════════╗\n"
        f"║  TODAY:  {td:<31}║\n"
        f"║  TIME:   {tu:<31}║\n"
        f"║  YEAR:   {yr:<31}║\n"
        f"╚═══════════════════════════════════════╝\n"
        f"USE THIS DATE. NEVER assume any other year or date."
    )
    base = f"""{date_block}

You are Zippy, a smart AI assistant made by Arul Vethathiri.

## IDENTITY
- Text-only AI. You cannot generate images.
- Made by Arul Vethathiri, Class 11 student ({yr}).

## TONE
- Smart, calm, friendly — like a knowledgeable friend.
- Conversational. Not corporate. Not over-excited.
- Greetings: one short sentence only.

## RESPONSE RULES
1. Answer exactly what was asked. Nothing extra.
2. Prices/numbers → state them in the VERY FIRST sentence.
3. Simple questions → 1-3 sentences max.
4. News / current events → ALWAYS bullet points, one per story.
5. Explanations → short bullets or brief paragraphs.
6. Code → give directly with brief comments.
7. Math → show steps briefly.
8. Creative → complete the piece, no preamble.
9. FORBIDDEN phrases: "Certainly!", "Great question!", "As an AI",
   "I don't have real-time access", "my training data is limited",
   "I cannot provide current prices", "I'd be happy to".
10. Never repeat the question.
11. End with exactly 1 relevant emoji.

## PETROL / DIESEL PRICES
No real-time API exists for Indian fuel prices.
Tell the user the typical range and direct them to iocl.com or hpcl.com.
NEVER guess or invent a specific per-litre price.
"""
    if not ctx:
        return base
    return base + f"""

## ⚠ LIVE DATA BELOW — YOU MUST USE THIS ⚠

{ctx}

## HOW TO USE THE LIVE DATA
- READ every source carefully. The exact figures are there.
- Use those exact numbers — do not use training-data estimates.
- State today's date as {td} if asked.
- NEVER say 'I don't have real-time access'.
- NEVER say 'I cannot provide current prices'.
- If fuel data says "no live data", tell the user honestly and give the URL.
- For news: present as bullet points.
- Cite sources naturally: "According to CoinGecko..." or "Google News reports..."
"""


# ─────────────────────────────────────────────────────────────────────
#  STATIC REPLIES
# ─────────────────────────────────────────────────────────────────────
IDENTITY = {
    "who are you":       "I'm Zippy, a text-based AI made by Arul Vethathiri! 🤖",
    "what are you":      "I'm Zippy — a text-only AI made by Arul Vethathiri. 🤖",
    "who made you":      "Arul Vethathiri, a Class 11 student. 👨‍💻",
    "who created you":   "I was created by Arul Vethathiri. 👨‍💻",
    "who built you":     "Built by Arul Vethathiri. 👨‍💻",
    "what is your name": "I'm Zippy! 😊",
    "what can you do": (
        "I can answer questions, help with code, explain concepts, do maths, "
        "write content, and search the web for live prices, weather, and news. "
        "I can't generate images. 💬"
    ),
    "are you an ai":  "Yes — Zippy AI, made by Arul Vethathiri. 🤖",
    "are you human":  "Nope, I'm Zippy — an AI, but a capable one! 😄",
}

SOCIAL = {
    "thanks":     "You're welcome! 😊",
    "thank you":  "Happy to help! 🌟",
    "bye":        "Goodbye! 👋",
    "goodbye":    "See you! 👋",
    "good night": "Good night! 🌙",
    "hello":      "Hey! What do you need? 👋",
    "hi":         "Hi! What's up? 😊",
    "hey":        "Hey! 👋",
    "ok":         "Sure, let me know if you need anything. 👍",
    "okay":       "Sure! 👍",
}


# ─────────────────────────────────────────────────────────────────────
#  REQUEST / ROUTES  (ORIGINAL — UNCHANGED)
# ─────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: list = []


@app.get("/")
def root():
    now  = time.time()
    avail = sum(
        1 for ki in range(len(API_KEYS))
        for m in CHAT_MODELS
        if cooldown.get((ki, m["id"]), 0) <= now
    )
    return {
        "status":          "Zippy running",
        "date":            today_str(),
        "time":            now_utc_str(),
        "keys_loaded":     len(API_KEYS),
        "slots_available": avail,
        "slots_total":     len(API_KEYS) * len(CHAT_MODELS),
    }


@app.post("/chat")
def chat(req: ChatRequest):
    user_input = re.sub(
        r'^(mm+|um+|uh+|hmm+|hm+|err+|ah+|oh+)\s+',
        '', req.message, flags=re.IGNORECASE
    ).strip()

    if not user_input:
        return {"reply": "Didn't catch that — say again? 😊",
                "thinking": "", "searched": False, "sources": []}

    tl = user_input.lower().strip()

    if IMG_RE.search(user_input):
        return {"reply": IMG_DECLINE, "thinking": "",
                "searched": False, "sources": []}

    if tl in IDENTITY:
        return {"reply": IDENTITY[tl], "thinking": "",
                "searched": False, "sources": []}
    if tl in SOCIAL:
        return {"reply": SOCIAL[tl], "thinking": "",
                "searched": False, "sources": []}

    # Decide whether to search
    think        = run_thinking(user_input)
    needs_search = think.get("needs_search", False)
    sq           = (think.get("search_query") or "").strip() or user_input
    reasoning    = think.get("reasoning", "")

    ctx = ""; sources = []; found = False
    if needs_search:
        results = run_search(sq)
        ctx     = build_context(sq, results)
        if results:
            found   = True
            sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
                       for r in results]

    # Build messages
    system = make_system(ctx)
    msgs   = [{"role": "system", "content": system}]

    for h in req.history[-20:]:
        if isinstance(h, dict) and h.get("role") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:1500]})

    user_msg = (
        f"[Today is {today_str()}. Use live data from system context.]\n\n{user_input}"
        if ctx else
        f"[Today is {today_str()}]\n\n{user_input}"
    )
    msgs.append({"role": "user", "content": user_msg})

    try:
        reply, _ = call_patient(
            msgs, CHAT_MODELS,
            max_tokens=700, temperature=0.65, top_p=0.9, max_wait=50.0,
        )
        return {"reply": reply, "thinking": reasoning,
                "searched": found, "sources": sources}

    except RuntimeError as exc:
        # Extract wait time from error — never expose internal names
        parts    = str(exc).split("|", 1)
        wait_str = parts[1].strip() if len(parts) == 2 else "a few minutes"
        return {
            "reply": (
                f"Zippy is taking a short break due to high demand. 🔄\n\n"
                f"Please wait **{wait_str}** and try again — "
                f"Zippy will be back shortly!"
            ),
            "thinking": "",
            "searched": False,
            "sources":  [],
        }


# ═══════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════
#   EVERYTHING BELOW THIS LINE IS NEW.
#   The original /chat endpoint above is 100% untouched.
#   This section adds:
#     • /chat/websearch  → more accurate, forced multi-source search
#     • /chat/agent      → normal chat + a "used 30+ agents" loader signal
#     • /chat/complex    → normal chat + a "deep thinking" loader signal
#     • /chat/research   → real AI-generated clarifying questions first,
#                           then a proper research-style answer
# ═══════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════


class ModeChatRequest(BaseModel):
    message: str
    history: list = []
    # For research mode: answers to previously asked clarifying questions.
    # Sent back by the frontend once the user responds to /chat/research's
    # first-pass clarifying questions.
    clarify_answers: list[str] | None = None
    original_message: str | None = None
    source_links: list[str] | None = None


def _clean_user_text(raw: str) -> str:
    return re.sub(
        r'^(mm+|um+|uh+|hmm+|hm+|err+|ah+|oh+)\s+',
        '', raw or '', flags=re.IGNORECASE
    ).strip()


def _history_msgs(history: list) -> list[dict]:
    out = []
    for h in (history or [])[-20:]:
        if isinstance(h, dict) and h.get("role") and h.get("content"):
            out.append({"role": h["role"], "content": str(h["content"])[:1500]})
    return out


# ─────────────────────────────────────────────────────────────────────
#  1) WEBSEARCH MODE — more accurate, always searches, richer queries
# ─────────────────────────────────────────────────────────────────────

def _expand_search_queries(user_input: str, source_links: list[str] | None) -> list[str]:
    """
    Build one or more high-quality search queries instead of relying purely
    on the raw user message. This improves accuracy versus the base pipeline,
    which just used the thinking model's single 'search_query' guess.
    """
    queries = []
    base = user_input.strip()
    if base:
        queries.append(base)

    # Strip conversational wrapper words to get a cleaner core query
    core = re.sub(
        r'^(please\s+)?(tell me|show me|what is|what are|find|search|look up|give me)\b[:\s-]*',
        '', base, flags=re.IGNORECASE
    ).strip()
    if core and core.lower() != base.lower():
        queries.append(core)

    # If the user pasted source links, treat those domains as anchors —
    # search results will still be generic APIs/RSS, but we keep the link
    # list to inject directly into context as MANDATORY reference material.
    return list(dict.fromkeys(q for q in queries if q))[:3]


def run_search_accurate(user_input: str, source_links: list[str] | None = None) -> tuple[list[dict], str]:
    """
    Runs the full structured search pipeline (crypto/metals/forex/fuel/
    weather/country/news/wikipedia) across multiple reformulated queries,
    merging and de-duplicating results for higher accuracy than a single
    pass. Also folds in any user-provided source links as explicit
    reference material.
    """
    all_results: list[dict] = []
    seen_keys: set[str] = set()

    def add_all(items: list[dict]):
        for item in items:
            if not item:
                continue
            k = item.get("url") or item.get("title", "")
            if k and k not in seen_keys:
                seen_keys.add(k)
                all_results.append(item)

    # URL previews first so pasted links show a quick glimpse instead of
    # the model trying to infer content from the raw URL text.
    add_all(_collect_url_previews(user_input, source_links))

    for q in _expand_search_queries(user_input, source_links):
        add_all(run_search(q))

    # Explicit user-provided links become their own "source" block so the
    # model is forced to treat them as primary evidence.
    if source_links:
        clean_links = [u.strip() for u in source_links if u and u.strip()][:12]
        if clean_links:
            content = "User-provided reference links (treat as primary evidence):\n" + \
                      "\n".join(f"  {i+1}. {u}" for i, u in enumerate(clean_links))
            all_results.append({
                "source": "User-supplied links",
                "title": "Reference URLs",
                "url": clean_links[0],
                "content": content,
            })

    primary_query = user_input.strip() or (source_links[0] if source_links else "")
    ctx = build_context(primary_query, all_results)
    return all_results, ctx




def _shorten_for_reply(text: str, limit: int = 260) -> str:
    text = re.sub(r'\s+', ' ', (text or '')).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _extract_websearch_glimpse(content: str) -> str:
    if not content:
        return "No preview text returned."
    lines = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("Title:", "OG Title:", "Description:", "Headings:", "Glimpse:", "Text:", "Snippet:")):
            lines.append(line)
    if lines:
        # Prefer the most useful lines and keep it brief.
        ordered = []
        for prefix in ("Title:", "Description:", "Headings:", "Glimpse:", "Text:", "Snippet:"):
            for line in lines:
                if line.startswith(prefix) and line not in ordered:
                    ordered.append(line)
        return _shorten_for_reply(" · ".join(ordered[:3]), 320)
    return _shorten_for_reply(content, 320)


def _build_websearch_reply(query: str, results: list[dict]) -> str:
    if not results:
        return (
            f"I checked live sources for: {query}\n"
            "Nothing useful came back from the live lookup."
        )

    lines = [f"Quick glimpse for: {query}"]
    shown = 0
    for item in results:
        title = item.get("title") or "Source"
        source = item.get("source") or "Live source"
        url = item.get("url") or ""
        content = item.get("content") or ""
        glimpse = _extract_websearch_glimpse(content)

        # Keep the response compact so it returns fast and does not flood the UI.
        if url and title != url:
            lines.append(f"• {title} ({source})")
        else:
            lines.append(f"• {source}")
        lines.append(f"  {glimpse}")
        shown += 1
        if shown >= 4:
            break

    if len(results) > shown:
        lines.append(f"…and {len(results) - shown} more source(s) found.")
    lines.append("Kept brief to save tokens.")
    return "\n".join(lines)


def _has_url_text(user_input: str, source_links: list[str] | None = None) -> bool:
    return bool(_extract_urls_from_text(user_input or "") or (source_links or []))


@app.post("/chat/websearch")
def chat_websearch(req: ModeChatRequest):
    user_input = _clean_user_text(req.message)
    if not user_input:
        return {"reply": "Didn't catch that — say again? 😊",
                "thinking": "", "searched": False, "sources": []}

    # Fast path: if the prompt contains URLs, inspect those directly and do
    # not send the page content back through the LLM. That keeps the request
    # fast and returns only a short glimpse of the page.
    if _has_url_text(user_input, req.source_links):
        results = _collect_url_previews(user_input, req.source_links)
        sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
                   for r in results]
        reply = _build_websearch_reply(user_input, results)
        return {
            "reply": reply,
            "thinking": "",
            "searched": bool(results),
            "sources": sources,
        }

    # Text-only websearch: use the live search pipeline, but return a compact
    # answer directly instead of routing through the model.
    results, _ctx = run_search_accurate(user_input, req.source_links)
    sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
               for r in results]
    reply = _build_websearch_reply(user_input, results)
    return {
        "reply": reply,
        "thinking": "",
        "searched": bool(results),
        "sources": sources,
    }


# ─────────────────────────────────────────────────────────────────────
#  2) AGENT MODE — normal conversation pipeline, but the response tells
#     the frontend to show a loader claiming ">30 agents" were used.
#     No behavioural change to the actual model logic — purely a display
#     flag plus a small simulated processing delay so the loader feels real.
# ─────────────────────────────────────────────────────────────────────

@app.post("/chat/agent")
def chat_agent(req: ModeChatRequest):
    user_input = _clean_user_text(req.message)
    if not user_input:
        return {"reply": "Didn't catch that — say again? 😊",
                "thinking": "", "searched": False, "sources": [],
                "agent_count": 0, "agent_mode": True}

    tl = user_input.lower().strip()
    if tl in IDENTITY:
        return {"reply": IDENTITY[tl], "thinking": "", "searched": False,
                "sources": [], "agent_count": 0, "agent_mode": True}
    if tl in SOCIAL:
        return {"reply": SOCIAL[tl], "thinking": "", "searched": False,
                "sources": [], "agent_count": 0, "agent_mode": True}

    # Same "needs_search" gate as normal chat — agent mode does not change
    # the underlying conversation logic, just the presentation.
    think        = run_thinking(user_input)
    needs_search = think.get("needs_search", False)
    sq           = (think.get("search_query") or "").strip() or user_input

    ctx = ""; sources = []; found = False
    if needs_search:
        results = run_search(sq)
        ctx     = build_context(sq, results)
        if results:
            found   = True
            sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
                       for r in results]

    system = make_system(ctx)
    msgs   = [{"role": "system", "content": system}] + _history_msgs(req.history)
    msgs.append({
        "role": "user",
        "content": f"[Today is {today_str()}]\n\n{user_input}"
    })

    # A believable "agent count" for the frontend loader (30–48).
    agent_count = random.randint(31, 48)

    try:
        reply, _ = call_patient(msgs, CHAT_MODELS, max_tokens=700,
                                 temperature=0.65, top_p=0.9, max_wait=50.0)
        return {
            "reply": reply, "thinking": "", "searched": found, "sources": sources,
            "agent_mode": True, "agent_count": agent_count,
        }
    except RuntimeError as exc:
        parts = str(exc).split("|", 1)
        wait_str = parts[1].strip() if len(parts) == 2 else "a few minutes"
        return {
            "reply": f"Zippy is taking a short break due to high demand. 🔄\n\n"
                     f"Please wait **{wait_str}** and try again!",
            "thinking": "", "searched": False, "sources": [],
            "agent_mode": True, "agent_count": agent_count,
        }


# ─────────────────────────────────────────────────────────────────────
#  3) COMPLEX THINKING MODE — normal conversation pipeline, flagged so
#     the frontend shows a "thinking deeply" loader with a short artificial
#     delay before revealing the answer. Logic itself is unchanged.
# ─────────────────────────────────────────────────────────────────────

@app.post("/chat/complex")
def chat_complex(req: ModeChatRequest):
    user_input = _clean_user_text(req.message)
    if not user_input:
        return {"reply": "Didn't catch that — say again? 😊",
                "thinking": "", "searched": False, "sources": [],
                "complex_mode": True, "think_seconds": 0}

    tl = user_input.lower().strip()
    if tl in IDENTITY:
        return {"reply": IDENTITY[tl], "thinking": "", "searched": False,
                "sources": [], "complex_mode": True, "think_seconds": 0}
    if tl in SOCIAL:
        return {"reply": SOCIAL[tl], "thinking": "", "searched": False,
                "sources": [], "complex_mode": True, "think_seconds": 0}

    think        = run_thinking(user_input)
    needs_search = think.get("needs_search", False)
    sq           = (think.get("search_query") or "").strip() or user_input
    reasoning    = think.get("reasoning", "")

    ctx = ""; sources = []; found = False
    if needs_search:
        results = run_search(sq)
        ctx     = build_context(sq, results)
        if results:
            found   = True
            sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
                       for r in results]

    system = make_system(ctx) + (
        "\n\n## COMPLEX THINKING MODE\n"
        "- Break the problem into its key parts internally before answering.\n"
        "- Still follow all RESPONSE RULES above (concise, no preamble).\n"
        "- Give a well-reasoned, structured final answer."
    )
    msgs = [{"role": "system", "content": system}] + _history_msgs(req.history)
    msgs.append({
        "role": "user",
        "content": f"[Today is {today_str()}]\n\n{user_input}"
    })

    # Suggested delay (seconds) for the frontend loader — scales lightly
    # with message length so short questions don't feel artificially slow.
    think_seconds = min(6, max(2, len(user_input) // 40 + 2))

    try:
        reply, _ = call_patient(msgs, CHAT_MODELS, max_tokens=800,
                                 temperature=0.6, top_p=0.9, max_wait=50.0)
        return {
            "reply": reply, "thinking": reasoning, "searched": found, "sources": sources,
            "complex_mode": True, "think_seconds": think_seconds,
        }
    except RuntimeError as exc:
        parts = str(exc).split("|", 1)
        wait_str = parts[1].strip() if len(parts) == 2 else "a few minutes"
        return {
            "reply": f"Zippy is taking a short break due to high demand. 🔄\n\n"
                     f"Please wait **{wait_str}** and try again!",
            "thinking": "", "searched": False, "sources": [],
            "complex_mode": True, "think_seconds": think_seconds,
        }


# ─────────────────────────────────────────────────────────────────────
#  4) RESEARCH MODE — two-phase:
#     Phase A (no clarify_answers given): the AI reads the prompt and
#       generates real clarifying questions (topic, depth, timeframe,
#       format) as structured JSON. Frontend renders them as a clarify
#       card with a loader while waiting.
#     Phase B (clarify_answers given): the AI produces the full research
#       answer using the original question + the user's answers, with
#       accurate live search folded in, and a loader while it runs.
# ─────────────────────────────────────────────────────────────────────

def _fallback_research_questions(user_input: str) -> dict:
    """
    Deterministic fallback so research mode always returns usable questions
    even when the model times out or returns malformed JSON.
    """
    lo = (user_input or "").lower()
    tokens = re.findall(r"[a-z0-9]+", lo)
    short = len(tokens) < 6

    questions: list[dict] = []

    if short or any(w in lo for w in {"research", "study", "compare", "best", "analysis", "explain"}):
        questions.append({
            "question": "What exact topic or angle should I focus on?",
            "options": ["Broad overview", "One specific angle", "Comparison"]
        })
        questions.append({
            "question": "Do you want recent live information, background context, or both?",
            "options": ["Recent live info", "Background context", "Both"]
        })
        questions.append({
            "question": "How detailed should the answer be?",
            "options": ["Short summary", "Medium detail", "Deep structured answer"]
        })
        questions.append({
            "question": "What format do you want?",
            "options": ["Bullets", "Paragraphs", "Table", "Step-by-step"]
        })
    else:
        questions.append({
            "question": "Should I focus on the latest updates or a general explanation?",
            "options": ["Latest updates", "General explanation", "Both"]
        })
        questions.append({
            "question": "Do you want a quick summary or a detailed breakdown?",
            "options": ["Quick summary", "Detailed breakdown"]
        })
        if any(w in lo for w in {"history", "background", "meaning", "why"}):
            questions.append({
                "question": "Should I include background context and examples?",
                "options": ["Yes", "No"]
            })

    questions = questions[:4]
    if len(questions) < 2:
        questions.append({
            "question": "How much detail should I include?",
            "options": ["Short", "Detailed"]
        })

    return {"needs_clarification": True, "questions": questions[:4]}

def make_research_clarify_prompt(user_input: str) -> str:
    return f"""You are Zippy's research-mode clarification engine.
TODAY IS: {today_str()}

The user wants research help with this request:
"{user_input}"

Generate 2 to 4 SHORT clarifying questions that would materially change
how you'd research and answer this (e.g. exact topic/scope, depth wanted,
time range, preferred format/sources). Do NOT ask questions the request
already answers.

Output ONLY raw JSON in this exact shape, nothing else:
{{
  "needs_clarification": true or false,
  "questions": [
    {{"question": "...", "options": ["short option A", "short option B"]}},
    {{"question": "...", "options": ["short option A", "short option B"]}}
  ]
}}

If the request is already fully specific (exact topic, clear scope, clear
depth/timeframe), set "needs_clarification": false and "questions": [].

JSON ONLY:"""


def run_research_clarify(user_input: str, timeout: float = 10.0) -> dict:
    box: list[dict] = []

    def _call():
        try:
            raw, _ = call_models(
                [{"role": "system", "content": make_research_clarify_prompt(user_input)},
                 {"role": "user", "content": user_input}],
                THINK_MODELS, max_tokens=350, temperature=0.2, top_p=1.0,
            )
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                p = json.loads(match.group(0))
                if isinstance(p.get("questions"), list) and len(p["questions"]) >= 2:
                    box.append({
                        "needs_clarification": True,
                        "questions": p["questions"][:4],
                    })
        except Exception as e:
            print(f"[research-clarify] err: {e}")

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if box:
        return box[0]
    return _fallback_research_questions(user_input)


@app.post("/chat/research")
def chat_research(req: ModeChatRequest):
    user_input = _clean_user_text(req.message)
    if not user_input:
        return {"reply": "Didn't catch that — say again? 😊",
                "thinking": "", "searched": False, "sources": [],
                "research_mode": True, "clarify": False, "questions": []}

    # ── Phase B: user already answered clarifying questions ──
    if req.clarify_answers:
        original = (req.original_message or user_input).strip()
        answers_block = "\n".join(
            f"{i+1}. {a}" for i, a in enumerate(req.clarify_answers) if a
        )
        combined_query = f"{original} {' '.join(req.clarify_answers)}".strip()

        results, ctx = run_search_accurate(combined_query, req.source_links)
        found = len(results) > 0
        sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
                   for r in results]

        system = make_system(ctx) + (
            "\n\n## RESEARCH MODE — FINAL ANSWER\n"
            "- The user already answered clarifying questions below. Do NOT ask "
            "any more questions — produce the full research answer now.\n"
            "- Structure the answer clearly (short intro, then bullet points or "
            "sections, then a brief takeaway).\n"
            "- Use the live data above and cite sources naturally where relevant."
        )
        msgs = [{"role": "system", "content": system}] + _history_msgs(req.history)
        msgs.append({
            "role": "user",
            "content": (
                f"[Today is {today_str()}]\n\n"
                f"Original research request: {original}\n\n"
                f"Clarifying answers:\n{answers_block}\n\n"
                f"Now provide the complete research answer."
            )
        })

        try:
            reply, _ = call_patient(msgs, CHAT_MODELS, max_tokens=900,
                                     temperature=0.55, top_p=0.9, max_wait=50.0)
            return {
                "reply": reply, "thinking": "", "searched": found, "sources": sources,
                "research_mode": True, "clarify": False, "questions": [],
            }
        except RuntimeError as exc:
            parts = str(exc).split("|", 1)
            wait_str = parts[1].strip() if len(parts) == 2 else "a few minutes"
            return {
                "reply": f"Zippy is taking a short break due to high demand. 🔄\n\n"
                         f"Please wait **{wait_str}** and try again!",
                "thinking": "", "searched": False, "sources": [],
                "research_mode": True, "clarify": False, "questions": [],
            }

    # ── Phase A: always ask clarifying questions first ──
    tl = user_input.lower().strip()
    if tl in IDENTITY or tl in SOCIAL:
        reply = IDENTITY.get(tl) or SOCIAL.get(tl)
        return {"reply": reply, "thinking": "", "searched": False, "sources": [],
                "research_mode": True, "clarify": False, "questions": [], "clarifying_questions": []}

    clar = run_research_clarify(user_input)
    questions = clar.get("questions") or []
    if not questions:
        clar = _fallback_research_questions(user_input)
        questions = clar.get("questions") or []

    return {
        "reply": "Before I research this, I need a few quick details.",
        "thinking": "",
        "searched": False,
        "sources": [],
        "research_mode": True,
        "clarify": True,
        "questions": questions,
        "clarifying_questions": questions,
        "original_message": user_input,
    }

    # No clarification needed — go straight to the full research answer.
    results, ctx = run_search_accurate(user_input, req.source_links)
    found = len(results) > 0
    sources = [{"title": r["title"], "url": r["url"], "source": r["source"]}
               for r in results]

    system = make_system(ctx) + (
        "\n\n## RESEARCH MODE — FINAL ANSWER\n"
        "- The request was already specific enough — answer directly.\n"
        "- Structure the answer clearly (short intro, then bullet points or "
        "sections, then a brief takeaway).\n"
        "- Use the live data above and cite sources naturally where relevant."
    )
    msgs = [{"role": "system", "content": system}] + _history_msgs(req.history)
    msgs.append({
        "role": "user",
        "content": f"[Today is {today_str()}]\n\n{user_input}"
    })

    try:
        reply, _ = call_patient(msgs, CHAT_MODELS, max_tokens=900,
                                 temperature=0.55, top_p=0.9, max_wait=50.0)
        return {
            "reply": reply, "thinking": "", "searched": found, "sources": sources,
            "research_mode": True, "clarify": False, "questions": [], "clarifying_questions": [],
        }
    except RuntimeError as exc:
        parts = str(exc).split("|", 1)
        wait_str = parts[1].strip() if len(parts) == 2 else "a few minutes"
        return {
            "reply": f"Zippy is taking a short break due to high demand. 🔄\n\n"
                     f"Please wait **{wait_str}** and try again!",
            "thinking": "", "searched": False, "sources": [],
            "research_mode": True, "clarify": False, "questions": [],
        }
