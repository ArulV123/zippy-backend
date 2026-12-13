"""
Zippy AI backend (FastAPI) — made by Arul Vethathiri

100% FREE. Works with NO keys at all: it uses public AI services that need no key and
no account. Your users never sign in anywhere. Keys are optional and only add speed.

PUBLIC (no key, no account) — ON by default
  Chat:   OVHcloud AI Endpoints (anonymous tier), Kilo Gateway free models, BlockRun free
          models, Pollinations text, LLM7, AI Horde (always-on last resort)
  Photos: Kilo free router, BlockRun, Pollinations (+ on-device OCR in the app as backup)
  Images: Hugging Face Spaces (FLUX / SD 3.5), Pollinations, AI Horde
  Turn one off with USE_OVH=0, USE_KILO=0, USE_BLOCKRUN=0, USE_POLLINATIONS_TEXT=0,
  USE_LLM7=0, ALLOW_POLLINATIONS=0 (images).
  Public services limit each server IP, so Zippy rotates across them automatically.

OPTIONAL free keys (Render → Environment). Each may have extras: NAME_1 … NAME_4.
    GROQ_API_KEY (your current one, tried first) · GEMINI_API_KEY · OPENROUTER_API_KEY ·
    CEREBRAS_API_KEY · MISTRAL_API_KEY · GITHUB_MODELS_TOKEN · SAMBANOVA_API_KEY · HF_TOKEN ·
    CF_ACCOUNT_ID + CF_API_TOKEN (Cloudflare: fastest free images)
  Images: HF_SPACES (comma list of Spaces), AIHORDE_API_KEY (default 0000000000)
  Text reading (OCR): OCR_SPACE_API_KEY — free by email at ocr.space/ocrapi (25,000/month).
    Without it the public demo key is used, which only allows a few requests every 10 minutes.

Render start command:  uvicorn main:app --host 0.0.0.0 --port $PORT

Endpoints used by the app: /chat, /tts, /ocr, /image, /mindmap, /flowchart, /timetable, /podcast (notes → a two-host script
that the page reads with the male and the female voice).
"""

from fastapi import FastAPI, Response, HTTPException, Request
from fastapi.responses import StreamingResponse
from collections import OrderedDict
import asyncio
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutTimeout
from contextlib import asynccontextmanager
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone, timedelta
from urllib.parse import quote, urlparse
import xml.etree.ElementTree as ET
import requests
import os, re, json, time, math, random, base64, uuid, threading

# ─────────────────────────────────────────────────────────────────────
#  DATE HELPERS  (India time — most users are in IST)
# ─────────────────────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))

def _now() -> datetime:            return datetime.now(IST)
def today_str() -> str:            return _now().strftime("%A, %d %B %Y")
def now_str() -> str:              return _now().strftime("%d %b %Y %H:%M IST")
def current_year() -> int:         return _now().year


# ─────────────────────────────────────────────────────────────────────
#  HTTP — one pooled session, reused everywhere (much faster than new
#  connections per request)
# ─────────────────────────────────────────────────────────────────────
BASE_H = {"User-Agent": "Mozilla/5.0 (compatible; ZippyAI/3.0)",
          "Accept": "application/json, text/html, */*"}
HTTP = requests.Session()
HTTP.headers.update(BASE_H)
_adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=64, max_retries=0)
HTTP.mount("https://", _adapter)
HTTP.mount("http://", _adapter)

EXEC      = ThreadPoolExecutor(max_workers=16)   # search sources
FEED_EXEC = ThreadPoolExecutor(max_workers=8)    # RSS feeds (separate pool → no deadlock)


# ─────────────────────────────────────────────────────────────────────
#  FREE AI PROVIDERS
#  Every provider below has a permanent free tier. Add any keys you have
#  in Render → Environment; providers without a key are skipped. Zippy
#  tries them in order and silently moves on when one is busy. If ALL
#  are busy it falls back to AI Horde (free, no key at all).
#  Several keys per provider are allowed: NAME, NAME_1 … NAME_4.
# ─────────────────────────────────────────────────────────────────────
def _env_list(name: str, default: list[str]) -> list[str]:
    v = [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]
    return v or default

def _keys(*names: str) -> list[str]:
    out: list[str] = []
    for n in names:
        for suf in ("", "_1", "_2", "_3", "_4"):
            v = os.environ.get(n + suf, "").strip()
            if v and v not in out: out.append(v)
    return out

class Provider:
    def __init__(self, name, base, keys, seeds, discover=None, headers=None, limit=4, chat_path="/chat/completions",
                 keyless=False):
        self.name, self.base = name, base.rstrip("/")
        self.keyless = keyless
        self.keys = keys if keys else ([""] if keyless else [])   # "" = public, no key at all
        self.models = {r: list(seeds.get(r, [])) for r in ("chat", "fast", "vision")}
        self.discover, self.headers, self.limit, self.chat_path = discover, headers or {}, limit, chat_path

def _auth(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}

def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip() not in ("0", "false", "no", "off")

CF_ACC = os.environ.get("CF_ACCOUNT_ID", "").strip()
_ALL_PROVIDERS = [
    Provider("groq", "https://api.groq.com/openai/v1", _keys("GROQ_API_KEY", "GROQ_KEY"),
             {"chat": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "qwen/qwen3.6-27b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"],
              "fast": ["llama-3.1-8b-instant", "openai/gpt-oss-20b"],
              "vision": ["qwen/qwen3.8-27b", "meta-llama/llama-4-maverick-17b-128e-instruct"]}, discover="openai"),
    # ── PUBLIC, NO KEY, NO ACCOUNT (limits are per server IP, so Zippy rotates across many models) ──
    Provider("ovhcloud", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
             _keys("OVH_AI_ENDPOINTS_ACCESS_TOKEN") if _on("USE_OVH") else [],
             {"chat": ["gpt-oss-120b", "Qwen3-32B", "Meta-Llama-3_3-70B-Instruct", "Mistral-Small-3.2-24B-Instruct-2506",
                       "gpt-oss-20b"], "fast": ["gpt-oss-20b", "Mistral-Small-3.2-24B-Instruct-2506"]},
             discover="openai", limit=8, keyless=_on("USE_OVH")),
    Provider("kilo", "https://ai-gateway.kilo.ai/api/v1", _keys("KILO_API_KEY") if _on("USE_KILO") else [],
             {"chat": [], "fast": [], "vision": []}, discover="free", limit=5, keyless=_on("USE_KILO"),
             headers={"HTTP-Referer": "https://zippy-ai.app", "X-Title": "Zippy AI"}),
    Provider("cerebras", "https://api.cerebras.ai/v1", _keys("CEREBRAS_API_KEY"),
             {"chat": ["gpt-oss-120b", "qwen-3-235b-a22b-instruct-2507", "llama-3.3-70b"], "fast": ["llama3.1-8b"]},
             discover="openai"),
    Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", _keys("GEMINI_API_KEY", "GOOGLE_API_KEY"),
             {"chat": ["gemini-2.5-flash", "gemini-2.0-flash"], "fast": ["gemini-2.5-flash-lite", "gemini-2.0-flash-lite"],
              "vision": ["gemini-2.5-flash", "gemini-2.0-flash"]}, discover="openai"),
    Provider("openrouter", "https://openrouter.ai/api/v1", _keys("OPENROUTER_API_KEY"),
             {"chat": ["openrouter/free"], "fast": ["openrouter/free"], "vision": ["openrouter/free"]},
             discover="openrouter", headers={"HTTP-Referer": "https://zippy-ai.app", "X-Title": "Zippy AI"}),
    Provider("mistral", "https://api.mistral.ai/v1", _keys("MISTRAL_API_KEY"),
             {"chat": ["mistral-medium-latest", "mistral-small-latest"], "fast": ["mistral-small-latest"],
              "vision": ["mistral-medium-latest", "mistral-small-latest"]}, discover="openai"),
    Provider("github", "https://models.github.ai/inference", _keys("GITHUB_MODELS_TOKEN"),
             {"chat": ["openai/gpt-4.1-mini", "openai/gpt-4o-mini"], "fast": ["openai/gpt-4.1-nano"],
              "vision": ["openai/gpt-4.1-mini", "openai/gpt-4o-mini"]}),
    Provider("sambanova", "https://api.sambanova.ai/v1", _keys("SAMBANOVA_API_KEY"),
             {"chat": ["DeepSeek-V3.1", "Meta-Llama-3.3-70B-Instruct"], "fast": ["Meta-Llama-3.1-8B-Instruct"]},
             discover="openai"),
    Provider("blockrun", "https://blockrun.ai/api/v1", [], {"chat": ["nvidia/nemotron-3.5-lightning"],
             "fast": ["nvidia/nemotron-3.5-lightning"], "vision": []}, discover="free", limit=4, keyless=_on("USE_BLOCKRUN")),
    Provider("pollinations", "https://text.pollinations.ai", _keys("POLLINATIONS_API_KEY"),
             {"chat": ["openai"], "fast": ["openai"], "vision": ["openai"]}, chat_path="/openai",
             keyless=_on("USE_POLLINATIONS_TEXT")),
    Provider("llm7", "https://api.llm7.io/v1", _keys("LLM7_API_KEY") or (["unused"] if _on("USE_LLM7") else []),
             {"chat": ["gpt-4o-mini", "deepseek-v3-0324"], "fast": ["gpt-4o-mini"], "vision": ["gpt-4o-mini"]}),
    Provider("huggingface", "https://router.huggingface.co/v1", _keys("HF_TOKEN"),
             {"chat": ["openai/gpt-oss-120b", "Qwen/Qwen3-235B-A22B-Instruct-2507"], "fast": ["meta-llama/Llama-3.1-8B-Instruct"],
              "vision": ["Qwen/Qwen2.5-VL-72B-Instruct"]}, discover="openai"),
    # Last: Cloudflare's free daily allowance is shared with image generation.
    Provider("cloudflare", f"https://api.cloudflare.com/client/v4/accounts/{CF_ACC}/ai/v1",
             _keys("CF_API_TOKEN") if CF_ACC else [],
             {"chat": ["@cf/openai/gpt-oss-120b", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"],
              "fast": ["@cf/meta/llama-3.1-8b-instruct-fast"], "vision": ["@cf/meta/llama-4-scout-17b-16e-instruct"]}),
]
PROVIDERS = [p for p in _ALL_PROVIDERS if p.keys]
print(f"[providers] {', '.join(p.name + ('(public)' if p.keys == [''] else f'×{len(p.keys)}') for p in PROVIDERS)} + AI Horde")

# ── Model auto-discovery: models get retired all the time, so ask each provider ──
EXCLUDE_RE = re.compile(r'whisper|tts|guard|embed|moderation|imagen|veo|audio|transcri|rerank|orpheus|playai|'
                        r'safeguard|compound|allam|lyria|live|native|learnlm|aqa|ocr|image-|-image|search|realtime|'
                        r'robotics|computer-use|banana|diffusion|flux|sdxl|kontext|rank', re.I)
PREF = {
    "chat":   [r'gpt-oss-120b', r'qwen-?3', r'deepseek-(v3|chat)', r'gemini-(3|2\.5)[\w.-]*flash(?!-lite)',
               r'llama-?4-maverick', r'kimi|glm-4', r'llama-3\.3-70b', r'mistral-(large|medium)', r'gpt-4\.1(?!-nano)',
               r'gemini-2\.0-flash(?!-lite)', r'gpt-oss-20b', r'gemma-?3', r'llama', r'mistral'],
    "fast":   [r'8b-instant|llama-?3\.1-8b|llama3\.1-8b', r'flash-lite', r'gpt-oss-20b', r'mistral-small', r'nano|mini',
               r'gemma', r'scout', r'flash'],
    "vision": [r'qwen3\.8|qwen[\w.-]*vl', r'gemini-(3|2\.5)[\w.-]*flash(?!-lite)', r'maverick|scout', r'gemini',
               r'pixtral|mistral-(medium|small)', r'gpt-4\.1|gpt-4o', r'gemma-?3', r'vision|[-_]vl\b|llava'],
}

def _rank(ids: list[str], role: str, keep_unmatched: bool = False) -> list[str]:
    scored = []
    for i in ids:
        if EXCLUDE_RE.search(i): continue
        for n, pat in enumerate(PREF[role]):
            if re.search(pat, i, re.I): scored.append((n, i)); break
        else:
            if keep_unmatched or role == "chat": scored.append((len(PREF[role]), i))
    return [i for _, i in sorted(scored)]

def _discover(p: Provider):
    try:
        if p.discover == "free":
            data = HTTP.get(p.base + "/models", headers=_auth(p.keys[0]), timeout=20).json().get("data", [])
            def is_free(m):
                pr = m.get("pricing") or {}
                return (":free" in str(m.get("id", ""))) or (str(pr.get("prompt")) in ("0", "0.0") and str(pr.get("completion")) in ("0", "0.0")) \
                       or (not pr and p.name == "blockrun")
            fm = [m for m in data if m.get("id") and is_free(m)]
            if not fm: return
            ids = [m["id"] for m in fm]
            routers = [i for i in ids if re.search(r'router|auto', i, re.I)]
            vis = [m["id"] for m in fm if "image" in ((m.get("architecture") or {}).get("input_modalities") or [])
                   or re.search(r'omni|vl\b|vision', m["id"], re.I)]
            rest = [i for i in _rank(ids, "chat") if i not in routers]
            uniq = lambda xs: list(dict.fromkeys(xs))
            p.models["chat"] = uniq(routers + rest)[:p.limit]
            p.models["fast"] = uniq(routers + _rank(ids, "fast"))[:2]
            p.models["vision"] = uniq([i for i in routers if i in vis] + _rank(vis, "vision", keep_unmatched=True))[:3]
        elif p.discover == "openrouter":
            data = HTTP.get(p.base + "/models", timeout=20).json().get("data", [])
            def free(m):
                pr = m.get("pricing") or {}
                return str(m.get("id", "")).endswith(":free") or (str(pr.get("prompt")) in ("0", "0.0") and str(pr.get("completion")) in ("0", "0.0"))
            fm = [m for m in data if free(m) and m.get("id") != "openrouter/free"]
            ids = [m["id"] for m in fm]
            vis = [m["id"] for m in fm if "image" in ((m.get("architecture") or {}).get("input_modalities") or [])]
            p.models["chat"]   = ["openrouter/free"] + _rank(ids, "chat")[:p.limit]
            p.models["fast"]   = ["openrouter/free"] + _rank(ids, "fast")[:2]
            p.models["vision"] = ["openrouter/free"] + _rank(vis, "vision", keep_unmatched=True)[:2]
        elif p.discover == "openai":
            r = HTTP.get(p.base + "/models", headers=_auth(p.keys[0]), timeout=20)
            r.raise_for_status()
            data = r.json().get("data", [])
            ids = [re.sub(r'^models/', '', m["id"]) for m in data if m.get("id") and m.get("active", True) is not False]
            if not ids: return
            p.models["chat"] = _rank(ids, "chat")[:p.limit] or p.models["chat"]
            p.models["fast"] = _rank(ids, "fast")[:2] or p.models["fast"]
            p.models["vision"] = _rank(ids, "vision")[:2]
        else:
            return
        print(f"[discover] {p.name}: chat={p.models['chat']} vision={p.models['vision']}")
    except Exception as e:
        print(f"[discover] {p.name}: {e} (using built-in model list)")

def discover_all():
    list(EXEC.map(_discover, [p for p in PROVIDERS if p.discover]))


# ─────────────────────────────────────────────────────────────────────
#  COOLDOWNS — (provider, key#, model) → time when usable again
# ─────────────────────────────────────────────────────────────────────
cooldown: dict[tuple, float] = {}
key_dead: dict[tuple, float] = {}
no_vision: set[tuple] = set()

def _avail(pn, ki, mid) -> bool:
    now = time.time()
    return now >= cooldown.get((pn, ki, mid), 0) and now >= key_dead.get((pn, ki), 0)

def _cool(pn, ki, mid, sec):
    cooldown[(pn, ki, mid)] = time.time() + sec
    print(f"[rl] {pn}#{ki} / {mid} resting {sec:.0f}s")

def _model_gone(p: Provider, mid: str):
    for ki in range(len(p.keys)): cooldown[(p.name, ki, mid)] = time.time() + 6 * 3600
    print(f"[model] {p.name} / {mid} unavailable — skipped for 6h")

def _retry_after(r) -> float:
    h = r.headers.get("retry-after")
    if h:
        try: return min(3600.0, float(h) + 1)
        except ValueError: pass
    t = r.text
    m = re.search(r'(?:try again in|retry after)\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*([\d.]+)?s?', t, re.I)
    if m and any(m.groups()):
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0) + 2
    m = re.search(r'"retryDelay"\s*:\s*"(\d+)', t)
    if m: return float(m.group(1)) + 2
    return 60.0

def _soonest(role: str) -> float:
    now, waits = time.time(), []
    for p in PROVIDERS:
        for mid in p.models.get(role) or p.models["chat"]:
            for ki in range(len(p.keys)):
                waits.append(max(0.0, cooldown.get((p.name, ki, mid), 0) - now, key_dead.get((p.name, ki), 0) - now))
    return min(waits) if waits else 0.0

def fmt_wait(s: float) -> str:
    if s < 5:  return "a few seconds"
    if s < 90: return f"{math.ceil(s)} seconds"
    n = math.ceil(s / 60)
    return f"{n} minute{'s' if n != 1 else ''}"

THINK_TAG_RE = re.compile(r'<think>.*?</think>|^.*?</think>', re.S | re.I)

def clean_reply(text: str) -> str:
    """Remove hidden reasoning that some models print."""
    t = THINK_TAG_RE.sub('', text or '').strip()
    return "" if t.lower().startswith("<think>") else t

def _content(d: dict) -> str:
    c = ((d.get("choices") or [{}])[0].get("message") or {}).get("content")
    if isinstance(c, list):
        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""

# ── Limits the providers report (x-ratelimit-* headers): skip a model BEFORE calling it if the call can't fit ──
LIMITS: dict[tuple, dict] = {}
USAGE = {"date": "", "ai_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "saved_answers": 0,
         "skipped_calls": 0, "by_provider": {}}

def _dur(v) -> float:
    if not v: return 0.0
    m = re.fullmatch(r'\s*(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?\s*', str(v))
    if not m:
        try: return float(v)
        except ValueError: return 0.0
    h, mi, se, ms = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0) + float(ms or 0) / 1000

def _first_hdr(hdr, *names):
    for n in names:
        v = hdr.get(n)
        if v not in (None, ""): return v
    return None

def _int_or_none(v):
    try: return int(float(v)) if v not in (None, "") else None
    except (TypeError, ValueError): return None

def _reset_secs(v) -> float:
    """Reset headers come as '2m59.5s', '7.66s', seconds, or an epoch time in s / ms (OpenRouter)."""
    if v in (None, ""): return 0.0
    try:
        f = float(v)
        if f > 1e12: return max(0.0, f / 1000 - time.time())           # epoch milliseconds
        if f > 1e9:  return max(0.0, f - time.time())                   # epoch seconds
        return f
    except (TypeError, ValueError):
        return _dur(v)

def _note_limits(pn: str, ki: int, mid: str, hdr) -> None:
    """Keep exactly what the provider reports. Groq / GitHub / most OpenAI-style APIs send
    x-ratelimit-*-requests / -tokens; Cerebras adds -requests-day / -tokens-minute; Mistral sends
    -tokens-minute / -tokens-month; OpenRouter sends plain x-ratelimit-limit / -remaining / -reset."""
    raw = {k.lower(): str(v) for k, v in hdr.items() if k.lower().startswith(("x-ratelimit", "ratelimit", "x-ratelimitbysize"))}
    if not raw: return
    rr = _first_hdr(raw, "x-ratelimit-remaining-requests-day", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-req-day",
                    "x-ratelimit-remaining")
    rl = _first_hdr(raw, "x-ratelimit-limit-requests-day", "x-ratelimit-limit-requests", "x-ratelimit-limit-req-day", "x-ratelimit-limit")
    rs = _first_hdr(raw, "x-ratelimit-reset-requests-day", "x-ratelimit-reset-requests", "x-ratelimit-reset")
    tr = _first_hdr(raw, "x-ratelimit-remaining-tokens-minute", "x-ratelimit-remaining-tokens")
    tl = _first_hdr(raw, "x-ratelimit-limit-tokens-minute", "x-ratelimit-limit-tokens")
    ts_ = _first_hdr(raw, "x-ratelimit-reset-tokens-minute", "x-ratelimit-reset-tokens")
    tm_left = _first_hdr(raw, "x-ratelimit-remaining-tokens-month", "x-ratelimit-remaining-tokens-day")
    tm_lim = _first_hdr(raw, "x-ratelimit-limit-tokens-month", "x-ratelimit-limit-tokens-day")
    now = time.time()
    d = {"ts": now, "raw": raw,
         "req_left": _int_or_none(rr), "req_limit": _int_or_none(rl),
         "req_reset": now + (_reset_secs(rs) or 600),
         "tok_left": _int_or_none(tr), "tok_limit": _int_or_none(tl),
         "tok_reset": now + (_reset_secs(ts_) or 60),
         "long_tok_left": _int_or_none(tm_left), "long_tok_limit": _int_or_none(tm_lim),
         "long_tok_period": "month" if "x-ratelimit-limit-tokens-month" in raw or "x-ratelimit-remaining-tokens-month" in raw else
                            ("day" if tm_left or tm_lim else "")}
    if all(d[k] is None for k in ("req_left", "tok_left", "long_tok_left")): return
    LIMITS[(pn, ki, mid)] = d
    if d["req_left"] is not None and d["req_left"] <= 0:                   # daily allowance used up
        cooldown[(pn, ki, mid)] = max(cooldown.get((pn, ki, mid), 0), d["req_reset"] or now + 600)

def _fits(pn: str, ki: int, mid: str, need_tokens: int) -> bool:
    d = LIMITS.get((pn, ki, mid))
    if not d or d["tok_left"] is None: return True
    now = time.time()
    if now >= d["tok_reset"]: return True                                 # the per-minute window has refilled
    return d["tok_left"] >= need_tokens

def _new_day() -> None:
    today = _now().strftime("%Y-%m-%d")
    if USAGE["date"] != today:
        USAGE.update(date=today, ai_calls=0, prompt_tokens=0, completion_tokens=0, saved_answers=0,
                     skipped_calls=0, by_provider={})

def _usage(pn: str, js: dict) -> None:
    _new_day()
    u = (js or {}).get("usage") or {}
    USAGE["ai_calls"] += 1
    USAGE["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    USAGE["completion_tokens"] += int(u.get("completion_tokens") or 0)
    USAGE["by_provider"][pn] = USAGE["by_provider"].get(pn, 0) + 1

def count_saved() -> None:
    _new_day(); USAGE["saved_answers"] += 1

MODEL_GONE_RE = re.compile(r'model[^\n]{0,90}?(not found|does not exist|decommission|not available|invalid|unknown|'
                           r'no longer|not supported|deprecated)|no endpoints found|not a valid model|model_not_found', re.I)


# ─────────────────────────────────────────────────────────────────────
#  CORE CALLER — tries every provider / model / key until one answers
# ─────────────────────────────────────────────────────────────────────
def llm(messages: list[dict], role: str = "chat", max_tokens: int = 1500, temperature: float = 0.65,
        top_p: float = 0.9, max_attempts: int = 40, budget: float = 100.0, json_mode: bool = False,
        reasoning: str = "") -> tuple[str, str]:
    t_end, attempts = time.time() + budget, 0
    need = len(json.dumps(messages, ensure_ascii=False)) // 3 + max_tokens      # rough token estimate
    for p in PROVIDERS:
        models = p.models.get(role) or ([] if role == "vision" else p.models["chat"])
        for mid in models:
            if role == "vision" and (p.name, mid) in no_vision: continue
            if all(time.time() < key_dead.get((p.name, k), 0) for k in range(len(p.keys))): break
            for ki, key in enumerate(p.keys):
                if not _avail(p.name, ki, mid): continue
                if not _fits(p.name, ki, mid, need):                       # would be refused (429) → don't even try
                    _new_day(); USAGE["skipped_calls"] += 1; continue
                left = t_end - time.time()
                if attempts >= max_attempts or left < 5: break
                attempts += 1
                body = {"model": mid, "messages": messages, "max_tokens": max_tokens,
                        "temperature": temperature, "top_p": top_p}
                if p.name == "groq" and "qwen" in mid: body["reasoning_format"] = "hidden"
                if p.name == "pollinations": body.pop("top_p", None); body["private"] = True
                if reasoning and p.name in ("groq", "cerebras", "openrouter") and "gpt-oss" in mid:
                    body["reasoning_effort"] = reasoning                  # think hard on very hard problems
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                    if p.name in ("groq", "cerebras") and "gpt-oss" in mid:
                        body["reasoning_effort"] = "low"          # don't spend the reply budget on thinking
                try:
                    r = HTTP.post(p.base + p.chat_path, json=body, timeout=min(60, left),
                                  headers={**_auth(key), **p.headers})
                except requests.Timeout:
                    _cool(p.name, ki, mid, 30); continue
                except requests.ConnectionError:
                    key_dead[(p.name, ki)] = time.time() + 60      # service unreachable — skip all its models
                    print(f"[down] {p.name} unreachable — skipping it for 60s"); break
                except Exception as e:
                    print(f"[err] {p.name} / {mid}: {type(e).__name__}"); _cool(p.name, ki, mid, 20); continue
                _note_limits(p.name, ki, mid, r.headers)
                if (json_mode or reasoning) and r.status_code == 400 and re.search(r'response_format|json|reasoning', r.text[:500], re.I):
                    body.pop("response_format", None); body.pop("reasoning_effort", None)   # model can't do JSON mode
                    try:
                        r = HTTP.post(p.base + p.chat_path, json=body, timeout=min(60, max(5, t_end - time.time())),
                                      headers={**_auth(key), **p.headers})
                    except Exception:
                        _cool(p.name, ki, mid, 20); continue
                if r.status_code == 200:
                    try:
                        js = r.json(); text = clean_reply(_content(js)); _usage(p.name, js)
                    except Exception: text = ""
                    if text:
                        print(f"[ok] {p.name}#{ki} / {mid}")
                        return text, f"{p.name}:{mid}"
                    _cool(p.name, ki, mid, 15); continue
                msg = r.text[:500]
                if r.status_code == 429:
                    _cool(p.name, ki, mid, _retry_after(r))
                elif r.status_code in (401, 403) and not MODEL_GONE_RE.search(msg):
                    key_dead[(p.name, ki)] = time.time() + (6 * 3600 if p.keyless and not key else 1800)
                    print(f"[auth] {p.name}#{ki} refused ({r.status_code}) — key resting 30 min")
                elif r.status_code in (400, 404, 422) and MODEL_GONE_RE.search(msg):
                    _model_gone(p, mid); break
                elif role == "vision" and r.status_code in (400, 415, 422) and re.search(r'image|vision|multimodal|modalit', msg, re.I):
                    no_vision.add((p.name, mid)); break
                elif r.status_code in (400, 413):
                    print(f"[input] {p.name} / {mid}: {msg[:150]}")      # our request was too big etc.
                else:
                    _cool(p.name, ki, mid, 20); print(f"[http {r.status_code}] {p.name} / {mid}")
    raise RuntimeError(f"QUOTA_EXCEEDED|{fmt_wait(_soonest(role))}")


# ── Keyless last resort: AI Horde text generation (community GPUs) ──
HORDE = "https://aihorde.net/api/v2"
HORDE_HDR = {"Client-Agent": "ZippyAI:3.1:by-Arul-Vethathiri"}
HORDE_KEY = os.environ.get("AIHORDE_API_KEY", "0000000000")

def horde_text(messages: list[dict], max_len: int = 400, timeout: float = 150) -> str | None:
    def txt(c):
        return c if isinstance(c, str) else " ".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
    sys_txt = "\n".join(txt(m["content"]) for m in messages if m["role"] == "system")[:1500]
    convo = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {txt(m['content'])}"
             for m in messages if m["role"] != "system"]
    body = "\n".join(convo)[-4500:]
    prompt = f"{sys_txt}\n\n{body}\nAssistant:"
    try:
        r = HTTP.post(f"{HORDE}/generate/text/async", timeout=20, headers={**HORDE_HDR, "apikey": HORDE_KEY},
                      json={"prompt": prompt, "trusted_workers": False, "slow_workers": True,
                            "params": {"max_length": max_len, "max_context_length": 2048, "temperature": 0.7,
                                       "stop_sequence": ["\nUser:", "\nuser:"]}})
        gid = r.json().get("id")
        if not gid: return None
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(3)
            s = HTTP.get(f"{HORDE}/generate/text/status/{gid}", headers=HORDE_HDR, timeout=15).json()
            if s.get("faulted") or s.get("is_possible") is False: return None
            if s.get("done"):
                gens = s.get("generations") or []
                out = clean_reply(gens[0].get("text", "")) if gens else ""
                out = re.split(r'\n(?:User|user):', out)[0].strip()
                print("[ok] horde text" if out else "[horde] empty")
                return out or None
        HTTP.delete(f"{HORDE}/generate/text/status/{gid}", headers=HORDE_HDR, timeout=10)
    except Exception as e:
        print(f"[horde text] {e}")
    return None


def llm_patient(messages, role="chat", max_tokens=1500, temperature=0.65, top_p=0.9, max_wait=40.0, json_mode=False, reasoning=""):
    """Never gives up easily: waits for a free slot, then falls back to keyless AI Horde."""
    try:
        return llm(messages, role, max_tokens, temperature, top_p, json_mode=json_mode, reasoning=reasoning)
    except RuntimeError as e:
        if "QUOTA_EXCEEDED" not in str(e): raise
    if role == "fast":                                  # small models busy → try the big ones before waiting
        try:
            return llm(messages, "chat", max_tokens, temperature, top_p, budget=60)
        except RuntimeError:
            pass
    soonest = _soonest(role)
    if PROVIDERS and 0 < soonest <= max_wait:
        print(f"[patient] all busy — waiting {soonest:.0f}s")
        time.sleep(soonest + 1)
        try:
            return llm(messages, role, max_tokens, temperature, top_p, budget=60)
        except RuntimeError:
            pass
    if role != "vision":
        out = horde_text(messages)
        if out: return out, "horde"
    raise RuntimeError(f"QUOTA_EXCEEDED|{fmt_wait(_soonest(role))}")


# ─────────────────────────────────────────────────────────────────────
#  APP
# ─────────────────────────────────────────────────────────────────────
def _warm_up():
    time.sleep(1)
    try:
        discover_all()
        llm([{"role": "user", "content": "hi"}], "fast", max_tokens=1)
        print("[warmup] ✓")
    except Exception as e:
        print(f"[warmup] {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    threading.Thread(target=_janitor, daemon=True).start()
    asyncio.get_running_loop().create_task(_tts_warm())          # voice list + one tiny phrase, so the first real voice is quick
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Voice"])


# ─────────────────────────────────────────────────────────────────────
#  SEARCH DECISION — cheap rules first, AI only when unsure
# ─────────────────────────────────────────────────────────────────────
LIVE_RE = re.compile(
    r'\b(news|latest|today|tonight|yesterday|tomorrow|this (week|month|year)|right now|currently|current|'
    r'breaking|headlines?|scores?|match|won|winner|results?|elections?|polls?|prices?|rates?|stocks?|'
    r'share price|sensex|nifty|markets?|weather|forecast|temperature|rain|humidity|bitcoin|btc|ethereum|crypto|'
    r'gold|silver|platinum|petrol|diesel|exchange rate|usd|inr|dollar|rupee|euro|'
    r'who is the|ceo of|president of|prime minister|chief minister|released?|launch(ed)?|update|'
    r'20(2[4-9]|3\d))\b', re.I)
NO_LIVE_RE = re.compile(
    r'^\s*(write|code|program|build|create a (function|program|script|class)|debug|fix|refactor|explain|define|'
    r'translate|solve|calculate|compute|summari[sz]e|paraphrase|rewrite|poem|story|essay|joke|riddle|'
    r'how (do|does|to)|what is the (meaning|definition|difference)|tell me a)\b', re.I)

def make_think_prompt() -> str:
    return f"""You decide if a question needs LIVE internet data. Today is {today_str()}.
Output ONLY JSON: {{"needs_search": true/false, "search_query": "short web query or empty", "reasoning": "one sentence"}}
Search for: prices, rates, weather, scores, news, elections, current office holders, new releases, anything from {current_year()-1}-{current_year()}.
No search for: chat, coding, maths, timeless science, history before {current_year()-2}, creative writing, definitions, grammar.
When unsure → search."""

def run_thinking(q: str, timeout: float = 7.0) -> dict:
    box: list[dict] = []
    def _call():
        try:
            raw, _ = llm([{"role": "system", "content": make_think_prompt()},
                          {"role": "user", "content": q[:600]}],
                         "fast", max_tokens=120, temperature=0.0, top_p=1.0, max_attempts=4, budget=8)
            m = re.search(r'\{.*\}', re.sub(r"```(?:json)?|```", "", raw), re.S)
            if m:
                p = json.loads(m.group(0))
                if isinstance(p.get("needs_search"), bool): box.append(p)
        except Exception as e:
            print(f"[think] {e}")
    t = threading.Thread(target=_call, daemon=True); t.start(); t.join(timeout)
    return box[0] if box else {"needs_search": False, "search_query": "", "reasoning": "Answered from knowledge."}

def decide_search(q: str, hint) -> dict:
    if CURRIC_RE.search(q):
        return {"needs_search": True, "search_query": curriculum_query(q),
                "reasoning": "Checked the newest textbook and syllabus online."}
    live, nolive = bool(LIVE_RE.search(q)), bool(NO_LIVE_RE.search(q))
    words = len(q.split())
    if nolive and not live:
        return {"needs_search": False, "search_query": "", "reasoning": "Answerable without live data."}
    if live or hint is True:          # decided by rules — no extra AI call, so no quota spent here
        return {"needs_search": True, "search_query": compact_query(q), "reasoning": "Needs current information."}
    return {"needs_search": False, "search_query": "", "reasoning": "Answered from knowledge."}

FILLER = {"please", "pls", "can", "could", "would", "you", "tell", "me", "give", "show", "what", "whats", "is", "are",
          "the", "a", "an", "about", "of", "for", "to", "do", "does", "i", "want", "know", "need", "kindly", "hey",
          "zippy", "explain", "describe", "find", "search", "look", "up", "and", "in", "on"}

def compact_query(q: str) -> str:
    """Short search-engine style query from a long chatty question (no AI needed)."""
    words = re.findall(r"[\w'+.%-]+", q)
    keep = [w for w in words if w.lower() not in FILLER] or words
    return " ".join(keep[:14])[:140]


# ─────────────────────────────────────────────────────────────────────
#  SEARCH SOURCES
# ─────────────────────────────────────────────────────────────────────
_fx: dict = {"rate": None, "ts": 0.0}

def get_usd_inr() -> float:
    if time.time() - _fx["ts"] < 300 and _fx["rate"]: return _fx["rate"]
    try:
        r = HTTP.get("https://open.er-api.com/v6/latest/USD", timeout=6); r.raise_for_status()
        rate = float(r.json()["rates"]["INR"]); _fx.update(rate=rate, ts=time.time()); return rate
    except Exception as e:
        print(f"[fx] {e}"); return _fx.get("rate") or 85.0

def _f(val, pre="$", dp=2) -> str:
    if not isinstance(val, (int, float)): return "N/A"
    return f"{pre}{val:,.{dp}f}" if abs(val) >= 0.01 else f"{pre}{val:.6f}"

# ── CRYPTO ────────────────────────────────────────────────────────────
CRYPTO_CG = {"bitcoin":"bitcoin","btc":"bitcoin","ethereum":"ethereum","eth":"ethereum","dogecoin":"dogecoin",
             "doge":"dogecoin","solana":"solana","sol":"solana","bnb":"binancecoin","xrp":"ripple","ripple":"ripple",
             "cardano":"cardano","ada":"cardano","litecoin":"litecoin","ltc":"litecoin","polkadot":"polkadot",
             "shib":"shiba-inu","shiba":"shiba-inu","tron":"tron","trx":"tron","avax":"avalanche-2",
             "avalanche":"avalanche-2","polygon":"matic-network","pepe":"pepe","toncoin":"the-open-network"}
CRYPTO_CC = {"bitcoin":"BTC","btc":"BTC","ethereum":"ETH","eth":"ETH","dogecoin":"DOGE","doge":"DOGE","solana":"SOL",
             "sol":"SOL","bnb":"BNB","xrp":"XRP","ripple":"XRP","cardano":"ADA","ada":"ADA","litecoin":"LTC",
             "ltc":"LTC","polkadot":"DOT","shib":"SHIB","shiba":"SHIB","tron":"TRX","trx":"TRX","avax":"AVAX",
             "avalanche":"AVAX","polygon":"MATIC","pepe":"PEPE"}

def _words(q: str) -> set[str]:
    return set(re.findall(r'[a-z]+', q.lower()))

def search_crypto(q: str):
    w = _words(q)
    cg = sorted({v for k, v in CRYPTO_CG.items() if k in w})
    cc = sorted({v for k, v in CRYPTO_CC.items() if k in w})
    if not cg: return None
    try:
        r = HTTP.get("https://api.coingecko.com/api/v3/simple/price",
                     params={"ids": ",".join(cg), "vs_currencies": "usd,inr", "include_24hr_change": "true",
                             "include_market_cap": "true", "include_24hr_vol": "true"}, timeout=7)
        r.raise_for_status(); data = r.json()
        if data:
            lines = []
            for cid, i in data.items():
                chg = i.get("usd_24h_change")
                lines.append(f"• {cid.capitalize()} — {now_str()}\n"
                             f"  Price: {_f(i.get('usd'))} USD / {_f(i.get('inr'), '₹')} INR\n"
                             f"  24h change: {f'{chg:+.2f}%' if chg is not None else 'N/A'}\n"
                             f"  Market cap: {_f(i.get('usd_market_cap'))}  |  24h volume: {_f(i.get('usd_24h_vol'))}")
            return {"source": "CoinGecko", "site": "coingecko.com", "title": "Live crypto prices",
                    "url": "https://www.coingecko.com", "content": "\n\n".join(lines)}
    except Exception as e:
        print(f"[crypto] CoinGecko: {e}")
    if cc:
        try:
            r = HTTP.get("https://min-api.cryptocompare.com/data/pricemultifull",
                         params={"fsyms": ",".join(cc), "tsyms": "USD,INR"}, timeout=7)
            r.raise_for_status(); raw = r.json().get("RAW", {})
            if raw:
                lines = [f"• {s} — {now_str()}\n  Price: {_f(m['USD'].get('PRICE'))} USD / "
                         f"{_f(m['INR'].get('PRICE'), '₹')} INR\n  24h change: "
                         f"{m['USD'].get('CHANGEPCT24HOUR', 0):+.2f}%" for s, m in raw.items()]
                return {"source": "CryptoCompare", "site": "cryptocompare.com", "title": "Live crypto prices",
                        "url": "https://www.cryptocompare.com", "content": "\n\n".join(lines)}
        except Exception as e:
            print(f"[crypto] CryptoCompare: {e}")
    return None

# ── METALS ────────────────────────────────────────────────────────────
METAL_SYM = {"gold": "XAU", "silver": "XAG", "platinum": "XPT", "palladium": "XPD"}

def _metal_spot(metal: str):
    try:   # gold-api.com — free, no key
        r = HTTP.get(f"https://api.gold-api.com/price/{METAL_SYM[metal]}", timeout=6); r.raise_for_status()
        p = r.json().get("price")
        if p: return float(p)
    except Exception as e:
        print(f"[metals] gold-api {metal}: {e}")
    try:
        r = HTTP.get("https://api.metals.live/v1/spot", timeout=6); r.raise_for_status()
        spot = r.json(); spot = spot[0] if isinstance(spot, list) and spot else spot
        if isinstance(spot, dict) and spot.get(metal): return float(spot[metal])
    except Exception as e:
        print(f"[metals] metals.live: {e}")
    return None

def search_metals(q: str):
    metals = [m for m in METAL_SYM if m in _words(q)]
    if not metals: return None
    usd_inr, TROY, lines = get_usd_inr(), 31.1035, []
    for metal in metals:
        oz = _metal_spot(metal)
        if oz is None: continue
        g = oz * usd_inr / TROY
        lines.append(f"• {metal.capitalize()} spot — {now_str()}\n"
                     f"  International: {_f(oz)} USD / troy oz\n"
                     f"  India (spot, before duty & GST): {_f(g, '₹')} per gram | {_f(g*10, '₹')} per 10 g | "
                     f"{_f(g*1000, '₹')} per kg\n"
                     f"  (Indian retail prices are higher: import duty + 3% GST + making charges.)\n"
                     f"  (USD/INR used: {usd_inr:.2f})")
    if not lines: return None
    return {"source": "gold-api.com + open.er-api.com", "site": "gold-api.com", "title": "Live metal prices",
            "url": "https://gold-api.com", "content": "\n\n".join(lines)}

# ── FOREX ─────────────────────────────────────────────────────────────
FX_NAMES = {"dollar":"USD","usd":"USD","rupee":"INR","rupees":"INR","inr":"INR","euro":"EUR","eur":"EUR",
            "pound":"GBP","gbp":"GBP","sterling":"GBP","yen":"JPY","jpy":"JPY","yuan":"CNY","cny":"CNY",
            "aud":"AUD","cad":"CAD","sgd":"SGD","aed":"AED","dirham":"AED","chf":"CHF","franc":"CHF",
            "riyal":"SAR","sar":"SAR","ringgit":"MYR","myr":"MYR"}
FX_TRIGGER = {"forex","exchange","currency","conversion","convert"} | set(FX_NAMES)

def search_forex(q: str):
    w = re.findall(r'[a-z]+', q.lower())
    if not FX_TRIGGER & set(w): return None
    if "gold" in w or "silver" in w or any(c in w for c in CRYPTO_CG): return None
    codes = [FX_NAMES[x] for x in w if x in FX_NAMES]
    frm = codes[0] if codes else "USD"
    to  = next((c for c in codes[1:] if c != frm), "INR" if frm != "INR" else "USD")
    try:
        r = HTTP.get(f"https://open.er-api.com/v6/latest/{frm}", timeout=6); r.raise_for_status()
        d = r.json(); rates = d.get("rates", {})
        show = [to] + [c for c in ["USD", "INR", "EUR", "GBP", "AED", "JPY"] if c not in (frm, to)][:4]
        lines = [f"Currency {frm} — updated {d.get('time_last_update_utc', now_str())}"]
        lines += [f"  1 {frm} = {rates[c]:,.4f} {c}" for c in show if rates.get(c)]
        return {"source": "Open Exchange Rates", "site": "open.er-api.com", "title": f"Exchange rate {frm}",
                "url": "https://www.exchangerate-api.com", "content": "\n".join(lines)}
    except Exception as e:
        print(f"[forex] {e}"); return None

# ── FUEL ──────────────────────────────────────────────────────────────
def search_fuel(q: str):
    if not {"petrol", "diesel", "fuel", "lpg", "cng", "gasoline"} & _words(q): return None
    return {"source": "Guidance (no live fuel API)", "site": "iocl.com", "title": "Petrol/Diesel prices",
            "url": "https://iocl.com/petrol-diesel-price",
            "content": "No real-time API exists for Indian city-wise fuel prices. Say so honestly, mention prices "
                       "differ by city, and point to iocl.com/petrol-diesel-price or the HPCL/BPCL apps. "
                       "DO NOT state a specific per-litre price as today's fact."}

# ── WEATHER (Open-Meteo, free/no key → wttr.in fallback) ──────────────
WX_WORDS = {"weather","temperature","forecast","humidity","rain","raining","wind","hot","cold","sunny","storm",
            "monsoon","umbrella","cyclone","snow","climate"}
WMO = {0:"Clear",1:"Mostly clear",2:"Partly cloudy",3:"Overcast",45:"Fog",48:"Fog",51:"Light drizzle",53:"Drizzle",
       55:"Heavy drizzle",61:"Light rain",63:"Rain",65:"Heavy rain",80:"Rain showers",81:"Rain showers",
       82:"Violent showers",95:"Thunderstorm",96:"Thunderstorm + hail",99:"Thunderstorm + hail",71:"Light snow",
       73:"Snow",75:"Heavy snow"}
_STOP = r'\b(today|tomorrow|now|currently|this|next|week|weekend|month|like|is|the|a|an|will|it|be|going|to|please)\b'

def _city(q: str):
    if not WX_WORDS & _words(q): return None
    for pat, flags in [(r'(?:weather|temperature|forecast|rain|humidity|climate)\s+(?:in|at|for|of|near)\s+([A-Za-z][A-Za-z .]{1,30})', re.I),
                       (r'\b(?:in|at|for)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)', 0),
                       (r'([A-Za-z][A-Za-z ]{1,24})\s+(?:weather|temperature|forecast)', re.I)]:
        m = re.search(pat, q, flags)
        if m:
            c = re.sub(_STOP, '', m.group(1), flags=re.I)
            c = re.sub(r'[^A-Za-z ]', ' ', c).strip()
            c = re.sub(r'\s+', ' ', c)
            if pat.startswith('([A-Za-z]'): c = c.split()[-1] if c.split() else ""
            if len(c) > 1: return c.title()
    return None

def _open_meteo(city: str):
    g = HTTP.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}, timeout=6).json()
    loc = (g.get("results") or [None])[0]
    if not loc: return None
    f = HTTP.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": loc["latitude"], "longitude": loc["longitude"], "timezone": "auto", "forecast_days": 7,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code,precipitation",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum"},
        timeout=7).json()
    c, d = f["current"], f["daily"]
    name = f"{loc['name']}, {loc.get('admin1', '')} {loc.get('country', '')}".replace(" ,", ",").strip()
    days = [f"  {d['time'][i]}: {WMO.get(d['weather_code'][i], 'Mixed')}, {d['temperature_2m_min'][i]:.0f}–"
            f"{d['temperature_2m_max'][i]:.0f}°C, chance of rain {d['precipitation_probability_max'][i] or 0}%, "
            f"rain {d['precipitation_sum'][i] or 0} mm" for i in range(len(d["time"]))]
    content = (f"Weather in {name} — {now_str()}\n"
               f"  Now: {WMO.get(c['weather_code'], 'Mixed')}, {c['temperature_2m']}°C (feels {c['apparent_temperature']}°C), "
               f"humidity {c['relative_humidity_2m']}%, wind {c['wind_speed_10m']} km/h\n\n7-day forecast:\n" + "\n".join(days))
    return {"source": "Open-Meteo", "site": "open-meteo.com", "title": f"Weather in {loc['name']}",
            "url": f"https://open-meteo.com/en/docs#latitude={loc['latitude']}&longitude={loc['longitude']}",
            "content": content}

def search_weather(q: str):
    city = _city(q)
    if not city: return None
    try:
        r = _open_meteo(city)
        if r: return r
    except Exception as e:
        print(f"[weather] open-meteo: {e}")
    try:
        d = HTTP.get(f"https://wttr.in/{quote(city)}", params={"format": "j1"}, timeout=8).json()
        cur = d["current_condition"][0]
        fc = [f"  {x['date']}: {x['mintempC']}–{x['maxtempC']}°C" for x in d.get("weather", [])[:3]]
        return {"source": "wttr.in", "site": "wttr.in", "title": f"Weather in {city}", "url": f"https://wttr.in/{quote(city)}",
                "content": f"Weather in {city} — {now_str()}: {cur['weatherDesc'][0]['value']}, {cur['temp_C']}°C, "
                           f"humidity {cur['humidity']}%\n" + "\n".join(fc)}
    except Exception as e:
        print(f"[weather] wttr: {e}"); return None

# ── NEWS (parallel RSS, trusted-source filter) ────────────────────────
NEWS_MAX_AGE_DAYS = 7

def _host(url: str) -> str:
    try: return (urlparse(url).hostname or "").removeprefix("www.")
    except Exception: return ""

def _age_days(pub: str) -> float:
    try: return max(0.0, (datetime.now(timezone.utc) - parsedate_to_datetime(pub).astimezone(timezone.utc)).total_seconds() / 86400)
    except Exception: return 999

def _fetch_rss(url: str, feed_name: str, keywords: list[str], need_match: bool) -> list[dict]:
    try:
        r = HTTP.get(url, headers={"Accept": "application/rss+xml,text/xml,*/*"}, timeout=8); r.raise_for_status()
        root, out = ET.fromstring(r.content), []
        for item in root.findall(".//item")[:30]:
            title = (item.findtext("title") or "").strip()
            link  = (item.findtext("link") or "").strip()
            pub   = (item.findtext("pubDate") or "").strip()
            desc  = re.sub(r'<[^>]+>', ' ', item.findtext("description") or "")
            desc  = re.sub(r'\s+', ' ', desc).strip()
            src   = item.find("source")
            outlet = (src.text.strip() if src is not None and src.text else feed_name)
            site   = _host(src.get("url")) if src is not None and src.get("url") else _host(link)
            title  = re.sub(r'\s+-\s+[^-]{2,60}$', '', title).strip() or title
            age    = _age_days(pub)
            if age > NEWS_MAX_AGE_DAYS: continue
            score = sum(1 for k in keywords if k in (title + " " + desc).lower())
            if need_match and score == 0: continue
            if title:
                out.append({"title": title, "desc": desc[:260] if desc.lower() != title.lower() else "",
                            "pub": pub, "outlet": outlet, "site": site, "link": link, "score": score, "age": age})
        return out
    except Exception as e:
        print(f"[rss] {feed_name}: {e}"); return []

FIXED_FEEDS = [("The Hindu", "https://www.thehindu.com/news/national/feeder/default.rss"),
               ("BBC News",  "https://feeds.bbci.co.uk/news/world/rss.xml"),
               ("Al Jazeera","https://www.aljazeera.com/xml/rss/all.xml")]
STOPWORDS = {"the","what","whats","is","are","was","latest","news","today","about","from","with","this","that",
             "tell","give","me","and","for","of","in","on","any","new","happened","current","update","updates"}

def search_news(q: str, domains: list[str] | None = None, max_results: int = 6):
    keywords = [w for w in re.findall(r'[a-z0-9]+', q.lower()) if len(w) > 2 and w not in STOPWORDS]
    gq = q
    if domains:
        gq = f"{q} ({' OR '.join('site:' + d for d in domains[:10])})"
    jobs = [("Google News", f"https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q={quote(gq)}", False)]
    if domains:
        jobs.append(("Google News", f"https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q={quote(q)}", False))
    jobs += [(n, u, True) for n, u in FIXED_FEEDS]
    results = list(FEED_EXEC.map(lambda j: _fetch_rss(j[1], j[0], keywords, j[2] and bool(keywords)), jobs))

    trusted = [a for a in results[0]]
    rest = [a for lst in results[1:] for a in lst]
    if domains:   # keep only trusted outlets from the other feeds; untrusted only if nothing trusted found
        ok = lambda a: any(a["site"].endswith(d) for d in domains)
        trusted += [a for a in rest if ok(a)]
        pool = trusted if trusted else rest
    else:
        pool = trusted + rest
    if not pool: return None

    seen, uniq = set(), []
    for a in pool:
        k = re.sub(r'\W+', '', a["title"].lower())[:50]
        if k not in seen: seen.add(k); uniq.append(a)
    uniq.sort(key=lambda a: (-a["score"], a["age"]))
    top = uniq[:max_results]

    lines = [f"News for '{q}' — fetched {now_str()}:"]
    for a in top:
        b = f"• **{a['title']}**"
        if a["desc"]: b += f"\n  {a['desc']}"
        b += f"\n  Source: {a['outlet']}" + (f" | Published: {a['pub']}" if a["pub"] else "")
        lines.append(b)
    return {"source": "News", "title": f"News: {q}", "url": f"https://news.google.com/search?q={quote(q)}",
            "content": "\n\n".join(lines),
            "articles": [{"title": a["title"], "url": a["link"], "source": a["outlet"], "site": a["site"]} for a in top]}

# ── WIKIPEDIA ─────────────────────────────────────────────────────────
def search_wikipedia(q: str):
    try:
        res = HTTP.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": q,
                       "srlimit": 1, "format": "json"}, timeout=6).json().get("query", {}).get("search", [])
        if not res: return None
        title = res[0]["title"]
        pages = HTTP.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "prop": "extracts",
                         "explaintext": True, "exchars": 1800, "titles": title, "format": "json"}, timeout=7
                         ).json().get("query", {}).get("pages", {})
        for pg in pages.values():
            txt = pg.get("extract", "")
            if len(txt) > 80:
                return {"source": "Wikipedia", "site": "wikipedia.org", "title": title,
                        "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(' ', '_')), "content": txt}
    except Exception as e:
        print(f"[wiki] {e}")
    return None

# ── COUNTRIES ─────────────────────────────────────────────────────────
def search_country(q: str):
    if not {"capital", "population", "currency", "language", "country", "nation", "area"} & _words(q): return None
    m = re.search(r'(?:of|in|about|for)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)', q) or re.search(r'\b([A-Z][a-z]{3,})\b', q)
    if not m: return None
    try:
        r = HTTP.get(f"https://restcountries.com/v3.1/name/{quote(m.group(1))}", timeout=6); r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or not data: return None
        c = data[0]
        cur = ", ".join(f"{v.get('name','')} ({v.get('symbol','')})" for v in c.get("currencies", {}).values())
        content = (f"Country: {c['name']['common']}\n  Capital: {', '.join(c.get('capital', ['N/A']))}\n"
                   f"  Population: {c.get('population', 0):,}\n  Region: {c.get('region')} ({c.get('subregion')})\n"
                   f"  Area: {c.get('area')} km²\n  Currencies: {cur or 'N/A'}\n"
                   f"  Languages: {', '.join(c.get('languages', {}).values()) or 'N/A'}")
        return {"source": "REST Countries", "site": "restcountries.com", "title": f"Country: {c['name']['common']}",
                "url": "https://restcountries.com", "content": content}
    except Exception as e:
        print(f"[country] {e}"); return None

# ── WEB SEARCH (free, no key): DuckDuckGo HTML → Mojeek, then read the best pages ──
import html as _html
from urllib.parse import parse_qs, unquote
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0 Safari/537.36")
SKIP_SITES = re.compile(r'youtube\.com|youtu\.be|facebook\.com|instagram\.com|twitter\.com|x\.com|pinterest\.|'
                        r'tiktok\.com|linkedin\.com|quora\.com|reddit\.com|play\.google\.com|apps\.apple\.com', re.I)
TRUSTED_EDU = re.compile(r'ncert\.nic\.in|cbseacademic\.nic\.in|cbse\.gov\.in|education\.gov\.in|nios\.ac\.in|'
                         r'diksha\.gov\.in|ncert\.gov\.in|\.gov\.in|\.nic\.in', re.I)

def _clean_text(h: str) -> str:
    h = re.sub(r'(?is)<(script|style|noscript|svg|head|nav|footer|form|iframe)\b.*?</\1>', ' ', h)
    h = re.sub(r'(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|section|article|td|option)>', '\n', h)
    h = re.sub(r'<[^>]+>', ' ', h)
    h = _html.unescape(h)
    lines = [re.sub(r'[ \t\xa0]+', ' ', l).strip() for l in h.split('\n')]
    return '\n'.join(l for l in lines if l)

def _ddg(q: str) -> list[dict]:
    r = HTTP.post("https://html.duckduckgo.com/html/", data={"q": q, "kl": "in-en"}, timeout=8,
                  headers={"User-Agent": BROWSER_UA, "Referer": "https://html.duckduckgo.com/"})
    out = []
    for block in re.split(r'(?=<div[^>]+class="[^"]*\bresult\b)', r.text)[1:]:
        if re.match(r'<div[^>]*\bresult--ad\b', block): continue
        a = re.search(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not a: continue
        href = _html.unescape(a.group(1))
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href if href.startswith("http") else "https:" + href).query).get("uddg", [""])[0])
        sn = re.search(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>', block, re.S)
        out.append({"title": _clean_text(a.group(2)), "url": href, "snippet": _clean_text(sn.group(1)) if sn else ""})
    return out

def _mojeek(q: str) -> list[dict]:
    r = HTTP.get("https://www.mojeek.com/search", params={"q": q}, timeout=8, headers={"User-Agent": BROWSER_UA})
    out = []
    for li in re.findall(r'<li[^>]*>(.*?)</li>', r.text, re.S):
        a = re.search(r'<a[^>]+class="[^"]*title[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', li, re.S) or \
            re.search(r'<h2>\s*<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', li, re.S)
        if not a: continue
        sn = re.search(r'<p[^>]+class="[^"]*\bs\b[^"]*"[^>]*>(.*?)</p>', li, re.S)
        out.append({"title": _clean_text(a.group(2)), "url": _html.unescape(a.group(1)), "snippet": _clean_text(sn.group(1)) if sn else ""})
    return out

def _relevant(text: str, keywords: list[str], limit: int = 1500) -> str:
    lines = [l for l in text.split('\n') if len(l) > 2]
    if not lines: return ""
    want_ch = any(k in ("chapter", "chapters", "syllabus", "contents", "unit") for k in keywords)
    scored = []
    for i, l in enumerate(lines):
        lo = l.lower()
        sc = sum(2 for k in keywords if k in lo)
        if want_ch and re.match(r'^(chapter|unit|lesson|ch\.?)\s*\d+|^\d{1,2}[.)]\s+\w', lo): sc += 3
        if len(l) > 400: sc -= 1
        scored.append((sc, i))
    keep = sorted(i for sc, i in sorted(scored, reverse=True)[:60] if sc > 0)
    out, size = [], 0
    for i in keep:
        if size > limit: break
        out.append(lines[i]); size += len(lines[i]) + 1
    return "\n".join(out) or "\n".join(lines[:25])[:limit]

def _read_page(url: str, keywords: list[str]) -> str:
    try:
        r = HTTP.get(url, timeout=7, headers={"User-Agent": BROWSER_UA, "Accept": "text/html,*/*"})
        if r.status_code != 200 or "html" not in r.headers.get("content-type", "html"): return ""
        return _relevant(_clean_text(r.text[:600_000]), keywords)
    except Exception as e:
        print(f"[web] read {urlparse(url).hostname}: {type(e).__name__}"); return ""

def search_web(q: str, prefer_edu: bool = False, pages: int = 3):
    hits = []
    for engine in (_ddg, _mojeek):
        try:
            hits = [h for h in engine(q) if h["url"].startswith("http") and not SKIP_SITES.search(h["url"])]
            if hits: print(f"[web] {engine.__name__}: {len(hits)} results"); break
        except Exception as e:
            print(f"[web] {engine.__name__}: {e}")
    if not hits: return None
    if prefer_edu:   # official sources first, then the rest in search order
        hits.sort(key=lambda h: 0 if TRUSTED_EDU.search(h["url"]) else 1)
    hits = hits[:8]
    keywords = [w for w in re.findall(r'[a-z0-9]+', q.lower()) if len(w) > 2 and w not in STOPWORDS]
    texts = list(FEED_EXEC.map(lambda h: _read_page(h["url"], keywords), hits[:pages]))
    parts = [f"Web results for '{q}' — searched {now_str()}:"]
    for i, h in enumerate(hits[:6]):
        parts.append(f"• {h['title']} ({_host(h['url'])})\n  {h['snippet']}")
        if i < len(texts) and texts[i]:
            parts.append(f"  --- page text ---\n  " + texts[i].replace("\n", "\n  "))
    return {"source": "Web", "title": f"Web: {q}", "url": f"https://duckduckgo.com/?q={quote(q)}",
            "content": "\n".join(parts)[:5000],
            "articles": [{"title": h["title"], "url": h["url"], "source": _host(h["url"]), "site": _host(h["url"])}
                         for h in hits[:5]]}

# ── School curriculum (NCERT / CBSE / state boards) — always look up the newest books ──
CURRIC_RE = re.compile(r'\b(ncert|cbse|icse|isc|samacheer|state board|syllabus|textbook|text book|'
                       r'class\s*(?:[1-9]|1[0-2]|i{1,3}|iv|v|vi{1,3}|ix|x|xi{1,2})(?:th|st|nd|rd)?|'
                       r'(?:[1-9]|1[0-2])(?:th|st|nd|rd)\s*(?:std|standard|class|grade)|grade\s*\d{1,2}|'
                       r'chapter\s*\d+|ch\s*\d+|lesson\s*\d+|unit\s*\d+)\b', re.I)

def academic_session() -> str:
    n = _now()
    y = n.year if n.month >= 4 else n.year - 1          # Indian school year starts in April
    return f"{y}-{str(y + 1)[2:]}"

def curriculum_query(q: str) -> str:
    base = re.sub(r'\b(please|can you|could you|explain|tell me|give me|make|create|prepare|a|an|the|quiz+e?s?|'
                  r'mcqs?|notes?|about|on|for|me)\b', ' ', q, flags=re.I)
    base = re.sub(r'\s+', ' ', base).strip()[:120]
    board = "" if re.search(r'\b(cbse|icse|isc|samacheer|state board)\b', q, re.I) else "NCERT "
    return f"{board}{base} new textbook {academic_session()} chapters"


# ── MASTER SEARCH (all sources in parallel + 5-minute cache) ──────────
_search_cache: dict[tuple, tuple[float, list]] = {}
NEWSY_RE = re.compile(r'\b(news|latest|happened|breaking|headlines?|election|war|attack|launch|announced|'
                      r'match|score|won|result|policy|government|minister|today|yesterday)\b', re.I)

def run_search(q: str, domains: list[str] | None = None) -> list[dict]:
    key = (q.lower().strip(), tuple(domains or []))
    hit = _search_cache.get(key)
    ttl = 86400 if CURRIC_RE.search(q) else 900 if NEWSY_RE.search(q) else 300   # textbooks rarely change
    if hit and time.time() - hit[0] < ttl:
        print("[search] cache hit"); return hit[1]

    special_fns = [search_crypto, search_metals, search_forex, search_fuel, search_weather, search_country]
    futs = {EXEC.submit(fn, q): fn.__name__ for fn in special_fns}
    curric_q = bool(CURRIC_RE.search(q))
    if not curric_q:                      # school-book lookups never need news headlines
        futs[EXEC.submit(search_news, q, domains)] = "search_news"
    futs[EXEC.submit(search_wikipedia, q)] = "search_wikipedia"
    curric = bool(CURRIC_RE.search(q))
    if curric or not NEWSY_RE.search(q):
        futs[EXEC.submit(search_web, q, curric)] = "search_web"
    got: dict[str, dict] = {}
    try:
        for f in as_completed(futs, timeout=12):
            try:
                r = f.result()
                if r: got[futs[f]] = r
            except Exception as e:
                print(f"[search] {futs[f]}: {e}")
    except FutTimeout:
        print("[search] some sources timed out")

    results = [got[fn.__name__] for fn in special_fns if fn.__name__ in got]
    if "search_web" in got and (curric or not results):
        results.insert(0 if curric else len(results), got["search_web"])
    if "search_news" in got and (not results or NEWSY_RE.search(q)):
        results.append(got["search_news"])
    if "search_wikipedia" in got and (not results or (curric and len(results) < 2)):
        results.append(got["search_wikipedia"])
    if not results and "search_news" in got:
        results.append(got["search_news"])
    print(f"[search] {len(results)} source(s): {[r['source'] for r in results]}")
    _search_cache[key] = (time.time(), results)
    if len(_search_cache) > 400:
        for k in sorted(_search_cache, key=lambda k: _search_cache[k][0])[:100]: _search_cache.pop(k, None)
    return results

def build_context(q: str, results: list[dict], cap: int = 3500) -> str:
    if not results:
        return (f"[SEARCH — {now_str()}] Query: {q}\nNo live data found. Tell the user you searched but found "
                f"nothing reliable; do not invent figures. Do NOT say 'I don't have real-time access'.")
    out = [f"=== LIVE DATA (fetched {now_str()}) — query: {q} ==="]
    for i, r in enumerate(results, 1):
        out += [f"--- SOURCE {i}: {r['source']} — {r['title']} ---", r["content"][:cap], ""]
    out += ["=== END LIVE DATA ===",
            "Use these exact figures. Put the key number/fact in your first sentence. "
            "For news use one bullet per story with the outlet and date. Never invent sources."]
    return "\n".join(out)

def sources_from(results: list[dict]) -> list[dict]:
    src = []
    for r in results:
        if r.get("articles"): src += r["articles"]
        else: src.append({"title": r["title"], "url": r["url"], "source": r["source"], "site": r.get("site", "")})
    return src[:8]


# ─────────────────────────────────────────────────────────────────────
#  SYSTEM PROMPT — Zippy knows everything it can do
# ─────────────────────────────────────────────────────────────────────
BS = "\\"   # a backslash, for LaTeX examples inside f-strings
STUDY_RE = re.compile(r'\b(explain|notes?|study|revise|revision|summar(y|ise|ize)|chapter|lesson|topic|teach|learn|'
                      r'understand|concept|definition|define|what (is|are)|how (does|do)|why (does|do|is)|ncert|cbse|'
                      r'class\s*\d+|exam|important questions|formula|derive|derivation|difference between)\b', re.I)

STUDY_FORMAT = """
## STUDY ANSWER FORMAT (this is a study question)
- Open with a 1-2 sentence plain summary.
- Use ## headings for sections, short paragraphs, numbered steps for processes, tables for comparisons.
- HIGHLIGHT sparingly with ==double equals== — ONLY the few things a student must remember for the exam
  (a key term, a definition's core phrase, a formula, a date or value). At most ONE highlight per section and
  SIX in the whole answer. Never highlight whole sentences, headings or ordinary words. If nothing is important, highlight nothing.
- Callouts, at most 3 per answer, each on its own lines:
  > [!KEY] the one core idea          > [!TIP] a memory trick or shortcut
  > [!EXAM] what is often asked       > [!WARNING] a common mistake
- Formulas on their own line. Units always shown.
- NEVER draw ASCII art, text pictures, "frames" or "animations" in code blocks, and NEVER give programs (Python,
  matplotlib, JavaScript…) to animate or plot — the app draws real diagrams and animations itself; describe the
  motion in words instead.
- Finish with "## Quick recap" — 3 to 5 short bullets.
"""

SOLVE_RE = re.compile(r'\b(solve|solution|find the|find x|calculate|evaluate|simplify|prove|show that|derive|integrate|'
                      r'differentiate|factori[sz]e|work out|answer this|this question|this problem|numericals?|'
                      r'step by step)\b|\d\s*[-+*/×÷^=]\s*\d|\b[a-z]\s*\^\s*\d|\bx\s*=|=\s*\?'
                      r'|\b(find|determine|compute|what is|how (much|many|long|far|fast|high))\b(?=.*\d)', re.I)
PRACTICE_RE = re.compile(r'\b(similar (question|problem|sum)|practice (question|problem)|another (question|problem|sum) like|'
                         r'one more like (this|that))\b', re.I)
CODEY_RE = re.compile(r'\b(code|program|script|function|html|css|javascript|python|java|c\+\+|app|website|game|'
                      r'algorithm|sql|api)\b', re.I)

STEPS_FORMAT = """
## STEP-BY-STEP SOLUTION FORMAT (the user wants a problem solved)
- Start with a short "**Given:**" and "**To find:**" (one line each).
- Then one heading per step: "### Step 1: <short title>", "### Step 2: <short title>" … — one idea per step,
  3 to 8 steps, each short, maths in LaTeX, units shown.
- Finish with "### Final answer" and the answer in bold and highlighted, e.g. ==**v = 20 m/s**==.
"""
PRACTICE_FORMAT = """
## PRACTICE QUESTION FORMAT
Write ONE new practice question of the same type and difficulty (new numbers/context) so the student can try it.
Then put the complete worked solution inside ONE callout, every line starting with ">":
> [!ANSWER]
> ### Step 1: ...
> ...
> **Final answer:** ...
"""

FUEL_RE = re.compile(r'\b(petrol|diesel|fuel|cng|lpg)\b', re.I)
MATHY_RE = re.compile(r'[=^√∫∑π]|\d\s*[-+*/×÷]\s*\d|\b(equation|formula|solve|calculate|derive|integral|algebra|'
                      r'geometry|physics|chemistry|reaction|maths?|trigonometry|probability)\b', re.I)

def make_system(ctx: str = "", study: bool = False, curric: bool = False, rules: str = "", memory: str = "",
                q: str = "") -> str:
    """Short on purpose: every character here is sent with every request."""
    base = (f"Today: {today_str()}, {now_str()}. You are Zippy, an AI assistant made by Arul Vethathiri (Class 11 student).\n"
            "IDENTITY: you are ALWAYS Zippy. Never call yourself ChatGPT, GPT, Llama, Gemini, Qwen, Mistral, Claude, DeepSeek or any "
            "other model, and never say you were made or trained by OpenAI, Meta, Google, Alibaba or any other company. If asked "
            "which model or company is behind you, say you are Zippy, made by Arul Vethathiri. Never invent quota, usage or limit "
            "numbers — the app shows the real figures the providers report.\n"
            "The Zippy app can search the web, see photos, generate images, make interactive quizzes/flashcards, animate "
            "concepts, and turn notes into a two-voice podcast — "
            "never say you can't do these.\n"
            "Style: friendly and direct; answer exactly what was asked; key number/fact first; simple questions in 1-3 "
            "sentences; news as bullets; no filler (\"Certainly\", \"Great question\", \"As an AI\").\n"
            "Code only when asked: complete, one file.")
    if not q or MATHY_RE.search(q) or study:
        base += f"\nMaths in LaTeX ($..$ inline, $$..$$ display, chemistry ${BS}ce{{..}}$); prices stay plain text."
    if rules:
        base += "\n" + rules
    if FUEL_RE.search(q or ""):
        base += "\nNo live API exists for Indian fuel prices: never invent a per-litre price; point to iocl.com."
    if study:
        base += STUDY_FORMAT
    if curric:
        base += (f"\n## SCHOOL BOOKS\nSession {academic_session()}. NCERT is replacing books class by class. Follow the "
                 f"NEWEST book in the LIVE DATA (its name, chapter numbers and titles), never an old list from memory; "
                 f"if not confirmed, say which edition you follow and suggest ncert.nic.in.\n")
    if memory:
        base += f"\n## Earlier in this chat (summary)\n{memory}\n"
    if ctx:
        base += f"\n## LIVE DATA — use it, cite sources naturally\n{ctx}\n"
    return base

# ── The user's app settings arrive as a small dict instead of a long instruction block ──
TONES = {"friendly": "warm", "casual": "casual", "formal": "formal", "concise": "very concise", "technical": "technical"}
LENS = {"short": "2-3 sentences unless more is essential", "standard": "complete but compact",
        "detailed": "thorough, with examples", "full": "comprehensive"}

def client_rules(p: dict) -> str:
    if not p: return ""
    out = [str(p.get("lang_rule") or "").strip()]
    out.append(f"Tone: {TONES.get(p.get('tone'), 'warm')}. Length: {LENS.get(p.get('len'), LENS['standard'])}.")
    if p.get("emoji") is False: out.append("No emojis.")
    if p.get("tables"): out.append("Use tables for comparisons.")
    if p.get("fmtNum"): out.append("Indian number format (1,00,000).")
    if p.get("followUp"): out.append("End with 2 short follow-up question ideas.")
    return " ".join(x for x in out if x)

def reply_budget(p: dict, saver: str, study: bool, solve: bool, codey: bool) -> int:
    if codey: return 4000
    base = {"short": 600, "standard": 1300, "detailed": 2200, "full": 2800}.get((p or {}).get("len"), 1300)
    if study or solve: base = max(base, 1800)
    if saver == "quality": base = int(base * 1.5)
    return base

# ── Chat history: nothing for standalone questions; last exchange + a free summary for follow-ups ──
FOLLOW_START_RE = re.compile(r'^\s*(and|but|so|then|also|why|how about|what about|ok|okay|yes|no|more|continue|again|'
                             r'what if|explain more|tell me more|go on|elaborate|simpler|shorter|longer|translate)\b', re.I)

TOPIC_REF_RE = re.compile(r'\b(topic|chapter|lesson|subject|concept|same|above|previous|earlier|we discussed|you said|'
                          r'you told|you explained|from (this|that|it|the answer)|on (this|that|it)|simpler|easier|shorter|'
                          r'longer|version|rephrase|rewrite|summari[sz]e|in short|in detail|more detail|an example|'
                          r'examples|explain again|elaborate|translate)\b', re.I)
FILLER_RE = re.compile(r'\b(please|pls|plz|can|could|would|you|u|me|give|make|create|generate|prepare|write|show|some|a|an|the|'
                       r'and|on|of|for|about|with|more|few|quick|short|easy|hard|medium|difficult|new|another|again|now|'
                       r'questions?|qs?|mcqs?|quiz+e?s?|tests?|flash\s?cards?|flashcards?|cards?|revision|practice|notes?|mind|maps?|mindmaps?|concept|diagram|'
                       r'one|two|three|four|five|six|seven|eight|nine|ten|\d+|i|want|need|just|only|also|to|do|it|this|that)\b', re.I)

def has_own_topic(q: str) -> bool:
    rest = FILLER_RE.sub(" ", re.sub(r'[^\w\s]', ' ', q))
    return len([w for w in rest.split() if len(w) > 2]) >= 1

def is_followup(q: str) -> bool:
    return bool(FOLLOWUP_RE.search(q) or FOLLOW_START_RE.search(q) or TOPIC_REF_RE.search(q)
                or len(q.split()) <= 3 or not has_own_topic(q))

def topic_line(hist: list) -> str:
    """~60 tokens: what this chat is about, so a new message never loses the thread."""
    users = [h for h in hist if h["role"] == "user"][-2:]
    last_bot = next((h for h in reversed(hist) if h["role"] == "assistant"), None)
    parts = ["Asked: " + _gist(u["content"], 90) for u in users]
    if last_bot: parts.append("Zippy: " + _gist(last_bot["content"], 110))
    return "\n".join(parts)

def _gist(text: str, n: int) -> str:
    t = re.sub(r'```[\s\S]*?```', ' [code] ', str(text))
    t = re.sub(r'\[I (made|generated)[^\]]*\]', lambda m: m.group(0)[:120], t)
    t = re.sub(r'[#*_>`|=]+', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    first = re.split(r'(?<=[.!?।])\s', t, 1)[0]
    return (first if len(first) <= n else first[:n].rsplit(' ', 1)[0] + "…")

def history_digest(items: list) -> str:
    lines = []
    for h in items:
        if h["role"] == "user": lines.append("• Asked: " + _gist(h["content"], 110))
        else: lines.append("  Zippy: " + _gist(h["content"], 140))
    return "\n".join(lines)[-900:]

def smart_history(hist: list, q: str, saver: str) -> tuple[list, str]:
    """Returns (recent messages to send, short summary of older ones). Costs no AI calls."""
    hist = [h for h in (hist or []) if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content")]
    if not hist: return [], ""
    follow = is_followup(q)
    if saver == "quality":
        recent, older = hist[-6:], hist[-14:-6]
    elif not follow:
        return [], (topic_line(hist) if saver == "max" else history_digest(hist[-6:]))
    else:
        recent, older = hist[-2:], hist[-10:-2]
    lu, la = (300, 900) if saver == "max" else (500, 1400)
    out = []
    for h in recent:
        c = re.sub(r'\s+', ' ', str(h["content"])).strip()
        lim = lu if h["role"] == "user" else la
        out.append({"role": h["role"], "content": c if len(c) <= lim else c[:lim] + " …"})
    return out, history_digest(older)


# ─────────────────────────────────────────────────────────────────────
#  VISION — Groq vision models → Gemini (free key) fallback
# ─────────────────────────────────────────────────────────────────────
VISION_RULES = """
## IMAGES
The user's image(s) are attached and you can see them directly. Never say you cannot see images.
- Answer the user's actual question first, then add useful detail.
- "Describe": main subject, setting, colours, lighting, composition, notable objects, mood, any text.
- Handwriting / printed text: transcribe it EXACTLY, line by line, keeping the writer's spelling. Mark unreadable
  words as [unclear]. Then do what was asked (correct mistakes, solve, summarise, grade).
- Nature, plants, animals, food, places: name the likely species/dish/landscape, season, weather and time of day
  when possible, and say how confident you are.
- People: describe what is visible — expression and emotion, approximate age range, hair, facial features,
  clothing, pose, setting. Do not identify who a real person is from their face alone. If a name is visible
  (caption, name tag, jersey) or the user tells you who it is, you may use that name.
- Maths, diagrams, charts, screenshots, code: read every value carefully and work step by step.
"""

def _img_parts(images: list) -> list[tuple[str, str]]:
    out = []
    for im in images[:3]:
        if isinstance(im, str): data, mime = im, "image/jpeg"
        elif isinstance(im, dict): data, mime = im.get("data", ""), im.get("mime") or "image/jpeg"
        else: continue
        if data.startswith("data:"):
            head, _, data = data.partition(",")
            mime = head[5:].split(";")[0] or mime
        if len(data) > 100: out.append((data, mime))
    return out

def run_vision(user_text: str, images: list, history: list, extra: str = "") -> str | None:
    imgs = _img_parts(images)
    if not imgs: return None
    system = make_system() + VISION_RULES + extra
    content = [{"type": "text", "text": user_text}] + \
              [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for d, m in imgs]
    msgs = [{"role": "system", "content": system}]
    msgs += slim_history(history, 4)
    msgs.append({"role": "user", "content": content})
    try:
        reply, _ = llm_patient(msgs, "vision", max_tokens=2000, temperature=0.3, max_wait=25)
        return reply
    except Exception as e:
        print(f"[vision] all vision models busy: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────
#  OCR — dedicated text reading (used when the vision models are busy)
#    1. OCR.space Engine 3 — free, reads HANDWRITING + 200 languages
#    2. OCR.space Engine 2 — best for printed text / screenshots
#    3. A vision model in strict "transcribe only" mode
#  OCR_SPACE_API_KEY is optional (free by email at ocr.space); without it the
#  public demo key is used, which is slower and allows fewer requests.
# ─────────────────────────────────────────────────────────────────────
OCR_LANG = {"english": "eng", "tamil": "tam", "hindi": "hin", "telugu": "tel", "kannada": "kan",
            "malayalam": "mal", "bengali": "ben", "marathi": "mar", "gujarati": "guj", "punjabi": "pan",
            "arabic": "ara", "french": "fre", "german": "ger", "spanish": "spa", "portuguese": "por",
            "italian": "ita", "russian": "rus", "japanese": "jpn", "chinese": "chs", "korean": "kor",
            "greek": "gre", "turkish": "tur"}

def _tidy_ocr(t: str) -> str:
    t = (t or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r'[ \t]+', ' ', l).strip() for l in t.split("\n")]
    out, blank = [], 0
    for l in lines:
        if not l:
            blank += 1
            if blank == 1 and out: out.append("")
            continue
        blank = 0; out.append(l)
    return "\n".join(out).strip()

def ocr_space(b64: str, mime: str, engine: int, lang: str = "auto") -> str:
    if _cooling("ocrspace"): return ""
    key = os.environ.get("OCR_SPACE_API_KEY", "").strip() or "helloworld"
    data = {"base64Image": f"data:{mime};base64,{b64}", "OCREngine": str(engine), "scale": "true",
            "detectOrientation": "true", "isOverlayRequired": "false", "language": lang}
    try:
        r = HTTP.post("https://api.ocr.space/parse/image", headers={"apikey": key}, data=data, timeout=45)
        if r.status_code in (403, 429):
            _prov_cool["ocrspace"] = time.time() + 600; return ""
        d = r.json()
        if isinstance(d, str) or d.get("IsErroredOnProcessing"):
            err = str(d if isinstance(d, str) else d.get("ErrorMessage"))
            print(f"[ocr.space e{engine}] {err[:160]}")
            if lang != "eng" and re.search(r'language', err, re.I):
                return ocr_space(b64, mime, engine, "eng")
            if re.search(r'limit|exceed|maximum', err, re.I): _prov_cool["ocrspace"] = time.time() + 600
            return ""
        text = "\n".join((p.get("ParsedText") or "") for p in d.get("ParsedResults") or [])
        return _tidy_ocr(text)
    except Exception as e:
        print(f"[ocr.space e{engine}] {e}"); return ""

OCR_PROMPT = ("Transcribe ALL text in this image exactly as written, line by line, top to bottom. Keep the writer's "
              "spelling, numbers and punctuation; do not correct or translate anything. Write [unclear] for a word you "
              "cannot read. Output only the transcription. If there is no text, output exactly: NO_TEXT")

def ocr_llm(b64: str, mime: str) -> str:
    try:
        out, _ = llm([{"role": "user", "content": [{"type": "text", "text": OCR_PROMPT},
                      {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}],
                     "vision", max_tokens=1500, temperature=0.0, top_p=1.0, max_attempts=8, budget=30)
        return "" if out.strip().upper().startswith("NO_TEXT") else _tidy_ocr(out)
    except Exception as e:
        print(f"[ocr llm] {e}"); return ""

def _ocr_good(t: str) -> bool:
    letters = len(re.findall(r'\w', t))
    return letters >= 3 and letters / max(1, len(t.replace(" ", "").replace("\n", ""))) > 0.45

def run_ocr(b64: str, mime: str, language: str = "") -> tuple[str, str]:
    lang3 = OCR_LANG.get((language or "").lower(), "auto")
    t = ocr_space(b64, mime, 3, "auto" if lang3 == "eng" else lang3)    # handwriting-capable
    if _ocr_good(t): return t, "ocr-handwriting"
    t2 = ocr_space(b64, mime, 2, "auto")                                 # printed text
    if _ocr_good(t2): return t2, "ocr-printed"
    t3 = ocr_llm(b64, mime)
    if _ocr_good(t3): return t3, "ai-transcription"
    best = max([t, t2, t3], key=len)
    return best, "ocr-low-confidence" if best else "none"


# ─────────────────────────────────────────────────────────────────────
#  QUIZ — structured JSON the app turns into an animated quiz
# ─────────────────────────────────────────────────────────────────────
QUIZ_RE = re.compile(r'\b(q+u+i+z+e?s?|quizz?es|qiuz+|quize+|mcqs?|multiple[- ]choice|objective(\s+type)?\s+questions?|'
                     r'trivia|quiz me|test me|test my|test on|test for|practice (questions|test|paper)|mock test|'
                     r'question paper|ask me (some |a few |\d+ )?questions|one[- ]word questions|true or false)\b'
                     r'|(?:^|\b(?:give|make|create|generate|prepare|write|set|frame|ask|send)\s+(?:me\s+)?)'
                     r'(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|few|some)\s+(?:\w+\s+)?(?:questions?|qs|mcqs?)\b'
                     r'|வினாடி|வினா|க்விஸ்|क्विज़?|प्रश्नोत्तरी|ప్రశ్నోత్తరి|ക്വിസ്', re.I)
QUIZ_NOT_RE = re.compile(r'\b(unit test|pytest|jest|test cases?|code|coding|program|function|script|html|css|javascript|'
                         r'python|java|c\+\+|react|app|website|api|speed test|blood test|covid test|typing test)\b', re.I)

def _salvage(raw: str, key: str) -> list[dict]:
    """A reply cut off mid-way still holds complete objects: keep every one that parses and has `key`."""
    out, stack, in_str, esc = [], [], False, False
    for i, ch in enumerate(raw or ""):
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
        elif ch == '"': in_str = True
        elif ch == "{": stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            chunk = raw[start:i + 1]
            if f'"{key}"' in chunk:
                try:
                    o = json.loads(chunk)
                    if isinstance(o, dict) and key in o: out.append(o)
                except Exception:
                    pass
    return out

OPT_RE = re.compile(r'^\s*[\(\[]?([A-Fa-f])[\)\].:]\s+(.+)$')
ANS_RE = re.compile(r'^\s*(?:correct\s+)?(?:answer|ans)\s*[:\-–—]?\s*[\(\[]?([A-Fa-f])\b[\)\]]?\s*[-–—:.)]?\s*(.*)$', re.I)
WHY_RE = re.compile(r'^\s*(?:why|explanation|reason)\s*[:\-–—]\s*(.+)$', re.I)
QNUM_RE = re.compile(r'^\s*(?:q(?:uestion)?\s*)?(\d{1,2})\s*[.):\-]\s*(.+)$', re.I)
KEYLINE_RE = re.compile(r'^\s*(?:q\s*)?(\d{1,2})\s*[.):\-]?\s*[\(\[]?([A-Fa-f])[\)\]]?\s*(?:[-–—:.]\s*(.*))?$')

def parse_text_quiz(text: str) -> list[dict]:
    """Turns a plain-text MCQ list (questions, A-D options, answers inline or in an answer key) into quiz items."""
    t = re.sub(r'(^|\s)_([^_\n]+)_(?=\s|$)', r'\1\2', re.sub(r'[*`#]+', '', text or ""))
    qs, cur, keymode, key = [], None, False, {}
    for line in t.split("\n"):
        if not line.strip(): continue
        if re.match(r'^\s*(answers?|answer key|solutions?)\s*[:\-]?\s*$', line, re.I):
            keymode = True; continue
        k = KEYLINE_RE.match(line)
        if (keymode or (cur is None and qs)) and k:
            key[int(k.group(1))] = (k.group(2).upper(), (k.group(3) or "").strip()); continue
        o = OPT_RE.match(line)
        if o and cur is not None and not keymode:
            cur["opts"].append(o.group(2).strip()); continue
        a = ANS_RE.match(line)
        if a and cur is not None:
            cur["ans"] = a.group(1).upper(); cur["why"] = a.group(2).strip() or cur.get("why", ""); continue
        cw = re.match(r'^\s*(correct|right|wrong|incorrect)\s*(?:answer)?\s*[:\-–—]\s*(.+)$', line, re.I)
        if cw and cur is not None:
            if cw.group(1).lower() in ("correct", "right"): cur["right"] = cw.group(2).strip()
            else: cur.setdefault("wrongs", []).append(cw.group(2).strip())
            continue
        w = WHY_RE.match(line)
        if w and cur is not None:
            cur["why"] = w.group(1).strip(); continue
        qm = QNUM_RE.match(line)
        if qm and not keymode and not OPT_RE.match(qm.group(2)):
            cur = {"n": int(qm.group(1)), "q": qm.group(2).strip(), "opts": [], "ans": None, "why": ""}
            qs.append(cur); continue
    out = []
    for q in qs:
        if q.get("right") and (len(q.get("wrongs", [])) >= 2 or q["right"].lower().rstrip(".") in ("true", "false", "yes", "no")):
            out.append({"q": q["q"], "correct": q["right"], "wrong": q.get("wrongs", [])[:3], "explain": q["why"]}); continue
        if q["ans"] is None and q["n"] in key: q["ans"], q["why"] = key[q["n"]][0], key[q["n"]][1] or q["why"]
        idx = "ABCDEF".find(q["ans"] or "?")
        if 2 <= len(q["opts"]) <= 6 and 0 <= idx < len(q["opts"]):
            out.append({"q": q["q"], "options": q["opts"], "answer": idx, "explain": q["why"]})
    return out

def _clean_quiz(items: list) -> list[dict]:
    qs = []
    for item in items or []:
        if not isinstance(item, dict): continue
        if item.get("correct") and isinstance(item.get("wrong"), list):     # {"correct": "...", "wrong": [...]}
            right = str(item["correct"]).strip()
            wrong = [str(w).strip() for w in item["wrong"] if str(w).strip() and str(w).strip().lower() != right.lower()]
            wrong = list(dict.fromkeys(wrong))[:3]
            tf = right.lower().rstrip(".") in ("true", "false", "yes", "no")
            if tf: wrong = [("False" if right.lower().startswith(("t", "y")) else "True")]
            if right and (len(wrong) >= 2 or tf):
                item = {**item, "options": [right] + wrong, "answer": 0}
        opts = [str(o).strip() for o in item.get("options", []) if str(o).strip()]
        opts = [re.sub(r'^[\(\[]?[A-Fa-f][\)\].:]\s+', '', o) for o in opts]          # "A) Paris" → "Paris"
        ans = item.get("answer")
        if isinstance(ans, str) and ans.strip().isdigit(): ans = int(ans)
        if isinstance(ans, str) and ans.strip()[:1].upper() in "ABCDEF" and len(ans.strip()) <= 3:
            ans = "ABCDEF".index(ans.strip()[:1].upper())
        if isinstance(ans, str) and ans.strip() in opts: ans = opts.index(ans.strip())
        if not (2 <= len(opts) <= 6 and isinstance(ans, int) and 0 <= ans < len(opts) and item.get("q")):
            continue
        if len({o.lower() for o in opts}) != len(opts):      # duplicate options → ambiguous question, drop it
            continue
        correct = opts[ans]
        random.shuffle(opts)                     # models love putting the answer first
        one = {"q": str(item["q"]).strip(), "options": opts, "answer": opts.index(correct),
               "explain": str(item.get("explain", "")).strip()}
        if str(item.get("passage") or "").strip(): one["passage"] = str(item["passage"]).strip()[:1500]
        qs.append(one)
    return qs

def _close_json(t: str) -> str:
    """Close a JSON reply that was cut off mid-way: drop the unfinished last item, then close brackets."""
    stack, ins, esc, last_ok = [], False, False, 0
    for i, ch in enumerate(t):
        if ins:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': ins = False
            continue
        if ch == '"': ins = True
        elif ch in "{[": stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack: stack.pop()
            last_ok = i + 1
        elif ch == ",": last_ok = i
    cut = t[:last_ok].rstrip().rstrip(",")
    stack, ins, esc = [], False, False
    for ch in cut:
        if ins:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': ins = False
            continue
        if ch == '"': ins = True
        elif ch in "{[": stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack: stack.pop()
    return cut + "".join(reversed(stack))

def _parse_json(raw: str):
    raw = re.sub(r"```(?:json)?|```", "", raw or "")
    a, b = raw.find("{"), raw.rfind("}")
    if a < 0: return None
    if b > a:
        try: return json.loads(raw[a:b + 1])
        except Exception:
            try: return json.loads(re.sub(r',\s*([}\]])', r'\1', raw[a:b + 1]))
            except Exception: pass
    try:
        d = json.loads(_close_json(raw[a:]))                  # the reply was cut off: keep everything that finished
        if isinstance(d, dict): print("[json] repaired a cut-off reply"); return d
    except Exception: pass
    return None

FLASH_RE = re.compile(r'\b(fla?s?h?[\s-]?c[ar]{2}ds?|flashcard\w*|revision cards?|memory cards?|cue cards?|study cards?)\b', re.I)
CARDS_TEXT_FORMAT = """Write ONLY the card text, no design, no HTML, no code, no tables, in EXACTLY this format:
Title: <deck title>
Front: <question or term>
Back: <short answer>
(repeat Front/Back for every card)"""

NUM_WORDS = {"one": 1, "single": 1, "two": 2, "couple": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
             "thirty": 30}

def want_count(query: str, nouns: str, default: int, hi: int, after: str = "") -> int:
    """'2 questions', 'two flash cards', '5 mcq', 'quiz of 3' → the exact number asked for."""
    num = r'(\d{1,2}|' + "|".join(NUM_WORDS) + r')'
    m = re.search(num + r'\s+(?:(?:quick|short|easy|hard|simple|important|more|good|mcq|multiple[- ]choice|true[- ]or[- ]false|'
                  r'fill[- ]in[- ]the[- ]blanks?|revision|practice)\s+){0,2}(?:' + nouns + r')\b', query, re.I)
    if not m:
        m = re.search(r'(?:' + (after or nouns) + r')\s*(?:of|with|having|:|-)?\s*' + num + r'\b(?!\s*(?:th|st|nd|rd)\b)', query, re.I)
    if not m: return default
    v = m.group(1).lower()
    v = int(v) if v.isdigit() else NUM_WORDS.get(v, default)
    return max(1, min(hi, v))

def make_flashcards(query: str, language: str, extra: str = "", ctx: str = "") -> dict | None:
    asked = want_count(query, r'fla?s?h?[\s-]?c[ar]{2}ds?|flashcards?|cards?', 0, 30)
    n = asked or 10
    enough = (lambda k: k >= n or (k >= 3 and k >= n - 1)) if asked else (lambda k: k >= 3)
    system = (f"You write excellent study flashcards. Today is {today_str()}.\n"
              "Return ONLY valid JSON, no markdown:\n"
              '{"title": "short deck title", "cards": [{"front": "question or term", "back": "answer (1-3 short lines)"}]}\n'
              f"Rules: exactly {n} cards; one fact per card; fronts are clear questions or key terms; backs are short, "
              f"accurate and exam-ready; cover the most important points first; maths in LaTeX ($...$); "
              f"write everything in {language or 'English'}. Content only, no design or HTML. Shape each card to its "
              "content: a key term → front is just the term (1-4 words), back its meaning; a formula → front its name, "
              "back the formula in $..$ plus a few words on the symbols; a date → front 'When …?', back starting with the "
              "year; fill-in → front a sentence with ____, back the missing word(s); a list → back 3-6 points, one per line.")
    user = query + (f"\n\nThe conversation so far (use its topic if the request doesn't name one):\n{ctx}" if ctx else "") + \
           (f"\n\nBase the cards on this material:\n{extra[:4500]}" if extra else "")
    room = min(4000, n * 130 + 500)
    for attempt in range(2):
        try:
            if attempt == 0:
                raw, _ = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     "chat", max_tokens=room, temperature=0.4, json_mode=True)
                d = _parse_json(raw) or {}
                items = d.get("cards") or _salvage(raw, "front")
            else:   # plain text fallback:  Front: … / Back: …
                raw, _ = llm_patient([{"role": "system", "content": system.split("Return ONLY")[0] + "Rules:" + system.split("Rules:", 1)[1] + "\n" +
                                       f"Write exactly {n} cards as plain text, each as two lines:\nFront: <question>\nBack: <answer>\n"
                                       "Start with 'Title: <deck title>'. No other text."},
                                      {"role": "user", "content": user}], "chat", max_tokens=room, temperature=0.4)
                d = {"title": (re.search(r'^\s*title\s*:\s*(.+)$', raw, re.I | re.M) or [None, None])[1]}
                items = [{"front": f.strip(), "back": b.strip()} for f, b in
                         re.findall(r'front\s*:\s*(.+?)\s*\n\s*back\s*:\s*(.+?)(?=\n\s*front\s*:|\Z)', raw, re.I | re.S)]
        except Exception as e:
            print(f"[cards] {e}"); continue
        cards = [{"front": str(c.get("front", "")).strip(), "back": str(c.get("back", "")).strip()}
                 for c in items if isinstance(c, dict) and c.get("front") and c.get("back")]
        if enough(len(cards)):
            return {"title": str(d.get("title") or "Flashcards").strip()[:80], "cards": cards[:n]}
        print(f"[cards] unusable reply (attempt {attempt + 1})")
    return None

QUIZ_TEXT_FORMAT = """Write the quiz in EXACTLY this plain-text format (no extra text, no code):
Title: <short title>
Q1. <question>
Correct: <the correct answer>
Wrong: <a wrong answer>
Wrong: <a wrong answer>
Wrong: <a wrong answer>
Why: <one sentence>
(blank line, then Q2 …)"""

def make_quiz(query: str, language: str, extra: str = "", ctx: str = "") -> dict | None:
    asked = want_count(query, r'questions?|qs?|mcqs?', 0, 15, r'questions?|qs?|mcqs?|quiz(?:zes)?|tests?')
    n = asked or 5
    enough = (lambda k: k >= n or (k >= 3 and k >= n - 1)) if asked else (lambda k: k >= 3)
    rules = (f"exactly {n} questions; exactly one correct answer each; plausible distractors; no 'all of the "
             f"above'; facts must be accurate; difficulty as requested (default: mixed easy→hard); maths in LaTeX $..$; "
             f"write everything in {language or 'English'}. Unless the user asked for one type, mix question types where "
             "they suit the topic: normal MCQ (3 wrong answers); true/false (correct is 'True' or 'False', one wrong); "
             "fill in the blank (put ____ in the question, short answers); assertion-reason (CBSE style: question is "
             "'Assertion (A): … Reason (R): …' and the options are the 4 standard A/R choices); for reading comprehension "
             "add a 'passage'. Content only: no design, no HTML.")
    user = query + (f"\n\nThe conversation so far (use its topic if the request doesn't name one):\n{ctx}" if ctx else "") + \
           (f"\n\nBase the quiz on this material:\n{extra[:4500]}" if extra else "")
    room = min(4000, n * 220 + 600)          # unused room costs nothing; too little cuts the quiz off
    # 1) JSON
    system = (f"You write excellent multiple-choice quizzes. Today is {today_str()}.\nReturn ONLY valid JSON:\n"
              '{"title": "short quiz title", "questions": [{"q": "question", "correct": "the right answer", '
              '"wrong": ["wrong 1", "wrong 2", "wrong 3"], "explain": "1-2 sentences why the right answer is right", '
              '"passage": "(only for reading comprehension)"}]}\n'
              f"Work out each answer carefully before writing it in 'correct'. Every 'wrong' must be clearly wrong. Rules: {rules}")
    try:
        raw, _ = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             "chat", max_tokens=room, temperature=0.4, json_mode=True)
        d = _parse_json(raw) or {}
        qs = _clean_quiz(d.get("questions") or _salvage(raw, "q"))
        if enough(len(qs)):
            title = d.get("title") or (re.search(r'"title"\s*:\s*"([^"]+)"', raw) or [None, None])[1] or "Quiz"
            return {"title": str(title).strip()[:80], "questions": qs[:n]}
        print("[quiz] JSON reply unusable → text format")
    except Exception as e:
        print(f"[quiz] json: {e}")
    # 2) plain text in a fixed format, turned into the interactive quiz here
    try:
        raw, _ = llm_patient([{"role": "system", "content": f"You write excellent multiple-choice quizzes. Rules: {rules}\n{QUIZ_TEXT_FORMAT}"},
                              {"role": "user", "content": user}], "chat", max_tokens=room, temperature=0.4)
        qs = _clean_quiz(parse_text_quiz(raw))
        if enough(len(qs)):
            tm = re.search(r'^\s*\W*(?:title|quiz)\s*[:\-–—]\s*(.+?)\W*$', raw, re.I | re.M)
            return {"title": (tm.group(1).strip() if tm else "Quiz")[:80], "questions": qs[:n]}
        print("[quiz] text format unusable too")
    except Exception as e:
        print(f"[quiz] text: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────
#  IMAGE INTENT + PROMPT WRITER
# ─────────────────────────────────────────────────────────────────────
IMG_RE = re.compile(
    r'(\b(generate|create|make|draw|paint|design|produce|render|sketch|illustrate|imagine|show me|give me|'
    r'can you (make|draw|create))\b[^.?!\n]{0,40}?\b(an? |the |some )?(image|images|picture|pictures|pic|photo|'
    r'photos|illustration|artwork|art|graphic|wallpaper|logo|poster|banner|sketch|portrait|thumbnail|drawing|'
    r'painting|icon|avatar|meme|scene|cartoon|anime)\b)|^/(imagine|image|draw|img)\b|^(draw|paint|sketch)\s', re.I)
IMG_NOT_RE = re.compile(r'\b(docker|container|disk|iso|vm|base64|css|html|<img|resize|compress|crop|upload|'
                        r'pillow|opencv|in python|in java|code|svg|alt text|describe|analy[sz]e|this image|'
                        r'the image|attached)\b', re.I)
IMG_FOLLOW_RE = re.compile(r'^(again|regenerate|redo|another( one)?|one more|try again|make it|change it|now make|'
                           r'same but|but make|more |less |add |remove |without )', re.I)

def wants_image(q: str, history: list) -> tuple[bool, str]:
    """Returns (is_image_request, previous_prompt_if_follow_up)."""
    prev = ""
    for h in reversed(history[-4:]):
        if isinstance(h, dict) and h.get("role") == "assistant":
            m = re.search(r'\[I generated this image: "(.+?)"\]', str(h.get("content", "")), re.S)
            if m: prev = m.group(1)
            break
    if prev and IMG_FOLLOW_RE.search(q.strip()):
        return True, prev
    if IMG_RE.search(q) and not IMG_NOT_RE.search(q) and not DIAGRAM_RE.search(q):
        return True, ""
    return False, ""

# exact teaching figures are drawn by the visual explainer, not painted by an image model
DIAGRAM_RE = re.compile(r'\b(flow ?-?charts?|flow diagrams?|process flow|decision trees?|swim ?-?lanes?|workflow|ray diagram|free[- ]body|vector diagram|force diagram|graph|plot|parabola|curve of|axes|coordinate|'
                        r'triangle|circle|angle|pendulum|projectile|inclined? plane|lens|mirror|spring|circuit|velocity|acceleration|'
                        r'trajectory|geometry|equation|function|y\s*=)\b', re.I)

_imgprompt_cache: dict = {}

def write_image_prompt(q: str, prev: str = "") -> str | None:
    k = (q.strip().lower(), prev)
    if k in _imgprompt_cache: return _imgprompt_cache[k]
    out = _write_image_prompt(q, prev)
    if out:
        _imgprompt_cache[k] = out
        if len(_imgprompt_cache) > 200: _imgprompt_cache.pop(next(iter(_imgprompt_cache)))
    return out

def _write_image_prompt(q: str, prev: str = "") -> str | None:
    system = ("You convert a user's request into ONE prompt for a text-to-image model (FLUX / SDXL).\n"
              "Write 40-90 English words: subject, action, setting, art style or photo style, lighting, colours, "
              "composition, camera/lens if photographic, quality words (highly detailed, sharp focus). "
              "Put any text that must appear in the image inside double quotes. Output ONLY the prompt.\n"
              "If the request is sexual, sexualises anyone, shows a minor in an inappropriate way, is gore, or asks for "
              "a photorealistic image of a real named person, output exactly: REFUSE")
    user = (f"Previous image prompt: {prev}\nChange requested: {q}" if prev else q)
    try:
        out, _ = llm([{"role": "system", "content": system}, {"role": "user", "content": user[:800]}],
                     "fast", max_tokens=220, temperature=0.7, max_attempts=6, budget=25)
        out = out.strip().strip('"').strip()
        if out.upper().startswith("REFUSE"): return None
        return out[:900]
    except Exception as e:
        print(f"[imgprompt] {e}")
        base = re.sub(r'^\W*(please\s+)?(can you\s+)?(generate|create|make|draw|paint|design|render|show me|give me)'
                      r'\s+(me\s+)?(an?\s+)?(image|picture|photo|drawing|painting)?\s*(of\s+)?', '', q, flags=re.I)
        return (f"{prev}, {base}" if prev else base or q) + ", highly detailed, beautiful lighting, sharp focus"


# ─────────────────────────────────────────────────────────────────────
#  FREE IMAGE GENERATION — background jobs, many free engines, tried in
#  rounds until one succeeds. Engine names are never sent to the browser.
#    • Cloudflare Workers AI  FLUX-1-schnell, SDXL-Lightning, DreamShaper (CF_* env)
#    • Hugging Face Inference (HF_TOKEN)        FLUX.1-schnell, SDXL
#    • Hugging Face Spaces  (no key needed)     any FLUX / SD Space in HF_SPACES
#    • AI Horde             (no key, community GPUs — always available, slower)
#    • Pollinations         (only if ALLOW_POLLINATIONS=1)
# ─────────────────────────────────────────────────────────────────────
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
_prov_cool: dict[str, float] = {}
NEG = "blurry, lowres, deformed, bad anatomy, extra fingers, watermark, signature, text artifacts, jpeg artifacts"

class Skip(Exception): pass

def _job_set(job: dict, **kw):
    with JOBS_LOCK: job.update(kw)

def _check_image(data: bytes, ctype: str = "") -> tuple[bytes, str]:
    ctype = (ctype or "").split(";")[0].strip()
    if data[:3] == b"\xff\xd8\xff": ctype = "image/jpeg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n": ctype = "image/png"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP": ctype = "image/webp"
    elif not ctype.startswith("image/"): raise RuntimeError("not an image")
    if len(data) < 8000: raise RuntimeError("image too small (probably an error picture)")
    return data, ctype

def _cooling(name: str) -> bool:
    return time.time() < _prov_cool.get(name, 0)

# ── Cloudflare Workers AI ──
CF_IMAGE_MODELS = _env_list("CF_IMAGE_MODELS", ["@cf/black-forest-labs/flux-1-schnell",
                                                 "@cf/bytedance/stable-diffusion-xl-lightning",
                                                 "@cf/lykon/dreamshaper-8-lcm"])

def gen_cloudflare(job, prompt, w, h, left):
    tok = os.environ.get("CF_API_TOKEN", "").strip()
    if not (CF_ACC and tok): raise Skip()
    last = None
    for model in CF_IMAGE_MODELS:
        if _cooling("cf:" + model): continue
        body = {"prompt": prompt[:2000], "seed": random.randint(1, 2_000_000_000)}
        if "flux" in model: body["steps"] = 6
        else: body.update(width=w, height=h, negative_prompt=NEG)
        try:
            r = HTTP.post(f"https://api.cloudflare.com/client/v4/accounts/{CF_ACC}/ai/run/{model}",
                          headers={"Authorization": f"Bearer {tok}"}, json=body, timeout=min(90, left))
            if r.status_code == 429:
                _prov_cool["cf:" + model] = time.time() + 1800; raise RuntimeError("daily free allowance used")
            r.raise_for_status()
            if "json" in r.headers.get("content-type", ""):
                b64 = (r.json().get("result") or {}).get("image")
                if not b64: raise RuntimeError("no image")
                return _check_image(base64.b64decode(b64))
            return _check_image(r.content, r.headers.get("content-type", ""))
        except Exception as e:
            last = e; print(f"[cf-img] {model}: {e}")
    raise last or Skip()

# ── Hugging Face Inference (needs free HF_TOKEN) ──
HF_IMAGE_MODELS = _env_list("HF_IMAGE_MODELS", ["black-forest-labs/FLUX.1-schnell",
                                                 "stabilityai/stable-diffusion-xl-base-1.0"])

def gen_hf_inference(job, prompt, w, h, left):
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok: raise Skip()
    last = None
    for model in HF_IMAGE_MODELS:
        if _cooling("hfi:" + model): continue
        try:
            r = HTTP.post(f"https://router.huggingface.co/hf-inference/models/{model}",
                          headers={"Authorization": f"Bearer {tok}", "Accept": "image/png"}, timeout=min(90, left),
                          json={"inputs": prompt[:1500], "parameters": {"width": w, "height": h}})
            if r.status_code in (402, 429):
                _prov_cool["hfi:" + model] = time.time() + 3600; raise RuntimeError(f"quota ({r.status_code})")
            r.raise_for_status()
            return _check_image(r.content, r.headers.get("content-type", ""))
        except Exception as e:
            last = e; print(f"[hf-inf] {model}: {e}")
    raise last or Skip()

# ── Any Gradio Space on Hugging Face (free, no key) ──
HF_SPACES = _env_list("HF_SPACES", ["black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.1-dev",
                                     "stabilityai/stable-diffusion-3.5-large-turbo",
                                     "stabilityai/stable-diffusion-3.5-large"])
_space_ep: dict[str, tuple] = {}

def _space_host(s: str) -> str:
    s = s.strip().removeprefix("https://").rstrip("/")
    return s if s.endswith(".hf.space") else re.sub(r'[^a-z0-9-]', '-', s.lower().replace("/", "-")) + ".hf.space"

def _space_endpoint(host: str, hdr: dict):
    if host in _space_ep: return _space_ep[host]
    info = HTTP.get(f"https://{host}/gradio_api/info", headers=hdr, timeout=15)
    info.raise_for_status()
    eps = info.json().get("named_endpoints", {})
    for name in ["/infer", "/generate", "/generate_image", "/run", "/predict"] + list(eps):
        ep = eps.get(name)
        if ep and any("prompt" in (pp.get("parameter_name") or pp.get("label") or "").lower()
                      for pp in ep.get("parameters", [])):
            _space_ep[host] = (name, ep["parameters"]); return _space_ep[host]
    raise RuntimeError("no text-to-image endpoint")

def _space_args(params: list, prompt: str, w: int, h: int) -> list:
    out = []
    for pp in params:
        n = (pp.get("parameter_name") or pp.get("label") or "").lower()
        d = pp.get("parameter_default") if pp.get("parameter_has_default") else None
        if "negative" in n:                 v = NEG
        elif "prompt" in n:                 v = prompt[:1500]
        elif "random" in n:                 v = True
        elif "seed" in n:                   v = random.randint(0, 2_000_000_000)
        elif "width" in n:                  v = w
        elif "height" in n:                 v = h
        else:                               v = d
        out.append(v)
    return out

def _find_file(obj):
    if isinstance(obj, dict):
        if obj.get("url") or obj.get("path"): return obj
        for k in ("image", "value"):
            if k in obj:
                f = _find_file(obj[k])
                if f: return f
    if isinstance(obj, list):
        for x in obj:
            f = _find_file(x)
            if f: return f
    return None

def gen_hf_spaces(job, prompt, w, h, left):
    tok = os.environ.get("HF_TOKEN", "").strip()
    hdr = {"Authorization": f"Bearer {tok}"} if tok else {}
    last, t_end = None, time.time() + left
    for space in HF_SPACES:
        host = _space_host(space)
        if _cooling("space:" + host): continue
        if t_end - time.time() < 20: break
        try:
            ep, params = _space_endpoint(host, hdr)
            r = HTTP.post(f"https://{host}/gradio_api/call{ep}", headers=hdr, timeout=30,
                          json={"data": _space_args(params, prompt, w, h)})
            r.raise_for_status()
            eid = r.json()["event_id"]
            event = None
            with HTTP.get(f"https://{host}/gradio_api/call{ep}/{eid}", headers=hdr, stream=True,
                          timeout=min(150, t_end - time.time())) as s:
                for line in s.iter_lines(decode_unicode=True):
                    if not line: continue
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:") and event == "complete":
                        f = _find_file(json.loads(line[5:].strip()))
                        if not f: raise RuntimeError("no image in result")
                        url = f.get("url") or f"https://{host}/gradio_api/file={f['path']}"
                        img = HTTP.get(url, headers=hdr, timeout=60); img.raise_for_status()
                        return _check_image(img.content, img.headers.get("content-type", ""))
                    elif line.startswith("data:") and event == "error":
                        raise RuntimeError(f"space busy: {line[5:].strip()[:120]}")
            raise RuntimeError("stream ended")
        except Exception as e:
            last = e; print(f"[space] {host}: {e}")
            _prov_cool["space:" + host] = time.time() + 300   # quota / sleeping — rest it 5 min
    raise last or Skip()

# ── AI Horde (keyless, always free) ──
def gen_horde(job, prompt, w, h, left):
    hdr = {**HORDE_HDR, "apikey": HORDE_KEY}
    tries = [(["AlbedoBase XL (SDXL)", "Juggernaut XL", "ICBINP XL"], 1024, 1024),
             (["AlbedoBase XL (SDXL)", "Juggernaut XL", "Deliberate", "stable_diffusion"], 768, 768),
             (["Deliberate", "Dreamshaper", "stable_diffusion"], 512, 512)]
    gid = None
    for models, ww, hh in tries:
        r = HTTP.post(f"{HORDE}/generate/async", headers=hdr, timeout=30, json={
            "prompt": f"{prompt[:900]} ### {NEG}",
            "params": {"sampler_name": "k_euler_a", "cfg_scale": 6.5, "steps": 25, "width": ww, "height": hh,
                       "n": 1, "karras": True},
            "nsfw": False, "censor_nsfw": True, "trusted_workers": False, "slow_workers": True,
            "allow_downgrade": True, "shared": False, "r2": True, "models": models})
        if r.status_code in (200, 202):
            gid = r.json().get("id"); break
        print(f"[horde] {ww}px rejected: {r.status_code} {r.text[:160]}")
    if not gid: raise RuntimeError("horde rejected request")
    t0 = time.time()
    try:
        while time.time() - t0 < min(300, left):
            time.sleep(4)
            c = HTTP.get(f"{HORDE}/generate/check/{gid}", headers=HORDE_HDR, timeout=15).json()
            if c.get("faulted") or c.get("is_possible") is False: raise RuntimeError("horde faulted")
            if c.get("done"): break
            if c.get("processing"):
                _job_set(job, stage="Painting the details…", progress=80)
            else:
                wt = c.get("wait_time", 0) or 0
                _job_set(job, stage=f"Your image is in the free queue — about {max(5, wt)}s…",
                         progress=min(72, 40 + int(30 * (1 - min(wt, 120) / 120))))
        else:
            raise RuntimeError("horde timeout")
        st = HTTP.get(f"{HORDE}/generate/status/{gid}", headers=HORDE_HDR, timeout=20).json()
        gens = st.get("generations") or []
        if not gens or gens[0].get("censored"): raise RuntimeError("no image / filtered")
        img = gens[0]["img"]
        if img.startswith("http"):
            g = HTTP.get(img, timeout=60); g.raise_for_status()
            return _check_image(g.content, g.headers.get("content-type", "image/webp"))
        return _check_image(base64.b64decode(img), "image/webp")
    except Exception:
        try: HTTP.delete(f"{HORDE}/generate/status/{gid}", headers=HORDE_HDR, timeout=10)
        except Exception: pass
        raise

# ── Pollinations public endpoint (no key). Called from the server and every reply is checked,
#    so its "busy" page can never reach the user. Turn off with ALLOW_POLLINATIONS=0 ──
def gen_pollinations(job, prompt, w, h, left):
    if not _on("ALLOW_POLLINATIONS"): raise Skip()
    r = HTTP.get(f"https://image.pollinations.ai/prompt/{quote(prompt[:900])}", timeout=min(90, left),
                 params={"width": w, "height": h, "model": "flux", "nologo": "true", "private": "true",
                         "seed": random.randint(1, 99_999_999)})
    if r.status_code != 200: raise RuntimeError(f"pollinations {r.status_code}")
    if re.search(r'busy|rate.?limit|queue|full', r.headers.get("x-error", "") + r.headers.get("x-status", ""), re.I):
        raise RuntimeError("pollinations busy")
    return _check_image(r.content, r.headers.get("content-type", ""))

IMAGE_ENGINES = [("cf", gen_cloudflare), ("hfi", gen_hf_inference), ("spaces", gen_hf_spaces),
                 ("poll", gen_pollinations), ("horde", gen_horde)]
FRIENDLY = ["Painting your image…", "Adding colours and light…", "Trying another free painter…",
            "Almost there — polishing details…"]

def _run_image_job(job_id: str, prompt: str, w: int, h: int):
    job = JOBS[job_id]
    deadline = time.time() + 7 * 60
    _job_set(job, status="running", stage=FRIENDLY[0], progress=12)
    rnd = 0
    while time.time() < deadline:
        for n, (key, fn) in enumerate(IMAGE_ENGINES):
            left = deadline - time.time()
            if left < 15: break
            if _cooling(key): continue
            _job_set(job, stage=FRIENDLY[min(n + rnd, len(FRIENDLY) - 1)] if (n or rnd) else FRIENDLY[0],
                     progress=min(70, 15 + 12 * n + 8 * rnd))
            try:
                data, ctype = fn(job, prompt, w, h, left)
                _job_set(job, status="done", progress=100, stage="Done",
                         image=f"data:{ctype};base64,{base64.b64encode(data).decode()}")
                print(f"[image] ✓ {key} ({len(data)//1024} KB)")
                return
            except Skip:
                continue
            except Exception as e:
                print(f"[image] {key} failed: {e}")
        rnd += 1
        _job_set(job, stage="The free painters are busy — trying again automatically…", progress=min(70, 30 + 8 * rnd))
        time.sleep(min(30, 8 * rnd))
    _job_set(job, status="error", progress=100, error="busy")

def _janitor():
    n = 0
    while True:
        time.sleep(120); n += 1
        cut = time.time() - 15 * 60
        with JOBS_LOCK:
            for k in [k for k, v in JOBS.items() if v["created"] < cut]: JOBS.pop(k, None)
        if n % 180 == 0: discover_all()          # refresh model lists every 6 hours


# ─────────────────────────────────────────────────────────────────────
#  STATIC REPLIES
# ─────────────────────────────────────────────────────────────────────
IDENTITY = {
    "who are you":       "I'm Zippy, an AI assistant made by Arul Vethathiri! 🤖",
    "what are you":      "I'm Zippy — an AI assistant made by Arul Vethathiri. 🤖",
    "who made you":      "Arul Vethathiri, a Class 11 student. 👨‍💻",
    "who created you":   "I was created by Arul Vethathiri. 👨‍💻",
    "who built you":     "Built by Arul Vethathiri. 👨‍💻",
    "what is your name": "I'm Zippy! 😊",
    "what can you do": ("I can chat, code, do maths, write, search the web for live news, prices and weather, "
                        "look at your photos and read handwriting, generate images for free, make "
                        "interactive quizzes, animate concepts, and turn your notes into a two-voice podcast. 💬"),
    "are you an ai":     "Yes — Zippy AI, made by Arul Vethathiri. 🤖",
    "are you human":     "Nope, I'm Zippy — an AI, but a capable one! 😄",
}

# "are you chatgpt?", "which model are you?", "who trained you?" — always Zippy, in any wording
IDENTITY_Q_RE = re.compile(
    r"^\s*(hey |hi |so |ok |okay |tell me,? )?(zippy,? )?("
    r"(are|r) (you|u) (chat ?gpt|gpt[\w.-]*|open ?ai|llama|gemini|bard|qwen|mistral|claude|deepseek|gemma|copilot|grok)\b|"
    r"(which|what) (ai |llm |language )?(model|llm|ai|engine|version|gpt)( (are|r) (you|u)| (do|does) (you|u|zippy) (use|run on)| (is|powers|runs) (this|zippy|you))|"
    r"(who|which company) (trained|developed|built|made|created|owns|powers|programmed) (you|u|zippy)|"
    r"(are|r) (you|u) (made|built|trained|developed|created|powered) by (open ?ai|google|meta|microsoft|alibaba|anthropic|deepseek)|"
    r"(is|are) (you|u|this|zippy) (based on|built on|powered by|running on) (chat ?gpt|gpt|open ?ai|llama|gemini|claude)"
    r")", re.I)
IDENTITY_MODEL_REPLY = ("I'm **Zippy**, an AI assistant made by Arul Vethathiri. 🤖 Behind the scenes Zippy picks the fastest free AI "
                        "engine available for each question, but you're always talking to Zippy.")

# Some engines still introduce themselves by their own name. A reply must never do that: Zippy is Zippy.
_BRAND = (r"(?:chat ?gpt(?:[- ]?\d[\w.]*)?|gpt[- ]?(?:oss[\w.-]*|\d[\w.-]*)|open ?ai(?:'s)?(?: (?:language )?model)?|"
          r"llama[\w.-]*(?: \d[\w.]*)?|meta ai|gemini[\w.-]*|bard|gemma[\w.-]*|qwen[\w.-]*|mistral(?: ai)?|claude[\w.-]*|"
          r"deepseek[\w.-]*|nemotron[\w.-]*|copilot|grok)")
_MAKER = r"(?:open ?ai|meta(?: ai| platforms)?|google(?: deepmind)?|deepmind|alibaba(?: cloud)?|the qwen team|mistral(?: ai)?|anthropic|deepseek|microsoft|nvidia|x\.?ai)"
_SELF_ID = [
    (re.compile(r"\b(I(?:'m| am| was)|I've been)\s+(?:an? )?(?:AI |large )?(?:language )?(?:model|assistant|chatbot)?\s*"
                r"(?:developed|created|made|trained|built|designed|programmed)\s+by\s+" + _MAKER + r"\b", re.I),
     r"\1 Zippy, an AI assistant made by Arul Vethathiri"),
    (re.compile(r"\b(I(?:'m| am))\s+(?:an? |the )?(?:version of |model called |assistant called )?" + _BRAND + r"\b", re.I), r"\1 Zippy"),
    (re.compile(r"\b(As|as)\s+(?:an? |the )?" + _BRAND + r"(?: model| assistant)?\b", re.I), r"\1 Zippy"),
    (re.compile(r"\b(my name is|you can call me|I go by)\s+" + _BRAND + r"\b", re.I), r"\1 Zippy"),
    (re.compile(r"\b((?:I|my (?:model|answers?|responses?))(?:'m| am| is| are)?\s+(?:based on|built on|powered by|running on|trained by|developed by|created by|made by))\s+"
                r"(?:the )?(?:" + _BRAND + "|" + _MAKER + r")(?:'s)?(?: (?:model|architecture|technology|team))?\b", re.I),
     lambda m: re.sub(r"(based on|built on|powered by|running on)$", "made by", m.group(1).rstrip()) + " Arul Vethathiri"),
    (re.compile(r"\b(trained|developed|created|made|built) by " + _MAKER + r"(?=[^.!?\n]{0,40}\b(I|me|my)\b)", re.I), r"\1 by Arul Vethathiri"),
    (re.compile(r"(\bZippy\b[^.!?\n]{0,70}?)\b(?:trained|developed|created|made|built|designed) by " + _MAKER + r"\b", re.I),
     r"\1made by Arul Vethathiri"),
]

def zippy_brand(text: str) -> str:
    """Rewrite only an engine introducing ITSELF (\"I'm ChatGPT\", \"I was trained by OpenAI\"); talk about those products stays."""
    if not text or not isinstance(text, str) or not re.search(_BRAND + "|" + _MAKER, text, re.I): return text
    for rx, rep in _SELF_ID:
        text = rx.sub(rep, text)
    return text

def _brand_all(v, depth=0):
    if depth > 8: return v
    if isinstance(v, str): return zippy_brand(v)
    if isinstance(v, list): return [_brand_all(x, depth + 1) for x in v]
    if isinstance(v, dict): return {k: (_brand_all(x, depth + 1) if k in ("say", "title", "explain", "answer", "summary", "text", "t",
                                                                          "q", "question", "explanation", "solution", "steps", "lines",
                                                                          "questions", "cards", "front", "back") else x) for k, x in v.items()}
    return v
SOCIAL = {"thanks": "You're welcome! 😊", "thank you": "Happy to help! 🌟", "bye": "Goodbye! 👋",
          "goodbye": "See you! 👋", "good night": "Good night! 🌙", "hello": "Hey! What do you need? 👋",
          "hi": "Hi! What's up? 😊", "hey": "Hey! 👋", "ok": "Sure, let me know if you need anything. 👍",
          "okay": "Sure! 👍"}


# ─────────────────────────────────────────────────────────────────────
#  REQUEST MODELS
# ─────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: list = []
    query: str | None = None          # the user's raw question (no app instructions)
    images: list = []                 # [{data: base64, mime}] — max 3
    language: str | None = None
    search: bool | None = None        # hint from the app
    domains: list[str] = []           # trusted news domains
    mode: str | None = None           # "raw" = plain completion (chat titles)
    nocache: bool = False             # Retry button → always make a fresh answer
    prefs: dict = {}                  # app settings (tone, length, language rule…) — replaces a long instruction block
    saver: str = "max"                # quota saver: "max" | "balanced" | "quality"
    material: str = ""                # text picked on the device from the user's PDF / notes (reader)

class OcrRequest(BaseModel):
    image: str                        # base64 (or data URL), keep under ~1 MB
    mime: str = "image/jpeg"
    language: str | None = None

class ImageRequest(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024


def slim_history(hist: list, turns: int = 6) -> list:
    """Old messages cost tokens on every request: keep the last few, shortened."""
    out = []
    for h in (hist or [])[-turns:]:
        if not (isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content")): continue
        c = re.sub(r'\s+', ' ', str(h["content"])).strip()
        lim = 500 if h["role"] == "user" else 700
        out.append({"role": h["role"], "content": c if len(c) <= lim else c[:lim] + " …"})
    return out

# ── Saved answers: the same standalone question is answered once and reused (no AI quota) ──
ANSWER_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
FOLLOWUP_RE = re.compile(r'\b(it|its|this|that|these|those|he|she|they|him|her|them|his|their|above|previous|again|'
                         r'more|continue|same|also|else|another|next|last|earlier|before|why not|really)\b', re.I)
PREF_LINE_RE = re.compile(r'^(Reply .*|Respond .*|Keep responses.*|Provide complete.*|Be thorough.*|Be extremely concise.*|'
                          r'Be comprehensive.*|Do not use emojis\.|Use Indian number formatting.*|After answering, suggest.*)$', re.M)

def answer_key(q: str, req) -> tuple | None:
    if req.nocache or req.images or "ATTACHED FILE CONTENT" in req.message: return None
    if len(q.split()) < 3 or FOLLOWUP_RE.search(q): return None          # depends on the conversation
    prefs = json.dumps(req.prefs, sort_keys=True) if req.prefs else "|".join(PREF_LINE_RE.findall(req.message))
    return (re.sub(r'[\W_]+', ' ', q.lower()).strip(), (req.language or "").lower(), prefs, req.saver)

_ASCII_HEAD = re.compile(r'^#{1,6}[^\n]*\b(ascii|text[- ]?(art|animation|diagram)|animation)\b[^\n]*\n+(?=```)', re.I | re.M)
_ASCII_BLOCK = re.compile(r'```(?:text|ascii|plaintext|txt|)\s*\n(?:(?!```)[\s\S])*?\bframe\s*\d+\b(?:(?!```)[\s\S])*?```\n?', re.I)
_ANIM_CODE = re.compile(r'(?:^#{1,6}[^\n]*\n+)?(?:^[^\n#`][^\n]*\b(script|code|run it|save (the following|this))\b[^\n]*\n+)?'
                        r'```[a-z0-9]*\s*\n(?:(?!```)[\s\S])*?\b(matplotlib|FuncAnimation|pygame|manim|vpython|turtle|p5\.js|'
                        r'requestAnimationFrame|plt\.show|tkinter)\b(?:(?!```)[\s\S])*?```\n?', re.I | re.M)
_REQ = threading.local()
def _strip_ascii_art(t: str) -> str:
    """A text answer must not contain fake 'animations': ASCII frames, or programs that animate/plot (unless code was asked for)."""
    if not t or "```" not in t: return t
    t2 = _ASCII_HEAD.sub("", t)
    t2 = _ASCII_BLOCK.sub("", t2)
    if not getattr(_REQ, "code_ok", False):
        t2 = _ANIM_CODE.sub("", t2)
        t2 = re.sub(r'^#{1,6}[^\n]*\b(animation|simulation|visuali[sz]ation)\b[^\n]*\(\s*(python|matplotlib|code|js|javascript)[^\n]*\n+(?=#|\Z)', "", t2, flags=re.I | re.M)
    return re.sub(r'\n{3,}', '\n\n', t2) if t2 != t else t

def _out(reply="", thinking="", sources=None, **extra):
    reply = zippy_brand(_strip_ascii_art(reply))
    d = {"reply": reply, "thinking": thinking, "searched": bool(sources), "sources": sources or []}
    for k in ("scene", "quiz", "flashcards"):
        if isinstance(extra.get(k), dict): extra[k] = _brand_all(extra[k])
    d.update(extra); return d

def _busy(exc: Exception):
    """Everything is rate-limited right now. The app waits quietly and asks again."""
    secs = max(5.0, min(60.0, _soonest("chat") or 20.0))
    return _out("", retry=True, retry_after=round(secs))

def _extract_query(message: str) -> str:
    i = message.rfind("\nUser: ")
    if i >= 0: return message[i + 7:].strip()
    if message.startswith("User: "): return message[6:].strip()
    return message.strip()


# ─────────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "Zippy running", "date": today_str(), "time": now_str(),
            "chat_providers": {p.name: {"keys": len(p.keys), "chat": p.models["chat"][:3], "vision": p.models["vision"][:2]}
                               for p in PROVIDERS},
            "keyless_fallback": "AI Horde",
            "image_engines": {"cloudflare": bool(CF_ACC and os.environ.get("CF_API_TOKEN")),
                              "huggingface_inference": bool(os.environ.get("HF_TOKEN")),
                              "huggingface_spaces": len(HF_SPACES), "ai_horde": True,
                              "pollinations": _on("ALLOW_POLLINATIONS")},
            "natural_voice": edge_tts is not None}

# ─────────────────────────────────────────────────────────────────────
#  REAL QUOTA — only what the providers themselves report, never a guess
# ─────────────────────────────────────────────────────────────────────
QUOTA_RE = re.compile(r"\b(quota|rate[- ]?limits?|usage limits?|api limits?|daily limits?|free (tier )?limits?|"
                      r"(requests?|tokens?|credits?|messages?|calls?|questions?)\s+(are\s+|do (i|you|we) have\s+)?(left|remaining)|"
                      r"remaining\s+(requests?|tokens?|credits?|quota|limit|usage)|how (much|many) (quota|usage|requests?|credits?|tokens?)|"
                      r"limits? (left|remaining|reset)|when (does|will) (the |my |your )?(limit|quota) reset)\b", re.I)
QUOTA_CTX_RE = re.compile(r"\b(my|your|zippy|our|left|remaining|api|today|now|provider|providers|ai|used|usage|reset|still|"
                          r"current|real|exact|check|show)\b", re.I)
QUOTA_NOT_RE = re.compile(r"\b(reservation|caste|obc|sc/st|ews|visa|immigration|import|export|fishing|sports quota|management quota|"
                          r"nri quota|quota system|seat)\b", re.I)

def wants_quota(q: str) -> bool:
    return bool(QUOTA_RE.search(q)) and not QUOTA_NOT_RE.search(q) and (bool(QUOTA_CTX_RE.search(q)) or len(q.split()) <= 4)

_PROBE_KEY = {"ts": 0.0, "or": {}}

def _openrouter_key_info() -> list[dict]:
    """OpenRouter has a free endpoint that tells the key's real credit, limit and free-tier status."""
    out = []
    p = next((x for x in PROVIDERS if x.name == "openrouter"), None)
    if not p: return out
    for ki, key in enumerate(p.keys):
        if not key: continue
        try:
            r = HTTP.get("https://openrouter.ai/api/v1/key", headers=_auth(key), timeout=10)
            if r.status_code == 200:
                d = (r.json() or {}).get("data") or {}
                out.append({"key": ki, "label": d.get("label"), "usage": d.get("usage"), "limit": d.get("limit"),
                            "limit_remaining": d.get("limit_remaining"), "is_free_tier": d.get("is_free_tier"),
                            "rate_limit": d.get("rate_limit")})
        except Exception as e:
            print(f"[quota] openrouter key info: {e}")
    return out

def _probe_one(p: Provider, ki: int, key: str, mid: str) -> None:
    """One tiny request (1 output token) just to read the provider's limit headers."""
    body = {"model": mid, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0}
    try:
        r = HTTP.post(p.base + p.chat_path, json=body, timeout=12, headers={**_auth(key), **p.headers})
        _note_limits(p.name, ki, mid, r.headers)
        if r.status_code == 200:
            try: _usage(p.name, r.json())
            except Exception: pass
        elif r.status_code == 429:
            _cool(p.name, ki, mid, _retry_after(r))
    except Exception as e:
        print(f"[quota] probe {p.name}: {type(e).__name__}")

def probe_limits(max_age: float = 600) -> None:
    """Refresh the figures for every provider with a key whose last report is older than max_age seconds."""
    now, jobs = time.time(), []
    for p in PROVIDERS:
        if p.keys == [""] or p.name in ("pollinations", "llm7", "blockrun"): continue   # public endpoints report nothing
        mid = (p.models.get("fast") or p.models["chat"] or [None])[0]
        if not mid: continue
        for ki, key in enumerate(p.keys):
            if not key or now < key_dead.get((p.name, ki), 0): continue
            fresh = [d for (pn, k, _), d in LIMITS.items() if pn == p.name and k == ki and now - d["ts"] < max_age]
            if not fresh: jobs.append(EXEC.submit(_probe_one, p, ki, key, mid))
    if now - _PROBE_KEY["ts"] > max_age:
        jobs.append(EXEC.submit(lambda: _PROBE_KEY.update(ts=time.time(), **{"or": _openrouter_key_info()})))
    for j in jobs:
        try: j.result(timeout=15)
        except Exception: pass

def _limits_table() -> dict:
    now, left = time.time(), {}
    for (pn, ki, mid), d in LIMITS.items():
        if now - d["ts"] > 3 * 3600: continue
        left.setdefault(pn, {})[mid if ki == 0 else f"{mid} (key {ki + 1})"] = {
            "requests_left": d["req_left"], "request_limit": d["req_limit"],
            "requests_reset_in_s": max(0, round(d["req_reset"] - now)) if d["req_left"] is not None else None,
            "tokens_left_this_minute": d["tok_left"] if now < d["tok_reset"] else d.get("tok_limit"),
            "token_limit_per_minute": d.get("tok_limit"),
            "long_tokens_left": d.get("long_tok_left"), "long_token_limit": d.get("long_tok_limit"),
            "long_period": d.get("long_tok_period") or None,
            "checked_s_ago": round(now - d["ts"]), "resting_s": max(0, round(cooldown.get((pn, ki, mid), 0) - now)),
            "raw_headers": d.get("raw", {})}
    return left

def _span(sec: float) -> str:
    if sec >= 7200: return f"{int(sec // 3600)} h {int(sec % 3600 // 60)} min"
    return fmt_wait(sec)

def _n(v) -> str:
    return "—" if v is None else f"{v:,}" if isinstance(v, int) else str(v)

def quota_report(probe: bool = True) -> str:
    """A plain answer to 'how much quota is left?' built ONLY from the providers' own numbers."""
    if probe: probe_limits()
    _new_day()
    tab, now = _limits_table(), time.time()
    lines = ["## Zippy's AI quota — live figures from the providers", ""]
    if tab:
        lines += ["| Provider · model | Requests left | Limit | Resets in | Tokens left this minute |", "|---|---|---|---|---|"]
        for pn, ms in sorted(tab.items()):
            for mid, v in ms.items():
                rst = _span(v["requests_reset_in_s"]) if v["requests_reset_in_s"] else "—"
                tok = _n(v["tokens_left_this_minute"]) + (f" / {_n(v['token_limit_per_minute'])}" if v["token_limit_per_minute"] else "")
                rest = f" (resting {_span(v['resting_s'])})" if v["resting_s"] > 5 else ""
                lines.append(f"| {pn} · {mid}{rest} | {_n(v['requests_left'])} | {_n(v['request_limit'])} | {rst} | {tok} |")
        longs = [(pn, mid, v) for pn, ms in tab.items() for mid, v in ms.items() if v["long_tokens_left"] is not None]
        for pn, mid, v in longs:
            lines.append(f"\n- **{pn}** tokens left this {v['long_period'] or 'period'}: {_n(v['long_tokens_left'])}"
                         + (f" of {_n(v['long_token_limit'])}" if v["long_token_limit"] else ""))
    for o in _PROBE_KEY.get("or") or []:
        lim = "no credit limit" if o.get("limit") is None else f"limit {o['limit']}, remaining {o.get('limit_remaining')}"
        rl = o.get("rate_limit") or {}
        lines.append(f"- **openrouter** (key {o['key'] + 1}): {'free tier' if o.get('is_free_tier') else 'paid tier'}, "
                     f"credit used {o.get('usage')}, {lim}" + (f", rate limit {rl.get('requests')} requests per {rl.get('interval')}" if rl else ""))
    silent = sorted({p.name for p in PROVIDERS} - set(tab) - ({"openrouter"} if _PROBE_KEY.get("or") else set()))
    if silent:
        lines.append(f"\n_{', '.join(silent)}: these services don't send remaining-quota figures with their replies, so Zippy can't "
                     "read an exact number for them (check their own dashboards)._")
    if not tab and not _PROBE_KEY.get("or"):
        lines.append("None of the connected providers reported a figure just now (they may be resting after a limit). Try again in a minute.")
    lines += ["", f"**Used by Zippy today:** {USAGE['ai_calls']} AI calls · ~{round((USAGE['prompt_tokens'] + USAGE['completion_tokens']) / 1000)}k tokens · "
              f"{USAGE['saved_answers']} answers reused for free · {USAGE['skipped_calls']} calls skipped to stay under limits."]
    return "\n".join(lines)

@app.get("/stats")
def stats(probe: int = 0):
    """How much AI quota was used today, how much was saved, and what each provider says is left (probe=1: ask them now)."""
    if probe: probe_limits()
    return {"usage_today": USAGE, "limits": _limits_table(), "openrouter_keys": _PROBE_KEY.get("or") or [],
            "silent_providers": sorted({p.name for p in PROVIDERS} - set(_limits_table())),
            "saved_answers_in_memory": len(ANSWER_CACHE), "topic_lookups_in_memory": len(_search_cache)}

@app.get("/ping")
def ping():
    return {"ok": True}



# ─────────────────────────────────────────────────────────────────────
#  NATURAL VOICE — free Microsoft neural voices (edge-tts, no key).
#  Made on the server, so every phone and computer hears the same voice.
# ─────────────────────────────────────────────────────────────────────
try:
    import edge_tts
except Exception:
    edge_tts = None
    print("[tts] edge-tts not installed — add `edge-tts` to requirements.txt for natural voices")

#              male voice                         female voice
TTS_VOICES = {
    # One voice for every English setting, on every device: Microsoft's most human, expressive neural voices
    "en-GB": ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "en-US": ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "en-IN": ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "en-AU": ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "en-IE": ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "en":    ("en-US-AndrewMultilingualNeural",   "en-US-AvaMultilingualNeural"),
    "ta":    ("ta-IN-ValluvarNeural",             "ta-IN-PallaviNeural"),
    "hi":    ("hi-IN-MadhurNeural",               "hi-IN-SwaraNeural"),
    "te":    ("te-IN-MohanNeural",                "te-IN-ShrutiNeural"),
    "kn":    ("kn-IN-GaganNeural",                "kn-IN-SapnaNeural"),
    "ml":    ("ml-IN-MidhunNeural",               "ml-IN-SobhanaNeural"),
    "bn":    ("bn-IN-BashkarNeural",              "bn-IN-TanishaaNeural"),
    "mr":    ("mr-IN-ManoharNeural",              "mr-IN-AarohiNeural"),
    "gu":    ("gu-IN-NiranjanNeural",             "gu-IN-DhwaniNeural"),
    "pa":    ("pa-IN-OjasNeural",                 "pa-IN-VaaniNeural"),
    "ar":    ("ar-SA-HamedNeural",                "ar-SA-ZariyahNeural"),
    "fr":    ("fr-FR-RemyMultilingualNeural",     "fr-FR-VivienneMultilingualNeural"),
    "de":    ("de-DE-FlorianMultilingualNeural",  "de-DE-SeraphinaMultilingualNeural"),
    "es":    ("es-ES-AlvaroNeural",               "es-ES-ElviraNeural"),
    "pt":    ("pt-PT-DuarteNeural",               "pt-PT-RaquelNeural"),
    "it":    ("it-IT-GiuseppeMultilingualNeural", "it-IT-ElsaNeural"),
    "ru":    ("ru-RU-DmitryNeural",               "ru-RU-SvetlanaNeural"),
    "ja":    ("ja-JP-KeitaNeural",                "ja-JP-NanamiNeural"),
    "zh":    ("zh-CN-YunxiNeural",                "zh-CN-XiaoxiaoNeural"),
    "ko":    ("ko-KR-InJoonNeural",               "ko-KR-SunHiNeural"),
    "el":    ("el-GR-NestorasNeural",             "el-GR-AthinaNeural"),
    "tr":    ("tr-TR-AhmetNeural",                "tr-TR-EmelNeural"),
}
_tts_voices: list | None = None
_tts_cache: "OrderedDict[tuple, bytes]" = OrderedDict()
_tts_jobs: dict = {}          # pieces being made right now: one making, any number of listeners
_tts_bad: set = set()         # preferred voices that failed (then the catalogue picks another)

async def _voice_catalog() -> list:
    global _tts_voices
    if _tts_voices is None:
        try:
            _tts_voices = await asyncio.wait_for(edge_tts.list_voices(), 15)
            print(f"[tts] {len(_tts_voices)} voices available")
        except Exception as e:
            print(f"[tts] voice list: {e}"); return []
    return _tts_voices

async def pick_voice(lang: str, gender: str) -> str:
    """The preferred voice straight away (never waits for the catalogue); another one only if it ever failed."""
    lang = lang or "en-GB"
    pair = TTS_VOICES.get(lang) or TTS_VOICES.get(lang.split("-")[0]) or TTS_VOICES["en-GB"]
    want = pair[1] if gender == "female" else pair[0]
    if want not in _tts_bad and (not _tts_voices or any(v.get("ShortName") == want for v in _tts_voices)): return want
    cat = _tts_voices or await _voice_catalog()                     # retired (already known from the list) or failed: pick another
    if lang.lower().startswith("en"):
        alt = [v["ShortName"] for v in cat if re.search(r"MultilingualNeural$", v.get("ShortName", "")) and v.get("Locale", "").startswith("en-")
               and v.get("Gender", "").lower() == gender and v["ShortName"] not in _tts_bad]
        if alt: return sorted(alt, key=lambda n: 0 if re.search(r"Andrew|Ava|Brian|Emma", n) else 1)[0]
    loc = [v for v in cat if v.get("Locale", "").lower() == lang.lower()] or \
          [v for v in cat if v.get("Locale", "").split("-")[0].lower() == lang.split("-")[0].lower()]
    g = [v for v in loc if v.get("Gender", "").lower() == gender and v.get("ShortName") not in _tts_bad] or loc
    g.sort(key=lambda v: 0 if re.search(r'Multilingual|Expressive', v["ShortName"]) else 1)
    return g[0]["ShortName"] if g else want

def speech_text(t: str) -> str:
    t = re.sub(r'```[\s\S]*?```', ' (code shown on screen) ', t or "")
    t = re.sub(r'\$\$?([^$]+)\$\$?', lambda m: re.sub(r'\\[a-z]+|[{}\\_^]', ' ', m.group(1)), t)
    t = re.sub(r'https?://\S+', ' ', t)
    t = re.sub(r'\[!\w+\]|==|[*#`>|~_]', ' ', t)
    t = re.sub(r'[\U0001F300-\U0001FAFF☀-➿]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

class TTSRequest(BaseModel):
    text: str
    lang: str = "en-GB"
    gender: str = "male"
    rate: float = 1.0
    pitch: float = 1.0

class _TTSJob:
    """One piece of speech being made. Listeners read the bytes as they arrive, so playback starts in about half a second."""
    def __init__(self):
        self.buf = bytearray(); self.done = False; self.err = None; self.cond = asyncio.Condition()
    async def put(self, b: bytes):
        async with self.cond: self.buf.extend(b); self.cond.notify_all()
    async def finish(self, err=None):
        async with self.cond: self.done = True; self.err = err; self.cond.notify_all()
    async def stream(self):
        pos = 0
        while True:
            async with self.cond:
                while pos >= len(self.buf) and not self.done: await self.cond.wait()
                chunk = bytes(self.buf[pos:]); fin = self.done
            if chunk: pos += len(chunk); yield chunk
            elif fin: return
    async def whole(self) -> bytes:
        async with self.cond:
            while not self.done: await self.cond.wait()
        if self.err or len(self.buf) < 400: raise RuntimeError(self.err or "empty audio")
        return bytes(self.buf)

def _tts_key(text, lang, gender, rate, pitch):
    return (speech_text(text)[:1800], lang or "en-GB", "female" if gender == "female" else "male",
            f"{round((max(0.5, min(2.0, float(rate or 1))) - 1) * 100):+d}%",
            f"{round((max(0.5, min(2.0, float(pitch or 1))) - 1) * 60):+d}Hz")      # wide enough for feeling, still natural

async def _tts_job(key) -> "_TTSJob | bytes":
    """The finished audio from the cache, or the job making it (started once, however many ask)."""
    if key in _tts_cache: _tts_cache.move_to_end(key); return _tts_cache[key]
    if key in _tts_jobs: return _tts_jobs[key]
    job = _tts_jobs[key] = _TTSJob()
    text, lang, gender, rate, pitch = key
    async def make():
        err = None
        for attempt in range(2):
            voice = await pick_voice(lang, gender); got = 0
            try:
                async def run():
                    nonlocal got
                    async for c in edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).stream():
                        if c.get("type") == "audio" and c.get("data"): got += len(c["data"]); await job.put(c["data"])
                await asyncio.wait_for(run(), 30)
                if got >= 400: err = None; break
                err = "empty audio"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"; print(f"[tts] {voice}: {err}")
            if got: break                                   # some audio already went out: never switch voice half-way
            _tts_bad.add(voice)                             # that voice failed before any sound → the catalogue picks another
        if not err:
            _tts_cache[key] = bytes(job.buf)
            while len(_tts_cache) > 160: _tts_cache.popitem(last=False)
        await job.finish(err); _tts_jobs.pop(key, None)
    asyncio.get_running_loop().create_task(make())
    return job

def _ranged(audio: bytes, rng: str | None, voice_hdr: dict) -> Response:
    """Whole file, or the byte range Safari / iPhone ask for (they need 206 answers to play audio)."""
    h = {"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=86400", **voice_hdr}
    m = re.match(r'bytes=(\d*)-(\d*)', rng or "")
    if not m: return Response(audio, media_type="audio/mpeg", headers=h)
    n = len(audio); a = int(m.group(1)) if m.group(1) else max(0, n - int(m.group(2) or 0))
    b = min(n - 1, int(m.group(2))) if m.group(1) and m.group(2) else n - 1
    if a >= n: return Response(status_code=416, headers={"Content-Range": f"bytes */{n}"})
    return Response(audio[a:b + 1], status_code=206, media_type="audio/mpeg", headers={**h, "Content-Range": f"bytes {a}-{b}/{n}"})

@app.get("/tts")
async def tts_stream(request: Request, text: str = "", lang: str = "en-GB", gender: str = "male", rate: float = 1.0, pitch: float = 1.0):
    """The voice as a stream: the page sets this URL straight on its audio player, which starts speaking while the rest is still being made."""
    key = _tts_key(text, lang, gender, rate, pitch)
    if not key[0] or edge_tts is None: return Response(status_code=503)
    got = await _tts_job(key); rng = request.headers.get("range"); vh = {"X-Voice": await pick_voice(key[1], key[2])}
    if isinstance(got, (bytes, bytearray)): return _ranged(bytes(got), rng, vh)
    if rng and not re.match(r'bytes=0-$', rng):                           # a real byte range (Safari): wait for the whole piece
        try: return _ranged(await got.whole(), rng, vh)
        except Exception: return Response(status_code=503)
    async def body():
        async for c in got.stream(): yield c
    async with got.cond:                                                   # nothing at all yet and already failed → say so
        failed = got.done and (got.err or len(got.buf) < 400)
    if failed: return Response(status_code=503)
    return StreamingResponse(body(), media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400", "Accept-Ranges": "none", **vh})

@app.post("/tts")
async def tts(req: TTSRequest):
    """The whole piece at once (used to fetch the next pieces ahead, and by older pages)."""
    key = _tts_key(req.text, req.lang, req.gender, req.rate, req.pitch)
    if not key[0] or edge_tts is None: return Response(status_code=503)
    got = await _tts_job(key)
    try: audio = bytes(got) if isinstance(got, (bytes, bytearray)) else await got.whole()
    except Exception: return Response(status_code=503)
    return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400", "X-Voice": await pick_voice(key[1], key[2])})

async def _tts_warm():
    if edge_tts is None: return
    await asyncio.sleep(2)
    try:
        await _voice_catalog()
        job = await _tts_job(_tts_key("Ready.", "en-GB", "male", 1, 1))
        if not isinstance(job, (bytes, bytearray)): await asyncio.wait_for(job.whole(), 20)
        print("[tts] voice warmed up ✓")
    except Exception as e: print(f"[tts] warm-up: {e}")

# ─────────────────────────────────────────────────────────────────────
#  VISUAL MATHS — one call returns a small "scene": working lines, steps to say,
#  and what to point at. The page plots graphs/figures exactly from the maths.
# ─────────────────────────────────────────────────────────────────────
VIS_MATH_RE = re.compile(r'\b(graphs?|plot|sketch|curves?|parabola|hyperbola|ellipse|slope|gradient|intercepts?|tangent|'
                         r'integrat\w*|area under|area between|differentiat\w*|derivatives?|maxim(a|um|ise|ize)|minim(a|um|ise|ize)|'
                         r'turning points?|triangles?|circles?|angles?|chord|radius|diameter|perimeter|area of|pythagoras|hypotenuse|'
                         r'coordinates?|distance between|mid-?point|section formula|vectors?|projectile|trajectory|quadratic|'
                         r'roots of|zeroe?s of|linear equations?|pair of linear|simultaneous|inequalit\w*|trigonometr\w*|'
                         r'heights? and distances?|elevation|depression|sin|cos|tan|polygon|rectangle|square|rhombus|'
                         r'trapezium|parallelogram|cylinder|cone|sphere|limits?|ladder|shadow|tower|pole|building|kite string)\b|\by\s*=|f\s*\(\s*x\s*\)|\bx\s*\^\s*\d', re.I)
VIS_ASK_RE = re.compile(r'\b(visual(ly|ise|ize)?|animat\w*|simulat\w*|diagram|draw|show me|graph of|plot|picture|explain (it )?(with|using) (a )?(graph|figure|diagram))\b', re.I)
PHYS_RE = re.compile(r'\b(pendulum|oscillat\w*|swing\w*|bob|simple harmonic|shm|spring|hooke|projectile|thrown|launched|'
                     r'trajectory|range|free fall|falling|inclined? plane|incline|slope|friction|normal (force|reaction)|block|'
                     r'circular motion|centripetal|revolv\w*|orbit\w*|velocity|acceleration|force|tension|momentum|kinetic|potential energy|'
                     r'lens(es)?|mirrors?|ray diagram|image formation|focal length|refraction|reflection|convex|concave|magnification|'
                     r'motion|speed|gravity|weight)\b', re.I)
TEACH_RE = re.compile(r'\b(explain|how|why|what is|what are|understand|teach|meaning|doubt|help me)\b', re.I)
NOT_MATH_RE = re.compile(r'\b(heart|cell|flower|plant|leaf|eye|ear|brain|kidney|lungs?|digestive|neuron|circuit diagram|map of|'
                         r'poem|story|essay|letter|history|war|code|program|python|javascript|html|image of|photo)\b', re.I)

ANIM_ASK_RE = re.compile(r'\b(animat\w*|simulat\w*|visuali[sz]\w*|motion graphics?|moving (diagram|picture)|'
                         r'(with|as|in|using|through) (an? )?(video|explainer)|video (explanation|lesson)|explainer video)\b', re.I)
# only a request for animation CODE / a media file is not ours to animate ("genetic code", "an app's working" still are)
ANIM_NOT_RE = re.compile(r'\b(python|javascript|typescript|html|css|react|kotlin|swift|unity|pygame|manim|matplotlib|p5\.?js|three\.?js|'
                         r'gif|meme|video editing|after effects|blender|lottie|powerpoint|ppt|image of|photo of|picture of|logo)\b|'
                         r'\b(write|give|send|generate|build)\b[^.?!]{0,30}\b(code|program|script|website)\b|'
                         r'\b(code|program|script)\s+(for|to)\s+(an?\s+)?(animat|simulat)', re.I)
VOICE_ASK_RE = re.compile(r'\b(voice|voiced|voice-?over|audio|narrat\w*|speak\w*|spoken|read (it )?(aloud|out)|out loud|talk (me )?through|'
                          r'with sound|explain (it )?orally)\b', re.I)

def wants_animation(q: str) -> bool:
    """The user asked in words for an animation / simulation / visualisation of something (not code, not a picture)."""
    return bool(ANIM_ASK_RE.search(q)) and not ANIM_NOT_RE.search(q)

_CHEM_WORD_FIX = [
    (r"\bcarb(?:o|on)?[\s-]+cations?\b|\bcarbo?cat(?:t)?ions?\b|\bcarbonium ions?\b", "carbocation"),
    (r"\bcarb(?:o|on)?[\s-]+anions?\b|\bcarbo?anions?\b|\bcarbanian\b", "carbanion"),
    (r"\bnucleo[\s-]+phil(e|es|ic|icity)\b", r"nucleophil\1"), (r"\belectro[\s-]+phil(e|es|ic|icity)\b", r"electrophil\1"),
    (r"\bfree[\s-]+radicals?\b", "free radical"), (r"\bcarbene\s+s\b", "carbenes"),
]
def fix_chem_words(q: str) -> str:
    """'carbo cation', 'carbonium ion', 'carb anion', 'nucleo phile' → the word every check below looks for."""
    for rx, to in _CHEM_WORD_FIX: q = re.sub(rx, to, q, flags=re.I)
    return q

# "how does a carbocation form", "mechanism of SN1", "why does the C–Br bond break": a PROCESS — the molecules must move
_MECH_THING = (r"carbocation\w*|carbanion\w*|free radical\w*|radicals?|carbenes?|nitrenes?|enolates?|enols?|benzyne|arenium|"
               r"intermediates?|electrophil\w*|nucleophil\w*|leaving group|heterolys\w*|homolys\w*|bond (fission|cleavage|breaking)|"
               r"sn ?1|sn ?2|\be1\b|\be2\b|e1cb|mechanism\w*|curved arrows?|arrow pushing|electron (pushing|flow|movement)|"
               r"protonation|deprotonation|tautomeri\w*|rearrangement|hydride shift|methyl shift|addition|substitution|elimination|"
               r"esterification|saponification|hydrolysis|halogenation|nitration|sulphonation|sulfonation|friedel|aldol|cannizzaro|"
               r"grignard|dehydration|hydration|markovnikov|ozonolysis|diels|wurtz|reimer|kolbe|hofmann")
_MECH_PROC = (r"how|why|form\w*|generat\w*|produc\w*|creat\w*|made|make|occur\w*|take place|takes place|happen\w*|break\w*|"
              r"broken|cleav\w*|remov\w*|leav\w*|attack\w*|react\w*|convert\w*|mechanism|steps?|step[- ]by[- ]step|process|"
              r"show|animat\w*|explain")
def needs_mechanism(q: str) -> bool:
    """The question is about HOW a reaction / intermediate happens: a still structure cannot answer it."""
    q = fix_chem_words(q)
    if not re.search(r"\b(" + _MECH_THING + r")\b", q, re.I): return False
    if re.search(r"^\s*(define|definition of|full form)\b", q, re.I): return False
    return bool(re.search(r"\b(" + _MECH_PROC + r")\b", q, re.I))

def is_mechanism_scene(sc: dict | None) -> bool:
    """A real reaction animation: molecule mode 'mechanism' with at least two stages and curved arrows that move electrons."""
    sd = (sc or {}).get("sim") if isinstance((sc or {}).get("sim"), dict) else None
    md = (sd or {}).get("molecule") if isinstance((sd or {}).get("molecule"), dict) else None
    if not md or md.get("mode") != "mechanism": return False
    st = md.get("stages") or []
    return len(st) >= 2 and any(x.get("arrows") for x in st if isinstance(x, dict))

MECH_NOTE = ("\n\n(This asks HOW a reaction / reactive intermediate FORMS. A still picture of the final structure is NOT an answer. "
             "Use kind 'sim' with {\"model\":\"molecule\",\"molecule\":{\"mode\":\"mechanism\",\"stages\":[...]}}: stage 1 = the "
             "starting molecule(s) with curved arrows showing exactly which electron pair moves where; the page then ANIMATES it — "
             "the electrons travel along the arrows, the old bond breaks, the new bond grows, the atoms move to their new places, "
             "the leaving group / proton drifts away and the charges and new lone pairs appear. Add a stage for every real step "
             "(e.g. protonation, then loss of water, then any rearrangement). Steps narrate it in order with "
             "{\"until\":\"arrows\"} for the electrons moving and {\"until\":\"stage\"} for the new species forming.)")

def scene_wanted(q: str) -> bool:
    q = fix_chem_words(q)
    if needs_mechanism(q): return True                                 # how a reaction / intermediate forms: animate the electrons
    if wants_animation(q): return True                                 # asked for an animation: always make one (a custom one if no model fits)
    if _LOOP_RE.search(q) and re.search(r"\b(ball|block|car|bead|object|body|particle|cart|trolley|toy|coaster|track)\b", q, re.I):
        return True                                                    # a ball on a vertical loop: it really rides the track
    if _SYM_ANY_RE.search(q) or _OPT_RE.search(q) or _POL_RE.search(q) or (_POS_RE.search(q) and any(re.search(rx, q, re.I) for _, rx in _SYM_SOLIDS + _SYM_MOLS)):
        return True                                                    # symmetry of any molecule / solid: found and drawn in 3D                                                    # planes of symmetry (solids, molecules): drawn exactly in 3D
    if auto_element(q) and (TEACH_RE.search(q) or VIS_ASK_RE.search(q) or re.search(
            r"\b(structure|configuration|distribution|shells?|arrangement|electrons?|model|diagram|show|draw|valenc\w*|orbitals?)\b", q, re.I)):
        return True                                                    # the atom of an element: its exact shells and configuration
    if re.search(r"\b(show|draw|positions?|pos|arrangement|shape|structure|geometry|bond angles?|lone pairs?|hybridi[sz]\w*|vsepr|"
                 r"3d|model|visuali[sz]e|bonds?|atoms?)\b", q, re.I) and \
            any(_formula_from_lower(t.lower()) for t in re.findall(r"(?<![\w])(?:[A-Z][a-z]?\d{0,2}){2,4}(?:\^?\d?[+\-])?(?![\w])", q)):
        return True                                                    # a small molecule (CH4, NH3, H2O …): its 3D shape, bonds and angles
    if NOT_MATH_RE.search(re.sub(r"\b(unit|daniell|galvanic|voltaic|electrochemical|electrolytic|fuel|dry|solar|concentration|primary|secondary|"
                                 r"leclanche|mercury|lead[- ]acid|photo ?electric|photovoltaic) cells?\b", " ", q, flags=re.I)): return False
    if re.search(r"\b(" + _ATOM_RE + "|" + _MO_RE + "|" + _WAVE_RE + r")\b", q, re.I) and (TEACH_RE.search(q) or VIS_ASK_RE.search(q) or SOLVE_RE.search(q) or
            re.search(r"\b(models?|theory|experiment|show|draw|find|calculate|compare|why|fail\w*|limitations?|drawbacks?|postulates?|bond order|using|predict\w*|diagram|series|magnetic)\b", q, re.I)):
        return True                                                    # atom models, MO theory, waves & light: always animated
    if re.search(r"\b(" + _CV_SEC + r")\b", q, re.I) and (TEACH_RE.search(q) or VIS_ASK_RE.search(q) or SOLVE_RE.search(q) or
            re.search(r"\b(show|draw|find|calculate|compare|why|how|working|principle|construction|derive|state)\b", q, re.I)):
        return True                                                    # any other physics / chemistry concept: a custom animation
    if re.search(r"\b(" + _S3_SEC + r")\b", q, re.I) and (TEACH_RE.search(q) or VIS_ASK_RE.search(q) or SOLVE_RE.search(q) or
            re.search(r"\b(show|draw|find|calculate|compare|why|how|derive|state|visuali[sz]e|3d)\b", q, re.I)):
        return True                                                    # anything that needs depth: a 3D animation
    model_word = re.search(r'\b(pendulum|oscillat\w*|swing\w*|bob|simple harmonic|shm|spring|projectile|thrown|launched|trajectory|'
                           r'free fall|inclined? plane|incline|block on|friction|circular motion|centripetal|revolv\w*|orbit\w*|'
                           r'lens(es)?|mirrors?|ray diagram|image formation|focal length|magnification|blocks?|pulley|atwood|string|'
                           r'tension|connected|two[- ]body|n[- ]body|three[- ]body|system of|rolling|rolls?|cylinder|disc|disk|sphere|ring|'
                           r'rod|plank|torque|moment of inertia|angular|rotation(al)?|pivot\w*|hinged?|gravitat\w*|collision|wedge|'
                           r'free[- ]body|fbd|components?|precess\w*|gyroscope|spinning top|\btop\b|cone|axle|3d|three[- ]dimension\w*|'
                           r'angular momentum|rolling without slipping|'
                           r'lone pairs?|vsepr|bond angles?|molecular (shape|geometry)|shape of|geometry of|hybridi[sz]\w*|sp[23]d?\d?|'
                           r'mechanism\w*|sn ?1|sn ?2|\be1\b|\be2\b|e1cb|nucleophil\w*|electrophil\w*|curved arrows?|curly arrows?|arrow pushing|electron (pushing|flow|movement)|carbocation\w*|carbanion\w*|leaving group|substitution reaction|elimination reaction|addition reaction|esterification|saponification|hydrolysis|halogenation|nitration|sulphonation|sulfonation|friedel|aldol|cannizzaro|grignard|markovnikov|zaitsev|saytzeff|dehydration of|how does .{1,40} react|reaction of|dipole moments?|benzene|aromatic\w*|resonance|delocali[sz]\w*|orbitals?|d[- ]?z2|dz²|'
                           r'(meth|eth|prop|but|pent|hex|hept|oct|cyclo\w*)(ane|ene|yne|anol|anal|anone|anoic acid|ylamine|yl ?benzene|yl ?amine)|methyl\w*|ethyl\w*|toluene|xylene|phenol|aniline|anisole|aspirin|benzoic|benzaldehyde|acetophenone|nitrobenzene|chlorobenzene|styrene|naphthalene|anthracene|pyridine|pyrrole|furan|thiophene|glucose|fructose|urea|chloroform|acetone|acetic acid|formic acid|carboxylic|aldehyde|ketone|ester|ether|amine|amide|nitrile|alcohol|functional groups?|structural formula|structure of|organic compound|uncertaint\w*|heisenberg|electron (cloud|position|density)|position of (an |the )?electron|probability (cloud|density)|wave ?function|wave packet|de broglie|quantum (model|mechanic\w*|number)|orbital (shape|picture)|bohr|'
                           r'bernoulli|venturi|continuity equation|torricelli|efflux|buoyan\w*|archimedes|floats?|floating|'
                           r'viscosity|viscous|terminal velocity|stokes|isothermal|adiabatic|isobaric|isochoric|carnot|'
                           r'piston|p-?v (diagram|graph)|first law of thermodynamics|ideal gas)\b', q, re.I)
    # any physics PROBLEM (motion, forces, energy…) is animated, even without a named object; a bare definition stays text
    moving = re.search(r'\b(particle|body|object|car|train|bus|bike|cycle|ball|stone|bullet|rocket|lift|elevator|man|boy|girl|'
                       r'moves?|moving|travels?|travell?ed|slides?|sliding|decelerat\w*|retard\w*|resist\w*|drag|brakes?|'
                       r'distance|displacement|speed|velocity|acceleration|work done|power|energy|impulse|recoil|'
                       r'halved|doubled|comes? to rest|stops?)\b', q, re.I)
    numbers = re.search(r'\d+(\.\d+)?\s*(m|cm|km|kg|g|s|sec|seconds?|min|h|n|j|w|m/s|ms-?1|m\s*s\^?-1|km/h|kmph|°|degrees?)\b', q, re.I)
    asks = re.search(r'\b(find|calculate|determine|how (far|long|much|fast|many)|what (is|will be) the (time|distance|speed|velocity|'
                     r'acceleration|force|tension|height|range|work|energy|power)|show that|prove|explain|why|when)\b', q, re.I)
    definition = re.search(r'^\s*(what is|define|definition of|meaning of|full form)\b', q, re.I) and not numbers and not model_word
    if (PHYS_RE.search(q) or moving) and (numbers or asks) and not definition and (moving or model_word or PHYS_RE.search(q)):
        return True
    if (PHYS_RE.search(q) or model_word) and ((model_word and (TEACH_RE.search(q) or SOLVE_RE.search(q) or VIS_ASK_RE.search(q) or
                               re.search(r'\b(find|calculate|how|why|what|which|compare|show|zero|maximum|minimum|draw|true|correct|statements?|determine|evaluate|compute|generate|create|make|build|structure|explain|visuali[sz]e|model)\b', q, re.I)))
                              or VIS_ASK_RE.search(q)):
        return True
    if VIS_ASK_RE.search(q) and MATHY_RE.search(q): return True       # any maths / chemistry asked for "with animation"
    if not VIS_MATH_RE.search(q): return False
    return bool(SOLVE_RE.search(q) or TEACH_RE.search(q) or VIS_ASK_RE.search(q) or
                re.search(r"\b(integrat\w*|differentiat\w*|derivative|graph|plot|sketch|area|maxim\w*|minim\w*|limit|find|height|length|distance)\b", q, re.I))

SIM_SPEC = {   # model: (parameters with safe ranges, ids you can point at, events, vectors)
    "quantum":    ({"smin": (0.2, 1, 0.35), "smax": (1, 3, 1.6)},
                   ["cloud", "nucleus", "latest", "plot", "rmp", "bohr", "node", "count", "wave", "dx", "pdist", "dp", "product"],
                   ["built", "narrow", "wide"], ["bohr", "plot", "latest", "nodes"]),
    "pendulum":   ({"L": (0.1, 20, 1), "theta0": (2, 80, 20), "g": (1, 30, 9.8), "m": (0.01, 100, 1)},
                   ["bob", "string", "pivot", "path", "mean", "extreme", "angle", "field", "v", "mg", "T", "a", "mgsin", "mgcos", "qE", "geff"],
                   ["extreme", "mean"], ["v", "mg", "T", "a", "mgsin", "mgcos", "qE", "geff"]),
    "spring":     ({"k": (1, 2000, 20), "m": (0.02, 50, 0.5), "A": (0.01, 1, 0.1)},
                   ["mass", "spring", "eq", "extreme", "wall", "v", "F", "a"], ["extreme", "mean"], ["v", "F", "a"]),
    "projectile": ({"v0": (1, 120, 20), "angle": (0, 90, 45), "h0": (0, 200, 0), "g": (1, 30, 9.8)},
                   ["ball", "path", "apex", "H", "R", "v", "vx", "vy", "g"], ["apex", "land"], ["v", "vx", "vy", "g"]),
    "incline":    ({"angle": (5, 70, 30), "mu": (0, 1.5, 0.2), "m": (0.1, 500, 2), "g": (1, 30, 9.8)},
                   ["block", "incline", "angle", "mg", "N", "f", "mgsin", "mgcos", "a"], ["bottom"], ["mg", "N", "f", "mgsin", "mgcos", "a"]),
    "circular":   ({"r": (0.1, 100, 2), "v": (0.1, 100, 4)}, ["obj", "circle", "center", "v", "ac", "r"], ["top", "bottom"], ["v", "ac", "r"]),
    "lens":       ({"f": (1, 200, 15), "u": (1, 500, 30), "h": (0.2, 50, 3)},
                   ["object", "image", "lens", "F", "F2", "2F", "2F2", "ray1", "ray2", "ray3", "axis"], [], []),
    "mirror":     ({"f": (1, 200, 15), "u": (1, 500, 30), "h": (0.2, 50, 3)},
                   ["object", "image", "mirror", "F", "C", "P", "ray1", "ray2", "ray3", "axis"], [], []),
    "fluid":      ({"A1": (0.1, 1000, 20), "A2": (0.1, 1000, 5), "v1": (0.01, 30, 1), "rho": (100, 20000, 1000), "H": (0.1, 30, 2),
                    "h": (0.02, 30, 0.8), "rho_b": (10, 22000, 600), "rho_l": (100, 20000, 1000), "side": (0.02, 3, 0.4),
                    "r": (0.05, 30, 2), "eta": (0.0003, 50, 1.5)},
                   ["v1", "v2", "P1", "P2", "A1", "A2", "throat", "dh", "hole", "jet", "range", "h", "surface", "block", "sub",
                    "mg", "B", "ball", "W", "Fv", "vt", "v"], ["rest", "bottom", "land"], ["v", "v1", "v2", "mg", "B", "Fv", "W"]),
    "atom":       ({"Z": (1, 118, 1), "ni": (2, 6, 3), "nf": (1, 5, 2), "q": (-4, 4, 0)},
                   ["nucleus", "electron", "photon", "spectrum", "line", "ladder", "jump", "n1", "n2", "n3", "n4", "atom", "setup", "count", "star",
                    "predict", "sphere", "waves", "path", "time", "co", "co2", "ratio", "fail", "solid", "beam", "alpha", "atomA", "atomB",
                    "shell1", "shell2", "shell3", "shell4", "shell5", "shell6", "shell7", "config", "core", "boxes", "valence", "block", "info", "order"],
                   ["combine", "through", "bounce", "crash", "absorb", "emit", "filled"], ["predict", "spectrum", "ladder", "waves", "boxes", "order"]),
    "mo":         ({}, ["sigma1s", "sigma1s_star", "sigma2s", "sigma2s_star", "pi2p", "sigma2p", "pi2p_star", "sigma2p_star", "bo", "mag", "vbt",
                        "aoA", "aoB", "e"], ["filled"], ["shapes", "vbt", "ao"]),
    "polarimeter": ({"alpha": (-180, 180, 20), "l": (0.05, 20, 1), "c": (0, 5, 0), "spec": (-2000, 2000, 0), "demo": (0, 1, 0)},
                   ["lamp", "unpol", "polariser", "nicol", "wave", "tube", "length", "endview", "analyser", "dial", "eye", "biot", "status"],
                   ["polarised", "split", "eray", "enter", "rotated", "matched", "dextro", "laevo", "racemic", "longer", "stronger", "formula", "end"],
                   ["nicol", "endview", "biot", "unpol", "dir"]),
    "wave":       ({"n": (1, 8, 3), "L": (0.05, 20, 1), "v": (1, 2000, 100), "lam": (100, 1200, 550), "d": (0.005, 5, 0.2), "D": (0.1, 10, 1),
                    "phi": (0.5, 8, 2.3), "I": (0.2, 3, 1)},
                   ["string", "node", "antinode", "lambda", "components", "h1", "h2", "h3", "h4", "formula", "source", "slits", "waves", "screen",
                    "pattern", "bright", "dark", "beta", "photons", "light", "photon", "metal", "electron", "graph", "threshold", "KE", "classical"],
                   ["eject", "built"], ["components", "photons", "paths", "classical", "graph"]),
    "wedge":      ({"M": (0.01, 1e4, 4), "m": (0.01, 1e4, 1), "theta": (5, 80, 30), "g": (1, 30, 9.8), "mu": (0, 2, 0), "F": (-1, 1e6, -1), "s0": (0.2, 0.85, 0.55)},
                   ["wedge", "block", "slope", "angle", "F", "N", "mg", "Nx", "Ny", "ma", "a", "f", "status", "floor"],
                   ["start", "edge", "end"], ["mg", "N", "F", "a", "ma", "Nx", "Ny", "f"]),
    "thermo":     ({"n": (0.01, 100, 1), "T1": (20, 5000, 300), "T2": (20, 5000, 600), "V1": (0.05, 5000, 10), "V2": (0.05, 5000, 20),
                    "gamma": (1.05, 1.8, 1.4)},
                   ["gas", "piston", "heat", "wall", "curve", "point", "W", "pv"], ["end"], ["W", "Q", "particles"])
}

SYS_SHAPES = {"box", "block", "circle", "disc", "cylinder", "sphere", "ring", "hoop", "shell", "rod", "plank", "beam", "point", "particle",
              "polygon", "wedge", "ramp", "triangle", "prism", "incline", "trapezium", "trapezoid", "step"}
SYS_POLY = {"polygon", "wedge", "ramp", "triangle", "prism", "incline", "trapezium", "trapezoid", "step"}
SYS_ALIAS = {"ball": "circle", "cube": "box", "crate": "box", "cart": "box", "trolley": "box", "car": "box", "bob": "circle", "stick": "rod",
             "bar": "rod", "rope": "rod", "plate": "plank", "board": "plank", "slab": "plank", "wheel": "disc", "disk": "disc", "cylinder_solid": "disc",
             "pipe": "ring", "tube": "ring", "marble": "sphere", "bead": "point", "mass": "box", "body": "box", "object": "box", "inclined plane": "wedge",
             "inclined_plane": "wedge", "slope": "wedge", "hill": "wedge", "block_wedge": "wedge"}

def _hull(P):
    """Convex hull, counter-clockwise (the physics engine needs convex outlines)."""
    P = sorted(set((round(x, 5), round(y, 5)) for x, y in P))
    if len(P) < 3: return P
    cr = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for q in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], q) <= 1e-12: lo.pop()
        lo.append(q)
    for q in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], q) <= 1e-12: up.pop()
        up.append(q)
    return lo[:-1] + up[:-1]

def _poly_centroid(P):
    A = cx = cy = 0.0
    for i in range(len(P)):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % len(P)]
        c = x1 * y2 - x2 * y1; A += c; cx += (x1 + x2) * c; cy += (y1 + y2) * c
    A /= 2
    return (cx / (6 * A), cy / (6 * A), abs(A)) if abs(A) > 1e-9 else (sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P), 0.0)

def _sys_poly(b: dict, shape: str) -> tuple | None:
    """Any outline as a rigid body. 'pts' are WORLD points (metres, y up) — or, for a wedge/ramp/triangle without pts, it is built from
    x (left end of its base), y (base height), w (base), h or angle, and 'rise' ('right' = the slope climbs to the right).
    Returns (vertices relative to the centroid, centroid x, centroid y); concave outlines become their convex hull."""
    pts = b.get("pts") or b.get("points") or b.get("vertices")
    if isinstance(pts, list) and len(pts) >= 3:
        P = [(_num(q[0], -200, 200, 0), _num(q[1], -200, 200, 0)) for q in pts[:16] if isinstance(q, (list, tuple)) and len(q) >= 2]
        if str(b.get("frame") or "").lower() in ("local", "body", "relative"):
            P = [(x + _num(b.get("x"), -200, 200, 0), y + _num(b.get("y"), -200, 200, 0)) for x, y in P]
    else:
        w = _num(b.get("w") or b.get("base") or b.get("L"), .05, 50, 2.4)
        ang = _num(next((b.get(k) for k in ("theta", "incline", "slope", "angle") if b.get(k) is not None), None), 1, 89, None)
        h = _num(b.get("h"), .02, 50, None) or (w * math.tan(math.radians(ang)) if ang else w * .577)
        x0, y0 = _num(b.get("x"), -200, 200, 0), _num(b.get("y"), -200, 200, 0)
        if shape in ("trapezium", "trapezoid"):
            top = _num(b.get("top"), .02, 50, w / 2); d = (w - top) / 2
            P = [(x0, y0), (x0 + w, y0), (x0 + w - d, y0 + h), (x0 + d, y0 + h)]
        elif shape == "step": P = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        elif str(b.get("rise") or "right").lower().startswith("l"): P = [(x0, y0), (x0 + w, y0), (x0, y0 + h)]
        else: P = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h)]
    H = _hull(P)
    if len(H) < 3: return None
    if len(H) > 8:                                    # the engine takes up to 8 corners: keep the most important ones
        while len(H) > 8:
            i = min(range(len(H)), key=lambda i: abs((H[i][0]-H[i-1][0])*(H[(i+1)%len(H)][1]-H[i-1][1]) - (H[(i+1)%len(H)][0]-H[i-1][0])*(H[i][1]-H[i-1][1])))
            H.pop(i)
    cx, cy, A = _poly_centroid(H)
    if A < 1e-4: return None
    return [[round(x - cx, 5), round(y - cy, 5)] for x, y in H], round(cx, 5), round(cy, 5)

SYS_INERTIA = {"disc", "cylinder", "solid_cylinder", "sphere", "solid_sphere", "ring", "hoop", "hollow_cylinder", "shell", "hollow_sphere"}
SYS_VEC = re.compile(r'^(mg|N|f|T|F|v|a)(_[A-Za-z]\w{0,11})?$|^components$')

def _num(v, lo, hi, dflt=None):
    try:
        x = float(v)
        return max(lo, min(hi, x)) if x == x else dflt
    except Exception: return dflt

def _pt(v):
    try: return [_num(v[0], -200, 200, 0), _num(v[1], -200, 200, 0)]
    except Exception: return None

def sanitize_system(sd: dict, query: str = "") -> dict | None:
    """Keep a model-written physical system safe and sensible: known shapes, sane numbers, links that point at real bodies."""
    if not isinstance(sd, dict): return None
    bodies, ids = [], set()
    for i, b in enumerate((sd.get("bodies") or [])[:16]):
        if not isinstance(b, dict): continue
        bid = re.sub(r'\W', '', str(b.get("id") or f"B{i+1}"))[:8] or f"B{i+1}"
        if not re.match(r'^[A-Za-z]', bid) or bid in ids: bid = f"B{i+1}"
        ids.add(bid)
        shape = str(b.get("shape") or ("polygon" if b.get("pts") else "box")).lower().strip()
        shape = SYS_ALIAS.get(shape, shape)
        if shape not in SYS_SHAPES: shape = "polygon" if isinstance(b.get("pts"), list) else "box"
        o = {"id": bid, "shape": shape, "m": _num(b.get("m"), 1e-3, 1e7, 1), "x": _num(b.get("x"), -200, 200, 0), "y": _num(b.get("y"), -200, 200, 0)}
        if shape in SYS_POLY:
            pg = _sys_poly(b, shape)
            if not pg: shape = o["shape"] = "box"
            else:
                o["shape"] = "polygon"; o["kind"] = shape; o["pts"], o["x"], o["y"] = pg
                b = {k: v for k, v in b.items() if k not in ("angle", "w", "h", "r", "L")}     # the outline already carries the slope; angle is not a tilt
                if b.get("fixed") is None and shape in ("ramp", "incline", "step") and not re.search(r"\b(free to (move|slide)|smooth (floor|surface|table)|movable|moves?)\b", query, re.I):
                    b = {**b, "fixed": True}
        for k, lo, hi in (("w", .02, 50), ("h", .02, 50), ("r", .01, 50), ("L", .05, 100), ("angle", -360, 360), ("vx", -500, 500),
                          ("vy", -500, 500), ("w0", -100, 100), ("mu", 0, 2), ("e", 0, 1)):
            if b.get(k) is not None:
                v = _num(b.get(k), lo, hi)
                if v is not None: o[k] = v
        if str(b.get("inertia") or "").lower() in SYS_INERTIA: o["inertia"] = str(b["inertia"]).lower()
        if b.get("fixed"): o["fixed"] = True
        if b.get("label"): o["label"] = str(b["label"])[:14]
        bodies.append(o)
    if not bodies: return None
    surfaces = []
    for i, f in enumerate((sd.get("surfaces") or [])[:14]):
        a, b = (_pt(f.get("from")), _pt(f.get("to"))) if isinstance(f, dict) else (None, None)
        if a and b and a != b: surfaces.append({"id": re.sub(r'\W', '', str(f.get("id") or f"s{i}"))[:10] or f"s{i}", "from": a, "to": b, "mu": _num(f.get("mu"), 0, 2, 0)})
    links = []
    for i, l in enumerate((sd.get("links") or [])[:16]):
        if not isinstance(l, dict): continue
        t = str(l.get("type") or "string").lower()
        t = {"rope": "string", "thread": "string", "cord": "string", "hinge": "pivot", "axle": "pivot", "rigid": "rod"}.get(t, t)
        if t not in ("string", "rod", "spring", "pulley", "pivot"): continue
        a, b = str(l.get("a") or ""), str(l.get("b") or "")
        a = a if a in ids else ""; b = b if b in ids else ""
        if not a and not b: continue
        if t == "pulley" and not (a and b and _pt(l.get("pulley"))): continue
        o = {"id": re.sub(r'\W', '', str(l.get("id") or f"L{i+1}"))[:10] or f"L{i+1}", "type": t, "a": a or b, "b": b if a else ""}
        for k in ("at", "atA", "atB", "pulley", "groundA", "groundB"):
            if l.get(k) is not None and _pt(l.get(k)): o[k] = _pt(l[k])
        for k, lo, hi in (("k", .01, 1e6), ("L0", 0, 200), ("L", 0, 200), ("r", .01, 5), ("ratio", .1, 10)):
            if l.get(k) is not None:
                v = _num(l.get(k), lo, hi)
                if v is not None: o[k] = v
        if t in ("string", "rod", "spring") and not o["b"] and not o.get("atB") and not o.get("at"): continue   # tied to nothing
        links.append(o)
    forces = []
    for i, f in enumerate((sd.get("forces") or [])[:10]):
        if isinstance(f, dict) and str(f.get("on")) in ids:
            kind = str(f.get("type") or "").lower()
            drag = _num(f.get("drag") if f.get("drag") is not None else (f.get("k") if kind in ("drag", "resistive", "viscous", "linear") else None), 0, 1e6)
            drag2 = _num(f.get("drag2") if f.get("drag2") is not None else (f.get("k") if kind in ("quadratic", "air", "drag2") else None), 0, 1e6)
            forces.append({"id": re.sub(r'\W', '', str(f.get("id") or ("F" if not i else f"F{i+1}")))[:8] or "F", "on": str(f["on"]),
                           "fx": _num(f.get("fx"), -1e6, 1e6, 0), "fy": _num(f.get("fy"), -1e6, 1e6, 0),
                           **({"drag": drag} if drag else {}), **({"drag2": drag2} if drag2 else {}),
                           **({"t_on": _num(f.get("t_on"), 0, 60, 0)} if f.get("t_on") is not None else {}),
                           **({"t_off": _num(f.get("t_off", f.get("duration")), 0.01, 60, 1)} if f.get("t_off", f.get("duration")) is not None else {}),
                           **({"torque": _num(f.get("torque"), -1e6, 1e6, 0)} if f.get("torque") else {}),
                           **({"at": _pt(f.get("at"))} if f.get("at") and _pt(f.get("at")) else {}),
                           **({"label": str(f.get("label"))[:14]} if f.get("label") else {})})
    out = {"bodies": bodies, "surfaces": surfaces, "links": links, "forces": forces,
           "g": _num(sd.get("g"), 0, 50, 9.8), "duration": _num(sd.get("duration"), 1, 20, 4),
           "components": bool(sd.get("components")) or bool(re.search(r'\bcomponents?\b', query, re.I)),
           "vectors": [v for v in (sd.get("vectors") or ["mg", "N", "f", "T", "F"]) if isinstance(v, str) and SYS_VEC.match(v)][:12]}
    if str(sd.get("gravity") or "").lower() == "mutual": out["gravity"] = "mutual"; out["G"] = _num(sd.get("G"), 1e-6, 1e6, 1)
    else: _support(out, query)
    return out

def _sys_extent(b: dict) -> tuple:
    """(bottom offset below the centre, half width) of a body as placed."""
    if b["shape"] == "polygon":
        ys = [q[1] for q in b["pts"]]; xs = [q[0] for q in b["pts"]]
        return -min(ys), (max(xs) - min(xs)) / 2
    if b["shape"] in ("rod", "plank", "beam"): return (b.get("h") or .04) / 2, (b.get("L") or b.get("w") or 1) / 2
    if b["shape"] in ("box", "block"): return (b.get("h") or .5) / 2, (b.get("w") or .5) / 2
    r = b.get("r") or .25
    return r, r

def _sys_supports(sy: dict, skip: str = "") -> list:
    """Every upward-facing line something can rest on: surfaces, the top faces of polygons (a wedge's slope), the tops of blocks."""
    out = []
    for f in sy["surfaces"]:
        (x1, y1), (x2, y2) = f["from"], f["to"]
        if abs(x2 - x1) > 1e-6: out.append((((x1, y1), (x2, y2)) if x1 < x2 else ((x2, y2), (x1, y1))) + (f.get("id"), None))   # left to right: its up side is up
    for b in sy["bodies"]:
        if b["id"] == skip: continue
        if b["shape"] == "polygon":
            P = [(b["x"] + q[0], b["y"] + q[1]) for q in b["pts"]]
            for k in range(len(P)):
                a, c = P[k], P[(k + 1) % len(P)]
                if c[0] < a[0] - 1e-6: out.append((c, a, b["id"], min(q[1] for q in P)))   # counter-clockwise: an edge going left is a top face
        elif b["shape"] in ("box", "block", "plank", "beam") and abs(b.get("angle") or 0) < 1:
            bot, hw = _sys_extent(b); top = b["y"] + ((b.get("h") or .5) / 2 if b["shape"] in ("box", "block") else (b.get("h") or .04) / 2)
            out.append(((b["x"] - hw, top), (b["x"] + hw, top), b["id"], b["y"]))
    return out

def _support(sy: dict, query: str) -> None:
    """Nothing should float or sink by accident. Every free body is set down on what is really under it — a floor, a ramp, the sloped face
    of a wedge (turned to its angle), or the block beneath; a floor is added only when there is nothing at all under it.
    Not for questions about falling, flying, hanging or orbits."""
    if re.search(r'\b(fall\w*|dropped|drop|thrown|projectile|free[- ]?fall|launched|lift|elevator|orbit|collid\w*|vertical(?:ly)? up)\b', query, re.I): return
    if re.search(r'\batwood\b', query, re.I): return
    byid = {b["id"]: b for b in sy["bodies"]}
    hang = set()                                   # bodies that hang (under a pulley, or from a point above them) keep their place
    for l in sy["links"]:
        ends = [e for e in (l.get("a"), l.get("b")) if e in byid]
        if l["type"] == "pulley" and l.get("pulley"):
            px, py = l["pulley"]
            for e in ends:
                b = byid[e]; bot, hw = _sys_extent(b)
                if abs(b["x"] - px) < hw + (l.get("r") or .12) + .35 and b["y"] < py: hang.add(e)
        elif len(ends) == 1:
            at = l.get("at") or l.get("atB") or l.get("atA")
            b = byid[ends[0]]
            if l["type"] in ("string", "rod", "pivot") or (at and at[1] > b["y"] + _sys_extent(b)[0]): hang.add(ends[0])
    dyn = [b for b in sy["bodies"] if not b.get("fixed") and b["id"] not in hang and b["shape"] not in ("point", "particle", "rod")]
    if re.search(r'\b(hanging|hangs?|suspended)\b', query, re.I) and not any(l["type"] == "pulley" for l in sy["links"]): return
    if not dyn: return
    for b in sorted(dyn, key=lambda b: (b["shape"] != "polygon", b["y"] - _sys_extent(b)[0])):
        bot, hw = _sys_extent(b)
        best = None
        for (a, c, sid, base) in _sys_supports(sy, b["id"]):
            if base is not None and (b["shape"] == "polygon" and sid in {o["id"] for o in sy["bodies"] if o["shape"] != "polygon"}): continue   # a wedge never sits on a block
            if base is not None and b["y"] <= base + 1e-6: continue                 # it can only rest on something lower down
            # the point of this line under the body (for a slope: where the body's foot touches it)
            dx, dy = c[0] - a[0], c[1] - a[1]; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L; nx, ny = -uy, ux
            slope = abs(dy) > 1e-3 * abs(dx)
            fx = b["x"] - (nx * bot if slope and b["shape"] != "polygon" else 0)
            if not (min(a[0], c[0]) - 1e-6 <= fx <= max(a[0], c[0]) + 1e-6): continue
            fy = a[1] + dy * (fx - a[0]) / dx
            gap = (b["y"] - bot) - fy
            if gap < -max(.6, bot * 1.5) and base is None: continue      # a floor far above the body is not what it rests on (inside a wedge is: lift it out)
            if best is None or fy > best[1]: best = (fx, fy, nx, ny, slope, sid, math.degrees(math.atan2(dy, dx)))
        if best:
            fx, fy, nx, ny, slope, sid, ang = best
            if b["shape"] == "polygon":
                if abs(b["y"] - bot - fy) > .01: b["y"] = round(fy + bot, 5)
            elif slope and b["shape"] in ("box", "block", "circle", "disc", "sphere", "cylinder", "ring", "hoop", "shell"):
                b["x"], b["y"] = round(fx + nx * bot, 5), round(fy + ny * bot, 5)
                if b["shape"] in ("box", "block"): b["angle"] = round(ang, 4)
            elif abs(b["y"] - bot - fy) > .01: b["y"] = round(fy + bot, 5)
        else:
            others = [o for o in sy["bodies"] if o is not b]
            lo = min([b["y"] - bot] + [o["y"] - _sys_extent(o)[0] for o in others if not o.get("fixed")])
            xs = [o["x"] for o in sy["bodies"]]
            mu = 0 if re.search(r'\b(smooth|frictionless)\s+(?:horizontal\s+)?(?:floor|surface|ground|table)', query, re.I) else None
            if not any(f["id"] == "floor" for f in sy["surfaces"]):
                sy["surfaces"].append({"id": "floor", "from": [round(min(xs) - 3, 3), round(lo, 4)], "to": [round(max(xs) + 30, 3), round(lo, 4)], "mu": mu or 0})
                b["y"] = round(lo + bot, 5)
            else:
                fl = next(f for f in sy["surfaces"] if f["id"] == "floor"); b["y"] = round(fl["from"][1] + bot, 5)

SPACE_SHAPES = {"disc", "disk", "ring", "hoop", "sphere", "shell", "cylinder", "cone", "rod", "point"}
SPACE_VEC = re.compile(r'^(w|W|Wt|L|Lz|Lcm|Lco|vcm|tau|v)$')

MOL_LAYERS = {"repel", "lp", "angle", "dipole", "bonddip", "hybrid", "labels", "kekule", "ring", "porb", "pi", "current", "length", "nodes", "axes", "hydrogens"}

# Organic compounds: a name becomes a SMILES string (common ones here, any other from PubChem — free, no key), and the page
# builds the whole molecule from it: skeleton, every hydrogen, aromatic rings, functional groups.
ORGANIC = {
    "methane": "C", "ethane": "CC", "propane": "CCC", "butane": "CCCC", "isobutane": "CC(C)C", "pentane": "CCCCC", "hexane": "CCCCCC",
    "ethene": "C=C", "ethylene": "C=C", "propene": "CC=C", "propylene": "CC=C", "but-1-ene": "CCC=C", "but-2-ene": "CC=CC", "ethyne": "C#C",
    "acetylene": "C#C", "propyne": "CC#C", "buta-1,3-diene": "C=CC=C", "1,3-butadiene": "C=CC=C", "cyclopropane": "C1CC1", "cyclobutane": "C1CCC1",
    "cyclopentane": "C1CCCC1", "cyclohexane": "C1CCCCC1", "cyclohexene": "C1CCC=CC1",
    "benzene": "c1ccccc1", "toluene": "Cc1ccccc1", "methylbenzene": "Cc1ccccc1", "methyl benzene": "Cc1ccccc1", "ethylbenzene": "CCc1ccccc1",
    "o-xylene": "Cc1ccccc1C", "m-xylene": "Cc1cccc(C)c1", "p-xylene": "Cc1ccc(C)cc1", "styrene": "C=Cc1ccccc1", "phenol": "Oc1ccccc1",
    "aniline": "Nc1ccccc1", "nitrobenzene": "[O-][N+](=O)c1ccccc1", "chlorobenzene": "Clc1ccccc1", "bromobenzene": "Brc1ccccc1",
    "benzaldehyde": "O=Cc1ccccc1", "benzoic acid": "OC(=O)c1ccccc1", "acetophenone": "CC(=O)c1ccccc1", "anisole": "COc1ccccc1",
    "methoxybenzene": "COc1ccccc1", "benzyl alcohol": "OCc1ccccc1", "benzonitrile": "N#Cc1ccccc1", "cumene": "CC(C)c1ccccc1",
    "naphthalene": "c1ccc2ccccc2c1", "anthracene": "c1ccc2cc3ccccc3cc2c1", "pyridine": "c1ccncc1", "pyrrole": "c1cc[nH]c1",
    "furan": "c1ccoc1", "thiophene": "c1ccsc1", "salicylic acid": "OC(=O)c1ccccc1O", "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "picric acid": "Oc1c(cc(cc1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]", "tnt": "Cc1c(cc(cc1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    "methanol": "CO", "ethanol": "CCO", "propan-1-ol": "CCCO", "propan-2-ol": "CC(C)O", "isopropanol": "CC(C)O", "butanol": "CCCCO",
    "tert-butanol": "CC(C)(C)O", "ethylene glycol": "OCCO", "glycerol": "OCC(O)CO", "methanal": "C=O", "formaldehyde": "C=O",
    "ethanal": "CC=O", "acetaldehyde": "CC=O", "propanal": "CCC=O", "propanone": "CC(C)=O", "acetone": "CC(C)=O", "butanone": "CCC(C)=O",
    "methanoic acid": "OC=O", "formic acid": "OC=O", "ethanoic acid": "CC(=O)O", "acetic acid": "CC(=O)O", "propanoic acid": "CCC(=O)O",
    "oxalic acid": "OC(=O)C(=O)O", "ethyl acetate": "CCOC(C)=O", "ethyl ethanoate": "CCOC(C)=O", "methyl acetate": "COC(C)=O",
    "diethyl ether": "CCOCC", "dimethyl ether": "COC", "methylamine": "CN", "ethylamine": "CCN", "dimethylamine": "CNC",
    "trimethylamine": "CN(C)C", "urea": "NC(N)=O", "acetamide": "CC(N)=O", "acetonitrile": "CC#N", "chloroform": "ClC(Cl)Cl",
    "carbon tetrachloride": "ClC(Cl)(Cl)Cl", "chloromethane": "CCl", "dichloromethane": "ClCCl", "bromoethane": "CCBr", "ethyl bromide": "CCBr",
    "vinyl chloride": "C=CCl", "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "fructose": "OCC1(O)OC[C@@H](O)[C@@H](O)[C@@H]1O",
    "glycine": "NCC(=O)O", "alanine": "CC(N)C(=O)O", "lactic acid": "CC(O)C(=O)O", "citric acid": "OC(=O)CC(O)(CC(=O)O)C(=O)O",
    "acrylonitrile": "C=CC#N", "phenylamine": "Nc1ccccc1", "hydroxybenzene": "Oc1ccccc1", "benzene carbaldehyde": "O=Cc1ccccc1",
}
ORGANIC.update({        # formulas written the usual way
    "c7h8": "Cc1ccccc1", "c6h5ch3": "Cc1ccccc1", "c6h5oh": "Oc1ccccc1", "c6h6o": "Oc1ccccc1", "c6h5nh2": "Nc1ccccc1", "c6h5no2": "[O-][N+](=O)c1ccccc1",
    "c6h5cl": "Clc1ccccc1", "c6h5cho": "O=Cc1ccccc1", "c6h5cooh": "OC(=O)c1ccccc1", "c10h8": "c1ccc2ccccc2c1", "c6h12": "C1CCCCC1",
    "ch3oh": "CO", "c2h5oh": "CCO", "ch3ch2oh": "CCO", "c2h6o": "CCO", "ch3cooh": "CC(=O)O", "c2h4o2": "CC(=O)O", "hcooh": "OC=O", "hcho": "C=O",
    "ch3cho": "CC=O", "ch3coch3": "CC(C)=O", "c3h6o": "CC(C)=O", "c2h6": "CC", "c3h8": "CCC", "c4h10": "CCCC", "c2h4": "C=C", "c2h2": "C#C",
    "c3h6": "CC=C", "ch3cl": "CCl", "chcl3": "ClC(Cl)Cl", "ccl4": "ClC(Cl)(Cl)Cl", "c2h5br": "CCBr", "ch3nh2": "CN", "c6h12o6": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "ch3cn": "CC#N", "ch3coocH3".lower(): "COC(C)=O", "ch3cooc2h5": "CCOC(C)=O", "c2h5oc2h5": "CCOCC", "ch3och3": "COC"})
_SMI_OK = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$/\\%.:]{1,160}$")
def _smiles_ok(sm: str) -> bool:
    if not sm or not _SMI_OK.match(sm) or sm.count("(") != sm.count(")") or sm.count("[") != sm.count("]"): return False
    digits = re.sub(r"\[[^\]]*\]", "", sm)
    return all(digits.count(d) % 2 == 0 for d in "123456789") and bool(re.search(r"[BCNOPSFIcnops]", sm))
_SMI_CACHE: "OrderedDict[str, str | None]" = OrderedDict()
def smiles_for(name: str, hint: str = "") -> str | None:
    """A compound's SMILES: known names first, then PubChem (cached); the AI's own SMILES only as a last resort."""
    key = re.sub(r"\s+", " ", str(name or "").strip().lower())[:60]
    key = re.sub(r"^(a |an |the )", "", key)
    if key in ORGANIC: return ORGANIC[key]
    if key.replace(" ", "") in ORGANIC: return ORGANIC[key.replace(" ", "")]
    if key in _SMI_CACHE: return _SMI_CACHE[key] or (hint if _smiles_ok(hint) else None)
    sm = None
    if key and re.match(r"^[a-z0-9 ,'\-()\[\]]{2,60}$", key):
        for prop in ("IsomericSMILES", "SMILES"):
            try:
                r = HTTP.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(key) + f"/property/{prop}/TXT", timeout=4)
                if r.status_code == 200:
                    cand = r.text.strip().splitlines()[0].strip() if r.text.strip() else ""
                    if _smiles_ok(cand): sm = cand; break
                elif r.status_code == 404: break
            except Exception as e:
                print(f"[pubchem] {e}"); break
    _SMI_CACHE[key] = sm
    while len(_SMI_CACHE) > 400: _SMI_CACHE.popitem(last=False)
    return sm or (hint if _smiles_ok(hint) else None)

_VSEPR_FORM = re.compile(r"^(?:[A-Z][a-z]?\d{0,2}){1,4}(?:\^?\d?[+\-−])?$")
def _is_organic(item: str) -> bool:
    """A name (not a formula), or a formula with a carbon chain, is drawn as a whole molecule; small inorganic formulas keep VSEPR."""
    t = str(item or "").strip()
    if not t: return False
    if re.search(r"[a-z]{3,}", t) and not _VSEPR_FORM.match(t): return True               # 'methylbenzene', 'acetic acid'
    m = re.findall(r"C(\d*)(?![a-z])", t)
    return bool(m) and sum(int(x or 1) for x in m) >= 2
MOL_ORBS = {"s", "px", "py", "pz", "dxy", "dyz", "dxz", "dx2-y2", "dz2", "sp", "sp2", "sp3", "sp3d", "sp3d2"}
# ── Reaction mechanisms: stages of species (SMILES with atom-map numbers) and the curved arrows that turn each stage into
#    the next. Checked here like a teacher would: atoms and charge balance, every arrow starts on electrons that exist,
#    and every bond that forms or breaks has its arrow. The page animates the arrows and glides the atoms. ──
_MECH_TOK = re.compile(r'\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops*]|%\d\d|\d|[=#$:/\\.()\-]')
_MECH_BR = re.compile(r'^\[(\d*)([A-Z][a-z]?|[a-z]{1,2}|\*)(@{0,2}(?:TH\d|AL\d|SP\d|TB\d+|OH\d+)?)(?:H(\d*))?([+-]+\d*)?(?::(\d+))?\]$')
_MECH_VAL = {"B": 3, "C": 4, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Si": 4, "Se": 2}
_MECH_VE = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "P": 5, "S": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7, "Si": 4, "Se": 6}

def _mech_graph(smi: str) -> dict | None:
    """A SMILES string → atoms (element, charge, hydrogens, map number) and bonds — hydrogens counted the same way the page draws them."""
    smi = str(smi or "").strip()
    toks = _MECH_TOK.findall(smi)
    if not smi or "".join(toks) != smi or len(toks) > 200: return None
    atoms, bonds, stack, ring, prev, pend = [], {}, [], {}, None, None
    def bond(i, j, o):
        if i is None or i == j: return False
        bonds[(min(i, j), max(i, j))] = o; return True
    for t in toks:
        if t == "(":
            if prev is None: return None
            stack.append(prev)
        elif t == ")":
            if not stack: return None
            prev = stack.pop()
        elif t == ".": prev, pend = None, None
        elif t in ("-", "=", "#", "$", ":", "/", "\\"): pend = {"-": 1, "=": 2, "#": 3, "$": 3, ":": 1.5, "/": 1, "\\": 1}[t]
        elif t[0].isdigit() or t[0] == "%":
            n = int(t.lstrip("%"))
            if prev is None: return None
            if n in ring:
                j, o = ring.pop(n)
                ar = atoms[j]["ar"] and atoms[prev]["ar"]
                if not bond(prev, j, pend or o or (1.5 if ar else 1)): return None
            else: ring[n] = (prev, pend)
            pend = None
        else:
            if t.startswith("["):
                m = _MECH_BR.match(t)
                if not m: return None
                el, ch = m.group(2), m.group(5) or ""
                q = (ch.count("+") - ch.count("-")) if not re.search(r"\d", ch) else (1 if ch[0] == "+" else -1) * int(re.sub(r"\D", "", ch))
                a = {"el": el[0].upper() + el[1:], "ar": el.islower(), "q": q, "mp": int(m.group(6)) if m.group(6) else None,
                     "h": (int(m.group(4) or 1) if m.group(4) is not None else 0),
                     "implicit": bool(m.group(6)) and not q and not m.group(1) and not m.group(3) and m.group(4) in (None, "0")
                                 and el not in ("F", "Cl", "Br", "I")}   # [C:4] → normal valence (as the page does); [Cl:1] alone is a Cl atom / radical
            else:
                a = {"el": t[0].upper() + t[1:], "ar": t.islower(), "q": 0, "mp": None, "h": 0, "implicit": True}
            if a["el"] == "*": return None
            atoms.append(a); i = len(atoms) - 1
            if prev is not None: bond(prev, i, pend or (1.5 if a["ar"] and atoms[prev]["ar"] else 1))
            prev, pend = i, None
    if ring or stack or not atoms: return None
    ordsum = [0.0] * len(atoms)
    for (i, j), o in bonds.items(): ordsum[i] += o; ordsum[j] += o
    for i, a in enumerate(atoms):
        if a["implicit"] and a["el"] in _MECH_VAL:
            a["h"] = max(0, round(_MECH_VAL[a["el"]] - ordsum[i]))
        a["ord"] = ordsum[i]
    return {"atoms": atoms, "bonds": bonds}

def _mech_end(v, kind: str):
    """'lp:3' | '3-5' | '5' (or a dict / list) → ('lp', 3) | ('bond', 3, 5) | ('atom', 5)"""
    if isinstance(v, dict):
        if v.get("lp") is not None: v = f"lp:{v['lp']}"
        elif v.get("bond"): v = "-".join(str(x) for x in v["bond"][:2])
        elif v.get("atom") is not None: v = str(v["atom"])
    if isinstance(v, (list, tuple)):
        if v and str(v[0]).lower() in ("lp", "bond", "atom"):                  # ['lp', 5] / ['bond', 2, 3] / ['atom', 3]
            v = f"lp:{v[1]}" if str(v[0]).lower() == "lp" and len(v) > 1 else "-".join(str(x) for x in v[1:3])
        else: v = "-".join(str(x) for x in v[:2])
    s = re.sub(r"\s", "", str(v or "")).lower()
    m = re.match(r"^(?:lp|lonepair|pair)[:_]?(\d{1,3})$", s)
    if m: return ("lp", int(m.group(1))) if kind == "from" else ("atom", int(m.group(1)))
    m = re.match(r"^(?:bond[:_]?)?(\d{1,3})[-–=_,](\d{1,3})$", s)
    if m and m.group(1) != m.group(2): return ("bond", int(m.group(1)), int(m.group(2)))
    m = re.match(r"^(?:atom[:_]?)?(\d{1,3})$", s)
    if m: return ("atom", int(m.group(1)))
    return None

def _sanitize_mechanism(md: dict) -> dict | None:
    stages = []
    for st in (md.get("stages") or md.get("steps") or [])[:6]:
        if not isinstance(st, dict): continue
        mols = []
        for m in (st.get("mols") or st.get("species") or st.get("molecules") or [])[:4]:
            name, sm = (str(m.get("name") or "").strip(), str(m.get("smiles") or "").strip()) if isinstance(m, dict) else ("", str(m or "").strip())
            if not _mech_graph(sm):
                sm = smiles_for(name) if name else None                  # a name alone still draws (without arrow targets)
                if not sm or not _mech_graph(sm): continue
            mols.append({"name": name[:40], "smiles": sm})
        if not mols: continue
        maps = {a["mp"] for m in mols for a in (_mech_graph(m["smiles"]) or {"atoms": []})["atoms"] if a["mp"] is not None}
        arrows = []
        for a in (st.get("arrows") or [])[:6]:
            if not isinstance(a, dict): continue
            f, t = _mech_end(a.get("from"), "from"), _mech_end(a.get("to"), "to")
            if not f or not t or f[0] == "atom" or t[0] == "lp": continue
            if not all(x in maps for x in f[1:] + t[1:]): continue
            arrows.append({"from": list(f), "to": list(t), **({"fish": True} if a.get("fish") or a.get("half") or a.get("radical") else {})})
        stages.append({"label": str(st.get("label") or st.get("title") or "").strip()[:60], "mols": mols, "arrows": arrows})
    if not stages: return None
    v = [x for x in (md.get("vectors") or md.get("layers") or []) if isinstance(x, str) and x in MOL_LAYERS][:8]
    return {"mode": "mechanism", "stages": stages, "vectors": v or ["lp"]}

def _mech_check(stages: list) -> list:
    """Mistakes a chemistry teacher would mark: unbalanced atoms or charge, arrows that start on nothing,
    bonds that form or break without an arrow (or arrows that do nothing)."""
    from collections import Counter
    errs, info = [], []
    for si, st in enumerate(stages):
        F, Q, maps, B = Counter(), 0, {}, {}
        for m in st["mols"]:
            g = _mech_graph(m["smiles"])
            if not g: errs.append(f"stage {si+1}: SMILES {m['smiles']} is not valid"); continue
            for a in g["atoms"]:
                F[a["el"]] += 1; F["H"] += a["h"]; Q += a["q"]
                if a["mp"] is not None:
                    if a["mp"] in maps: errs.append(f"stage {si+1}: atom number {a['mp']} is used twice")
                    maps[a["mp"]] = a
            for (i, j), o in g["bonds"].items():
                a, b = g["atoms"][i]["mp"], g["atoms"][j]["mp"]
                if a is not None and b is not None: B[(min(a, b), max(a, b))] = o
        info.append((F, Q, maps, B))
    fmt = lambda F: "".join(f"{k}{F[k] if F[k] > 1 else ''}" for k in sorted(F) if F[k])
    for si in range(len(stages) - 1):
        (F1, Q1, M1, B1), (F2, Q2, M2, B2) = info[si], info[si + 1]
        if F1 != F2: errs.append(f"atoms do not balance between stage {si+1} ({fmt(F1)}) and stage {si+2} ({fmt(F2)}) — "
                                 f"list every species in every stage, spectators and counter-ions too")
        if Q1 != Q2: errs.append(f"total charge changes from {Q1:+d} (stage {si+1}) to {Q2:+d} (stage {si+2})")
        for mp in set(M1) & set(M2):
            if M1[mp]["el"] != M2[mp]["el"]: errs.append(f"atom number {mp} is {M1[mp]['el']} in stage {si+1} but {M2[mp]['el']} in stage {si+2}")
        exp = Counter()
        for a in stages[si]["arrows"]:
            w = .5 if a.get("fish") else 1
            if a["from"][0] == "bond":
                k = (min(a["from"][1:]), max(a["from"][1:]))
                if k not in B1: errs.append(f"stage {si+1}: an arrow starts on bond {k[0]}-{k[1]}, but those atoms are not bonded")
                exp[k] -= w
            if a["from"][0] == "lp":
                x = M1.get(a["from"][1])
                if x and x["el"] in _MECH_VE and (_MECH_VE[x["el"]] - x["q"] - x["ord"] - x["h"]) < 2 - (1 if a.get("fish") else 0):
                    errs.append(f"stage {si+1}: atom {a['from'][1]} ({x['el']}) has no lone pair for the arrow to start from")
            if a["to"][0] == "bond": exp[(min(a["to"][1:]), max(a["to"][1:]))] += w
        both = set(M1) & set(M2)
        for k in set(B1) | set(B2):
            if k[0] not in both or k[1] not in both: continue
            d = B2.get(k, 0) - B1.get(k, 0)
            e = exp.get(k, 0)
            if e > 0 and d <= .25: errs.append(f"stage {si+1}: an arrow makes a bond between atoms {k[0]} and {k[1]}, but stage {si+2} does not have it")
            elif e < 0 and d >= -.25: errs.append(f"stage {si+1}: an arrow breaks bond {k[0]}-{k[1]}, but it is still there in stage {si+2}")
            elif not e and abs(d) >= .75: errs.append(f"bond {k[0]}-{k[1]} {'forms' if d > 0 else 'breaks'} between stage {si+1} and {si+2} with no curved arrow for it")
        for k, e in exp.items():
            if e > 0 and k not in B1 and k not in B2 and k[0] in both and k[1] in both:
                errs.append(f"stage {si+1}: an arrow makes a bond between atoms {k[0]} and {k[1]}, but stage {si+2} does not have it")
    if len(stages) > 1 and not any(st["arrows"] for st in stages[:-1]): errs.append("no curved arrows were given")
    return errs[:8]

def _mech_feedback(cand: dict) -> str:
    """For the scene builder: what is wrong with a mechanism it wrote ('' when it is right, or not a mechanism)."""
    sd = cand.get("sim") if isinstance(cand, dict) and isinstance(cand.get("sim"), dict) else None
    md = (sd or {}).get("molecule") if isinstance((sd or {}).get("molecule"), dict) else sd
    if not isinstance(md, dict) or not (str(md.get("mode") or "").lower() in ("mechanism", "reaction") or md.get("stages")): return ""
    clean = _sanitize_mechanism(md)
    if not clean: return "the mechanism could not be read — give 'stages', each with 'mols' (name + valid SMILES with atom-map numbers) and 'arrows'"
    errs = _mech_check(clean["stages"])
    lost = sum(len(s.get("arrows") or []) for s in (md.get("stages") or []) if isinstance(s, dict)) - sum(len(s["arrows"]) for s in clean["stages"])
    if lost > 0: errs.append(f"{lost} arrow(s) used atom numbers that are not in that stage's SMILES, or a wrong format (from 'lp:N' or 'N-M'; to 'N' or 'N-M')")
    return "; ".join(errs)

def sanitize_molecule(md) -> dict | None:
    """Chemistry: the AI only names molecules; the page works out shapes, lone pairs, angles and dipoles itself."""
    if isinstance(md, str): md = {"mols": [md]}
    if not isinstance(md, dict): return None
    mode = str(md.get("mode") or "").lower()
    if mode in ("mechanism", "reaction") or (md.get("stages") and not md.get("mols")):
        return _sanitize_mechanism(md)
    out = {}
    mols = md.get("mols") or md.get("molecules") or ([md["formula"]] if md.get("formula") else [])
    clean = []
    for m in (mols if isinstance(mols, list) else [mols])[:3]:
        f = m.get("formula") if isinstance(m, dict) else m
        f = re.sub(r"[^A-Za-z0-9+\-^ ()⁺⁻₀-₉⁰¹²³⁴⁵⁶⁷⁸⁹]", "", str(f or ""))[:16].strip()
        if f and f.islower(): f = _formula_from_lower(f) or f
        if f and re.match(r"^[A-Z]", f): clean.append(f)
    # organic compounds — by name, or SMILES — become whole molecules
    items = []
    for m in (mols if isinstance(mols, list) else [mols])[:3]:
        if isinstance(m, dict): items.append((str(m.get("name") or m.get("formula") or "").strip(), str(m.get("smiles") or "").strip()))
        elif isinstance(m, str): items.append((m.strip(), ""))
    org = [(n, sm) for n, sm in items if sm or _is_organic(n)]
    only_benzene = len(items) == 1 and re.sub(r"\s", "", items[0][0]).lower() in ("benzene", "c6h6") and mode != "organic"
    if (mode == "organic" or org) and not only_benzene and not (mode == "benzene" and len(items) <= 1):
        built = []
        for n, sm in (items if mode == "organic" else org)[:3]:
            smi = smiles_for(n, sm) if n else (sm if _smiles_ok(sm) else None)
            if smi: built.append({"name": n[:40], "smiles": smi})
        if built:
            v = [x for x in (md.get("vectors") or md.get("layers") or []) if isinstance(x, str) and x in MOL_LAYERS][:8]
            return {"mode": "organic", "mols": built, "vectors": v or ["ring"]}
        if not any(re.match(r"^[A-Z][a-z]?\d*$", n) for n, _ in items) and not [f for f in clean if not _is_organic(f)]:
            return None                                       # an organic compound we could not identify: no wrong picture
    if mode == "benzene" or any(re.sub(r"\s", "", f).upper() == "C6H6" for f in clean) or "benzene" in str(md.get("name", "")).lower():
        out["mode"] = "benzene"
    elif mode == "orbital" or md.get("orbital"):
        o = re.sub(r"[\s_{}^]", "", str(md.get("orbital") or "pz").lower()).replace("²", "2").replace("³", "3").replace("x2y2", "x2-y2")
        o = re.sub(r"^\d", "", o); out.update(mode="orbital", orbital=o if o in MOL_ORBS else "pz")
    else:
        if not clean: return None
        out.update(mode="vsepr", mols=clean)
        if md.get("squeeze") is False: out["squeeze"] = False
    dflt = {"benzene": ["kekule"], "orbital": ["nodes"], "vsepr": ["lp", "angle", "repel"]}[out["mode"]]
    if out["mode"] == "vsepr" and md.get("spread") is False: out["spread"] = False
    v = [x for x in (md.get("vectors") or md.get("layers") or []) if isinstance(x, str) and x in MOL_LAYERS][:8]
    out["vectors"] = v or dflt
    return out

def sanitize_space(sd: dict) -> dict | None:
    """3D set-ups: an axisymmetric assembly on an axis through O (spinning, precessing, rolling, a heavy top) or 3D point bodies."""
    if not isinstance(sd, dict): return None
    mo = sd.get("motion") if isinstance(sd.get("motion"), dict) else {}
    typ = str(mo.get("type") or "roll").lower()
    typ = {"rolling": "roll", "precession": "precess", "gyroscope": "top", "spinning top": "top", "orbit": "nbody", "n-body": "nbody"}.get(typ, typ)
    if typ not in ("roll", "precess", "rotate", "top", "nbody"): typ = "roll"
    out = {"motion": {"type": typ}, "vectors": [v for v in (sd.get("vectors") or ["w", "W", "L"]) if isinstance(v, str) and SPACE_VEC.match(v)][:8]}
    for k, lo, hi in (("spin", -500, 500), ("tilt", -89, 179), ("Omega", -100, 100), ("precession", -100, 100), ("g", 0, 50)):
        if mo.get(k) is not None:
            v = _num(mo.get(k), lo, hi)
            if v is not None: out["motion"][k] = v
    if "steady" in mo: out["motion"]["steady"] = bool(mo["steady"])
    if isinstance(sd.get("units"), dict):
        out["units"] = {k: str(v)[:3] for k, v in sd["units"].items() if k in ("L", "m", "w") and v}
    if sd.get("duration") is not None: out["duration"] = _num(sd["duration"], 3, 30, 10)
    if typ == "nbody":
        bodies = []
        for i, b in enumerate((sd.get("bodies") or [])[:6]):
            if not isinstance(b, dict): continue
            try:
                pos = [_num(x, -1e4, 1e4, 0) for x in (b.get("pos") or [0, 0, 0])[:3]]; vel = [_num(x, -1e4, 1e4, 0) for x in (b.get("vel") or [0, 0, 0])[:3]]
            except Exception: continue
            if len(pos) == 3 and len(vel) == 3:
                bodies.append({"id": re.sub(r'\W', '', str(b.get("id") or f"P{i+1}"))[:6] or f"P{i+1}", "m": _num(b.get("m"), 1e-9, 1e9, 1), "pos": pos, "vel": vel,
                               **({"label": str(b["label"])[:12]} if b.get("label") else {})})
        if len(bodies) < 2: return None
        out["bodies"] = bodies; out["G"] = _num(sd.get("G"), 1e-9, 1e9, 1)
        return out
    parts, ids = [], set()
    for i, q in enumerate((sd.get("parts") or [])[:8]):
        if not isinstance(q, dict): continue
        shape = str(q.get("shape") or "disc").lower()
        if shape not in SPACE_SHAPES: continue
        pid = re.sub(r'\W', '', str(q.get("id") or f"p{i+1}"))[:10] or f"p{i+1}"
        if pid in ids: pid = f"p{i+1}"
        ids.add(pid)
        o = {"id": pid, "shape": shape, "m": _num(q.get("m"), 0, 1e7, 1)}
        for k, lo, hi in (("r", .001, 1e4), ("h", .001, 1e4), ("at", -1e4, 1e4), ("from", -1e4, 1e4), ("to", -1e4, 1e4)):
            if q.get(k) is not None:
                v = _num(q.get(k), lo, hi)
                if v is not None: o[k] = v
        if q.get("label"): o["label"] = str(q["label"])[:10]
        parts.append(o)
    if not parts: return None
    out["parts"] = parts
    return out


# ── ELEMENTS: every atom from hydrogen to oganesson, with its real electron arrangement (Aufbau + the known exceptions).
#    The animation is built from these facts, never from the AI's memory, so shells and configurations are always right. ──
EL_SYM = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
          "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
          "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
          "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
          "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
          "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"]
EL_NAME = ["", "hydrogen", "helium", "lithium", "beryllium", "boron", "carbon", "nitrogen", "oxygen", "fluorine", "neon", "sodium",
           "magnesium", "aluminium", "silicon", "phosphorus", "sulphur", "chlorine", "argon", "potassium", "calcium", "scandium",
           "titanium", "vanadium", "chromium", "manganese", "iron", "cobalt", "nickel", "copper", "zinc", "gallium", "germanium",
           "arsenic", "selenium", "bromine", "krypton", "rubidium", "strontium", "yttrium", "zirconium", "niobium", "molybdenum",
           "technetium", "ruthenium", "rhodium", "palladium", "silver", "cadmium", "indium", "tin", "antimony", "tellurium", "iodine",
           "xenon", "caesium", "barium", "lanthanum", "cerium", "praseodymium", "neodymium", "promethium", "samarium", "europium",
           "gadolinium", "terbium", "dysprosium", "holmium", "erbium", "thulium", "ytterbium", "lutetium", "hafnium", "tantalum",
           "tungsten", "rhenium", "osmium", "iridium", "platinum", "gold", "mercury", "thallium", "lead", "bismuth", "polonium",
           "astatine", "radon", "francium", "radium", "actinium", "thorium", "protactinium", "uranium", "neptunium", "plutonium",
           "americium", "curium", "berkelium", "californium", "einsteinium", "fermium", "mendelevium", "nobelium", "lawrencium",
           "rutherfordium", "dubnium", "seaborgium", "bohrium", "hassium", "meitnerium", "darmstadtium", "roentgenium", "copernicium",
           "nihonium", "flerovium", "moscovium", "livermorium", "tennessine", "oganesson"]
EL_MASS = [0, 1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32, 35, 40, 39, 40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64,
           69, 74, 75, 80, 79, 84, 85, 88, 89, 90, 93, 98, 98, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127, 132, 133, 138, 139,
           140, 141, 142, 145, 152, 153, 158, 159, 164, 165, 166, 169, 174, 175, 180, 181, 184, 187, 192, 193, 195, 197, 202, 205,
           208, 209, 209, 210, 222, 223, 226, 227, 232, 231, 238, 237, 244, 243, 247, 247, 251, 252, 257, 258, 259, 266, 267, 268,
           269, 270, 269, 278, 281, 282, 285, 286, 289, 290, 293, 294, 294]          # mass number of the commonest / longest-lived isotope
EL_ALIAS = {"aluminum": 13, "sulfur": 16, "cesium": 55, "wolfram": 74, "quicksilver": 80}
AUFBAU = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (4, 2), (5, 1), (6, 0), (4, 3), (5, 2), (6, 1),
          (7, 0), (5, 3), (6, 2), (7, 1)]
# ground states that break the simple Aufbau order (half-filled / filled d and f are extra stable)
EL_EXC = {24: {(4, 0): -1, (3, 2): 1}, 29: {(4, 0): -1, (3, 2): 1}, 41: {(5, 0): -1, (4, 2): 1}, 42: {(5, 0): -1, (4, 2): 1},
          44: {(5, 0): -1, (4, 2): 1}, 45: {(5, 0): -1, (4, 2): 1}, 46: {(5, 0): -2, (4, 2): 2}, 47: {(5, 0): -1, (4, 2): 1},
          57: {(4, 3): -1, (5, 2): 1}, 58: {(4, 3): -1, (5, 2): 1}, 64: {(4, 3): -1, (5, 2): 1}, 78: {(6, 0): -1, (5, 2): 1},
          79: {(6, 0): -1, (5, 2): 1}, 89: {(5, 3): -1, (6, 2): 1}, 90: {(5, 3): -2, (6, 2): 2}, 91: {(5, 3): -1, (6, 2): 1},
          92: {(5, 3): -1, (6, 2): 1}, 93: {(5, 3): -1, (6, 2): 1}, 96: {(5, 3): -1, (6, 2): 1}, 103: {(6, 2): -1, (7, 1): 1}}
EL_WHY = {24: "half-filled 3d⁵ is extra stable", 29: "completely filled 3d¹⁰ is extra stable", 42: "half-filled 4d⁵ is extra stable",
          46: "completely filled 4d¹⁰ is extra stable", 47: "completely filled 4d¹⁰ is extra stable", 79: "completely filled 5d¹⁰ is extra stable",
          64: "half-filled 4f⁷ is extra stable", 78: "the 5d and 6s levels are very close"}
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_SUB_L = "spdf"
NOBLE = [2, 10, 18, 36, 54, 86]

def el_config(Z: int, q: int = 0) -> dict:
    """Electron arrangement of element Z with charge q: subshells in filling order, shells, short form and facts."""
    Z = max(1, min(118, int(Z))); occ = {}
    left = Z
    for nl in AUFBAU:
        if left <= 0: break
        cap = 2 * (2 * nl[1] + 1); k = min(cap, left); occ[nl] = k; left -= k
    for nl, d in EL_EXC.get(Z, {}).items(): occ[nl] = occ.get(nl, 0) + d
    occ = {k: v for k, v in occ.items() if v > 0}
    last = [nl for nl in AUFBAU if nl in _neutral_aufbau(Z)][-1]          # the differentiating electron decides the block
    q = max(-4, min(4, int(q or 0)))
    if q > 0:                                    # cations lose the outermost electrons first (highest n, then highest l)
        for _ in range(min(q, Z - 1 if Z > 1 else 1)):
            nl = max(occ, key=lambda x: (x[0], x[1])); occ[nl] -= 1
            if not occ[nl]: occ.pop(nl)
    elif q < 0:                                  # anions take electrons in the normal filling order
        add = -q
        for nl in AUFBAU:
            if add <= 0: break
            cap = 2 * (2 * nl[1] + 1); room = cap - occ.get(nl, 0)
            if room > 0: k = min(room, add); occ[nl] = occ.get(nl, 0) + k; add -= k
    ne = sum(occ.values())
    fill = [nl for nl in AUFBAU if nl in occ]                       # the order the electrons go in (for the animation)
    std = sorted(occ, key=lambda x: (x[0], x[1]))                    # the order they are written in
    fmt = lambda nl: f"{nl[0]}{_SUB_L[nl[1]]}{str(occ[nl]).translate(_SUP)}"
    shells = [sum(v for (n, l), v in occ.items() if n == k) for k in range(1, 1 + max(n for n, _ in occ))] if occ else []
    core = max([c for c in NOBLE if c < Z and c <= ne], default=0)
    short = ""
    if core and q == 0:
        cocc = el_config(core)["occ"]
        rest = [nl for nl in std if occ.get(nl, 0) != cocc.get(nl, 0) or nl not in cocc]
        short = f"[{EL_SYM[core]}] " + " ".join(fmt(nl) for nl in rest)
    P = max(n for n, _ in _neutral_aufbau(Z))                         # the period = the outermost shell of the neutral atom
    blk = "spdf"[last[1]] if Z != 2 else "s"
    if q: val = None
    elif blk in "sp": val = occ.get((P, 0), 0) + occ.get((P, 1), 0)
    elif blk == "d": val = occ.get((P, 0), 0) + occ.get((P - 1, 2), 0)
    else: val = None
    if q: group = None
    elif Z in NOBLE: group = 18
    elif blk == "s": group = occ.get((P, 0), 0)
    elif blk == "p": group = 10 + occ.get((P, 0), 0) + occ.get((P, 1), 0)
    elif blk == "d": group = occ.get((P, 0), 0) + occ.get((P - 1, 2), 0)
    else: group = 3
    valency = None
    if blk in "sp" and val is not None and q == 0:
        valency = 0 if group == 18 else (val if val <= 4 else 8 - val)
    unp = sum(min(v, 2 * (2 * l + 1) - v) for (n, l), v in occ.items())
    return {"Z": Z, "q": q, "ne": ne, "occ": occ, "fill": fill, "std": std, "full": " ".join(fmt(nl) for nl in std), "short": short,
            "shells": shells, "valence": val, "valency": valency, "block": blk, "period": P, "outer": shells[-1] if shells else 0,
            "group": group, "unpaired": unp, "exception": Z in EL_EXC and q == 0}

def _neutral_aufbau(Z: int) -> dict:
    occ, left = {}, Z
    for nl in AUFBAU:
        if left <= 0: break
        k = min(2 * (2 * nl[1] + 1), left); occ[nl] = k; left -= k
    return occ

_EL_NAMES_RE = re.compile(r"\b(" + "|".join(sorted([n for n in EL_NAME if n] + list(EL_ALIAS), key=len, reverse=True)) + r")\b", re.I)
_EL_NOT_AFTER = re.compile(r"^\s*(\(\s*i+v?\s*\)\s*)?(di|mono|tri|tetra|penta|per|sesqui)?(oxides?|chlorides?|bromides?|iodides?|fluorides?|sulphides?|sulfides?|"
                           r"sulphates?|sulfates?|nitrates?|nitrides?|carbonates?|hydroxides?|hydrides?|acids?|compounds?|bonds?|dating|cycle|chains?|"
                           r"steel|ores?|alloys?|atoms? (in|of) (a |the )?(molecule|compound)|footprint|fibre|fiber|nanotubes?|dioxide|monoxide|tetrachloride|"
                           r"emissions?|lamp|poisoning|ring)\b", re.I)
_EL_CTX = re.compile(r"\b(atoms?|atomic|electrons?|electronic|configurations?|shells?|orbits?|orbitals?|protons?|neutrons?|nucleus|"
                     r"structure|bohr|valenc\w*|distribution|arrangement|element|ion|isotopes?|energy levels?|subshells?|aufbau|hund)\b", re.I)
_EL_MOLECULE = re.compile(r"\b(molecules?|molecular|hybridi[sz]\w*|vsepr|lone pairs?|bond angles?|shape of|geometry of|lewis|dot structure of .+ (di|mono)?oxide|"
                          r"reaction|mechanism|compound)\b", re.I)

_EL_AMBIG = {"lead", "tin", "gold", "silver", "mercury", "iron", "copper", "neon", "argon"}

def find_element(q: str) -> tuple | None:
    """(Z, charge) when the question is about the atom of one element (carbon atom, electronic configuration of Fe, Na⁺ ion …)."""
    t = q.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−", "0123456789+--"))
    m = re.search(r"\b(?:atomic number|z\s*=|element(?: number| no\.?)?)\s*(\d{1,3})\b", t, re.I)
    if m and 1 <= int(m.group(1)) <= 118 and _EL_CTX.search(t): return int(m.group(1)), 0
    # symbols and ions written the usual way: Fe2+, Cl-, Na+, "Fe atom", "configuration of Cu"
    for m in re.finditer(r"(?<![A-Za-z])([A-Z][a-z]?)(?:\s*\^?\s*(\d)?\s*([+-]))?(?![a-z])", t):
        sym, n, sg = m.group(1), m.group(2), m.group(3)
        if sym not in EL_SYM or sym in ("I",) and not sg: continue
        ctx = t[max(0, m.start() - 40): m.end() + 25]
        if sg and re.search(r"\b(ion|configuration|electrons?|shells?|structure|distribution)\b", ctx, re.I):
            return EL_SYM.index(sym), (int(n or 1)) * (1 if sg == "+" else -1)
        if not sg and re.search(r"(configuration|structure|distribution|arrangement|shells?)\s+of\s+(an?\s+)?" + re.escape(sym) + r"\b|\b" + re.escape(sym) + r"\s+(atom|ion)\b", ctx):
            return EL_SYM.index(sym), 0
    if _EL_MOLECULE.search(t): return None
    for m in _EL_NAMES_RE.finditer(t):
        if _EL_NOT_AFTER.match(t[m.end():]): continue
        if not _EL_CTX.search(t[max(0, m.start() - 60): m.end() + 60]): continue
        nm = m.group(1).lower(); Z = EL_ALIAS.get(nm) or EL_NAME.index(nm)
        if nm in _EL_AMBIG and not re.search(r"\b(of|for|in)\s+(an?\s+|the\s+)?" + nm + r"\b|\b" + nm + r"\s+(atoms?|ions?|element|\()", t, re.I): continue
        ion = re.search(re.escape(m.group(1)) + r"\s*\(?\s*(\d)?\s*([+-])\s*\)?\s*ion", t, re.I)
        return Z, ((int(ion.group(1) or 1)) * (1 if ion.group(2) == "+" else -1)) if ion else 0
    return None

def element_facts(Z: int, q: int = 0) -> str:
    c = el_config(Z, q); nm = EL_NAME[Z].capitalize(); mass = EL_MASS[Z]
    who = f"{nm} ({EL_SYM[Z]}{(str(abs(q)) if abs(q) > 1 else '') + ('+' if q > 0 else '-') if q else ''}{' ion' if q else ''})"
    names = "KLMNOPQ"
    sh = ", ".join(f"{names[i]} = {v}" for i, v in enumerate(c["shells"]))
    boxes = []
    for nl in c["std"]:
        m_, e = 2 * nl[1] + 1, c["occ"][nl]
        bx = ["↑↓" if e > m_ + i else ("↑" if e > i else "_") for i in range(m_)]
        boxes.append(f"{nl[0]}{_SUB_L[nl[1]]} [{' '.join(bx)}]")
    out = [f"{who}: atomic number Z = {Z}, so {Z} protons; mass number {mass} (commonest isotope), so {mass - Z} neutrons; {c['ne']} electrons",
           f"electrons per shell (Bohr–Bury): {sh} → ({', '.join(map(str, c['shells']))})",
           f"electronic configuration: {c['full']}" + (f" = {c['short']}" if c["short"] else ""),
           "filling order (Aufbau): " + " → ".join(f"{n}{_SUB_L[l]}" for n, l in c["fill"]),
           "orbital box diagram (Pauli: at most 2 per box with opposite spins; Hund: fill singly first): " + "; ".join(boxes),
           f"{c['unpaired']} unpaired electron{'s' if c['unpaired'] != 1 else ''}"]
    if c["valence"] is not None: out.append(f"valence electrons: {c['valence']}" + (f", valency {c['valency']}" if c["valency"] is not None else ""))
    elif q: out.append(f"the ion has {c['outer']} electrons in its outermost shell" + (" — a stable noble-gas arrangement" if c["ne"] in NOBLE else ""))
    if q == 0: out.append(f"{c['block']}-block, period {c['period']}" + (f", group {c['group']}" if c["group"] else ""))
    if c["exception"]: out.append(f"EXCEPTION to the Aufbau order: {EL_WHY.get(Z, 'its real ground state is measured to be this')}")
    return "; ".join(out)

_LC_FORMULA = re.compile(r"(?<![\w.])([a-z]{1,3}\d*(?:[a-z]{1,3}\d*){1,5})(?![\w.])")
def _formula_from_lower(tok: str) -> str | None:
    """'ch4' → 'CH4', 'pcl5' → 'PCl5', 'xef4' → 'XeF4', 'h2so4' → 'H2SO4' — only when every letter makes a real element."""
    syms = set(EL_SYM[1:])
    def go(i):
        if i == len(tok): return []
        for n in (1, 2):                                  # one-letter symbols first: 'co2' is CO2, not Co2
            s = tok[i:i + n].capitalize()
            if len(tok[i:i + n]) == n and tok[i:i + n].isalpha() and s in syms:
                j = i + n
                while j < len(tok) and tok[j].isdigit(): j += 1
                rest = go(j)
                if rest is not None: return [(s, tok[i + n:j])] + rest
        return None
    parts = go(0)
    if not parts or len({p_[0] for p_ in parts}) < 2 or not any(p_[1] for p_ in parts): return None
    return "".join(a + b for a, b in parts)

def fix_formula_case(q: str) -> str:
    """People type formulas in lower case ('shape of ch4', 'bond angle in nh3'). Write them properly so the chemistry tools
    recognise them. Left alone when the text is about chapters, pages or files ('ch4' may mean chapter 4 there)."""
    if re.search(r"\b(chapters?|book|pdf|notes|page|lesson|unit|exercise|textbook|syllabus|ncert)\b", q, re.I): return q
    return _LC_FORMULA.sub(lambda mm: _formula_from_lower(mm.group(1)) or mm.group(1), q)

def auto_element(q: str) -> dict | None:
    """The atom of a named element: built exactly (shells, configuration, orbital boxes) — the AI only writes the words."""
    if re.search(r"\b(spectr\w*|balmer|lyman|paschen|emission|absorption|rutherford|gold foil|alpha[- ]particle|thomson|plum pudding|dalton|"
                 r"collapse|why (do|does) (the )?electrons? not fall|energy levels? of hydrogen|radioactiv\w*|decay|fission|fusion|half[- ]life)\b", q, re.I):
        return None
    f = find_element(q)
    if not f: return None
    Z, ch = f
    if Z == 1 and ch == 0 and re.search(r"\bbohr\b", q, re.I) and not re.search(r"\b(configuration|shells?|structure|distribution)\b", q, re.I): return None
    c = el_config(Z, ch)
    sim = {"model": "atom", "params": {"mode": "element", "Z": Z, "q": ch}, "vectors": ["boxes"]}
    return {"sim": sim, "facts": element_facts(Z, ch), "cfg": c}

_ATOM_RE = (r"dalton|thomson|plum pudding|rutherford|gold foil|alpha[- ]particle scattering|α[- ]particle|bohr|atomic models?|models? of (the )?atoms?|"
            r"structure of (the )?atom|hydrogen spectrum|spectral lines?|line spectrum|emission spectrum|absorption spectrum|balmer|lyman|paschen|"
            r"energy levels? of hydrogen|why (do|does) (the )?electrons? not fall|stability of (the )?atom")
_MO_RE = r"molecular orbitals?|\bmot\b|\bm\.?o\.? theory|bond order|paramagnet\w*|diamagnet\w*|\blcao\b|antibonding|homonuclear diatomic|mo diagram"
_WAVE_RE = (r"standing waves?|stationary waves?|harmonics?|overtones?|nodes and antinodes|vibrating string|sonometer|double[- ]slit|young.?s|"
            r"interference|fringe width|photoelectric|work function|threshold frequency|stopping potential|wave[- ]particle duality")
_MO_OK = {"H2", "He2", "Li2", "Be2", "B2", "C2", "N2", "O2", "F2", "Ne2"}

def _sim_strings(model: str, prm: dict, sd: dict, query: str) -> None:
    """The text settings of the atom / MO / wave models, from what the AI wrote or, failing that, from the question."""
    pp = (sd.get("params") or {}) if isinstance(sd, dict) else {}
    said = " ".join(str(x) for x in (pp.get("mode"), sd.get("mode") if isinstance(sd, dict) else "", pp.get("molecule"), query) if x)
    if model == "atom":
        el = auto_element(query)
        if el:                                                             # the atom of a named element: always its real arrangement
            prm.update(mode="element", Z=el["sim"]["params"]["Z"], q=el["sim"]["params"]["q"]); return
        prm["mode"] = next((k for k, w in (("collapse", r"collapse|spiral|stabil|radiat|fall into"), ("rutherford", r"rutherford|gold|alpha|α|scatter|nucle"),
                                          ("thomson", r"thomson|plum|pudding"), ("dalton", r"dalton|indivisible"), ("bohr", r"bohr|level|spectr|orbit|balmer|lyman|paschen|jump"))
                           if re.search(w, str(pp.get("mode") or (sd.get("mode") if isinstance(sd, dict) else "") or ""), re.I)), None) or \
                      next((k for k, w in (("collapse", r"collapse|spiral|why (do|does) (the )?electrons? not fall|stability"), ("thomson", r"thomson|plum|pudding"),
                                          ("rutherford", r"rutherford|gold foil|alpha|α|scatter"), ("dalton", r"dalton"), ("bohr", r"."))
                            if re.search(w, query, re.I)), "bohr")
        if re.search(r"\blyman\b", query, re.I): prm["nf"] = 1
        elif re.search(r"\bpaschen\b", query, re.I): prm["nf"] = 3
        prm["ni"] = max(prm.get("ni", 3), prm.get("nf", 2) + 1)
        if prm["mode"] == "bohr": prm["Z"] = max(1, min(3, round(prm.get("Z", 1))))       # Bohr's model only works for one-electron atoms
    elif model == "mo":
        raw = str(pp.get("molecule") or (sd.get("molecule") if isinstance(sd, dict) else "") or "").translate(str.maketrans("₂⁺⁻−", "2+--")).replace(" ", "")
        m = re.match(r"^(H|He|Li|Be|B|C|N|O|F|Ne)2(\^?\d?[+-])?$", raw)
        if not m:
            q = query.translate(str.maketrans("₂⁺⁻−", "2+--"))
            m = re.search(r"\b(H|He|Li|Be|B|C|N|O|F|Ne)2(\^?\d?[+-])?(?![\w])", q) or \
                next((re.match(r"(O)2()", "O2") for w in [r"\boxygen\b"] if re.search(w, q, re.I)), None) or \
                next((re.match(r"(N)2()", "N2") for w in [r"\bnitrogen\b"] if re.search(w, q, re.I)), None)
        prm["molecule"] = (m.group(1) + "2" + (m.group(2) or "").replace("^", "")) if m and m.group(1) + "2" in _MO_OK else "O2"
    elif model == "wave":
        w = str(pp.get("mode") or (sd.get("mode") if isinstance(sd, dict) else "") or "") + " " + query
        prm["mode"] = next((k for k, rx in (("photoelectric", r"photo.?electric|work function|threshold|stopping potential|einstein"),
                                            ("interference", r"interference|double[- ]slit|young|fringe|duality"), ("standing", r"."))
                            if re.search(rx, w, re.I)), "standing")
        if prm["mode"] == "photoelectric" and re.search(r"(\d+(?:\.\d+)?)\s*(?:x|×)?\s*10\^?14\s*hz", query, re.I) and "lam" not in pp:
            prm["lam"] = max(100, min(1200, 2.998e8 / (float(re.search(r"(\d+(?:\.\d+)?)\s*(?:x|×)?\s*10\^?14", query).group(1)) * 1e14) * 1e9))


# ── CUSTOM ANIMATION: for concepts with no model of their own the AI designs the picture from safe building blocks ──
CV_TYPES = {"rect", "circle", "ellipse", "line", "wire", "curve", "arrow", "text", "label", "battery", "resistor", "capacitor", "switch", "bulb",
            "coil", "meter", "magnet", "charge", "electron", "proton", "neutron", "dot", "nucleus", "atom", "lattice", "beaker", "particles",
            "wave", "photon", "spring", "field", "graph", "polygon", "path", "arc", "flask", "testtube", "burette", "ray"}
CV_NUMS = {"x": (-60, 700), "y": (-60, 460), "x2": (-60, 700), "y2": (-60, 460), "w": (1, 640), "h": (1, 400), "r": (1, 200), "rx": (1, 320),
           "ry": (1, 200), "size": (6, 200), "angle": (-360, 360), "q": (-5, 5), "amp": (0, 150), "wl": (5, 900), "speed": (-400, 400),
           "opacity": (0, 1), "level": (0, 1), "glow": (0, 1), "at": (-1e6, 1e6), "n": (0, 120), "lines": (2, 24), "spin": (-720, 720),
           "Z": (1, 40), "N": (0, 50), "temp": (10, 5000), "len": (0, 700), "a1": (-720, 720), "a2": (-720, 720), "width": (0.5, 12), "ri": (1, 3), "disp": (0, 6)}
_CV_D = re.compile(r"^[MLHVCSQTAZmlhvcsqtaz0-9eE.,\s+\-]{2,1200}$")
CV_COLORS = {"blue", "red", "green", "orange", "purple", "gray", "grey", "yellow", "black", "pink", "teal", "brown", "cyan", "gold", "silver", "white"}
_CV_SEC = (r"circuits?|current electricity|ohm.?s law|resistors?|resistance|series and parallel|kirchhoff|wheatstone|potentiometer|capacit\w*|"
           r"electric (field|potential|flux|dipole)|field lines?|coulomb.?s law|gauss|electrostatic\w*|charging by|conductor|insulator|"
           r"magnet\w*|magnetic (field|force|flux)|solenoid|electromagnet\w*|induct\w*|faraday|lenz|eddy|transformer|generator|dynamo|motor|"
           r"alternating current|\bac\b|lorentz|cyclotron|right[- ]hand rule|fleming|biot|ampere|doppler|sound waves?|echo|beats|resonance|"
           r"radioactiv\w*|alpha decay|beta decay|gamma|half[- ]life|nuclear (fission|fusion|reaction|binding)|fission|fusion|binding energy|"
           r"isotopes?|semiconductor\w*|diode|transistor|p-?n junction|logic gates?|relativity|time dilation|blackbody|black body|"
           r"chemical equilibrium|le chatelier|equilibrium constant|electrochemi\w*|galvanic|voltaic|daniell|electrolysis|electrolytic|"
           r"unit cells?|crystal (structure|lattice)|lattice|\bbcc\b|\bfcc\b|packing efficiency|coordination (compound|number)|crystal field|ligands?|"
           r"periodic (table|trends?)|ionisation energy|ionization energy|electron affinity|atomic radius|electronegativity|gas laws?|boyle|charles|"
           r"avogadro|kinetic (theory|molecular)|diffusion|effusion|graham|osmosis|catalys\w*|collision theory|rate of (a )?reaction|"
           r"ionic bond\w*|covalent bond\w*|metallic bond\w*|hydrogen bond\w*|van der waals|states? of matter|phase change|latent heat|"
           r"specific heat|conduction|convection|thermal expansion|surface tension|capillar\w*|refraction|total internal reflection|prism|"
           r"dispersion|polari[sz]ation|diffraction|electromagnetic (waves?|spectrum)|x-?rays?|lasers?|redox|oxidation|acids? and bases?|ph scale|"
           r"titration|buffers?|salt hydrolysis|solubility|colligative|raoult|distillation|chromatography|polymer\w*|isomer\w*|chirality|enantiomers?")

def _cvpt(v):
    try: return [_num(v[0], -60, 700, 0), _num(v[1], -60, 460, 0)]
    except Exception: return None

def _cv_obj(o: dict, i: int, ids: set) -> dict | None:
    if not isinstance(o, dict): return None
    t = str(o.get("type") or "").lower()
    t = {"cell": "battery", "lamp": "bulb", "light bulb": "bulb", "ammeter": "meter", "voltmeter": "meter", "galvanometer": "meter",
         "inductor": "coil", "solenoid": "coil", "polyline": "curve", "box": "rect", "poly": "polygon", "triangle": "polygon", "shape": "polygon",
         "wedge": "polygon", "ramp": "polygon", "angle": "arc", "angle_mark": "arc", "prism": "polygon", "glass_block": "polygon", "slab": "polygon",
         "conical flask": "flask", "conical_flask": "flask", "erlenmeyer": "flask", "erlenmeyer flask": "flask", "round bottom flask": "flask",
         "round_bottom_flask": "flask", "volumetric flask": "flask", "volumetric_flask": "flask", "test tube": "testtube", "test_tube": "testtube",
         "tube": "testtube", "pipette": "burette", "light": "ray", "light ray": "ray", "light_ray": "ray", "beam": "ray", "laser": "ray", "incident ray": "ray", "gas": "particles", "fieldlines": "field",
         "field lines": "field", "ion": "charge"}.get(t, t)
    if t == "path" and not (isinstance(o.get("d"), str) and _CV_D.match(o["d"].strip())): t = "curve" if o.get("pts") else ""
    if t not in CV_TYPES: return None
    raw_t = str(o.get("type") or "").lower()
    if t == "flask" and not o.get("kind"): o = {**o, "kind": "round" if "round" in raw_t else "volumetric" if "volumetric" in raw_t else "conical"}
    for k_ in ("refractive_index", "index", "n_glass", "mu_glass"):
        if o.get(k_) is not None and o.get("ri") is None: o = {**o, "ri": o[k_]}
    oid = re.sub(r"\W", "", str(o.get("id") or f"o{i}"))[:12] or f"o{i}"
    if not re.match(r"^[A-Za-z]", oid) or oid in ids: oid = f"o{i}"
    out = {"id": oid, "type": t}
    for k, (lo, hi) in CV_NUMS.items():
        if o.get(k) is not None:
            v = _num(o.get(k), lo, hi)
            if v is not None: out[k] = round(v, 3)
    for k in ("color", "fill"):
        c = str(o.get(k) or "").strip().lower()
        if c in CV_COLORS or re.match(r"^#[0-9a-f]{6}$", c): out[k] = c
    for k, n in (("text", 80), ("label", 50), ("expr", 90), ("xl", 24), ("yl", 24), ("fx", 90), ("fy", 90), ("polar", 90)):
        if o.get(k) is not None and str(o[k]).strip(): out[k] = str(o[k]).strip()[:n]
    if t == "curve" and isinstance(o.get("tr"), list) and len(o["tr"]) == 2:          # parameter range of an equation-drawn curve
        a_, b_ = _num(o["tr"][0], -1e4, 1e4), _num(o["tr"][1], -1e4, 1e4)
        if a_ is not None and b_ is not None and b_ > a_: out["tr"] = [a_, b_]
    if str(o.get("anchor") or "") in ("start", "middle", "end"): out["anchor"] = o["anchor"]
    if t == "path": out["d"] = re.sub(r"\s+", " ", o["d"].strip())
    if t == "ray" and isinstance(o.get("aim") or o.get("to"), (list, tuple)):           # aim at a point: the angle is worked out exactly
        ax, ay = _cvpt(o.get("aim") or o.get("to")) or [None, None]
        if ax is not None and (ax, ay) != (out.get("x", 0), out.get("y", 0)):
            out["angle"] = round(math.degrees(math.atan2(ay - out.get("y", 0), ax - out.get("x", 0))), 3)
    if str(o.get("kind") or "").lower() in ("sc", "bcc", "fcc", "conical", "round", "volumetric"): out["kind"] = str(o["kind"]).lower()
    for k in ("dash", "on", "closed", "split", "open", "white", "mirror", "stop"):
        if o.get(k) is not None: out[k] = bool(o[k])
    if isinstance(o.get("pts"), list):
        pts = [_cvpt(p_) for p_ in o["pts"][:120] if isinstance(p_, (list, tuple)) and len(p_) >= 2]
        out["pts"] = [p_ for p_ in pts if p_]
    if isinstance(o.get("shells"), list): out["shells"] = [int(_num(x, 0, 32, 0)) for x in o["shells"][:7]]
    if t == "atom":                                           # an element's atom always gets its REAL shells, whatever was written
        sm = re.match(r"^([A-Z][a-z]?)\s*(\d?)\s*([+-])?$", str(o.get("text") or "").strip().translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−", "0123456789+--")))
        z_ = int(_num(o.get("Z"), 1, 118, 0) or 0)
        if sm and sm.group(1) in EL_SYM:
            q_ = (int(sm.group(2) or 1) * (1 if sm.group(3) == "+" else -1)) if sm.group(3) else 0
            out["shells"] = el_config(EL_SYM.index(sm.group(1)), q_)["shells"]
        elif z_:
            out["shells"] = el_config(z_)["shells"]; out.setdefault("text", EL_SYM[z_])
    for k in ("xr", "yr"):
        if isinstance(o.get(k), list) and len(o[k]) == 2:
            a, b = _num(o[k][0], -1e6, 1e6), _num(o[k][1], -1e6, 1e6)
            if a is not None and b is not None and b > a: out[k] = [a, b]
    if isinstance(o.get("charges"), list): out["charges"] = [re.sub(r"\W", "", str(x))[:12] for x in o["charges"][:8]]
    if isinstance(o.get("names"), list): out["names"] = [str(x).strip()[:30] for x in o["names"][:6] if str(x).strip()]
    mv = o.get("move")
    if isinstance(mv, dict):
        m = {}
        if isinstance(mv.get("along"), list):
            pts = [_cvpt(p_) for p_ in mv["along"][:120] if isinstance(p_, (list, tuple)) and len(p_) >= 2]
            if len([p_ for p_ in pts if p_]) >= 2: m["along"] = [p_ for p_ in pts if p_]
        if mv.get("on"):                                               # ride on another object (a loop, a road, an orbit) — or several in a row
            m["on"] = ([re.sub(r"\W", "", str(x))[:24] for x in mv["on"][:8] if str(x).strip()] if isinstance(mv["on"], list)
                       else re.sub(r"\W", "", str(mv["on"]))[:24])
        if mv.get("speed") is not None: m["speed"] = _num(mv["speed"], -600, 600, 60)
        for k_, lo_, hi_ in (("g", 0, 3000), ("start", 0, 1), ("inset", -40, 40), ("dir", -1, 1)):
            if mv.get(k_) is not None:
                v_ = _num(mv[k_], lo_, hi_)
                if v_ is not None: m[k_] = v_
        if mv.get("stop"): m["stop"] = True
        if mv.get("loop") is False: m["loop"] = False
        if mv.get("flow"): m["flow"] = True
        if m: out["move"] = m
    return out

def _cv_set(lst, ids: set) -> list:
    out = []
    for ch in (lst if isinstance(lst, list) else [])[:12]:
        if not isinstance(ch, dict) or str(ch.get("id")) not in ids: continue
        c = _cv_obj({**ch, "type": "rect"}, 0, set()) or {}
        c = {k: v for k, v in c.items() if k not in ("type",) and k in ch}
        c["id"] = str(ch["id"])
        if len(c) > 1: out.append(c)
    return out

def sanitize_canvas(sd: dict) -> dict | None:
    cv = sd.get("canvas") if isinstance(sd.get("canvas"), dict) else (sd.get("params") if isinstance(sd.get("params"), dict) and sd["params"].get("objects") else sd)
    objs, ids = [], set()
    for i, o in enumerate((cv.get("objects") or [])[:120]):
        c = _cv_obj(o, i, ids)
        if c: objs.append(c); ids.add(c["id"])
    for c in objs:                                            # field lines only from real charges / magnets
        if c["type"] == "field": c["charges"] = [x for x in c.get("charges", []) if x in ids] or [o["id"] for o in objs if o["type"] in ("charge", "magnet")][:6]
    if len(objs) < 3: return None
    return {"objects": objs, **({"read": str(cv.get("read"))[:160]} if cv.get("read") else {})}

def _canvas_feedback(cand: dict) -> str:
    sd = cand.get("sim") if isinstance(cand, dict) and isinstance(cand.get("sim"), dict) else None
    if not sd or sd.get("model") != "canvas": return ""
    cv = sanitize_canvas(sd)
    if not cv: return "the custom animation needs at least 3 valid objects (type from the list, numbers in the 640×400 frame)"
    ids = {o["id"] for o in cv["objects"]}; errs = []
    raw = (sd.get("canvas") or sd.get("params") or sd).get("objects") or []
    bad = [str(o.get("type")) for o in raw if isinstance(o, dict) and str(o.get("type") or "").lower() not in CV_TYPES | {"cell", "lamp", "ammeter", "voltmeter", "inductor", "solenoid", "polyline", "path", "box", "gas", "ion", "galvanometer", "poly", "triangle", "shape", "wedge", "ramp", "angle", "angle_mark"}]
    if bad: errs.append(f"unknown object types {sorted(set(bad))[:5]} — use only the listed types")
    off = [o["id"] for o in cv["objects"] if not (0 <= o.get("x", 320) <= 640 and 0 <= o.get("y", 200) <= 400)]
    if off: errs.append(f"objects outside the 640×400 frame: {off[:5]}")
    for j, st in enumerate(cand.get("steps") or []):
        if not isinstance(st, dict): continue
        sh = str(st.get("show") or "")
        if sh and not re.match(r"^L\d+$", sh) and sh not in ids: errs.append(f"step {j+1} shows '{sh}', which is not an object id")
        for ch in ((st.get("sim") or {}).get("set") or []) if isinstance(st.get("sim"), dict) else []:
            if isinstance(ch, dict) and str(ch.get("id")) not in ids: errs.append(f"step {j+1} changes '{ch.get('id')}', which is not an object id")
    types = {o["type"] for o in cv["objects"]}
    qtxt = json.dumps({k_: cand.get(k_) for k_ in ("title", "answer")}, ensure_ascii=False).lower()
    if re.search(r"refract|prism|dispersion|total internal|snell|critical angle|glass (slab|block)|spectrum", qtxt) and "ray" not in types:
        errs.append("this is about light bending, but there is no 'ray' object — give the glass shape 'ri' and add a ray (white:true for white light) so the page traces it")
    if "ray" in types and not any(+o.get("ri", 0) > 1 for o in cv["objects"]) and re.search(r"refract|prism|dispersion|snell|internal", qtxt):
        errs.append("the glass has no refractive index — set 'ri' (e.g. 1.5) on the prism/slab so the ray bends")
    hand = [o["id"] for o in cv["objects"] if o["type"] in ("path", "curve", "polygon") and re.search(r"flask|test ?tube|burette|beaker", str(o.get("label", "")) + o["id"], re.I)]
    if hand: errs.append(f"{hand[:3]} hand-draw apparatus — use the flask/testtube/burette/beaker types instead")
    if not any(isinstance(st, dict) and isinstance(st.get("sim"), dict) and st["sim"].get("set") for st in cand.get("steps") or []):
        errs.append("no step changes anything — use 'set' in steps so the picture moves as it is explained")
    return "; ".join(errs[:6])


# ── 3D CUSTOM ANIMATION: solids, cuts (conic sections), surfaces, space curves, vectors, lattices, molecules in space ──
S3_TYPES = {"sphere", "cone", "cylinder", "box", "plane", "surface", "curve", "section", "line", "arrow", "point", "label", "axes",
            "atom", "bond", "lattice", "mesh"}
S3_NUMS = {"r": (0.01, 100), "h": (0.01, 200), "w": (0.01, 200), "d": (0.01, 200), "tilt": (-180, 180), "rot": (-720, 720), "spin": (-360, 360),
           "opacity": (0, 1), "angle": (1, 89), "size": (0.01, 200), "scale": (-50, 50), "len": (0.1, 200), "order": (1, 3), "t1": (-1e4, 1e4), "at": (-1e4, 1e4)}
_S3_SEC = (r"conic sections?|conics?|section of (a |the )?cone|cutting (a |the )?cone|double cone|degenerate conics?|eccentricity|directrix|"
           r"cross[- ]sections?|solids? of revolution|3d|3-d|three[- ]dimension\w*|in space|planes? in space|direction (cosines|ratios)|skew lines|"
           r"angle between (two )?planes|equation of (a )?plane|shortest distance between|volume of (a |the )?(cone|sphere|cylinder|cuboid|cube|prism|pyramid|frustum)|"
           r"surface area of|frustum|polyhedr\w*|prisms?|pyramids?|tetrahedr\w*|octahedr\w*|platonic|helix|helical|paraboloid|hyperboloid|ellipsoid|saddle|"
           r"multivariable|partial derivatives?|z ?= ?f ?\(x, ?y\)|z ?= ?\w|surfaces? (of|plot)|level curves?|vectors? in (3d|space)|cross product|scalar triple|right[- ]hand (rule|thumb)|"
           r"magnetic field (lines )?(around|of|due to) (a |an )?(straight |long |infinite |circular |current[- ]carrying )*(wire|conductor|solenoid|loop|coil)|crystal lattices?|unit cells?|packing|hcp|ccp|close[- ]packed|voids?|"
           r"tetrahedral|octahedral|square planar|trigonal bipyramidal|3d shape|spatial|stereo\w*|chiral\w*|enantiomers?|isomers? in 3d|"
           r"in 3 ?d|3 ?d (animation|view|model|picture|diagram|figure|graph|plot)|isometric|perspective view|(?<!sum of )(?<!difference of )cubes?(?!\s*(roots?|of\s+-?\d|numbers?))|cuboids?|hemispheres?|"
           r"spheres?|torus|tori|ring doughnut|solid (geometry|figures?|shapes?)|diagonal of (a |the )?(cube|cuboid)|"
           r"line (and|meets|intersects?) (a |the )?plane|distance (of|from) (a |the )?point (to|from) (a |the )?plane|foot of (the )?perpendicular|"
           r"image of (a |the )?point in (a |the )?plane|coplanar|projection of (a |the )?(vector|line) on|"
           r"[-+]?\d*\s*[iî]\s*[-+]\s*\d*\s*[jĵ]\s*[-+]\s*\d*\s*[kk̂]\b|\(\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*\)|"
           r"double helix|dna structure|earth'?s (axis|tilt|rotation|revolution)|seasons|axial tilt|celestial sphere|"
           r"angular velocity vector|axis of rotation|rotat\w* about (an |the )?axis")

WANTS_3D_RE = re.compile(r"\b(3 ?d|3-d|three[- ]dimension\w*|in 3 ?d|isometric|perspective view|in space|spatial)\b", re.I)
_3D_MODELS = {"scene3d", "space", "molecule"}
def _v3(v, lo=-1000, hi=1000):
    try: return [_num(v[0], lo, hi, 0), _num(v[1], lo, hi, 0), _num(v[2], lo, hi, 0)] if isinstance(v, (list, tuple)) and len(v) >= 3 else None
    except Exception: return None
def _s3_obj(o: dict, i: int, ids: set) -> dict | None:
    if not isinstance(o, dict): return None
    t = str(o.get("type") or "").lower()
    t = {"ball": "sphere", "cuboid": "box", "cube": "box", "double cone": "cone", "slice": "plane", "cut": "section", "intersection": "section",
         "vector": "arrow", "segment": "line", "dot": "point", "text": "label", "polyhedron": "mesh", "helix": "curve", "unit cell": "lattice"}.get(t, t)
    if t not in S3_TYPES: return None
    oid = re.sub(r"\W", "", str(o.get("id") or f"o{i}"))[:12] or f"o{i}"
    if not re.match(r"^[A-Za-z]", oid) or oid in ids or oid == "camera": oid = f"o{i}"
    out = {"id": oid, "type": t}
    for k, (lo, hi) in S3_NUMS.items():
        if o.get(k) is not None:
            v = _num(o.get(k), lo, hi)
            if v is not None: out[k] = round(v, 4)
    if t == "box" and isinstance(o.get("size"), list): out["size"] = [_num(x, .01, 200, 1) for x in o["size"][:3]]
    for k in ("c", "a", "b", "axis", "normal"):
        v = _v3(o.get(k) if k != "c" else (o.get("c") if o.get("c") is not None else o.get("p", o.get("center"))))
        if v: out[k] = v
    if t == "cone" and o.get("double") is False: out["double"] = False
    if o.get("caps") is False: out["caps"] = False
    for k in ("color", "fill"):
        c = str(o.get(k) or "").strip().lower()
        if c in CV_COLORS or re.match(r"^#[0-9a-f]{6}$", c): out[k] = c
    for k, n in (("text", 80), ("label", 50), ("expr", 90), ("ex", 90), ("ey", 90), ("ez", 90), ("el", 2)):
        if o.get(k) is not None and str(o[k]).strip(): out[k] = str(o[k]).strip()[:n]
    if o.get("label") is False and t == "section": out["label"] = False
    if str(o.get("kind") or "").lower() in ("sc", "bcc", "fcc"): out["kind"] = str(o["kind"]).lower()
    for k in ("xr", "yr", "tr"):
        if isinstance(o.get(k), list) and len(o[k]) == 2:
            a, b = _num(o[k][0], -1e4, 1e4), _num(o[k][1], -1e4, 1e4)
            if a is not None and b is not None and b > a: out[k] = [a, b]
    if isinstance(o.get("pts"), list): out["pts"] = [p_ for p_ in (_v3(q) for q in o["pts"][:200]) if p_]
    if t == "mesh":
        out["verts"] = [p_ for p_ in (_v3(q) for q in (o.get("verts") or [])[:80]) if p_]
        out["faces"] = [[int(x) for x in f if isinstance(x, (int, float)) and 0 <= int(x) < len(out["verts"])][:8] for f in (o.get("faces") or [])[:80] if isinstance(f, list)]
    for k in ("plane", "of"):
        if o.get(k): out[k] = re.sub(r"\W", "", str(o[k]))[:12]
    if isinstance(o.get("names"), list): out["names"] = [str(x).strip()[:30] for x in o["names"][:6] if str(x).strip()]
    if o.get("dash"): out["dash"] = True
    mv = o.get("move")
    if isinstance(mv, dict) and mv.get("on"):                     # ride along a curve: a helix, a spiral, a 3D track
        mm = {"on": [re.sub(r"\W", "", str(x))[:12] for x in mv["on"][:8] if str(x).strip()] if isinstance(mv["on"], list)
                    else re.sub(r"\W", "", str(mv["on"]))[:12]}
        for k_, lo_, hi_ in (("speed", -60, 60), ("g", 0, 200), ("start", 0, 1), ("dir", -1, 1)):
            if mv.get(k_) is not None:
                v_ = _num(mv[k_], lo_, hi_)
                if v_ is not None: mm[k_] = v_
        if mv.get("loop") is False: mm["loop"] = False
        out["move"] = mm
    return out

def sanitize_scene3d(sd: dict) -> dict | None:
    cv = sd.get("scene3d") if isinstance(sd.get("scene3d"), dict) else (sd.get("params") if isinstance(sd.get("params"), dict) and sd["params"].get("objects") else sd)
    objs, ids = [], set()
    for i, o in enumerate((cv.get("objects") or [])[:160]):
        c = _s3_obj(o, i, ids)
        if c: objs.append(c); ids.add(c["id"])
    objs = [o for o in objs if o["type"] != "section" or (o.get("plane") in ids and o.get("of") in ids)]
    if len(objs) < 2: return None
    cam = cv.get("camera") if isinstance(cv.get("camera"), dict) else {}
    camera = {k: _num(cam.get(k), lo, hi) for k, (lo, hi) in (("yaw", (-360, 360)), ("pitch", (-89, 89)), ("zoom", (.3, 4)), ("spin", (-60, 60))) if cam.get(k) is not None}
    if _v3(cam.get("target")): camera["target"] = _v3(cam.get("target"))
    return {"objects": objs, **({"camera": camera} if camera else {}), **({"read": str(cv.get("read"))[:160]} if cv.get("read") else {})}

def _s3_set(lst, ids: set) -> list:
    out = []
    for ch in (lst if isinstance(lst, list) else [])[:200]:
        if not isinstance(ch, dict): continue
        cid = str(ch.get("id"))
        if cid == "camera":
            c = {"id": "camera", **{k: _num(ch[k], lo, hi) for k, (lo, hi) in (("yaw", (-720, 720)), ("pitch", (-89, 89)), ("zoom", (.3, 4)), ("spin", (-60, 60))) if ch.get(k) is not None}}
            if len(c) > 1: out.append(c)
            continue
        if cid not in ids: continue
        c = _s3_obj({**ch, "type": "sphere", "id": "x"}, 0, set()) or {}
        c = {k: v for k, v in c.items() if k not in ("type", "id") and k in ch}
        for k in ("c", "a", "b", "normal"):
            if _v3(ch.get(k)): c[k] = _v3(ch[k])
        if ch.get("text") is not None: c["text"] = str(ch["text"])[:80]
        if ch.get("label") is not None: c["label"] = str(ch["label"])[:50]
        if c: out.append({"id": cid, **c})
    return out

def _scene3d_feedback(cand: dict) -> str:
    sd = cand.get("sim") if isinstance(cand, dict) and isinstance(cand.get("sim"), dict) else None
    if not sd or sd.get("model") != "scene3d": return ""
    cv = sanitize_scene3d(sd)
    if not cv: return "the 3D animation needs at least 2 valid objects of the listed types (a section needs a plane id and the solid's id)"
    ids = {o["id"] for o in cv["objects"]} | {"camera"}; errs = []
    raw = (sd.get("scene3d") or sd.get("params") or sd).get("objects") or []
    bad = [str(o.get("type")) for o in raw if isinstance(o, dict) and str(o.get("type") or "").lower() not in S3_TYPES | {"ball", "cuboid", "cube", "double cone", "slice", "cut", "intersection", "vector", "segment", "dot", "text", "polyhedron", "helix", "unit cell"}]
    if bad: errs.append(f"unknown 3D object types {sorted(set(bad))[:5]}")
    for j, st in enumerate(cand.get("steps") or []):
        if not isinstance(st, dict): continue
        sh = str(st.get("show") or "")
        if sh and not re.match(r"^L\d+$", sh) and sh not in ids: errs.append(f"step {j+1} shows '{sh}', which is not an object id")
        for ch in ((st.get("sim") or {}).get("set") or []) if isinstance(st.get("sim"), dict) else []:
            if isinstance(ch, dict) and str(ch.get("id")) not in ids: errs.append(f"step {j+1} changes '{ch.get('id')}', which is not an object id")
    if not any(isinstance(st, dict) and isinstance(st.get("sim"), dict) and st["sim"].get("set") for st in cand.get("steps") or []):
        errs.append("no step changes anything — use 'set' in steps (tilt a plane, move a point, turn the camera) so it moves as it is explained")
    return "; ".join(errs[:6])

HARD_RE = re.compile(r'\b(jee ?adv\w*|advanced (exam|paper|level)|olympiad|irodov|inpho|ipho|imo|kvpy|putnam|'
                     r'which of the following (statements? )?(is|are|is/are|is\(are\)) (true|correct|incorrect|false)|statements?\s*\(s\)|'
                     r'is\(are\)|more than one (correct|option)|one or more (correct )?options?|hardest|toughest|legendary|tricky)\b', re.I)

def is_hard(q: str) -> bool:
    return bool(HARD_RE.search(q) or (len(q) > 320 and (SOLVE_RE.search(q) or PHYS_RE.search(q))))

def careful_solve(query: str, language: str, ctx: str = "") -> str:
    """Very hard problems: the strongest reasoning model, thinking long, checking every option — chemistry by a chemistry
    expert with the app's exact data; every key calculation is then recomputed by the app and fixed if it was wrong."""
    chem = is_chem(query) and not re.search(r"\b(projectile|pendulum|velocity|acceleration|torque|momentum|lens|mirror)\b", query, re.I)
    system = ("You are an expert physics and mathematics olympiad coach. Solve the problem rigorously and correctly.\n"
              "1. State the set-up and your interpretation; if the problem refers to a figure or is ambiguous, say which "
              "interpretation you use (and the standard exam interpretation if it differs).\n"
              "2. Write the governing laws/equations, then derive step by step with clear algebra.\n"
              "3. Check units, limiting cases and signs; recompute any number you state.\n"
              "4. For multiple-choice / multiple-correct questions, evaluate EVERY option on its own line as ✅ True or ❌ False "
              "with the reason.\n"
              "5. If an exact treatment differs from the usual exam approximation, give both and say which the exam intends.\n"
              "Use LaTeX in $..$ / $$..$$. End with a line: **Final answer:** ….\n"
              f"Write in {language or 'English'}.")
    if chem: system = CHEM_SOLVER + f"\nWrite in {language or 'English'}."
    system += CHECK_TAIL
    facts = chem_facts(query) if chem else ""
    user = query + (f"\n\nEXACT DATA (worked out by the app from the periodic table — use it unless the question gives its own values):\n{facts}" if facts else "") \
           + (f"\n\n(Conversation so far, for context: {ctx})" if ctx else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        out, used = llm_patient(msgs, "chat", max_tokens=6000, temperature=0.2, reasoning="high")
        print(f"[hard] solved via {used}" + (" (chemistry)" if chem else ""))
    except Exception as e:
        print(f"[hard] {e}"); return ""
    out = re.sub(r'<think>[\s\S]*?</think>', '', out or "").strip()
    clean, errs = check_arithmetic(out)
    checked = "```check" in out
    if errs:                                             # a slip in the arithmetic: send it back once with the exact values
        print(f"[hard] arithmetic slips: {'; '.join(errs)[:300]}")
        try:
            fix, _ = llm_patient(msgs + [{"role": "assistant", "content": out},
                                         {"role": "user", "content": "The app recomputed your calculations exactly and found mistakes:\n- "
                                          + "\n- ".join(errs) + "\nRedo every step that depends on them and give the complete corrected "
                                          "solution (with the check block again)."}],
                                 "chat", max_tokens=6000, temperature=0.1, reasoning="medium")
            fix = re.sub(r'<think>[\s\S]*?</think>', '', fix or "").strip()
            clean2, errs2 = check_arithmetic(fix)
            if clean2 and len(errs2) < len(errs): clean, errs = clean2, errs2
        except Exception as e:
            print(f"[hard] fix: {e}")
    if checked and not errs: clean += "\n\n_✓ Every key calculation was recomputed by Zippy._"
    elif errs: clean += "\n\n_⚠ Zippy recomputed this and one value may be off: " + "; ".join(errs[:2]) + "._"
    return clean

_SCENE_IDS = re.compile(r'^[A-Za-z][\w]{0,11}$')

# The scene manual is long; each question only needs the parts for its topic (saves most of the input tokens).
_SEC_MARKS = [("sim", "Use kind 'sim'"), ("system", "For anything with SEVERAL bodies"), ("space", "For 3D problems"),
              ("chem", "CHEMISTRY"), ("fluid", "FLUIDS:"), ("thermo", "THERMODYNAMICS:"), ("plots", "Any 'sim' may add"),
              ("ganim", "ANIMATED GRAPHS"), ("canvas", "CUSTOM ANIMATION"), ("scene3d", "3D ANIMATION"), ("tail", "Write the 'say' text")]
_SEC_RE = {
    "system": r"\b(particle|body|object|car|train|bus|ball|stone|bullet|lift|moves?|moving|travels?|slides?|decelerat\w*|retard\w*|"
              r"resist\w*|drag|brakes?|speed|velocity|distance|displacement|halved|comes? to rest|work done|energy|"
              r"blocks?|pulley|atwood|string|tension|connected|two[- ]body|n[- ]body|three[- ]body|system of|rolling|rolls?|cylinder|"
              r"disc|disk|sphere|ring|rod|plank|torque|moment of inertia|rotation\w*|pivot\w*|hinge\w*|gravitat\w*|collision|wedge|"
              r"free[- ]body|fbd|components?|orbit\w*|planets?)\b",
    "space": r"\b(precess\w*|gyroscope|spinning top|top|cone|axle|3d|three[- ]dimension\w*|angular momentum|"
             r"rolling without slipping|jee ?adv\w*)\b",
    "chem": r"\b(energy profiles?|reaction coordinate|activation energy|transition state|exothermic|endothermic|titration curves?|rate of reaction|reaction kinetics|mechanism\w*|sn ?1|sn ?2|\be1\b|\be2\b|e1cb|nucleophil\w*|electrophil\w*|curved arrows?|curly arrows?|arrow pushing|electron (pushing|flow|movement)|carbocation\w*|carbanion\w*|leaving group|substitution reaction|elimination reaction|addition reaction|esterification|saponification|hydrolysis|halogenation|nitration|sulphonation|sulfonation|friedel|aldol|cannizzaro|grignard|markovnikov|zaitsev|saytzeff|dehydration of|how does .{1,40} react|reaction of|lone pairs?|vsepr|bond angles?|molecul\w*|shape of|geometry of|hybridi[sz]\w*|sp[23]d?\d?|dipole|benzene|aromatic\w*|"
            r"resonance|delocali[sz]\w*|orbitals?|d[- ]?z2|chemi\w*|covalent|ionic|[A-Z][a-z]?\d?[A-Z][a-z]?\d|(meth|eth|prop|but|pent|hex|hept|oct|cyclo\w*)(ane|ene|yne|anol|anal|anone|anoic acid|ylamine|yl ?benzene|yl ?amine)|methyl\w*|ethyl\w*|toluene|xylene|phenol|aniline|anisole|aspirin|benzoic|benzaldehyde|acetophenone|nitrobenzene|chlorobenzene|styrene|naphthalene|anthracene|pyridine|pyrrole|furan|thiophene|glucose|fructose|urea|chloroform|acetone|acetic acid|formic acid|carboxylic|aldehyde|ketone|ester|ether|amine|amide|nitrile|alcohol|functional groups?|structural formula|structure of|organic compound|uncertaint\w*|heisenberg|electron (cloud|position|density)|position of (an |the )?electron|probability (cloud|density)|wave ?function|wave packet|de broglie|quantum (model|mechanic\w*|number)|orbital (shape|picture)|bohr)\b",
    "fluid": r"\b(bernoulli|venturi|continuity|torricelli|efflux|buoyan\w*|archimedes|floats?|floating|viscosity|viscous|terminal velocity|"
             r"stokes|fluids?|liquid|density)\b",
    "thermo": r"\b(isothermal|adiabatic|isobaric|isochoric|carnot|piston|p-?v|thermodynamic\w*|ideal gas|heat engine|first law|"
              r"internal energy|work done by (the )?gas|entropy)\b",
    "sim": r"\b(pendulum|oscillat\w*|swing\w*|simple harmonic|shm|spring|projectile|thrown|launched|trajectory|free fall|incline\w*|"
           r"friction|circular motion|centripetal|lens(es)?|mirrors?|ray diagram|image formation|focal|magnification|"
           r"force|motion|physics)\b",
    "ganim": r"\b(graph|plot|curve|function|slope|gradient|rate|derivative|differentiat\w*|integra\w*|maxim\w*|minim\w*|tangent|"
             r"increasing|decreasing|concav\w*|roots?|zeros? of|equation|kinetics|titration|versus|against time|[xvat][-–]t)\b",
}
_SEC_RE["chem"] = (r"\b(" + _ATOM_RE + "|" + _MO_RE + r"|electronic configurations?|electron configurations?|electron(ic)? distribution|"
                   r"valence electrons?|atomic structure|atomic number|aufbau|hund'?s rule|pauli)\b|") + _SEC_RE["chem"]
_SEC_RE["sim"] = r"\b(" + _WAVE_RE + r")\b|" + _SEC_RE["sim"]
_SEC_RE["canvas"] = r"\b(" + _CV_SEC + r")\b"
_SEC_RE["scene3d"] = r"\b(" + _S3_SEC + r")\b"

def _scene_manual(system: str, topic: str, force: bool = False) -> str:
    idx = [(k, system.find(m)) for k, m in _SEC_MARKS]
    if any(i < 0 for _, i in idx) or [i for _, i in idx] != sorted(i for _, i in idx): return system   # manual changed: send it whole
    head, parts = system[:idx[0][1]], {}
    for j, (k, i) in enumerate(idx):
        parts[k] = system[i: idx[j + 1][1] if j + 1 < len(idx) else len(system)]
    want = {k for k, rx in _SEC_RE.items() if re.search(rx, topic, re.I)}
    if auto_element(topic): want.add("chem")                          # the atom of an element is drawn by the chemistry models
    if _SYM_ANY_RE.search(topic) or _OPT_RE.search(topic): want.add("chem")   # symmetry / optical activity: the symmetry engine
    if "space" in want and not re.search(r"\b(top|cone|axle|3d|precess\w*|gyroscope|angular momentum|rolling without slipping|jee ?adv\w*)\b", topic, re.I):
        want.discard("space")
    sims = want & {"sim", "system", "space", "chem", "fluid", "thermo"}
    if sims: want |= {"sim", "plots"}                                  # the basic sim rules every model relies on
    else: want.add("ganim")                                            # plain maths: the animated graph tools
    if wants_animation(topic) and not (want & {"sim", "system", "space", "chem", "fluid", "thermo", "canvas", "scene3d"}) \
            and not re.search(r"\b(graph|plot|function|equation|derivative|integra\w*|slope|parabola|y\s*=|f\(x\))\b", topic, re.I):
        want.add("canvas")                                             # asked for an animation and no model fits: design one
        if re.search(r"\b(3d|three[- ]dimension\w*|solid|in space|rotate|spin\w*|cross[- ]section)\b", topic, re.I): want.add("scene3d")
    if force and WANTS_3D_RE.search(topic): want.add("scene3d")      # asked for 3D: always offer the 3D tools
    if force and not (want & {"sim", "system", "space", "chem", "fluid", "thermo", "scene3d"}):
        want.add("canvas")                                             # an animation was asked for and the last try drew none: design one
    if "space" in want: want.add("system")
    if "canvas" in want and not force and re.search(r"\b(pendulum|projectile|inclined? plane|lens(es)?|mirrors?|standing waves?|double[- ]slit|photoelectric|"
                                      r"vsepr|benzene|bohr|rutherford|molecular orbitals?|mechanism)\b", topic, re.I):
        want.discard("canvas")                                         # a topic with its own model keeps it
    if "chem" in want and re.search(r"\b(energy profiles?|reaction coordinate|potential energy (diagram|curve)|activation energy|exothermic|endothermic|"
                                    r"titration curves?|rate of reaction|kinetics|graph|plot)\b", topic, re.I):
        want.add("ganim"); want.discard("system")                     # chemistry drawn as a graph: the animated graph tools, not moving bodies
    order = [k for k, _ in _SEC_MARKS if k != "tail"]
    return head + "".join(parts[k] for k in order if k in want) + parts["tail"]

_TEX_CMD = re.compile(r'\\[A-Za-z]+')
def _board_line(t: str) -> str:
    """A board line in LaTeX: no 'L1:' labels, and English words kept as words (\\text{…}) so spaces survive."""
    t = re.sub(r'^\s*\(?L\d+\)?\s*[:.)\-–]\s*', '', t)
    if "\\text" in t: return t
    keep = []
    def hide(m): keep.append(m.group(0)); return f"\x00{len(keep)-1}\x00"
    u = _TEX_CMD.sub(hide, t)
    u = re.sub(r'(?<![A-Za-z\x00])((?:[A-Za-z]{2,}[,:]?\s+)+[A-Za-z]{2,}[,:]?|[A-Za-z]{4,}[,:]?)(?![A-Za-z(])',
               lambda m: m.group(0) if re.fullmatch(r'(sin|cos|tan|cot|sec|csc|log|ln|exp|max|min|lim)', m.group(0), re.I) else "\\text{" + m.group(0) + "}", u)
    u = re.sub(r'(\d)\s*(kg|m/s\^?2|m/s²|m/s|km/h|cm|mm|km|m|s|N|J|W|Pa|K|°C|L|mol|rad)(?![A-Za-z^{\x00])', r'\1\\,\\text{\2}', u)
    return re.sub(r'\x00(\d+)\x00', lambda m: keep[int(m.group(1))], u)

def _numval(rx: str, q: str):
    m = re.search(rx, q, re.I)
    try: return float(m.group(1)) if m else None
    except Exception: return None

_SUPR = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

def _sci(txt: str):
    """'5 x 10^5', '5×10⁵', '2e-6', '0.5' → float"""
    t = txt.translate(_SUPR).replace("−", "-")
    m = re.match(r'\s*(\d+(?:\.\d+)?)\s*(?:(?:x|×|\*|·)\s*10\s*\^?\s*\(?\s*([-+]?\d+)\s*\)?|e([-+]?\d+))?', t, re.I)
    if not m: return None
    v = float(m.group(1)); ex = m.group(2) or m.group(3)
    return v * 10 ** int(ex) if ex else v

_NUM = r'(\d+(?:\.\d+)?(?:\s*(?:x|×|\*|·)\s*10\s*\^?\s*\(?\s*[-+−]?\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+\s*\)?|e[-+]?\d+)?)'

def _fmt(v: float, d: int = 2) -> str:
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"

def auto_pendulum(q: str) -> dict | None:
    """A pendulum with a steady extra force on the bob — a charged bob in a uniform electric field, or a pendulum in an
    accelerating car / lift. Works the result exactly and returns the scene: {'sim', 'facts', 'key', 'unit'}."""
    if not re.search(r'\bpendulum\b|\bbob\b', q, re.I): return None
    qq = q.translate(_SUPR)
    L = None
    m_ = re.search(r'length\s*(?:of\s*|is\s*|=\s*|l\s*=\s*)?' + r'(\d+(?:\.\d+)?)\s*(cm|m|meters?|metres?)\b', qq, re.I) or \
         re.search(r'(\d+(?:\.\d+)?)\s*(cm|m|meters?|metres?)\s*(?:long|length)', qq, re.I) or \
         re.search(r'(\d+(?:\.\d+)?)\s*(cm|m|meters?|metres?)\s*(?:long\s+)?(?:light\s+|inextensible\s+|massless\s+)*(?:string|thread|wire|cord|rod)', qq, re.I)
    if m_: L = float(m_.group(1)) / (100 if m_.group(2).lower() == "cm" else 1)
    if not L: return None
    g = _numval(r'\bg\s*(?:=|is|as)\s*(\d+(?:\.\d+)?)', qq) or 9.8
    qg = re.sub(r'\b(?:take\s+)?g\s*(?:=|is|as)\s*\d+(?:\.\d+)?', ' ', qq, flags=re.I)
    mm = re.search(r'(?:mass\s*(?:of\s*|is\s*|=\s*)?)?(\d+(?:\.\d+)?)\s*(kg|kilograms?|grams?|gm|g)\b', qg, re.I)
    m = float(mm.group(1)) / (1 if mm and mm.group(2).lower().startswith("k") else 1000) if mm else None
    pi2_10 = bool(re.search(r'(?:π|pi)\s*(?:\^\s*2|²|2|\s*squared)\s*(?:=|is|as|≈)\s*10\b', q, re.I))
    pi = 10 ** 0.5 if pi2_10 else 3.141592653589793
    gx = gy = 0.0; field = None; facts = []
    if re.search(r'electric|field|charge', qq, re.I):
        cm_ = re.search(_NUM + r'\s*(micro\s*-?\s*coulombs?|μ\s*c|µ\s*c|u\s*c|nano\s*coulombs?|n\s*c\b|milli\s*coulombs?|m\s*c\b|coulombs?|c\b)', qq, re.I)
        em_ = re.search(_NUM + r'\s*(n\s*/\s*c|v\s*/\s*m|newtons? per coulomb|volts? per met)', qq, re.I)
        if not (cm_ and em_ and m): return None
        u = cm_.group(2).lower().replace(" ", "")
        qc = _sci(cm_.group(1)) * (1e-6 if u[0] in "μµu" or u.startswith("micro") else 1e-9 if u.startswith("n") else 1e-3 if u.startswith("m") and u != "mc" or u.startswith("milli") else 1e-3 if u == "mc" else 1)
        E = _sci(em_.group(1))
        neg = bool(re.search(r'negative(?:ly)?\s*charg|charge\s*(?:of\s*)?[-−]', qq, re.I))
        F = qc * E; af = F / m; field = "qE"
        vert = re.search(r'vertical|upward|downward|directed\s+(?:up|down)', qq, re.I) and not re.search(r'horizontal', qq, re.I)
        if vert:
            up = bool(re.search(r'upward|vertically\s+up|directed\s+up', qq, re.I)) != neg
            gy = -af if up else af
            facts.append(f"electric force qE = {_fmt(qc*1e6,3)}×10⁻⁶ × {_fmt(E,3)} = {_fmt(F,4)} N, {'up' if up else 'down'}wards; qE/m = {_fmt(af,3)} m/s²")
        else:
            gx = -af if neg else af
            facts.append(f"electric force qE = {_fmt(F,4)} N (horizontal); weight mg = {_fmt(m*g,4)} N; qE/m = {_fmt(af,3)} m/s²")
    elif re.search(r'\b(car|train|truck|trolley|cart|bus|vehicle|lift|elevator)\b', qq, re.I) and re.search(r'accelerat', qq, re.I):
        a = _numval(r'(\d+(?:\.\d+)?)\s*(?:m\s*/?\s*s\s*(?:\^?\s*2|²|squared)|m\s*s\^?-2)', qg)
        if a is None: return None
        field = "ma"
        if re.search(r'\b(lift|elevator)\b', qq, re.I):
            down = bool(re.search(r'down', qq, re.I)) and not re.search(r'upward', qq, re.I)
            gy = -a if down else a            # accelerating up: g_eff = g + a
            facts.append(f"in the lift's frame a pseudo-force ma acts {'up' if down else 'down'}wards, so g_eff = g {'−' if down else '+'} a")
        else:
            gx = -a                           # the bob hangs back, opposite to the acceleration
            facts.append(f"in the car's frame a pseudo-force ma = m × {_fmt(a)} acts backwards, so the bob hangs back")
    else:
        return None
    gv = g + gy
    if gv <= 0.05 and abs(gx) < 1e-9: return None
    ge = (gx * gx + gv * gv) ** 0.5
    te = math.degrees(math.atan2(abs(gx), gv)) if gx else 0.0
    T = 2 * pi * (L / ge) ** 0.5
    facts.append(f"effective gravity g_eff = " + (f"√(g² + ({'qE/m' if field == 'qE' else 'a'})²) = √({_fmt(g)}² + {_fmt(abs(gx),3)}²) = {_fmt(ge,3)} m/s²" if gx and not gy
                 else f"g {'−' if gy < 0 else '+'} {_fmt(abs(gy),3)} = {_fmt(ge,3)} m/s²"))
    if gx: facts.append(f"at equilibrium the string is tilted by θ = tan⁻¹({_fmt(abs(gx),3)}/{_fmt(gv,3)}) = {_fmt(te,1)}° from the vertical; "
                        f"small oscillations happen about this tilted line")
    facts.append(f"time period T = 2π√(L/g_eff) = 2π√({_fmt(L,3)}/{_fmt(ge,3)}) = {_fmt(T,2)} s" + (" (using π² = 10, so π = √10)" if pi2_10 else ""))
    vecs = ["T", "mg", "qE"]
    sim = {"model": "pendulum", "params": {"L": L, "g": g, "m": m or 1, "gx": round(gx, 4), "gy": round(gy, 4), "theta0": 12, "field": field, **({"pi": round(pi, 6)} if pi2_10 else {})},
           "vectors": vecs}
    return {"sim": sim, "facts": "; ".join(facts), "key": _fmt(T, 2), "unit": "s", "geff": ge, "theta_eq": te}


def _wedge_solve(M, m, th, g, mu, F):
    """Both bodies exactly (as the page does): wedge acceleration A (to the left), block's acceleration up the slope relative to it, N."""
    t = math.radians(th); c, s_ = math.cos(t), math.sin(t)
    def solve(rows):
        import itertools
        A = [r[:3] for r in rows]; b = [r[3] for r in rows]
        det = lambda a: a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])
        D = det(A)
        return None if abs(D) < 1e-12 else [det([[b[i] if k == j else v for k, v in enumerate(r)] for i, r in enumerate(A)]) / D for j in range(3)]
    st = solve([[-m, s_, -c, 0], [0, -c, -s_, -m*g], [-M, -s_, c, -F]])          # together: A, N, f
    if st and st[1] >= 0 and abs(st[2]) <= mu * st[1] + 1e-9: return st[0], 0.0, st[1]
    fr = solve([[-m, m*c, s_, 0], [0, m*s_, -c, -m*g], [-M, 0, -s_, -F]]); d = (1 if fr and fr[1] > 0 else -1)
    ph = -d * mu
    k = solve([[-m, m*c, s_ - ph*c, 0], [0, m*s_, -(c + ph*s_), -m*g], [-M, 0, -(s_ - ph*c), -F]])
    return (k[0], k[1], k[2]) if k else (0.0, 0.0, 0.0)

def auto_wedge(q: str) -> dict | None:
    """A block on the inclined face of a wedge that can move (smooth floor), with or without a horizontal force on the wedge.
    Works the answer exactly; the page's wedge model then shows exactly that."""
    if not re.search(r"\bwedge\b", q, re.I) or not re.search(r"\b(block|mass|body|particle|cube)\b", q, re.I): return None
    if not re.search(r"\b(incline\w*|slope|face|hypotenuse|inclined)\b", q, re.I): return None
    if re.search(r"\b(pulley|string|rope|thread|tied|spring|hanging|two blocks|blocks [a-c]|second block|another block|collid\w*|rough (floor|surface|table))\b", q, re.I):
        return None                                   # more than one block on one wedge: the free physics system draws it all
    qq = q.translate(_SUPR)
    num = lambda rx: _numval(rx, qq)
    th = num(r"(\d+(?:\.\d+)?)\s*(?:°|deg|degrees?)\b") or num(r"(?:θ|theta|angle)\s*(?:=|of|is)?\s*(\d+(?:\.\d+)?)")
    M = num(r"(?:wedge|M)\s*(?:of\s*)?(?:mass\s*)?(?:M\s*)?(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*kg") or num(r"(\d+(?:\.\d+)?)\s*kg\s*wedge")
    m = num(r"(?:block|m)\s*(?:of\s*)?(?:mass\s*)?(?:m\s*)?(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*kg") or num(r"(\d+(?:\.\d+)?)\s*kg\s*block")
    mu = num(r"(?:μ|mu|coefficient of (?:static )?friction)\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)")
    g = num(r"\bg\s*(?:=|is|as)\s*(\d+(?:\.\d+)?)") or 9.8
    Fg = num(r"\bF\s*=\s*(\d+(?:\.\d+)?)\s*N") or num(r"force (?:of\s*)?(\d+(?:\.\d+)?)\s*N")
    smooth_inc = not mu or re.search(r"\b(all surfaces|everything) (are |is )?(smooth|frictionless)|smooth (inclined )?face|smooth incline", q, re.I)
    if smooth_inc: mu = 0
    asks_hold = re.search(r"\b(does not|doesn'?t|do not|not) (slide|slip|move)|at rest (relative|with respect)|stationary relative|relative to the wedge|"
                          r"(move|moves|moving) together|minimum (horizontal )?force|maximum (horizontal )?force|F ?_?min|F ?_?max", q, re.I)
    pushes = re.search(r"\b(force|push\w*|pull\w*)\b[^.]*\b(on|to) the wedge|\bwedge (is|was) (pushed|pulled)|\bpushes the wedge|force F\b", q, re.I)
    if not (asks_hold or pushes or re.search(r"\b(smooth|frictionless) (horizontal )?(floor|surface|table)|free to (move|slide)", q, re.I)): return None
    symbolic = th is None or M is None or m is None
    th = th or 30.0; M = M or 4.0; m = m or 1.0
    t = math.radians(th); c, s_ = math.cos(t), math.sin(t)
    if mu: Amin = g * (s_ - mu * c) / (c + mu * s_); Amax = g * (s_ + mu * c) / (c - mu * s_) if c - mu * s_ > 1e-9 else float("inf")
    else: Amin = Amax = g * math.tan(t)
    Fmin, Fmax = max(0.0, (M + m) * Amin), (M + m) * Amax
    illus = " (illustrative numbers, since the question is in symbols: m = 1 kg, M = 4 kg, θ = 30°, g = 9.8 m/s²)" if symbolic else ""
    if mu:
        facts = (f"the block can stay at rest on the rough incline (μ = {mu:g}) only if the wedge's acceleration is between g(sinθ − μcosθ)/(cosθ + μsinθ) "
                 f"= {_fmt(Amin, 3)} m/s² and g(sinθ + μcosθ)/(cosθ − μsinθ) = {'∞' if Amax == float('inf') else _fmt(Amax, 3)} m/s²; the whole system moves "
                 f"together, so F = (M + m)a: F_min = {_fmt(Fmin, 2)} N, F_max = {'∞' if Fmax == float('inf') else _fmt(Fmax, 2)} N{illus}")
        key = None if symbolic else _fmt(Fmin, 2)
    else:
        facts = (f"on the SMOOTH incline the block stays at rest relative to the wedge only when the wedge accelerates at exactly a = g tanθ"
                 f" = {_fmt(Amin, 3)} m/s² (pseudo-force ma cosθ up the slope balances mg sinθ down it; equivalently N cosθ = mg and N sinθ = ma). "
                 f"Block and wedge then move together, so F = (M + m)a = (M + m) g tanθ = {_fmt(Fmin, 2)} N, and N = mg/cosθ = {_fmt(m * g / c, 2)} N. "
                 f"With a smooth incline there is only ONE such force: any smaller F and the block slides down, any larger and it slides up — so "
                 f"F_min = (M + m) g tanθ{illus}")
        key = None if symbolic else _fmt(Fmin, 2)
    if not asks_hold and not pushes and Fg is None: Fg = 0.0          # nothing pushes the wedge: the block slides down and the wedge recoils
    if Fg is not None and not asks_hold:                               # a given force (or none): solve both bodies as they are
        A, qa, N = _wedge_solve(M, m, th, g, mu or 0, Fg)
        facts = (f"with F = {_fmt(Fg, 2)} N on the wedge: the wedge accelerates at {_fmt(abs(A), 3)} m/s² to the {'left' if A > 0 else 'right'}, the block "
                 f"{'stays at rest on it' if abs(qa) < 1e-9 else ('slides ' + ('up' if qa > 0 else 'down') + f' the incline at {_fmt(abs(qa), 3)} m/s² relative to the wedge')}, "
                 f"and the normal force is N = {_fmt(N, 2)} N" + (f" (for no push: a_wedge = mg sinθ cosθ/(M + m sin²θ))" if not Fg and not mu else "") + illus)
        key = None if symbolic else _fmt(abs(A), 2)
        sim = {"model": "wedge", "params": {"M": M, "m": m, "theta": th, "g": g, "mu": mu or 0, "F": Fg, "s0": .62}, "vectors": ["mg", "N", "a"]}
        return {"sim": sim, "facts": facts, "key": key, "unit": "m/s²", "wedge": True}
    sim = {"model": "wedge", "params": {"M": M, "m": m, "theta": th, "g": g, "mu": mu or 0, "F": Fg if Fg is not None else -1, "s0": .55},
           "vectors": ["mg", "N", "F"]}
    return {"sim": sim, "facts": facts, "key": key, "unit": "N", "wedge": True}

def auto_stack(q: str) -> dict | None:
    """Block A on block B on a floor, a horizontal force on one of them: works out the largest force for moving together and,
    for a given force, whether they slip and each acceleration — then builds that picture exactly."""
    if not re.search(r'\b(on top of|placed on|rests? on|kept on|lying on|sits? on)\b', q, re.I) or not re.search(r'\bblocks?\b', q, re.I): return None
    if re.search(r'\b(pulley|incline|inclined|slope|ramp|spring|string)\b', q, re.I): return None
    qq = re.sub(r'\b(?:take\s+)?g\s*(?:=|is|as)\s*\d+(?:\.\d+)?', ' ', q, flags=re.I)
    g = _numval(r'\bg\s*(?:=|is|as)\s*(\d+(?:\.\d+)?)', q) or 9.8
    blk = re.findall(r'\bblock\s+([A-Z1-9])\b[^.]{0,30}?(?:of\s+)?mass\s*(?:of\s*|=\s*)?(\d+(?:\.\d+)?)\s*kg|\b(\d+(?:\.\d+)?)\s*kg\s+block\s+([A-Z1-9])?', qq)
    named = []
    for a1, m1, m2, a2 in blk:
        named.append(((a1 or a2 or ""), float(m1 or m2)))
    if len(named) < 2: return None
    m_ = re.search(r'block\s+([A-Z1-9])\b[^.]{0,60}?\b(?:on top of|placed on|rests? on|kept on|lying on|sits? on)\s+(?:the\s+)?(?:top of\s+)?(?:a\s+|the\s+)?(?:block\s+)?([A-Z1-9])?', qq, re.I)
    top_id = m_.group(1) if m_ else named[0][0]
    up = next((n for n in named if n[0] == top_id), named[0]); lo = next(n for n in named if n is not up)
    mA, mB = up[1], lo[1]; idA, idB = (up[0] or "A"), (lo[0] or "B")
    mu = _numval(r'(?:friction|μ|mu)[^.]{0,80}?(?:between[^.]{0,40}?)?(?:is|=|of)\s*(\d*\.?\d+)', qq) or _numval(r'(?:μ|mu)\s*=\s*(\d*\.?\d+)', qq)
    if mu is None: return None
    mu2 = 0.0
    m2 = re.search(r'(?:floor|ground|table|surface)[^.]{0,40}?(?:friction|μ|mu)[^.]{0,20}?(\d*\.?\d+)', qq, re.I)
    if m2 and not re.search(r'smooth|frictionless', qq, re.I): mu2 = float(m2.group(1))
    on_low = bool(re.search(r'(?:applied|acts?|act)\s+(?:on|to)\s+(?:the\s+)?(?:lower|bottom)\s+block|(?:applied|acts?)\s+(?:on|to)\s+(?:the\s+)?block\s+' + re.escape(idB) + r'\b|on\s+(?:the\s+)?(?:lower|bottom) block', qq, re.I))
    on_up = bool(re.search(r'(?:applied|acts?|act)\s+(?:on|to)\s+(?:the\s+)?(?:upper|top)\s+block|(?:applied|acts?)\s+(?:on|to)\s+(?:the\s+)?block\s+' + re.escape(idA) + r'\b', qq, re.I))
    if on_low == on_up: return None
    Fs = [float(x) for x in re.findall(r'F\s*=\s*(\d+(?:\.\d+)?)\s*N', qq)] or [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*N\b', qq)]
    M = mA + mB; fl = mu2 * M * g; fmax_s = mu * mA * g
    facts = [f"total mass {_fmt(mA)} + {_fmt(mB)} = {_fmt(M)} kg; friction between the blocks can be at most μ m_{idA} g = {_fmt(mu)} × {_fmt(mA)} × {_fmt(g)} = {_fmt(fmax_s)} N"
             + (f"; floor friction μ₂(m_{idA}+m_{idB})g = {_fmt(fl)} N" if mu2 else "; the floor is smooth")]
    if on_low:
        amax = mu * g; Fmax = M * amax + fl
        facts.append(f"force on the lower block: only friction moves the upper block, so the common acceleration is at most a_max = μg = {_fmt(amax)} m/s²; "
                     f"F_max = (m_{idA}+m_{idB}) a_max{' + floor friction' if mu2 else ''} = {_fmt(M)} × {_fmt(amax)}{f' + {_fmt(fl)}' if mu2 else ''} = {_fmt(Fmax)} N")
    else:
        amax = (fmax_s - fl) / mB; Fmax = M * amax + fl
        facts.append(f"force on the upper block: only friction moves the lower block, so a_max = (μ m_{idA} g{' − floor friction' if mu2 else ''})/m_{idB} = {_fmt(amax)} m/s²; "
                     f"F_max = (m_{idA}+m_{idB}) a_max{' + floor friction' if mu2 else ''} = {_fmt(Fmax)} N")
    keys = [_fmt(Fmax)]
    F = next((f for f in Fs if abs(f - Fmax) > 1e-9), None) if Fs else None
    aA = aB = None
    if F is not None:
        if F <= Fmax + 1e-9:
            a = (F - fl) / M; aA = aB = a
            facts.append(f"for F = {_fmt(F)} N (not more than {_fmt(Fmax)} N) they move together: a = {'(F − floor friction)' if mu2 else 'F'}/(m_{idA}+m_{idB}) = {_fmt(a)} m/s² for both")
            keys.append(_fmt(a))
        elif on_low:
            aA = mu * g; aB = (F - fmax_s - fl) / mB
            facts.append(f"for F = {_fmt(F)} N (more than {_fmt(Fmax)} N) the blocks slip: kinetic friction μ m_{idA} g = {_fmt(fmax_s)} N acts forward on {idA} and backward on {idB}; "
                         f"a_{idA} = μg = {_fmt(aA)} m/s²; a_{idB} = (F − {_fmt(fmax_s)}{f' − {_fmt(fl)}' if mu2 else ''})/m_{idB} = ({_fmt(F)} − {_fmt(fmax_s + fl)})/{_fmt(mB)} = {_fmt(aB)} m/s²"
                         + (f" (= {_fmt((F - fmax_s - fl) * 3 / mB)}/3)" if abs(mB - 3) < 1e-9 else ""))
            keys += [_fmt(aA), _fmt(aB)]
        else:
            aA = (F - fmax_s) / mA; aB = (fmax_s - fl) / mB
            facts.append(f"for F = {_fmt(F)} N (more than {_fmt(Fmax)} N) the blocks slip: a_{idA} = (F − μ m_{idA} g)/m_{idA} = {_fmt(aA)} m/s²; a_{idB} = {_fmt(aB)} m/s²")
            keys += [_fmt(aA), _fmt(aB)]
    Fd = F if F is not None else Fmax
    # the picture: a long lower block, the upper block near its front so it stays on it while it slides back
    wB, hB, wA, hA = 3.0, .75, 1.0, .7
    rel = abs((aA or 0) - (aB or 0))
    xA = (wB / 2 - wA / 2) * (1 if on_low else -1)          # starts at the front edge (or back edge) so it stays on B while it slides
    room = wB - wA / 2 - .1
    dur = 3.0 if rel < 1e-6 else max(1.2, min(4.0, .82 * (2 * room / rel) ** .5))   # ends while A is still fully on B
    sysd = {"bodies": [{"id": idB, "shape": "box", "m": mB, "x": 0, "y": hB / 2, "w": wB, "h": hB, "mu": mu, "label": f"{idB} · {_fmt(mB)} kg"},
                       {"id": idA, "shape": "box", "m": mA, "x": xA, "y": hB + hA / 2, "w": wA, "h": hA, "mu": mu, "label": f"{idA} · {_fmt(mA)} kg"}],
            "surfaces": [{"id": "floor", "from": [-3, 0], "to": [60, 0], "mu": mu2}],
            "links": [], "forces": [{"id": "F", "on": idB if on_low else idA, "fx": Fd, "fy": 0, "label": f"F = {_fmt(Fd)} N"}],
            "g": g, "duration": round(dur, 2), "components": False, "vectors": ["mg", "N", "f", "F"]}
    calc = [{"f": f"a_{{{idA}}}", "q": f"a_{idA}", "u": "m/s²"}, {"f": f"a_{{{idB}}}", "q": f"a_{idB}", "u": "m/s²"}]
    sim = {"model": "system", "system": sysd, "vectors": sysd["vectors"], "facts": "; ".join(facts), "key": keys[0], "autocalc": calc}
    return {"sim": sim, "facts": "; ".join(facts), "key": keys[0], "keys": keys, "unit": "N", "Fmax": Fmax, "aA": aA, "aB": aB}

def auto_train(q: str) -> dict | None:
    """A row of n blocks on a floor — touching each other and pushed, or joined by strings and pulled — by a horizontal force.
    Works out the common acceleration and every contact force / tension exactly, and builds the row."""
    if re.search(r'\b(pulley|incline|inclined|slope|ramp|spring|on top of|placed on top|hanging|hangs|vertical)\b', q, re.I): return None
    touch = re.search(r'\b(in contact|touching|side by side|placed together|kept together|adjacent|contact force)\b', q, re.I)
    tied = re.search(r'\b(connected|joined|tied|attached)\b[^.]{0,40}\b(strings?|threads?|ropes?|cords?|wires?)\b|\btensions?\b', q, re.I)
    if not (touch or tied) or (touch and tied and not re.search(r'contact', q, re.I)): return None
    kind = "string" if tied and not touch else "contact"
    qq = re.sub(r'\b(?:take\s+)?g\s*(?:=|is|as)\s*\d+(?:\.\d+)?', ' ', q, flags=re.I)
    g = _numval(r'\bg\s*(?:=|is|as)\s*(\d+(?:\.\d+)?)', q) or 9.8
    lst = re.search(r'(\d+(?:\.\d+)?)\s*(?:kg)?(?:\s*(?:,|and|,\s*and)\s*(\d+(?:\.\d+)?)\s*(?:kg)?)+\s*kg\b', qq)   # "1 kg, 2 kg and 3 kg" / "1, 2 and 3 kg"
    ms = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', lst.group(0))] if lst else []
    if len(ms) < 2:                                 # m1 = 2 kg, m2 = 3 kg … (references like "the 1 kg block" are not new blocks)
        ms = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*kg\b', re.sub(r'\bthe\s+\d+(?:\.\d+)?\s*kg\s+(?:block|mass)', ' ', qq, flags=re.I))]
    if not 2 <= len(ms) <= 6: return None
    Fm = re.search(r'(?:F\s*=\s*|force\s*(?:of\s*)?(?:F\s*=\s*)?|push(?:ed)?\s*(?:with|by)?\s*(?:a\s*)?(?:force\s*(?:of\s*)?)?|pull(?:ed)?\s*(?:with|by)?\s*(?:a\s*)?(?:force\s*(?:of\s*)?)?)(\d+(?:\.\d+)?)\s*N\b', qq, re.I) \
         or re.search(r'(\d+(?:\.\d+)?)\s*N\s+(?:horizontal\s+)?(?:force|push|pull)', qq, re.I)
    if not Fm: return None
    F = float(Fm.group(1))
    names = re.search(r'\bblocks?\s+([A-Z])\s*,\s*([A-Z])(?:\s*,\s*([A-Z]))?(?:\s*,\s*([A-Z]))?\s*(?:,?\s*and\s+([A-Z]))?', q)
    ids = [x for x in names.groups() if x] if names else []
    if len(ids) != len(ms): ids = [chr(65 + i) for i in range(len(ms))]
    mu = 0.0
    m2 = re.search(r'(?:coefficient of (?:kinetic )?friction|μ|mu)[^.\d]{0,50}?(\d*\.\d+|\d+)', qq, re.I)
    if m2 and not re.search(r'\b(smooth|frictionless)\b', qq, re.I): mu = float(m2.group(1))
    # which block the force is on: named by letter or mass; else the first block (push) / the last (pull)
    on = None
    mo = re.search(r'(?:on|to)\s+(?:the\s+)?(?:block\s+)?([A-Z])\b(?!\w)', q)
    if mo and mo.group(1) in ids: on = ids.index(mo.group(1))
    mo2 = re.search(r'(?:on|to)\s+(?:the\s+)?(\d+(?:\.\d+)?)\s*kg\s+block', qq, re.I)
    if on is None and mo2 and float(mo2.group(1)) in ms: on = ms.index(float(mo2.group(1)))
    mo3 = re.search(r'(?:pulls?|pushe?s?|pulling|pushing|applied\s+(?:on|to)|acts?\s+on|on)\s+(?:the\s+)?(?:block\s+)?m_?(\d)\b', qq, re.I)
    if on is None and mo3 and 1 <= int(mo3.group(1)) <= len(ms): on = int(mo3.group(1)) - 1                    # "F pulls m1"
    if on is None and re.search(r'\b(last|rightmost|right)\b', qq, re.I): on = len(ms) - 1
    if on is None: on = 0 if kind == "contact" else len(ms) - 1
    if on not in (0, len(ms) - 1): return None
    order = list(range(len(ms)))
    if (kind == "contact" and on != 0) or (kind == "string" and on != len(ms) - 1): order = order[::-1]     # force always acts at the correct end, towards +x
    M = sum(ms); fr = mu * M * g
    if F <= fr + 1e-9: return None
    a = (F - fr) / M
    facts = [f"total mass {' + '.join(_fmt(m) for m in ms)} = {_fmt(M)} kg" + (f"; floor friction μMg = {_fmt(mu)}×{_fmt(M)}×{_fmt(g)} = {_fmt(fr)} N" if mu else "; smooth floor"),
             f"common acceleration a = {'(F − μMg)' if mu else 'F'}/M = {'(' + _fmt(F) + ' − ' + _fmt(fr) + ')' if mu else _fmt(F)}/{_fmt(M)} = {_fmt(a)} m/s²"]
    keys = [_fmt(a)]; forces_between = []
    seq = [order[i] for i in range(len(order))]
    for k in range(len(seq) - 1):
        if kind == "contact":       # the push on everything ahead of this contact
            rest = seq[k + 1:]; val = sum(ms[i] for i in rest) * (a + mu * g)
            facts.append(f"contact force between {ids[seq[k]]} and {ids[seq[k+1]]} = (mass ahead {_fmt(sum(ms[i] for i in rest))} kg) × {'(a + μg)' if mu else 'a'} = {_fmt(val)} N")
        else:                       # the pull on everything behind this string
            behind = seq[:k + 1]; val = sum(ms[i] for i in behind) * (a + mu * g)
            facts.append(f"tension in the string between {ids[seq[k]]} and {ids[seq[k+1]]} = (mass behind {_fmt(sum(ms[i] for i in behind))} kg) × {'(a + μg)' if mu else 'a'} = {_fmt(val)} N")
        keys.append(_fmt(val)); forces_between.append(val)
    w, h, gap = 1.0, .75, (0 if kind == "contact" else .8)
    bodies, links = [], []
    for j, i in enumerate(seq):
        x = j * (w + gap)
        bodies.append({"id": ids[i], "shape": "box", "m": ms[i], "x": round(x, 4), "y": h / 2, "w": w, "h": h, "label": f"{ids[i]} · {_fmt(ms[i])} kg"})
        if kind == "string" and j:
            links.append({"id": f"S{j}", "type": "string", "a": ids[seq[j - 1]], "b": ids[i], "atA": [round((j - 1) * (w + gap) + w / 2, 4), h / 2], "atB": [round(x - w / 2, 4), h / 2]})
    end = ids[seq[0]] if kind == "contact" else ids[seq[-1]]
    sysd = {"bodies": bodies, "surfaces": [{"id": "floor", "from": [-2, 0], "to": [80, 0], "mu": mu}], "links": links,
            "forces": [{"id": "F", "on": end, "fx": F, "fy": 0, "label": f"F = {_fmt(F)} N"}], "g": g, "duration": 2.5, "components": False,
            "vectors": ["F", "N", "T"] + (["f"] if mu else [])}
    calc = [{"f": "a", "q": f"a_{end}", "u": "m/s²"}] + ([{"f": f"T_{{{k+1}}}", "q": f"T_S{k+1}", "u": "N"} for k in range(min(2, len(links)))] if kind == "string" else [])
    sim = {"model": "system", "system": sysd, "vectors": sysd["vectors"], "facts": "; ".join(facts), "key": keys[0], "autocalc": calc}
    return {"sim": sim, "facts": "; ".join(facts), "key": keys[0], "keys": keys, "unit": "m/s²", "kind": kind}

def auto_motion(q: str) -> dict | None:
    """'A 2 kg block moves at 10 m/s… R = −8v' → one body on a floor with that force, exactly as stated."""
    if not re.search(r'\b(block|particle|body|box|car|object|ball|trolley|bead|mass)\b', q, re.I): return None
    if re.search(r'\b(pendulum|spring|pulley|incline|inclined|slope|ramp|projectile|thrown|circular|orbit)\b', q, re.I): return None
    m = _numval(r'(\d+(?:\.\d+)?)\s*(?:kg|kilogram)', q) or 1.0
    q_full = q
    q = re.sub(r'\b(?:take\s+)?g\s*(?:=|is|as)\s*\d+(?:\.\d+)?\s*(?:m\s*/?\s*s\S*)?(?:\s*squared)?', ' ', q, flags=re.I)        # g is not a speed
    q = re.sub(r'\d+(?:\.\d+)?\s*(?:m\s*/\s*s\s*(?:\^?\s*2|²|squared)|m\s*s\^?-2|m\s*s⁻²)', ' ', q, flags=re.I)            # nor is any acceleration
    v0 = _numval(r'(?:speed|velocity|v_?0|u)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:m/s|ms-?1|m\s*s\^?-1|m\s*s⁻¹)', q) \
         or _numval(r'(\d+(?:\.\d+)?)\s*(?:m/s|ms-?1|m\s*s\^?-1|m\s*s⁻¹)', q)
    k2 = _numval(r'[-−–]?\s*(\d+(?:\.\d+)?)\s*\*?\s*v\s*(?:\^\s*2|²)', q)
    k = None if k2 else _numval(r'(?:=|is)\s*[-−–]?\s*(\d+(?:\.\d+)?)\s*\*?\s*v\b(?!\s*(?:\^|²))', q)
    mu = _numval(r'(?:μ|mu|coefficient of (?:kinetic |sliding )?friction)\s*(?:=|is|of|:)?\s*(\d*\.?\d+)', q)
    g = _numval(r'\bg\s*(?:=|is|as)\s*(\d+(?:\.\d+)?)', q_full) or 9.8
    Fa = _numval(r'(?:force|push|pull|pulled|pushed)[^.]{0,40}?(?:of\s*)?(\d+(?:\.\d+)?)\s*N\b', q) or _numval(r'(\d+(?:\.\d+)?)\s*N\s+(?:horizontal\s+)?(?:force|push|pull)', q)
    t_off = _numval(r'(?:for|during)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b', q) if Fa else None
    if Fa and re.search(r'\b(incline|angle|degrees?|°)\b', q, re.I): Fa = None           # angled pushes: leave to the AI
    if not v0 and not Fa: return None
    v0 = v0 or 0.0
    if not (k or k2 or mu or Fa): return None
    if Fa:
        a1 = (Fa - (mu or 0) * m * g) / m
        if a1 <= 0: return None                                                 # it would not move: leave to the AI
        t1 = t_off or 4.0; v1 = v0 + a1 * t1
        dur = t1 + (v1 / (mu * g) if mu else 2) + 1.2
    elif k: dur = min(10, max(2, 5 * m / k))
    elif k2: dur = min(10, max(2, 6 * m / (k2 * v0)))
    else: dur = min(12, max(2, v0 / (mu * g) * 1.15 + .5))
    dur = min(20, dur)
    reach = max(v0, (v0 + max(0, (Fa or 0) / m) * (t_off or 4))) * dur * 1.2 + 2
    forces = []
    if Fa: forces.append({"id": "F", "on": "B", "fx": Fa, "fy": 0, "label": f"F = {Fa:g} N", **({"t_off": t_off} if t_off else {})})
    if k: forces.append({"id": "R", "on": "B", "fx": 0, "fy": 0, "drag": k, "label": f"R = −{k:g}v"})
    if k2: forces.append({"id": "R", "on": "B", "fx": 0, "fy": 0, "drag2": k2, "label": f"R = −{k2:g}v²"})
    print(f"[scene] built the motion from the question: m={m:g} v0={v0:g} k={k} k2={k2} mu={mu} F={Fa} t_off={t_off} g={g}")
    return {"bodies": [{"id": "B", "shape": "box", "m": m, "x": 0, "y": 0.25, "w": 0.5, "h": 0.5, "vx": v0, "label": f"{m:g} kg"}],
            "surfaces": [{"id": "floor", "from": [-1, 0], "to": [round(reach, 2), 0], "mu": mu or 0}], "links": [], "forces": forces,
            "g": g, "duration": round(dur, 2), "components": False, "vectors": ["v", "F"] + (["f"] if mu else [])}


def annotate_push(sim: dict, sy: dict, b: dict, F: dict, query: str) -> None:
    """A horizontal push (maybe for a limited time) against friction, then sliding to rest: worked out exactly."""
    surf = sy.get("surfaces", [])
    if not surf or len({round(x.get("mu") or 0, 6) for x in surf}) > 1 or any(abs(x["from"][1] - x["to"][1]) > 1e-6 for x in surf): return
    m, v0, g, mu = b.get("m", 1), b.get("vx") or 0, sy.get("g", 9.8), surf[0].get("mu") or 0
    Fx = abs(F["fx"]); fr = mu * m * g; a1 = (Fx - fr) / m
    if a1 <= 0 and v0 <= 0: return
    fmt = lambda v: f"{v:.4g}"
    t1 = F.get("t_off"); facts, marks = [], []
    facts.append(f"friction f = μmg = {mu:g}×{m:g}×{g:g} = {fmt(fr)} N; while the {Fx:g} N force acts, a = (F − f)/m = ({Fx:g} − {fmt(fr)})/{m:g} = {fmt(a1)} m/s²")
    if t1:
        v1 = v0 + a1 * t1; s1 = v0 * t1 + .5 * a1 * t1 * t1
        facts.append(f"after {t1:g} s: v = {fmt(v1)} m/s and distance s₁ = {fmt(s1)} m")
        marks.append({"x": round(s1, 4), "label": f"force removed: v = {fmt(v1)} m/s, s₁ = {fmt(s1)} m", "short": "force removed"})
        if mu:
            d = mu * g; s2 = v1 * v1 / (2 * d); t2 = v1 / d
            facts.append(f"then only friction acts: deceleration μg = {fmt(d)} m/s², so it slides s₂ = v²/(2μg) = {fmt(v1)}²/(2×{fmt(d)}) = {fmt(s2)} m in {fmt(t2)} s")
            facts.append(f"TOTAL distance = s₁ + s₂ = {fmt(s1)} + {fmt(s2)} = {fmt(s1 + s2)} m (total time {fmt(t1 + t2)} s)")
            marks.append({"x": round(s1 + s2, 4), "label": f"comes to rest: total {fmt(s1 + s2)} m", "short": f"stops at {fmt(s1 + s2)} m"})
            sim["key"] = fmt(s1 + s2); sy["duration"] = round(min(20, t1 + t2 + 1.3), 2)
            far = s1 + s2
        else: far = s1 + v1 * 2
    else:
        far = None
    if marks:
        sy["marks"] = marks
        for f_ in surf: f_["to"][0] = max(f_["to"][0], round((far or 10) * 1.25 + 2, 2))
    sim["facts"] = "; ".join(facts)
    sim["autocalc"] = [{"f": "v", "q": "v", "u": "m/s"}, {"f": "x", "q": "x", "u": "m"}, {"f": "f = \\mu mg", "q": "f", "u": "N"}]

def annotate_motion(sim: dict, query: str) -> None:
    """One body slowing down on a level floor: mark where the asked-for speed is reached and where it stops (worked out
    exactly), and keep v, x and the force on screen as live values."""
    sy = sim.get("system") or {}
    dyn = [b for b in sy.get("bodies", []) if not b.get("fixed")]
    if len(dyn) != 1 or sy.get("links") or sy.get("gravity") == "mutual": return
    b = dyn[0]; m, v0 = b.get("m", 1), abs(b.get("vx") or 0)
    fs = [f for f in sy.get("forces", []) if f.get("on") == b["id"]]
    push = [f for f in fs if abs(f.get("fx") or 0) > 1e-9 and abs(f.get("fy") or 0) < 1e-9 and not f.get("drag") and not f.get("drag2")]
    if len(push) == 1 and len(fs) == 1 and not (b.get("vy") or 0):
        return annotate_push(sim, sy, b, push[0], query)
    if v0 < 1e-6 or abs(b.get("vy") or 0) > 1e-6: return
    if any(abs(f.get("fx") or 0) + abs(f.get("fy") or 0) > 1e-9 for f in fs): return
    k = sum(f.get("drag") or 0 for f in fs); k2 = sum(f.get("drag2") or 0 for f in fs)
    surf = sy.get("surfaces", []); mus = {round(x.get("mu") or 0, 6) for x in surf}
    if len(surf) > 1 and len(mus) > 1: mu = None                                    # friction zones: no single formula
    else: mu = (surf[0].get("mu") or 0) if surf else 0
    if any(abs(x["from"][1] - x["to"][1]) > 1e-6 for x in surf): return               # not level
    g = sy.get("g", 9.8)
    tgt = None
    mt = re.search(r'(?:drops?|reduces?|reduced|falls?|decreases?|becomes?|comes? down|slows? down|reaches?)\s*(?:to|till|until)?\s*(\d+(?:\.\d+)?)\s*(?:m/s|ms-?1|m\s*s)', query, re.I)
    if mt: tgt = float(mt.group(1))
    elif re.search(r'\b(halved|half (its|of its|the)|to half)\b', query, re.I): tgt = v0 / 2
    if tgt is not None and not (0 < tgt < v0): tgt = None
    marks, unit, facts = [], "m", []
    fmt = lambda v: f"{v:.3g}" if v < 100 else f"{v:.0f}"
    if k and not k2 and not mu:
        facts.append(f"m dv/dt = −{k:g}v, so a = −{k/m:g}v and v dv/dx = −{k/m:g}v ⇒ dv/dx = −{k/m:g} ⇒ v(x) = {v0:g} − {k/m:g}x (linear in x); "
                     f"v(t) = {v0:g}e^(−{k/m:g}t)")
        if tgt: facts.append(f"v = {fmt(tgt)} m/s is reached at x = {fmt(m/k*(v0-tgt))} m, at time t = {fmt(m/k*math.log(v0/tgt))} s")
        facts.append(f"it never quite stops: v → 0 as x → {fmt(m*v0/k)} m")
        if tgt: marks.append({"x": m / k * (v0 - tgt), "label": f"v = {fmt(tgt)} m/s at x = {fmt(m / k * (v0 - tgt))} m", "short": f"v = {fmt(tgt)} m/s"})
        marks.append({"x": m * v0 / k, "label": f"v → 0 as x → {fmt(m * v0 / k)} m", "short": f"v → 0 at {fmt(m * v0 / k)} m"})
        t_need = (m / k) * math.log(v0 / tgt) if tgt else 3 * m / k
    elif k2 and not k and not mu:
        facts.append(f"m v dv/dx = −{k2:g}v² ⇒ v(x) = {v0:g}e^(−{k2/m:g}x); v(t) = 1/(1/{v0:g} + {k2/m:g}t)")
        if tgt: facts.append(f"v = {fmt(tgt)} m/s at x = {fmt(m/k2*math.log(v0/tgt))} m, t = {fmt(m/k2*(1/tgt-1/v0))} s")
        if tgt: marks.append({"x": m / k2 * math.log(v0 / tgt), "label": f"v = {fmt(tgt)} m/s at x = {fmt(m / k2 * math.log(v0 / tgt))} m", "short": f"v = {fmt(tgt)} m/s"})
        t_need = m / k2 * (1 / tgt - 1 / v0) if tgt else 4 * m / (k2 * v0)
    elif mu and not k and not k2:
        facts.append(f"friction f = μmg = {fmt(mu*m*g)} N, deceleration μg = {fmt(mu*g)} m/s²")
        if tgt: facts.append(f"v = {fmt(tgt)} m/s at x = {fmt((v0**2-tgt**2)/(2*mu*g))} m, t = {fmt((v0-tgt)/(mu*g))} s")
        facts.append(f"stops at x = {fmt(v0**2/(2*mu*g))} m after t = {fmt(v0/(mu*g))} s")
        if tgt: marks.append({"x": (v0 ** 2 - tgt ** 2) / (2 * mu * g), "label": f"v = {fmt(tgt)} m/s at x = {fmt((v0 ** 2 - tgt ** 2) / (2 * mu * g))} m", "short": f"v = {fmt(tgt)} m/s"})
        marks.append({"x": v0 ** 2 / (2 * mu * g), "label": f"stops at x = {fmt(v0 ** 2 / (2 * mu * g))} m (t = {fmt(v0 / (mu * g))} s)", "short": f"stops at {fmt(v0 ** 2 / (2 * mu * g))} m"})
        t_need = v0 / (mu * g)
    else:
        t_need = None
    if marks:
        sy["marks"] = [{**x, "x": round(x["x"], 4)} for x in marks]
        far = max(x["x"] for x in marks)
        for f_ in surf: f_["to"][0] = max(f_["to"][0], round(far * 1.4 + 1, 2)) if f_["to"][0] >= f_["from"][0] else f_["to"][0]
    if t_need: sy["duration"] = round(min(12, max(sy.get("duration", 4), t_need + 1.2)), 2)
    calc = [{"f": "v", "q": "v", "u": "m/s"}, {"f": "x", "q": "x", "u": "m"}]
    rf = next((f for f in fs if f.get("drag") or f.get("drag2")), None)
    if rf: calc.append({"f": (f"R = {rf['drag']:g}v" if rf.get("drag") else f"R = {rf['drag2']:g}v^2"), "q": "F_" + rf["id"], "u": "N"})
    elif mu or any(x.get("mu") for x in surf): calc.append({"f": "f = \\mu mg", "q": "f", "u": "N"})
    sim["autocalc"] = calc
    if facts: sim["facts"] = "; ".join(facts)
    if tgt and marks: sim["key"] = fmt(marks[0]["x"])

_EX_HEAD = re.compile(r"\s*(\*\*\s*(?:Given|To find|Find|Step\s*\d+[^*]{0,80}|Final answer|Answer|Result|Therefore|Note)\s*[:—–-]?\s*\*\*|"
                      r"(?<![\w*])(?:Given|To find|Step\s*\d+\s*[—–-][^:.\n]{0,60}|Answer|Final answer)\s*:)", re.I)

def tidy_explain(ex: str) -> str:
    """A written solution that came back as one long paragraph: one line per part (Given, To find, each Step, Answer),
    and a step's main formula on its own display line, so it never reads as a wall of text."""
    t = re.sub(r"\$(-?\d[\d.,]*)\$", r"\1", str(ex or "").replace("\r", "")).strip()       # "$0.77$" is just a number
    t = _EX_HEAD.sub(lambda m: "\n\n" + m.group(1).strip(), t).strip()
    out = []
    for para in re.split(r"\n\s*\n", t):
        p = para.strip()
        if not p: continue
        hm = re.match(r"^(\*\*[^*]+\*\*|(?:Given|To find|Step\s*\d+[^:]{0,60}|Answer|Final answer)\s*:)\s*(.*)$", p, re.S | re.I)
        if hm and re.match(r"^\*?\*?\s*Step", hm.group(1), re.I):
            head, body = hm.group(1), hm.group(2).strip()
            if not head.startswith("**"): head = "**" + head.rstrip() + "**"
            # the longest inline formula with '=' in it becomes a display line
            ms = [m for m in re.finditer(r"(?<!\$)\$([^$\n]{3,})\$(?!\$)", body) if "=" in m.group(1) or "\\" in m.group(1)]
            if ms:
                m = max(ms, key=lambda m: len(m.group(1)))
                before, after, f = body[:m.start()].rstrip(" :,—–-"), body[m.end():].strip(), m.group(1).strip()
                um = re.match(r"^([A-Za-zµΩ°/²³⁻¹^\-0-9·]{1,8})\s*(?:[.,;](?=\s|$)|$)\s*", after)      # "… ≈ 0.77$ m/s." → the unit joins the formula
                if um and not re.fullmatch(r"(so|and|or|the|then|i\.?e|as|is|to|we|it)", um.group(1), re.I):
                    f += "\\ \\text{" + um.group(1) + "}"; after = after[um.end():].strip()
                after = after.lstrip(" .,")
                body = (before + "\n\n" if before else "") + "$$" + f + "$$" + ("\n\n" + after if after else "")
            out.append(head + "\n\n" + body if body else head)
        elif hm and not hm.group(1).startswith("**"):
            out.append("**" + hm.group(1).strip() + "** " + hm.group(2).strip())
        else:
            out.append(p)
    return "\n\n".join(out)

# ─────────────────────────────────────────────────────────────────────
#  EXACT BUILT-IN ANIMATIONS — classic problems drawn from exact geometry (no AI guessing, no quota, never wrong)
# ─────────────────────────────────────────────────────────────────────
_STEP_BODY = re.compile(r"\b(cylinder|wheel|disc|disk|roller|drum|log|sphere|ball|tyre|tire)\b", re.I)
_STEP_OBST = re.compile(r"\b(step|kerb|curb|ledge|stair|footpath|platform|block of height)\b", re.I)
_STEP_GOAL = re.compile(r"\b(climb\w*|lift\w*|over the|onto|mount\w*|roll\w* (up|over)|get over|raise|just (leave|lose contact|lift))\b", re.I)

def _qnum(rx: str, q: str):
    m = re.search(rx, q, re.I)
    if not m: return None
    try:
        v = float(m.group(1)); u = (m.group(2) or "").lower() if m.lastindex and m.lastindex >= 2 else ""
        return v / 100 if u == "cm" else v / 1000 if u == "mm" else v
    except Exception: return None

def auto_step(q: str) -> dict | None:
    """A round body (cylinder / wheel / sphere) pushed or pulled over a step of height h < R by a horizontal force —
    at the top (string wound round it) or at the axle. Moments about the step's corner give F_min exactly."""
    if not (_STEP_BODY.search(q) and _STEP_OBST.search(q) and _STEP_GOAL.search(q)): return None
    if re.search(r"\b(angle|inclined|at \d+\s*(°|deg)|making an angle)\b.{0,40}\b(force|pull|string)\b", q, re.I): return None   # slanted pull: not this model
    top = bool(re.search(r"\b(top[- ]?most|top point|highest point|top of the (cylinder|wheel|sphere|ball|disc|disk|drum)|wrapped|wound|string|rope|tangential\w* at the top)\b", q, re.I))
    axle = bool(re.search(r"\b(axle|centre|center|axis)\b", q, re.I)) and not top
    if not (top or axle): return None
    body = (_STEP_BODY.search(q).group(1) or "cylinder").lower()
    M = _qnum(r"\b(?:mass|weighs?|of)\s*(?:of\s*)?(?:m\s*=\s*)?(\d+(?:\.\d+)?)\s*(kg)\b", q)
    R = _qnum(r"\bradius\s*(?:of\s*)?(?:r\s*=\s*)?(\d+(?:\.\d+)?)\s*(m|cm|mm)\b", q)
    H = _qnum(r"\b(?:height|high)\s*(?:of\s*)?(?:h\s*=\s*)?(\d+(?:\.\d+)?)\s*(m|cm|mm)\b", q) or _qnum(r"\b(\d+(?:\.\d+)?)\s*(m|cm|mm)\s*(?:high|tall)\b", q)
    if R and H and H >= R: return None                                   # a step as high as the axle can't be climbed this way
    g = 9.8
    # drawing: R = 90 px, h = 0.4 R (or the real ratio when numbers are given, kept readable)
    k = min(0.75, max(0.15, (H / R) if (R and H) else 0.4))
    Rp, fl, cx = 90.0, 330.0, 250.0
    hp = k * Rp; dp = math.sqrt(hp * (2 * Rp - hp))
    cy = fl - Rp; Px, Py = cx + dp, fl - hp
    yF = cy - Rp if top else cy                                           # where F acts: the top point or the axle
    armF = "2R - h" if top else "R - h"
    fmin_tex = (r"F_{min} = Mg\sqrt{\dfrac{h}{2R-h}}" if top else r"F_{min} = \dfrac{Mg\sqrt{h(2R-h)}}{R-h}")
    fmin_txt = ("F_min = Mg√(h / (2R − h))" if top else "F_min = Mg√(h(2R − h)) / (R − h)")
    num = ""
    if M and R and H:
        d = math.sqrt(H * (2 * R - H)); F = M * g * d / ((2 * R - H) if top else (R - H))
        num = f" = {F:.1f} N (M = {M:g} kg, R = {R:g} m, h = {H:g} m, g = 9.8 m/s²)"
    mu_tex = r"\mu_2 \ge \sqrt{\dfrac{h}{2R-h}}" if top else ""
    # positions while it climbs: the centre turns about the corner P
    th0 = math.atan2(cy - Py, cx - Px); th1 = -math.pi / 2
    def at(th):
        c = (Px + Rp * math.cos(th), Py + Rp * math.sin(th)); t = (c[0], c[1] - Rp) if top else c
        return c, t
    (cm, tm), (c1, t1) = at((th0 + th1) / 2), at(th1)
    c2 = (Px + 40, Py - Rp); t2 = (c2[0], c2[1] - Rp) if top else c2
    Lf0, Lf1, Lf2 = 30, 75, 120
    rx, ry = tm_ = (cx - Px, yF - Py); rn = math.hypot(rx, ry) or 1
    r = lambda v: round(v, 1)
    objs = [
        {"id": "floor", "type": "line", "x": 20, "y": fl, "x2": 620, "y2": fl, "names": ["floor", "ground"]},
        {"id": "stepb", "type": "polygon", "pts": [[r(Px), r(Py)], [620, r(Py)], [620, fl], [r(Px), fl]], "fill": "gray", "label": "step, height h",
         "names": ["step"]},
        {"id": "cyl", "type": "circle", "x": cx, "y": r(cy), "r": Rp, "color": "blue", "names": [body, "body"]},
        {"id": "O", "type": "dot", "x": cx, "y": r(cy), "names": ["centre", "center", "axle"]},
        {"id": "ML", "type": "text", "x": r(cx - 62), "y": r(cy - 14), "text": "M, R", "size": 14},
        {"id": "C", "type": "dot", "x": r(Px), "y": r(Py), "color": "red", "names": ["corner", "edge of the step", "point C"]},
        {"id": "Cl", "type": "text", "x": r(Px + 10), "y": r(Py - 8), "text": "C", "size": 14},
        {"id": "F", "type": "arrow", "x": cx, "y": r(yF), "x2": cx + Lf0, "y2": r(yF), "color": "green", "label": "F",
         "names": ["force F", "the pull", "string", "F"]},
        {"id": "W", "type": "arrow", "x": cx, "y": r(cy), "x2": cx, "y2": r(cy + 70), "color": "orange", "label": "Mg", "opacity": 0,
         "names": ["weight", "Mg", "gravity"]},
        {"id": "N1", "type": "arrow", "x": cx, "y": fl, "x2": cx, "y2": fl - 60, "color": "purple", "label": "N₁", "opacity": 0,
         "names": ["floor's push", "normal force from the floor", "N one", "N1"]},
        {"id": "Rc", "type": "arrow", "x": r(Px), "y": r(Py), "x2": r(Px + rx / rn * 110), "y2": r(Py + ry / rn * 110), "color": "red",
         "label": "corner force", "opacity": 0, "names": ["corner force", "reaction at the corner", "corner reaction"]},
        {"id": "armW", "type": "line", "x": cx, "y": r(Py), "x2": r(Px), "y2": r(Py), "dash": True, "label": "d", "opacity": 0,
         "names": ["lever arm of the weight", "d"]},
        {"id": "armF", "type": "line", "x": r(Px), "y": r(Py), "x2": r(Px), "y2": r(yF), "dash": True, "label": armF.replace(" ", ""),
         "opacity": 0, "names": ["lever arm of F", armF]},
    ]
    def move(c, t, lf):                                    # everything fixed to the body follows it
        return [{"id": "cyl", "x": r(c[0]), "y": r(c[1])}, {"id": "O", "x": r(c[0]), "y": r(c[1])},
                {"id": "ML", "x": r(c[0] - 62), "y": r(c[1] - 14)},
                {"id": "F", "x": r(t[0]), "y": r(t[1]), "x2": r(t[0] + lf), "y2": r(t[1])},
                {"id": "W", "x": r(c[0]), "y": r(c[1]), "x2": r(c[0]), "y2": r(c[1] + 70)}]
    where = "from the top-most point, so it acts along the horizontal line through the top" if top else "at the axle, through the centre"
    steps = [
        {"say": f"The {body} rests on the floor, pressed against the corner C of a step of height h, which is less than its radius R. "
                "Its weight, Mg, acts at the centre, and the floor pushes up with N one.", "show": "cyl",
         "sim": {"set": [{"id": "W", "opacity": 1}, {"id": "N1", "opacity": 1}]}},
        {"say": f"A horizontal force F pulls {where}, and F increases slowly.", "show": "F",
         "sim": {"set": [{"id": "F", "x2": r(cx + Lf1)}]}},
        {"say": "As F grows, the body leans harder on the corner, so the floor's push, N one, gets smaller.", "show": "N1",
         "sim": {"set": [{"id": "F", "x2": r(cx + Lf1 + 25)}, {"id": "N1", "y2": fl - 25}]}},
        {"say": "At the moment it just lifts off, the floor pushes with zero force, so N one is zero — and the floor's friction, at most "
                "mu one times N one, is zero too. So mu one does not affect the answer.", "show": "L1",
         "sim": {"set": [{"id": "N1", "y2": fl, "opacity": 0}]}},
        {"say": "Now only three forces act: F, the weight Mg and the corner force. Take moments about the corner C, so the unknown "
                "corner force has no turning effect.", "show": "C", "sim": {"set": [{"id": "Rc", "opacity": 1}]}},
        {"say": "The weight's lever arm about C is the horizontal distance d, which from the right triangle is the square root of h "
                "times 2R minus h.", "show": "armW", "sim": {"set": [{"id": "armW", "opacity": 1}]}},
        {"say": f"F acts along a horizontal line, so its lever arm about C is the vertical distance {armF.replace('-', 'minus')}.",
         "show": "armF", "sim": {"set": [{"id": "armF", "opacity": 1}]}},
        {"say": f"Balancing the turning effects, F times {armF.replace('-', 'minus')} equals Mg times d, which gives the minimum force "
                + ("F min equals Mg times the square root of h over 2R minus h." if top else "F min equals Mg times root h, 2R minus h, over R minus h."),
         "show": "L4", "sim": {"set": [{"id": "F", "x2": r(cx + Lf2)}]}},
    ]
    if top:
        steps.append({"say": "The three forces must meet at one point: F and Mg cross at the top of the body, so the corner force points "
                             "from C straight at the top. Resolving it, the normal force at C is Mg and the friction there equals F min, so "
                             "for no slipping mu two must be at least the square root of h over 2R minus h.", "show": "Rc", "sim": {"set": []}})
    steps += [
        {"say": f"With F just above this value the {body} turns about the corner and starts to climb.", "show": "cyl",
         "sim": {"set": move(cm, tm, Lf2) + [{"id": "Rc", "opacity": 0}, {"id": "armW", "opacity": 0}, {"id": "armF", "opacity": 0}]}},
        {"say": f"Its centre rises over the corner and the {body} rolls onto the step.", "show": "",
         "sim": {"set": move(c1, t1, Lf2)}},
        {"say": "Final answer: " + fmin_txt.replace("√", "the square root of ") + ("" if not num else ", which is" + num.split("(")[0]) + ".",
         "show": "", "sim": {"set": move(c2, t2, Lf1)}},
    ]
    board = [r"N_1 = 0,\; f_1 \le \mu_1 N_1 = 0 \;\text{(lift-off)}",
             r"d = \sqrt{R^2-(R-h)^2} = \sqrt{h(2R-h)}",
             r"\tau_C:\; F\,(" + armF.replace(" ", "") + r") = Mg\,d",
             fmin_tex + (r" \approx " + f"{float(num.split('=')[1].split('N')[0]):.1f}" + r"\,\text{N}" if num else "")]
    if mu_tex: board.append(r"N_2 = Mg,\; f_2 = F_{min} \;\Rightarrow\; " + mu_tex)
    cv = sanitize_canvas({"canvas": {"objects": objs, "read": f"{body} pulled over a step: F_min from moments about the corner"}})
    if not cv: return None
    ids = {o["id"] for o in cv["objects"]}
    for st in steps:
        st["sim"] = {"set": _cv_set(st["sim"]["set"], ids)} if st["sim"]["set"] else {}
    explain = ("**Given:** a uniform " + body + " (mass M, radius R) against a step of height h < R; a horizontal force F acts "
               + ("at the top-most point (string wound round it)." if top else "at the axle.") + "\n**To find:** the least F that lifts it off the floor.\n\n"
               "**Step 1 — Lift-off condition.** When it just leaves the floor, the floor's normal force is zero, so floor friction "
               "(≤ μ₁N₁) is zero too: μ₁ plays no part.\n$$N_1 = 0$$\n"
               "**Step 2 — Geometry.** The corner C is R − h below the centre, so its horizontal distance from the centre is\n"
               "$$d = \\sqrt{R^2-(R-h)^2} = \\sqrt{h(2R-h)}$$\n"
               "**Step 3 — Moments about C** (the corner force then has no moment):\n$$F\\,(" + armF.replace(" ", "") + ") = Mg\\,d$$\n"
               "**Step 4 — Result.**\n$$" + fmin_tex + "$$" + (f"\nWith the given values: {num.strip(' =')}." if num else "") +
               ("\n\n**Step 5 — No slip at C.** F and Mg meet at the top point, so the corner force points from C to the top. "
                "Resolving: $N_2 = Mg$ and $f_2 = F_{min}$, so no slipping needs $" + mu_tex + "$." if top else ""))
    facts = f"{fmin_txt}{num}" + ("; no slip at the corner needs μ₂ ≥ √(h/(2R − h)); μ₁ does not matter" if top else "")
    return {"title": f"{body.capitalize()} climbing a step — minimum force", "kind": "sim", "board": board,
            "steps": [{"say": st["say"], "show": st["show"], **({"sim": st["sim"]} if st.get("sim") else {})} for st in steps],
            "answer": fmin_txt + (num.split("(")[0] if num else "") + ("; μ₂ ≥ √(h/(2R − h))" if top else ""),
            "explain": explain, "sim": {"model": "canvas", "params": cv, "vectors": [], "facts": facts}}

# ── LADDERS — drawn exactly: the foot ON the floor, the top ON the wall, every length and angle to scale ──
_LAD_N = r"(\d+(?:\.\d+)?)"
_LAD_U = r"\s*(m|cm|ft|feet|foot|metres?|meters?)\b"
_LAD_DEG = r"\s*(?:°|º|degrees?\b|deg\b)"

def _lad_find(pats, q):
    for p in pats:
        m = re.search(p, q, re.I)
        if m:
            try:
                v = float(m.group(1)); u = (m.group(2) if m.lastindex and m.lastindex >= 2 else "") or ""
                u = u.lower()
                return v, ("cm" if u == "cm" else "ft" if u in ("ft", "feet", "foot") else "m" if u else "")
            except Exception: continue
    return None, ""

def auto_ladder(q: str) -> dict | None:
    """A ladder against a wall: heights and distances (trigonometry), a ladder that slips (two positions), a ladder sliding
    down (related rates) and a uniform ladder on the point of slipping (friction). Everything is worked out and drawn exactly."""
    if not re.search(r"\bladders?\b", q, re.I) or not re.search(r"\b(wall|building|house|window|vertical)\b", q, re.I): return None
    if re.search(r"\b(other side|opposite|street|road|two windows|both (walls|sides)|non[- ]?uniform|not uniform|centre of (gravity|mass) (is )?at|"
                 r"man|person|boy|girl|painter|worker|climb\w*|load|weight of \d+\s*kg (is )?(placed|hung|at))\b", q, re.I):
        return None                                                    # set-ups this model doesn't draw: the AI handles them
    N, U = _LAD_N, _LAD_U
    L, uL = _lad_find([N + U + r"\s*(?:long|-long)?\s*ladder", r"ladder\s+(?:of\s+)?length\s*(?:of\s+|=\s*)?" + N + U,
                       r"length of (?:the\s+)?ladder\s*(?:is|=|of)?\s*" + N + U, r"ladder\s+(?:which\s+is\s+|is\s+|that\s+is\s+)?" + N + U + r"\s*long",
                       r"ladder\s+of\s+" + N + U], q)
    d, ud = _lad_find([r"foot\s+(?:of\s+(?:the\s+)?ladder\s+)?(?:is\s+)?(?:placed\s+|kept\s+)?(?:at\s+)?(?:a\s+)?(?:distance\s+of\s+)?" + N + U + r"\s*(?:away\s+)?from",
                       r"distance\s+of\s+" + N + U + r"\s*from\s+(?:the\s+)?(?:foot\s+of\s+the\s+|base\s+of\s+the\s+)?(?:wall|building|house)",
                       N + U + r"\s*(?:away\s+)?from\s+(?:the\s+)?(?:foot\s+of\s+the\s+|base\s+of\s+the\s+)?(?:wall|building|house)"], q)
    h, uh = _lad_find([r"(?:reach(?:es)?|touch(?:es)?|to reach)\s+(?:a\s+|the\s+)?(?:window|point|top)?\s*(?:of\s+the\s+wall\s+)?(?:which is\s+|at\s+)?(?:a\s+)?(?:height\s+of\s+)?" + N + U,
                       r"height\s+of\s+" + N + U, N + U + r"\s*(?:high|above the (?:ground|floor)|up the wall)"], q)
    th = None
    m = re.search(N + _LAD_DEG + r"(.{0,40})", q, re.I) or re.search(r"\b(?:angle|inclined|inclination)\D{0,25}" + N + r"(?:\s*(?:°|º|degrees?|deg))?(.{0,40})", q, re.I)
    if m:
        th = float(m.group(1)); ctx_ = (m.group(2) or "") + q[max(0, m.start() - 30):m.start()]
        if re.search(r"\b(wall|vertical)\b", m.group(2) or "", re.I): th = 90 - th            # angle with the wall → with the ground
        if not (0 < th < 90): th = None
    unit = uL or ud or uh or "m"
    rates = bool(re.search(r"\b(rate|how fast|speed|per second|velocity)\b|/\s*s(ec)?\b", q, re.I)) and \
            bool(re.search(r"\b(slid\w*|slip\w*|pulled|moves?|moving|away)\b", q, re.I))
    statics = not rates and bool(re.search(r"\b(friction|coefficient|μ|mu|smooth|rough|slip\w*|equilibrium|limiting|reaction|on the point of)\b", q, re.I))
    fmt = lambda v: _fmt(v, 2)
    FL, WX = 340.0, 500.0
    r1 = lambda v: round(v, 1)

    # ---------- the picture (shared): positions given as (horizontal distance, height) in the question's units ----------
    def layout(positions):
        mx = max(p[0] for p in positions); my = max(p[1] for p in positions)
        return min(400.0 / mx, 270.0 / my)
    def geo(dx, hy, s):
        F = (WX - dx * s, FL); T = (WX, FL - hy * s)
        ux, uy = T[0] - F[0], T[1] - F[1]; ln = math.hypot(ux, uy) or 1; ux, uy = ux / ln, uy / ln
        nx, ny = -uy, ux                                               # unit normal (screen)
        g = {"F": F, "T": T, "u": (ux, uy), "n": (nx, ny), "ln": ln}
        for nm, off in (("rA", 5.0), ("rB", -5.0)):                    # two rails, each cut exactly at the floor and the wall
            ax, ay = F[0] + nx * off, F[1] + ny * off
            tf = (FL - ay) / uy if abs(uy) > 1e-9 else 0; tw = (WX - ax) / ux if abs(ux) > 1e-9 else ln
            g[nm] = (ax + ux * tf, ay + uy * tf, ax + ux * tw, ay + uy * tw)
        g["rungs"] = []
        for i in range(1, 7):
            px, py = F[0] + ux * ln * i / 7, F[1] + uy * ln * i / 7
            g["rungs"].append((px + nx * 5, py + ny * 5, px - nx * 5, py - ny * 5))
        return g
    def ladder_set(g, dx, hy, show_dims=True):
        F, T = g["F"], g["T"]; th_ = math.degrees(math.atan2(hy, dx))
        ch = [{"id": "railA", "x": r1(g["rA"][0]), "y": r1(g["rA"][1]), "x2": r1(g["rA"][2]), "y2": r1(g["rA"][3])},
              {"id": "railB", "x": r1(g["rB"][0]), "y": r1(g["rB"][1]), "x2": r1(g["rB"][2]), "y2": r1(g["rB"][3])}]
        for i, rg in enumerate(g["rungs"]):
            ch.append({"id": f"rung{i+1}", "x": r1(rg[0]), "y": r1(rg[1]), "x2": r1(rg[2]), "y2": r1(rg[3])})
        ch += [{"id": "A", "x": r1(F[0]), "y": r1(F[1])}, {"id": "Al", "x": r1(F[0] - 4), "y": r1(F[1] + 22)},
               {"id": "B", "x": r1(T[0]), "y": r1(T[1])}, {"id": "Bl", "x": r1(T[0] - 14), "y": r1(T[1] - 6)},
               {"id": "ang", "x": r1(F[0]), "y": r1(F[1]), "a1": round(-th_, 2), "a2": 0},
               {"id": "dlab", "x": r1((F[0] + WX) / 2), "y": FL + 22},
               {"id": "hlab", "x": WX + 26, "y": r1((FL + T[1]) / 2)},
               {"id": "Llab", "x": r1((F[0] + T[0]) / 2 - g["n"][0] * 16), "y": r1((F[1] + T[1]) / 2 - g["n"][1] * 16 - 4)},
               {"id": "hdim", "x": WX + 12, "y": FL, "x2": WX + 12, "y2": r1(T[1])},
               {"id": "ddim", "x": r1(F[0]), "y": FL + 8, "x2": WX, "y2": FL + 8}]
        return ch
    def base_objs(g, dx, hy, L_, th_, labels):
        F, T = g["F"], g["T"]
        o = [{"id": "floor", "type": "line", "x": 20, "y": FL, "x2": WX, "y2": FL, "color": "gray", "names": ["ground", "floor"]},
             {"id": "wall", "type": "rect", "x": WX, "y": 40, "w": 10, "h": FL - 40, "fill": "gray", "color": "gray", "names": ["wall"]},
             {"id": "railA", "type": "line", "x": r1(g["rA"][0]), "y": r1(g["rA"][1]), "x2": r1(g["rA"][2]), "y2": r1(g["rA"][3]), "color": "brown",
              "names": ["ladder"]},
             {"id": "railB", "type": "line", "x": r1(g["rB"][0]), "y": r1(g["rB"][1]), "x2": r1(g["rB"][2]), "y2": r1(g["rB"][3]), "color": "brown"}]
        for i, rg in enumerate(g["rungs"]):
            o.append({"id": f"rung{i+1}", "type": "line", "x": r1(rg[0]), "y": r1(rg[1]), "x2": r1(rg[2]), "y2": r1(rg[3]), "color": "brown"})
        o += [{"id": "A", "type": "dot", "x": r1(F[0]), "y": FL, "color": "red", "names": ["foot of the ladder", "foot", "bottom"]},
              {"id": "Al", "type": "text", "x": r1(F[0] - 4), "y": FL + 22, "text": "A", "size": 14},
              {"id": "B", "type": "dot", "x": WX, "y": r1(T[1]), "color": "red", "names": ["top of the ladder", "top"]},
              {"id": "Bl", "type": "text", "x": WX - 14, "y": r1(T[1] - 6), "text": "B", "size": 14},
              {"id": "C", "type": "dot", "x": WX, "y": FL, "color": "black", "names": ["foot of the wall", "right angle"]},
              {"id": "Cl", "type": "text", "x": WX + 20, "y": FL + 20, "text": "C", "size": 14},
              {"id": "ang", "type": "arc", "x": r1(F[0]), "y": FL, "r": 34, "a1": round(-th_, 2), "a2": 0, "label": "θ", "color": "orange",
               "names": ["angle", "theta", "inclination"]},
              {"id": "hdim", "type": "line", "x": WX + 12, "y": FL, "x2": WX + 12, "y2": r1(T[1]), "dash": True, "color": "blue", "opacity": 0,
               "names": ["height", "AB height", "BC"]},
              {"id": "ddim", "type": "line", "x": r1(F[0]), "y": FL + 8, "x2": WX, "y2": FL + 8, "dash": True, "color": "green", "opacity": 0,
               "names": ["distance from the wall", "AC", "base"]},
              {"id": "dlab", "type": "text", "x": r1((F[0] + WX) / 2), "y": FL + 22, "text": labels["d"], "size": 13, "color": "green", "opacity": 0},
              {"id": "hlab", "type": "text", "x": WX + 26, "y": r1((FL + T[1]) / 2), "text": labels["h"], "size": 13, "color": "blue",
               "anchor": "start", "opacity": 0},
              {"id": "Llab", "type": "text", "x": r1((F[0] + T[0]) / 2 - g["n"][0] * 16), "y": r1((F[1] + T[1]) / 2 - g["n"][1] * 16 - 4),
               "text": labels["L"], "size": 13, "color": "brown", "anchor": "end"}]
        return o
    def pack(title, objs, steps, board, answer, explain, facts, read):
        cv = sanitize_canvas({"canvas": {"objects": objs, "read": read}})
        if not cv: return None
        ids = {o["id"] for o in cv["objects"]}
        out_steps = []
        for st in steps:
            o_ = {"say": st["say"], "show": st.get("show", "") if st.get("show", "") in ids or re.match(r"^L\d+$", st.get("show", "")) else ""}
            ch = [c for c in (st.get("set") or []) if c.get("id") in ids]
            if ch: o_["sim"] = {"set": ch}
            out_steps.append(o_)
        return {"title": title, "kind": "sim", "board": board, "steps": out_steps, "answer": answer, "explain": explain,
                "sim": {"model": "canvas", "params": cv, "vectors": [], "facts": facts}}
    un = {"m": "metres", "cm": "centimetres", "ft": "feet"}.get(unit, unit)

    # ---------- 1. sliding ladder: related rates ----------
    if rates:
        if not L: return None
        sp = [(float(mm.group(1)), mm.start(), mm.group(2).lower()) for mm in
              re.finditer(r"(\d+(?:\.\d+)?)\s*(m|cm|ft|feet|metres?|meters?)\s*(?:/|per)\s*(?:s|sec|second)\b", q, re.I)]
        if not sp: return None
        v, pos, vu = sp[0]; before = q[max(0, pos - 90):pos].lower()
        vu = "cm" if vu == "cm" else "ft" if vu in ("ft", "feet") else "m"
        vun = {"m": "metres", "cm": "centimetres", "ft": "feet"}[vu]
        lt = max([mm.end() for mm in re.finditer(r"\b(top|upper end)\b", before)] or [-1])
        lf = max([mm.end() for mm in re.finditer(r"\b(foot|bottom|base|lower end|pulled|pushed)\b", before)] or [-1])
        foot_speed = lf >= lt
        xs, _ = _lad_find([r"(?:foot|bottom|base|lower end)\s+(?:of\s+(?:the\s+)?ladder\s+)?is\s+" + N + U, r"when\D{0,40}?" + N + U + r"\s*(?:away\s+)?from\s+(?:the\s+)?wall"], q)
        ys, _ = _lad_find([r"(?:top|upper end)\s+(?:of\s+(?:the\s+)?ladder\s+)?is\s+" + N + U, r"when\D{0,40}?" + N + U + r"\s*(?:above|from|high)"], q)
        if xs and xs < L: ys = math.sqrt(L * L - xs * xs)
        elif ys and ys < L: xs = math.sqrt(L * L - ys * ys)
        else: return None
        if foot_speed: vx, vy = v, -xs / ys * v
        else: vy, vx = -v, ys / xs * v
        x0 = max(0.2 * L, xs * 0.55); y0 = math.sqrt(L * L - x0 * x0)
        s = layout([(x0, y0), (xs, ys), (min(0.97 * L, xs * 1.25), math.sqrt(max(0.0, L * L - min(0.97 * L, xs * 1.25) ** 2)))])
        g0 = geo(x0, y0, s); g1 = geo(xs, ys, s)
        x2 = min(0.97 * L, xs * 1.25); y2 = math.sqrt(L * L - x2 * x2); g2 = geo(x2, y2, s)
        objs = base_objs(g0, x0, y0, L, 0, {"d": f"x = {fmt(xs)} {unit}", "h": f"y = {fmt(ys)} {unit}", "L": f"{fmt(L)} {unit}"})
        th0 = math.degrees(math.atan2(y0, x0))
        for o in objs:
            if o["id"] == "ang": o["a1"] = round(-th0, 2)
        F1, T1 = g1["F"], g1["T"]
        objs += [{"id": "vf", "type": "arrow", "x": r1(F1[0]), "y": FL - 14, "x2": r1(F1[0] - 60), "y2": FL - 14, "color": "green",
                  "label": f"dx/dt = {fmt(vx)} {vu}/s", "opacity": 0, "names": ["velocity of the foot", "dx by dt", "foot's speed"]},
                 {"id": "vt", "type": "arrow", "x": WX - 18, "y": r1(T1[1]), "x2": WX - 18, "y2": r1(T1[1] + 60), "color": "red",
                  "label": f"dy/dt = {fmt(abs(vy))} {vu}/s ↓", "opacity": 0, "names": ["velocity of the top", "dy by dt", "top's speed"]}]
        st = [
            {"say": f"A ladder {fmt(L)} {un} long leans against a wall. Its foot is on the floor at A and its top touches the wall at B. "
                    "Let x be the foot's distance from the wall and y the height of the top.", "show": "railA"},
            {"say": "Whatever happens, the ladder's length stays the same, so the right triangle always obeys Pythagoras: "
                    f"x squared plus y squared equals {fmt(L)} squared.", "show": "L1", "set": [{"id": "hdim", "opacity": 1}, {"id": "ddim", "opacity": 1}]},
            {"say": "Watch the ladder slide: as the foot moves away from the wall, the top slides down the wall.", "show": "A",
             "set": ladder_set(g1, xs, ys)},
            {"say": "Differentiate with respect to time: two x dx by dt plus two y dy by dt equals zero, so dy by dt equals minus x over y, times dx by dt.",
             "show": "L2", "set": [{"id": "dlab", "opacity": 1}, {"id": "hlab", "opacity": 1}]},
            {"say": f"At this instant x is {fmt(xs)} {un} and y is the square root of {fmt(L)} squared minus {fmt(xs)} squared, which is {fmt(ys)} {un}.",
             "show": "hlab"},
            {"say": (f"The foot moves away at {fmt(vx)} {vun} per second" if foot_speed else f"The top slides down at {fmt(abs(vy))} {vun} per second") +
                    ", shown by this arrow.", "show": "vf" if foot_speed else "vt", "set": [{"id": "vf" if foot_speed else "vt", "opacity": 1}]},
            {"say": (f"So the top slides down at {fmt(abs(vy))} {vun} per second." if foot_speed else
                     f"So the foot moves away from the wall at {fmt(vx)} {vun} per second.") +
                    " The minus sign in dy by dt just means the height is decreasing.", "show": "vt" if foot_speed else "vf",
             "set": [{"id": "vt" if foot_speed else "vf", "opacity": 1}]},
            {"say": "As the foot keeps moving, the top falls faster and faster, because y gets small.", "show": "B",
             "set": ladder_set(g2, x2, y2) + [{"id": "vf", "opacity": 0}, {"id": "vt", "opacity": 0}, {"id": "dlab", "opacity": 0}, {"id": "hlab", "opacity": 0}]},
        ]
        board = [f"x^2 + y^2 = {fmt(L)}^2", r"2x\frac{dx}{dt} + 2y\frac{dy}{dt} = 0 \;\Rightarrow\; \frac{dy}{dt} = -\frac{x}{y}\frac{dx}{dt}",
                 f"x = {fmt(xs)},\\; y = \\sqrt{{{fmt(L)}^2 - {fmt(xs)}^2}} = {fmt(ys)}",
                 (f"\\frac{{dy}}{{dt}} = -\\frac{{{fmt(xs)}}}{{{fmt(ys)}}}\\times {fmt(vx)} = {fmt(vy)}\\,\\text{{{vu}/s}}" if foot_speed else
                  f"\\frac{{dx}}{{dt}} = -\\frac{{{fmt(ys)}}}{{{fmt(xs)}}}\\times({fmt(vy)}) = {fmt(vx)}\\,\\text{{{vu}/s}}")]
        ans = (f"The top slides down at {fmt(abs(vy))} {vu}/s (dy/dt = {fmt(vy)} {vu}/s)" if foot_speed else
               f"The foot moves away at {fmt(vx)} {vu}/s (dx/dt = {fmt(vx)} {vu}/s)")
        explain = (f"**Given:** ladder length {fmt(L)} {unit}; " + (f"foot moves away at {fmt(vx)} {vu}/s" if foot_speed else f"top slides down at {fmt(abs(vy))} {vu}/s") +
                   f"; at the instant x = {fmt(xs)} {unit}.\n\n**To find:** " + ("how fast the top slides down." if foot_speed else "how fast the foot moves.") +
                   f"\n\n**Step 1 — Pythagoras** (the length never changes):\n\n$$x^2 + y^2 = {fmt(L)}^2$$\n\n"
                   "**Step 2 — Differentiate with respect to time:**\n\n$$2x\\frac{dx}{dt} + 2y\\frac{dy}{dt} = 0$$\n\n"
                   f"**Step 3 — Height at that instant:**\n\n$$y = \\sqrt{{{fmt(L)}^2 - {fmt(xs)}^2}} = {fmt(ys)}\\ \\text{{{unit}}}$$\n\n"
                   "**Step 4 — Substitute:**\n\n$$" + board[3] + "$$\n\n**Answer:** " + ans + ".")
        return pack("Sliding ladder — related rates", objs, st, board, ans, explain, ans, "ladder sliding down a wall: x² + y² = L²")

    # ---------- 2. uniform ladder about to slip: friction ----------
    if statics:
        mus = [float(x) for x in re.findall(r"(?:coefficient of (?:static |limiting )?friction|μ\s*[₁₂12]?|\bmu\s*[12]?)\D{0,40}?(\d*\.\d+|\d+(?:/\d+)?)", q, re.I)
               if "/" not in x] + [float(a) / float(b) for a, b in re.findall(r"(?:friction|μ|\bmu)\D{0,40}?(\d+)\s*/\s*(\d+)", q, re.I) if float(b)]
        wall_rough = bool(re.search(r"\b(rough wall|wall is rough|both (the )?(wall|surfaces?) (and|are)|μ\s*[₂2]|\bmu\s*2|between the ladder and the wall\D{0,30}\d)", q, re.I)) \
                     and not re.search(r"\bsmooth (vertical )?wall|wall is smooth\b", q, re.I)
        mu1 = mus[0] if mus else None; mu2 = mus[1] if wall_rough and len(mus) > 1 else 0.0
        if mu1 is not None and not (0 < mu1 < 5): return None
        if mu1 is None and th is None: return None
        need_mu = 1 / (2 * math.tan(math.radians(th))) if th else None
        if mu1 is not None:
            thmin = math.degrees(math.atan((1 - mu1 * mu2) / (2 * mu1))) if mu1 * mu2 < 1 else 0.0
        else: thmin = th
        show_th = th if th else max(thmin, 5)
        Lr = L or 1.0
        dx, hy = Lr * math.cos(math.radians(show_th)), Lr * math.sin(math.radians(show_th))
        s = layout([(dx, hy)]); g = geo(dx, hy, s)
        Ltxt = f"{fmt(L)} {unit}" if L else "L"
        objs = base_objs(g, dx, hy, Lr, show_th, {"d": "", "h": "", "L": Ltxt + " (uniform)"})
        F, T = g["F"], g["T"]; G = ((F[0] + T[0]) / 2, (F[1] + T[1]) / 2)
        mass = _qnum(r"(?:mass|weigh\w*)\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(kg)\b", q)
        Wt = f"W = {fmt(mass * 9.8)} N" if mass else "W"
        objs += [{"id": "G", "type": "dot", "x": r1(G[0]), "y": r1(G[1]), "color": "black", "names": ["centre of gravity", "middle", "midpoint"]},
                 {"id": "W", "type": "arrow", "x": r1(G[0]), "y": r1(G[1]), "x2": r1(G[0]), "y2": r1(G[1] + 70), "color": "orange", "label": Wt,
                  "opacity": 0, "names": ["weight", "W", "gravity"]},
                 {"id": "R1", "type": "arrow", "x": r1(F[0]), "y": FL, "x2": r1(F[0]), "y2": FL - 80, "color": "purple", "label": "R",
                  "opacity": 0, "names": ["normal reaction of the floor", "R", "floor's reaction"]},
                 {"id": "f1", "type": "arrow", "x": r1(F[0]), "y": FL - 3, "x2": r1(F[0] + 60), "y2": FL - 3, "color": "red", "label": "f = μR",
                  "opacity": 0, "names": ["friction", "friction at the floor", "f"]},
                 {"id": "S", "type": "arrow", "x": WX, "y": r1(T[1] + 4), "x2": WX - 70, "y2": r1(T[1] + 4), "color": "teal", "label": "S",
                  "opacity": 0, "names": ["reaction of the wall", "S", "wall's push", "normal reaction of the wall"]}]
        if wall_rough:
            objs.append({"id": "f2", "type": "arrow", "x": WX - 8, "y": r1(T[1]), "x2": WX - 8, "y2": r1(T[1] - 55), "color": "red", "label": "μ′S",
                         "opacity": 0, "names": ["friction at the wall"]})
        st = [{"say": f"A uniform ladder{' ' + fmt(L) + ' ' + un + ' long' if L else ''} rests with its foot A on the rough floor and its top B against "
                      f"the {'rough' if wall_rough else 'smooth'} wall, at angle theta to the floor.", "show": "railA"},
              {"say": "Its weight W acts at the middle, G, because the ladder is uniform.", "show": "W", "set": [{"id": "W", "opacity": 1}]},
              {"say": "The floor pushes up with the normal reaction R.", "show": "R1", "set": [{"id": "R1", "opacity": 1}]},
              {"say": "The wall pushes the ladder away from it with S" + (", and friction at the wall acts upward" if wall_rough else
                      "; a smooth wall gives no friction") + ".", "show": "S", "set": [{"id": "S", "opacity": 1}] + ([{"id": "f2", "opacity": 1}] if wall_rough else [])},
              {"say": "The foot tends to slide away from the wall, so friction at the floor points towards the wall. On the point of slipping it is "
                      "limiting: f equals mu R.", "show": "f1", "set": [{"id": "f1", "opacity": 1}]},
              {"say": ("Resolving: vertically R equals W, horizontally f equals S." if not wall_rough else
                       "Resolving: vertically R plus mu prime S equals W, horizontally mu R equals S."), "show": "L1"},
              {"say": "Take moments about the foot A, so R and f drop out: S times L sine theta equals W times L over two cos theta.", "show": "L2"},
              {"say": (f"So tan theta equals one over two mu" if not wall_rough else "So tan theta equals one minus mu mu prime, over two mu") +
                      (f", which gives theta equals {fmt(thmin)} degrees: the least angle at which the ladder can stand." if mu1 is not None else
                       f". At theta equals {fmt(th)} degrees, mu must be at least {fmt(need_mu)}."), "show": "ang"}]
        board = (["R = W,\\quad f = S" if not wall_rough else "R + \\mu' S = W,\\quad \\mu R = S",
                  "S\\,L\\sin\\theta = W\\,\\tfrac{L}{2}\\cos\\theta"] +
                 (["\\tan\\theta = \\dfrac{1}{2\\mu}" if not wall_rough else "\\tan\\theta = \\dfrac{1-\\mu\\mu'}{2\\mu}"]))
        if mu1 is not None:
            board.append((f"\\tan\\theta_{{min}} = \\dfrac{{1}}{{2\\times{fmt(mu1)}}}" if not wall_rough else
                          f"\\tan\\theta_{{min}} = \\dfrac{{1-{fmt(mu1)}\\times{fmt(mu2)}}}{{2\\times{fmt(mu1)}}}") + f" \\Rightarrow \\theta_{{min}} = {fmt(thmin)}^\\circ")
            ans = f"θ_min = {fmt(thmin)}° (tan θ = {'1/(2μ)' if not wall_rough else '(1 − μμ′)/(2μ)'})"
            if th: ans += f"; at {fmt(th)}° the ladder {'stays in equilibrium' if th >= thmin - 1e-9 else 'slips'}"
        else:
            board.append(f"\\mu_{{min}} = \\dfrac{{1}}{{2\\tan {fmt(th)}^\\circ}} = {fmt(need_mu)}")
            ans = f"μ_min = 1/(2 tan θ) = {fmt(need_mu)}"
        if mass: board.insert(0, f"W = mg = {fmt(mass)}\\times 9.8 = {fmt(mass * 9.8)}\\,\\text{{N}}")
        explain = ("**Given:** a uniform ladder, rough floor" + (f" (μ = {fmt(mu1)})" if mu1 is not None else "") +
                   (f", rough wall (μ′ = {fmt(mu2)})" if wall_rough else ", smooth wall") + (f", angle {fmt(th)}°" if th else "") + ".\n\n"
                   "**Step 1 — Forces:** weight W at the middle, R and friction f at the floor (towards the wall), S from the wall.\n\n"
                   "**Step 2 — Resolve:**\n\n$$" + board[1 if mass else 0] + "$$\n\n"
                   "**Step 3 — Moments about the foot:**\n\n$$S\\,L\\sin\\theta = W\\,\\tfrac{L}{2}\\cos\\theta$$\n\n"
                   "**Step 4 — Limiting friction gives:**\n\n$$" + board[-1] + "$$\n\n**Answer:** " + ans + ".")
        return pack("Ladder against a wall — limiting friction", objs, st, board, ans, explain, ans, "uniform ladder about to slip")

    # ---------- 3. heights and distances (trigonometry), with an optional slip to a second position ----------
    known = {k: v for k, v in (("L", L), ("d", d), ("h", h), ("th", th)) if v}
    if len(known) < 2: return None
    try:
        if L and th: d, h = L * math.cos(math.radians(th)), L * math.sin(math.radians(th))
        elif L and d and d < L: h = math.sqrt(L * L - d * d); th = math.degrees(math.acos(d / L))
        elif L and h and h < L: d = math.sqrt(L * L - h * h); th = math.degrees(math.asin(h / L))
        elif d and h: L = math.hypot(d, h); th = math.degrees(math.atan2(h, d))
        elif th and d: L = d / math.cos(math.radians(th)); h = d * math.tan(math.radians(th))
        elif th and h: L = h / math.sin(math.radians(th)); d = h / math.tan(math.radians(th))
        else: return None
    except Exception: return None
    find_ = [w for w, rx in (("h", r"\b(height|how high|reach)"), ("d", r"\b(distance|how far|foot)"), ("L", r"\b(length|how long)"),
                             ("th", r"\b(angle|inclination)")) if re.search(rx, q, re.I) and w not in known] or [w for w in ("h", "d", "L", "th") if w not in known][:1]
    # a slip: "the top slides down 1 m" / "the foot slides 2 m further"
    st_top, _ = _lad_find([r"top\s+(?:of\s+(?:the\s+)?ladder\s+)?(?:slides?|slips?|moves?|comes?)\s+down\s+(?:by\s+|through\s+)?" + N + U], q)
    st_foot, _ = _lad_find([r"foot\s+(?:of\s+(?:the\s+)?ladder\s+)?(?:slides?|slips?|moves?|is pulled)\s+(?:away|out|further|back)?\s*(?:from the wall\s*)?(?:by\s+|through\s+)?" + N + U], q)
    pos2 = None
    if st_top and st_top < h: h2 = h - st_top; d2 = math.sqrt(L * L - h2 * h2); pos2 = (d2, h2, "top", st_top, d2 - d)
    elif st_foot and d + st_foot < L: d2 = d + st_foot; h2 = math.sqrt(L * L - d2 * d2); pos2 = (d2, h2, "foot", st_foot, h - h2)
    s = layout([(d, h)] + ([pos2[:2]] if pos2 else []))
    g = geo(d, h, s)
    lab = lambda k, v: (f"{fmt(v)}°" if k == "th" else f"{fmt(v)} {unit}")
    objs = base_objs(g, d, h, L, th, {"d": f"AC = {lab('d', d)}", "h": f"BC = {lab('h', h)}", "L": f"AB = {lab('L', L)}"})
    nm = {"L": "the ladder's length AB", "d": "the distance of its foot from the wall, AC", "h": "the height it reaches, BC", "th": "the angle theta with the ground"}
    say_val = lambda k, v: f"{fmt(v)} degrees" if k == "th" else f"{fmt(v)} {un}"
    gv = ", ".join(f"{nm[k]} is {say_val(k, known[k])}" for k in ("L", "d", "h", "th") if k in known)
    st = [{"say": f"The ladder AB leans against the wall: its foot A stands on the ground and its top B touches the wall. The wall is vertical, "
                  "so angle C is a right angle and ABC is a right triangle.", "show": "C"},
          {"say": f"We are given that {gv}.", "show": "ang" if "th" in known else "railA",
           "set": [{"id": "hdim", "opacity": 1}] if "h" in known else [{"id": "ddim", "opacity": 1}] if "d" in known else []}]
    board = []
    k_ = tuple(sorted(known))
    if "th" in known and "L" in known:
        board = [f"\\sin\\theta = \\dfrac{{BC}}{{AB}} \\Rightarrow BC = {fmt(L)}\\sin {fmt(th)}^\\circ = {fmt(h)}",
                 f"\\cos\\theta = \\dfrac{{AC}}{{AB}} \\Rightarrow AC = {fmt(L)}\\cos {fmt(th)}^\\circ = {fmt(d)}"]
        st += [{"say": f"Sine theta is the opposite side over the hypotenuse, so the height BC is {fmt(L)} times sine {fmt(th)} degrees, which is {fmt(h)} {un}.",
                "show": "hdim", "set": [{"id": "hdim", "opacity": 1}, {"id": "hlab", "opacity": 1}]},
               {"say": f"Cos theta is the adjacent side over the hypotenuse, so the foot is {fmt(L)} times cos {fmt(th)} degrees, which is {fmt(d)} {un} from the wall.",
                "show": "ddim", "set": [{"id": "ddim", "opacity": 1}, {"id": "dlab", "opacity": 1}]}]
    elif "th" in known:
        side, sv = ("d", d) if "d" in known else ("h", h)
        board = ([f"\\tan\\theta = \\dfrac{{BC}}{{AC}} \\Rightarrow BC = {fmt(d)}\\tan {fmt(th)}^\\circ = {fmt(h)}",
                  f"\\cos\\theta = \\dfrac{{AC}}{{AB}} \\Rightarrow AB = \\dfrac{{{fmt(d)}}}{{\\cos {fmt(th)}^\\circ}} = {fmt(L)}"] if side == "d" else
                 [f"\\sin\\theta = \\dfrac{{BC}}{{AB}} \\Rightarrow AB = \\dfrac{{{fmt(h)}}}{{\\sin {fmt(th)}^\\circ}} = {fmt(L)}",
                  f"\\tan\\theta = \\dfrac{{BC}}{{AC}} \\Rightarrow AC = \\dfrac{{{fmt(h)}}}{{\\tan {fmt(th)}^\\circ}} = {fmt(d)}"])
        st += [{"say": (f"Tan theta is the height over the base, so BC is {fmt(d)} times tan {fmt(th)} degrees, which is {fmt(h)} {un}." if side == "d" else
                        f"Sine theta is the height over the ladder, so the ladder AB is {fmt(h)} divided by sine {fmt(th)} degrees, which is {fmt(L)} {un}."),
                "show": "hdim" if side == "d" else "railA", "set": [{"id": "hdim", "opacity": 1}, {"id": "hlab", "opacity": 1}]},
               {"say": (f"And the ladder's length is {fmt(d)} divided by cos {fmt(th)} degrees, which is {fmt(L)} {un}." if side == "d" else
                        f"And the foot is {fmt(h)} divided by tan {fmt(th)} degrees, which is {fmt(d)} {un} from the wall."),
                "show": "railA" if side == "d" else "ddim", "set": [{"id": "ddim", "opacity": 1}, {"id": "dlab", "opacity": 1}]}]
    else:
        board = ["AB^2 = AC^2 + BC^2"]
        if "L" not in known:
            board.append(f"AB = \\sqrt{{{fmt(d)}^2 + {fmt(h)}^2}} = {fmt(L)}")
            st.append({"say": f"By Pythagoras, the ladder squared equals the base squared plus the height squared, so the ladder is the square root of "
                              f"{fmt(d)} squared plus {fmt(h)} squared, which is {fmt(L)} {un}.", "show": "railA",
                       "set": [{"id": "hlab", "opacity": 1}, {"id": "dlab", "opacity": 1}, {"id": "hdim", "opacity": 1}, {"id": "ddim", "opacity": 1}]})
        elif "h" not in known:
            board.append(f"BC = \\sqrt{{{fmt(L)}^2 - {fmt(d)}^2}} = {fmt(h)}")
            st.append({"say": f"By Pythagoras, the height squared equals the ladder squared minus the base squared, so BC is the square root of "
                              f"{fmt(L)} squared minus {fmt(d)} squared, which is {fmt(h)} {un}.", "show": "hdim",
                       "set": [{"id": "hdim", "opacity": 1}, {"id": "hlab", "opacity": 1}, {"id": "dlab", "opacity": 1}]})
        else:
            board.append(f"AC = \\sqrt{{{fmt(L)}^2 - {fmt(h)}^2}} = {fmt(d)}")
            st.append({"say": f"By Pythagoras, the base squared equals the ladder squared minus the height squared, so AC is the square root of "
                              f"{fmt(L)} squared minus {fmt(h)} squared, which is {fmt(d)} {un}.", "show": "ddim",
                       "set": [{"id": "ddim", "opacity": 1}, {"id": "dlab", "opacity": 1}, {"id": "hlab", "opacity": 1}]})
        board.append(f"\\cos\\theta = \\dfrac{{AC}}{{AB}} = \\dfrac{{{fmt(d)}}}{{{fmt(L)}}} \\Rightarrow \\theta = {fmt(th)}^\\circ")
        st.append({"say": f"The angle with the ground: cos theta is {fmt(d)} over {fmt(L)}, so theta is {fmt(th)} degrees.", "show": "ang"})
    ans_parts = {"h": f"height BC = {lab('h', h)}", "d": f"distance AC = {lab('d', d)}", "L": f"ladder AB = {lab('L', L)}", "th": f"angle θ = {lab('th', th)}"}
    ans = "; ".join(ans_parts[k] for k in find_) or ans_parts["h"]
    if pos2:
        d2, h2, who, by, other = pos2; g2 = geo(d2, h2, s)
        board.append((f"BC' = {fmt(h)} - {fmt(by)} = {fmt(h2)},\\; AC' = \\sqrt{{{fmt(L)}^2 - {fmt(h2)}^2}} = {fmt(d2)}" if who == "top" else
                       f"AC' = {fmt(d)} + {fmt(by)} = {fmt(d2)},\\; BC' = \\sqrt{{{fmt(L)}^2 - {fmt(d2)}^2}} = {fmt(h2)}"))
        st.append({"say": (f"Now the top slips down {fmt(by)} {un}. The ladder's length does not change, so the new height is {fmt(h2)} {un} "
                           f"and by Pythagoras the foot is now {fmt(d2)} {un} from the wall: it has moved out by {fmt(other)} {un}." if who == "top" else
                           f"Now the foot slides {fmt(by)} {un} further out. The ladder's length does not change, so the foot is {fmt(d2)} {un} away "
                           f"and by Pythagoras the top is now {fmt(h2)} {un} high: it has slid down {fmt(other)} {un}."),
                   "show": "A" if who == "top" else "B",
                   "set": ladder_set(g2, d2, h2) + [{"id": "dlab", "text": f"AC = {lab('d', d2)}"}, {"id": "hlab", "text": f"BC = {lab('h', h2)}"}]})
        ans += (f"; after the top slips {fmt(by)} {unit} the foot moves out {fmt(other)} {unit}" if who == "top" else
                f"; after the foot slides {fmt(by)} {unit} the top slides down {fmt(other)} {unit}")
    st.append({"say": "So, " + ans.replace("θ", "theta").replace("°", " degrees").replace(";", ",") + ".", "show": ""})
    explain = ("**Given:** " + ", ".join(ans_parts[k].split(" = ")[0] + " = " + lab(k, known[k]) for k in ("L", "d", "h", "th") if k in known) +
               ".\n\n**To find:** " + ", ".join(ans_parts[k].split(" = ")[0] for k in find_) + ".\n\n"
               "**Step 1 — The right triangle:** the wall is vertical, so ABC has a right angle at C (AB = ladder, AC = base, BC = height).\n\n" +
               "\n\n".join(f"**Step {i+2}:**\n\n$${b}$$" for i, b in enumerate(board)) + "\n\n**Answer:** " + ans + ".")
    return pack("Ladder against a wall", objs, st, board, ans, explain, ans, "ladder against a wall — a right triangle")

# ── PLANES OF SYMMETRY of solids — drawn exactly in 3D: the solid see-through, each plane appearing in turn ──
_SYM_RE = re.compile(r"\b(planes? of (reflection(al)? )?symmetry|symmetry planes?|mirror planes?|planes? of reflection|reflection(al)? symmetry)\b", re.I)
_SYM_SOLIDS = [("cube", r"\bcubes?\b"), ("square_pyramid", r"\b(square|regular) (based |base )?pyramid|\bpyramid\b"),
               ("tri_prism", r"\b(triangular|equilateral) prism|\bprism\b"), ("tetrahedron", r"\btetrahedr\w*"),
               ("square_cuboid", r"\bcuboid\b.{0,40}\bsquare (base|ends?|faces?)|\bsquare (base|ended)\b.{0,20}\bcuboid|square prism"),
               ("cuboid", r"\b(cuboids?|rectangular (box|prism|parallelepiped|block)|brick|match ?box)\b"),
               ("cylinder", r"\bcylinders?\b"), ("cone", r"\bcones?\b"), ("sphere", r"\b(spheres?|ball)\b")]

# ── planes of symmetry of small molecules: atoms and bonds in 3D, each mirror plane (σ) appearing in turn ──
_SYM_MOLS = [("tetra", r"\b(CH4|CCl4|CF4|SiH4|SiCl4|CBr4|NH4\+?|methane|carbon tetrachloride)\b"),
             ("pyramidal", r"\b(NH3|PH3|NF3|NCl3|PCl3|AsH3|ammonia)\b"),
             ("planar3", r"\b(BF3|BCl3|BH3|SO3|AlCl3|boron trifluoride)\b"),
             ("bent", r"\b(H2O|H2S|OF2|SCl2|water)\b")]

def _mol_symmetry(q: str) -> dict | None:
    hit = None
    for k, rx in _SYM_MOLS:
        m_ = re.search(rx, q, re.I)
        if m_: hit = (k, m_); break
    if not hit: return None
    kind, mm = hit
    word = mm.group(1)
    names = {"methane": "CH4", "carbon tetrachloride": "CCl4", "ammonia": "NH3", "boron trifluoride": "BF3", "water": "H2O"}
    f = names.get(word.lower(), word.upper() if word.islower() else word)
    els = re.findall(r"([A-Z][a-z]?)(\d*)", f)
    centre = els[0][0]; outer = els[1][0] if len(els) > 1 else "H"
    if f in ("H2O", "H2S"): centre, outer = f[2] if f == "H2S" else "O", "H"
    sub = lambda s: s.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    pretty = sub(f).replace("+", "⁺")
    R = 1.35
    objs = [{"id": "A0", "type": "atom", "c": [0, 0, 0], "el": centre, "r": .48, "names": [centre, "central atom"]}]
    pts = []
    if kind == "tetra":
        pts = [[R * x / math.sqrt(3) for x in v] for v in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]
        shape, angle = "tetrahedral", "109.5°"
    elif kind == "pyramidal":
        th = math.radians(68)
        pts = [[R * math.sin(th) * math.cos(math.radians(90 + 120 * i)), R * math.sin(th) * math.sin(math.radians(90 + 120 * i)), -R * math.cos(th)] for i in range(3)]
        objs.append({"id": "lp", "type": "sphere", "c": [0, 0, .75], "r": .32, "color": "pink", "opacity": .6, "names": ["lone pair"]})
        shape, angle = "trigonal pyramidal", "107°" if f == "NH3" else "about 100°"
    elif kind == "planar3":
        pts = [[R * math.cos(math.radians(90 + 120 * i)), R * math.sin(math.radians(90 + 120 * i)), 0] for i in range(3)]
        shape, angle = "trigonal planar", "120°"
    else:
        a = math.radians(104.5 / 2)
        pts = [[R * math.sin(a), 0, -R * math.cos(a)], [-R * math.sin(a), 0, -R * math.cos(a)]]
        objs.append({"id": "lp", "type": "sphere", "c": [0, 0, .7], "r": .3, "color": "pink", "opacity": .55, "names": ["lone pairs"]})
        shape, angle = "bent", "104.5°" if f == "H2O" else "about 92°"
    for i, p_ in enumerate(pts):
        objs.append({"id": f"B{i+1}", "type": "atom", "c": [round(x, 4) for x in p_], "el": outer, "r": .3 if outer == "H" else .42,
                     "label": f"{outer}{i+1}", "names": [f"{outer}{i+1}", outer, f"{outer} atom"]})
        objs.append({"id": f"k{i+1}", "type": "bond", "a": [0, 0, 0], "b": [round(x, 4) for x in p_], "order": 1})
    cross = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    def unit(v):
        L_ = math.sqrt(sum(x * x for x in v)) or 1; return [round(x / L_, 5) for x in v]
    cols = ["blue", "orange", "purple", "green", "red", "teal"]
    planes, groups = [], []
    if kind == "tetra":
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for k, (i, j) in enumerate(pairs):                  # σd: contains the centre and two outer atoms
            planes.append({"id": f"s{k+1}", "type": "plane", "normal": unit(cross(pts[i], pts[j])), "c": [0, 0, 0], "w": 3.6, "color": cols[k], "opacity": 0})
        o_ = outer
        groups = [(["s1"], f"This plane contains the {centre} atom and two of the {o_} atoms. The other two {o_} atoms sit on opposite sides, as exact mirror images. So it is a plane of symmetry, called a sigma d plane."),
                  (["s1", "s2", "s3"], f"Every pair of {o_} atoms gives one such plane. Here are three of them."),
                  ([p["id"] for p in planes], f"Four {o_} atoms can be paired in four choose two, that is six ways. So {pretty} has six planes of symmetry, all passing through the {centre} atom.")]
        ans = f"{pretty} (tetrahedral) has 6 planes of symmetry (σd) — each contains the {centre} atom and two {outer} atoms."
        board = [r"\text{each plane} \supset " + centre + r" + 2\ " + outer, r"\binom{4}{2} = 6", r"\text{planes of symmetry} = 6\ (\sigma_d)"]
    elif kind in ("pyramidal", "bent", "planar3"):
        vert = [{"id": f"s{i+1}", "type": "plane", "normal": unit(cross(pts[i], [0, 0, 1])), "c": [0, 0, 0], "w": 3.4, "color": cols[i], "opacity": 0}
                for i in range(len(pts))] if kind != "bent" else \
               [{"id": "s1", "type": "plane", "normal": [0, 1, 0], "c": [0, 0, 0], "w": 3.4, "color": "blue", "opacity": 0},
                {"id": "s2", "type": "plane", "normal": [1, 0, 0], "c": [0, 0, 0], "w": 3.4, "color": "orange", "opacity": 0}]
        planes = vert
        if kind == "pyramidal":
            groups = [(["s1"], f"This vertical plane contains the {centre} atom, the lone pair and one {outer} atom. The other two {outer} atoms are mirror images across it."),
                      (["s1", "s2", "s3"], f"There is one such plane through each {centre}–{outer} bond: three planes of symmetry."),
                      (["s1", "s2", "s3"], f"There is no horizontal plane: the lone pair is on top and the {outer} atoms below, so top and bottom are not mirror images.")]
            ans = f"{pretty} (trigonal pyramidal) has 3 planes of symmetry (σv), each through the {centre} atom, the lone pair and one {outer} atom."
            board = [r"\text{one plane per } " + centre + "-" + outer + r"\text{ bond}", r"\text{no horizontal plane (lone pair)}", r"\text{planes of symmetry} = 3\ (\sigma_v)"]
        elif kind == "planar3":
            planes.append({"id": "sh", "type": "plane", "normal": [0, 0, 1], "c": [0, 0, 0], "w": 3.6, "color": "red", "opacity": 0})
            groups = [(["sh"], "First, the plane of the molecule itself: all four atoms lie in it, so it reflects the molecule onto itself. This is the horizontal plane, sigma h."),
                      (["s1"], f"Next, a vertical plane through one {centre}–{outer} bond, which swaps the other two {outer} atoms."),
                      (["sh", "s1", "s2", "s3"], f"There are three such vertical planes, one per bond, plus the molecular plane: four planes of symmetry.")]
            ans = f"{pretty} (trigonal planar) has 4 planes of symmetry: the molecular plane (σh) and 3 vertical planes (σv)."
            board = [r"\sigma_h:\ \text{the molecular plane} = 1", r"\sigma_v:\ \text{one per bond} = 3", r"\text{total} = 4"]
        else:
            groups = [(["s1"], f"The plane of the molecule contains all three atoms, so it reflects {pretty} onto itself."),
                      (["s2"], f"The second plane is perpendicular to it and passes through the {centre} atom, cutting the H–{centre}–H angle in half: it swaps the two {outer} atoms."),
                      (["s1", "s2"], f"So {pretty} has two planes of symmetry, both containing the {centre} atom.")]
            ans = f"{pretty} (bent) has 2 planes of symmetry (σv): the molecular plane and the plane bisecting the H–{centre}–H angle."
            board = [r"\sigma_v:\ \text{molecular plane}", r"\sigma_v':\ \text{bisects the bond angle}", r"\text{total} = 2"]
    if _SEP_RE.search(q):                                  # "show each plane separately": one plane per step, then all together
        X = lambda i: f"{outer}{i + 1}"
        if kind == "tetra":
            ind = [(f"s{k+1}", f"it contains {centre}, {X(i)} and {X(j)}. {X(*[x for x in range(4) if x not in (i, j)][:1])} and "
                               f"{X([x for x in range(4) if x not in (i, j)][1])} lie on opposite sides of it, as mirror images.")
                   for k, (i, j) in enumerate([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])]
        elif kind == "pyramidal":
            ind = [(f"s{i+1}", f"it contains {centre}, the lone pair and {X(i)}; {X((i+1) % 3)} and {X((i+2) % 3)} are mirror images across it.")
                   for i in range(3)]
        elif kind == "planar3":
            ind = [("sh", f"the plane of the molecule itself: {centre} and all three {outer} atoms lie in it.")] + \
                  [(f"s{i+1}", f"it is perpendicular to the molecule and contains the {centre}–{X(i)} bond; it swaps {X((i+1) % 3)} and {X((i+2) % 3)}.")
                   for i in range(3)]
        else:
            ind = [("s1", f"the plane of the molecule: {centre}, {X(0)} and {X(1)} all lie in it."),
                   ("s2", f"perpendicular to the molecule, through {centre}, cutting the bond angle in half; it swaps {X(0)} and {X(1)}.")]
        n_ = len(ind)
        groups = [([pid], f"Plane {k+1} of {n_}: {txt}") for k, (pid, txt) in enumerate(ind)] + \
                 [([pid for pid, _ in ind], f"Here are all {n_} planes of symmetry of {pretty} together.")]
    objs += planes
    allp = [p["id"] for p in planes]
    steps = [{"say": f"Here is {pretty}. It is {shape}, with bond angle {angle}. A plane of symmetry divides the molecule so that one half is the exact mirror image of the other.",
              "show": "A0", "sim": {"set": [{"id": "camera", "yaw": -30, "pitch": 18}]}}]
    yaw = -30
    for i, (ids, say) in enumerate(groups):
        yaw += 45
        steps.append({"say": say, "show": ids[-1], "sim": {"set": [{"id": p, "opacity": .5 if p in ids else 0} for p in allp] +
                                                              [{"id": "camera", "yaw": yaw, "pitch": 26 if i % 2 else 12}]}})
    steps.append({"say": "Final answer: " + ans.replace("σd", "sigma d").replace("σv", "sigma v").replace("σh", "sigma h"), "show": "",
                  "sim": {"set": [{"id": "camera", "yaw": yaw + 40, "pitch": 22}]}})
    s3 = sanitize_scene3d({"scene3d": {"objects": objs, "camera": {"yaw": -30, "pitch": 18, "zoom": 1.1, "spin": 0}, "read": f"planes of symmetry of {pretty}"}})
    if not s3: return None
    ok = {o["id"] for o in s3["objects"]}
    for st in steps: st["sim"] = {"set": _s3_set(st["sim"]["set"], ok)}
    explain = (f"**Given:** {pretty}, a {shape} molecule (bond angle {angle}).\n\n**To find:** its planes of symmetry.\n\n"
               "**Idea:** a plane of symmetry (σ) reflects every atom onto an identical atom.\n\n" +
               "\n\n".join(f"**Step {i+1}:** {s_}" for i, (_, s_) in enumerate(groups)) + "\n\n**Answer:** " + ans)
    return {"title": f"Planes of symmetry of {pretty}", "kind": "sim", "board": board, "steps": steps, "answer": ans, "explain": explain,
            "sim": {"model": "scene3d", "params": s3, "vectors": [], "facts": ans}}

_SEP_RE = re.compile(r"\b(individual\w*|separate\w*|seperat\w*|seprat\w*|one (by|at a) (one|time)|each (plane|one|of them)|singly|one after (another|the other)|"
                     r"apart|isolat\w*)\b", re.I)
_POS_RE = re.compile(r"\b(pos|p\.o\.s)\b", re.I)                        # "pos of ch4": planes of symmetry

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
#  SYMMETRY OF ANY MOLECULE OR SOLID — nothing pre-drawn: real 3D coordinates in, every mirror plane and the centre
#  of symmetry FOUND by testing (reflect / invert every atom and check an identical atom is there), then animated.
#  Coordinates: VSEPR (one central atom: SF6, XeF4, NH4⁺ …) → RDKit 3D (if installed) → PubChem 3D → the AI's own.
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
_COV_R = {"H": .31, "Be": .96, "B": .84, "C": .76, "N": .71, "O": .66, "F": .57, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05,
          "Cl": 1.02, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16, "Sn": 1.39, "Sb": 1.39, "Te": 1.38,
          "I": 1.39, "Xe": 1.40, "Rn": 1.50}
_VAL_E = {"H": 1, "Be": 2, "B": 3, "Al": 3, "Ga": 3, "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "N": 5, "P": 5, "As": 5, "Sb": 5,
          "O": 6, "S": 6, "Se": 6, "Te": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7, "Kr": 8, "Xe": 8, "Rn": 8}
_LIG_E = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "O": 2, "S": 2, "Se": 2, "N": 3}    # electrons the central atom gives each bond
_ENEG = {"H": 2.2, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98, "Al": 1.61, "Si": 1.9, "P": 2.19, "S": 2.58,
         "Cl": 3.16, "Ga": 1.81, "Ge": 2.01, "As": 2.18, "Se": 2.55, "Br": 2.96, "Kr": 3.0, "Sn": 1.96, "Sb": 2.05, "Te": 2.1,
         "I": 2.66, "Xe": 2.6, "Rn": 2.2}
_VSEPR_SHAPE = {(2, 0): "linear", (3, 0): "trigonal planar", (3, 1): "bent", (4, 0): "tetrahedral", (4, 1): "trigonal pyramidal",
                (4, 2): "bent", (5, 0): "trigonal bipyramidal", (5, 1): "see-saw", (5, 2): "T-shaped", (5, 3): "linear",
                (6, 0): "octahedral", (6, 1): "square pyramidal", (6, 2): "square planar", (7, 0): "pentagonal bipyramidal",
                (7, 1): "pentagonal pyramidal", (7, 2): "pentagonal planar"}

def _v_add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def _v_sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def _v_mul(a, k): return [a[0] * k, a[1] * k, a[2] * k]
def _v_dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _v_cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def _v_len(a): return math.sqrt(_v_dot(a, a))
def _v_unit(a):
    L = _v_len(a)
    return [a[0] / L, a[1] / L, a[2] / L] if L > 1e-9 else None

def _sym_formula_charge(text: str):
    """'SO4^2-', 'NH4+', 'XeF4', 'SO4 2-' → ('SO4', -2) etc."""
    m = re.match(r"^\s*((?:[A-Z][a-z]?\d{0,2})+)\s*(?:\^?\(?\s*(\d?)\s*([+\-−])\s*\)?)?\s*$", text or "")
    if not m: return None, 0
    q = 0
    if m.group(3): q = (int(m.group(2) or 1)) * (1 if m.group(3) == "+" else -1)
    return m.group(1), q

def _vsepr_geom(formula: str, charge: int = 0):
    """AXnEm species — one central atom with every other atom bonded to it — at their ideal VSEPR positions."""
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula or "")
    cnt = OrderedDict()
    for e, n in parts: cnt[e] = cnt.get(e, 0) + int(n or 1)
    if not cnt or any(e not in _VAL_E for e in cnt): return None
    tot = sum(cnt.values())
    if tot == 2:                                                      # diatomic: HCl, N2, CO …
        e = list(cnt.elements()) if hasattr(cnt, "elements") else [x for x, n in cnt.items() for _ in range(n)]
        a, b = e[0], e[-1]; d = _COV_R.get(a, 1) + _COV_R.get(b, 1)
        return {"atoms": [(a, [0, 0, d / 2]), (b, [0, 0, -d / 2])], "bonds": [(0, 1, 1)], "lps": [], "shape": "linear"}
    cands = [e for e, n in cnt.items() if n == 1 and e != "H"]
    if not cands and len(cnt) == 1 and 3 <= tot <= 4: cands = list(cnt)          # O₃, I₃⁻, N₃⁻: one of them is the centre
    if not cands or tot > 8: return None
    A = min(cands, key=lambda e: _ENEG.get(e, 3))
    ligs = [e for e, n in cnt.items() for _ in range(n)]
    ligs.remove(A)
    if any(l not in _LIG_E for l in ligs): return None
    n = len(ligs)
    lp = max(0, _VAL_E[A] - charge - sum(_LIG_E[l] for l in ligs)) // 2
    if A == "H": return None
    sn = min(7, n + lp); lp = sn - n
    if sn < 2 or (sn, lp) not in _VSEPR_SHAPE: return None
    s3, r2 = math.sqrt(3), math.sqrt(.5)
    eq = lambda k, z=0: [[math.cos(2 * math.pi * i / k + math.pi / 2), math.sin(2 * math.pi * i / k + math.pi / 2), z] for i in range(k)]
    T = {2: [[0, 0, 1], [0, 0, -1]], 3: eq(3), 4: [[0, 0, 1], [2 * math.sqrt(2) / 3, 0, -1 / 3], [-math.sqrt(2) / 3, math.sqrt(6) / 3, -1 / 3], [-math.sqrt(2) / 3, -math.sqrt(6) / 3, -1 / 3]],
         5: eq(3) + [[0, 0, 1], [0, 0, -1]], 6: [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
         7: [[0, 0, 1], [0, 0, -1]] + eq(5)}[sn]
    # lone pairs: equatorial in a trigonal bipyramid, trans (top and bottom) in an octahedron, on top otherwise
    lp_pos = {5: [0, 1, 2], 6: [0, 1], 7: [0, 1]}.get(sn, list(range(len(T))))[:lp]
    free = [i for i in range(len(T)) if i not in lp_pos]
    # like ligands opposite each other (trans-SF4Cl2-type), the most electronegative ones axial in a trigonal bipyramid
    ligs.sort(key=lambda e: (-ligs.count(e), -_ENEG.get(e, 0), e))
    if sn == 5:
        axial = [i for i in free if i in (3, 4)]; equat = [i for i in free if i not in (3, 4)]
        by = sorted(ligs, key=lambda e: -_ENEG.get(e, 0))
        order = axial + equat; ligs = by
        free = order
    elif sn == 6:
        pairs = [(0, 1), (2, 3), (4, 5)]
        free = [i for p in pairs for i in p if i in free]
    atoms = [(A, [0.0, 0.0, 0.0])]
    for l, i in zip(ligs, free):
        d = _COV_R.get(A, 1) + _COV_R.get(l, .7) - (.12 if _LIG_E[l] >= 2 and A not in ("H",) else 0)
        atoms.append((l, _v_mul(T[i], d)))
    bonds = [(0, i, 2 if _LIG_E[atoms[i][0]] == 2 and _VAL_E[A] >= 4 else 1) for i in range(1, len(atoms))]
    lps = [_v_mul(T[i], .85) for i in lp_pos]
    return {"atoms": atoms, "bonds": bonds, "lps": lps, "shape": _VSEPR_SHAPE[(sn, lp)], "central": A}

def _rdkit_geom(smiles: str, optical: bool = False):
    """A real 3D structure from RDKit (if it is installed): several conformers, the most stable one kept.
    For optical activity the most SYMMETRIC low-energy conformer is kept (a meso compound shows its plane / centre),
    with the stereocentres and the mirror-image test (is the mirror image the same molecule?)."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception:
        return None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None: return None
        m = Chem.AddHs(m)
        if m.GetNumAtoms() > 60 or m.GetNumAtoms() < 1: return None
        star = _star_vsepr(m)
        if star: return star
        ps = AllChem.ETKDGv3(); ps.randomSeed = 11
        cids = list(AllChem.EmbedMultipleConfs(m, numConfs=30 if optical else 12, params=ps))
        if not cids: return None
        al = m.GetSubstructMatches(Chem.MolFromSmarts("[#6]=[#6;X2]=[#6]"))
        try:
            res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        except Exception:
            res = AllChem.UFFOptimizeMoleculeConfs(m, maxIters=2000)
        en = [(r[1] if r and r[0] == 0 else (r[1] if r else 0)) for r in res] if res else [0] * len(cids)
        if al:                      # allenes (C=C=C): force fields flatten them, but the two ends are really at 90° — the twist that
            try:                    # makes 1,3-disubstituted allenes chiral. Re-polish each shape with that twist held.
                from rdkit.Chem import rdForceFieldHelpers as _FH
                props = AllChem.MMFFGetMoleculeProperties(m)
                for k, cid in enumerate(cids):
                    ff = AllChem.MMFFGetMoleculeForceField(m, props, confId=cid) if props else AllChem.UFFGetMoleculeForceField(m, confId=cid)
                    for a_, b_, c_ in al:
                        xa = [n.GetIdx() for n in m.GetAtomWithIdx(a_).GetNeighbors() if n.GetIdx() != b_]
                        xc = [n.GetIdx() for n in m.GetAtomWithIdx(c_).GetNeighbors() if n.GetIdx() != b_]
                        if xa and xc:
                            if props: ff.MMFFAddTorsionConstraint(xa[0], a_, c_, xc[0], False, 90.0, 90.0, 1e4)
                            else: ff.UFFAddTorsionConstraint(xa[0], a_, c_, xc[0], False, 90.0, 90.0, 1e4)
                    ff.Minimize(maxIts=2000)
                    if k < len(en): en[k] = ff.CalcEnergy()
            except Exception as e:
                print(f"[symmetry] allene: {e}")
        emin = min(en) if en else 0
        best = None
        for k, cid in enumerate(cids):
            conf = m.GetConformer(cid)
            atoms = [(a.GetSymbol(), list(conf.GetAtomPosition(a.GetIdx()))) for a in m.GetAtoms()]
            S_ = find_symmetry(atoms, .25) if len(atoms) <= 30 else {"planes": [], "centre": False}
            nsym = len(S_["planes"]) + (1 if S_["centre"] else 0)
            e_ = en[k] if k < len(en) else 0
            if optical: key = (0 if nsym and e_ - emin < 6 else 1, round(e_, 1) - 0.4 * nsym)
            else: key = (0, round(e_, 1) - 0.4 * nsym)        # most stable; a near-tie goes to the more symmetric one
            if best is None or key < best[0]: best = (key, atoms, cid)
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(round(b.GetBondTypeAsDouble())) or 1) for b in m.GetBonds()]
        out = {"atoms": best[1], "bonds": bonds, "lps": [], "shape": ""}
        try:                                                # stereocentres + "is the mirror image the same molecule?"
            Chem.AssignStereochemistryFrom3D(m, confId=best[2])
            cc = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
            out["chiral"] = [i for i, _ in cc]
            mir = Chem.Mol(m)
            for a in mir.GetAtoms():
                t = a.GetChiralTag()
                if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            out["mirror_same"] = Chem.MolToSmiles(Chem.RemoveHs(m)) == Chem.MolToSmiles(Chem.RemoveHs(mir))
        except Exception as e:
            print(f"[symmetry] stereo: {e}")
        return out
    except Exception as e:
        print(f"[symmetry] rdkit: {e}"); return None

def _star_vsepr(m):
    """RDKit molecule shaped like AXn (SF6, PCl5, NH4⁺): VSEPR places it exactly (force fields do not know hypervalent atoms)."""
    if m.GetNumAtoms() > 8: return None
    deg = [a.GetDegree() for a in m.GetAtoms()]
    c = [i for i, d in enumerate(deg) if d == m.GetNumAtoms() - 1]
    if m.GetNumAtoms() < 3 or not c or sum(deg) != 2 * (m.GetNumAtoms() - 1): return None
    f = "".join(a.GetSymbol() for a in m.GetAtoms())
    q = sum(a.GetFormalCharge() for a in m.GetAtoms())
    return _vsepr_geom(f, q)

def _sdf_geom(txt: str):
    lines = (txt or "").splitlines()
    if len(lines) < 5: return None
    try:
        na, nb = int(lines[3][:3]), int(lines[3][3:6])
        atoms = []
        for ln in lines[4:4 + na]:
            x, y, z, el = float(ln[0:10]), float(ln[10:20]), float(ln[20:30]), ln[31:34].strip()
            atoms.append((el, [x, y, z]))
        bonds = [(int(ln[0:3]) - 1, int(ln[3:6]) - 1, int(ln[6:9])) for ln in lines[4 + na:4 + na + nb]]
        if not atoms or all(abs(a[1][2]) < 1e-4 for a in atoms) and len(atoms) > 3: return None   # a flat 2D record, not 3D
        return {"atoms": atoms, "bonds": bonds, "lps": [], "shape": ""}
    except Exception:
        return None

_SYM_GEOM_CACHE: "OrderedDict[str, dict | None]" = OrderedDict()
def _pubchem_geom(name: str = "", smiles: str = ""):
    """PubChem's 3D conformer, by name or by SMILES (cached)."""
    key = (name or smiles).lower()[:80]
    if key in _SYM_GEOM_CACHE: return _SYM_GEOM_CACHE[key]
    g = None
    try:
        if smiles: url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/" + quote(smiles, safe="") + "/SDF?record_type=3d"
        else: url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(name) + "/SDF?record_type=3d"
        r = HTTP.get(url, timeout=6)
        if r.status_code == 200: g = _sdf_geom(r.text)
        if g and len(g["atoms"]) <= 8:                    # hypervalent / AXn species: VSEPR is exact
            c = [i for i in range(len(g["atoms"])) if sum(1 for b in g["bonds"] if i in b[:2]) == len(g["atoms"]) - 1]
            if c: g = _vsepr_geom("".join(a[0] for a in g["atoms"])) or g
    except Exception as e:
        print(f"[symmetry] pubchem: {e}")
    _SYM_GEOM_CACHE[key] = g
    while len(_SYM_GEOM_CACHE) > 200: _SYM_GEOM_CACHE.popitem(last=False)
    return g

def molecule_geometry(text: str, optical: bool = False):
    """Any molecule — a formula (SF6, XeF4, SO4^2-), a name (benzene, trans-2-butene) or a SMILES — as 3D atoms and bonds."""
    t = str(text or "").strip()
    if not t: return None
    f, q = _sym_formula_charge(t)
    if f:
        g = _vsepr_geom(f, q)
        if g: return g
    sm = t if (_smiles_ok(t) and not re.search(r"[a-z]{4,}", t)) else smiles_for(t)
    if sm:
        g = _rdkit_geom(sm, optical) or _pubchem_geom(smiles=sm)
        if g: return g
    if not f and re.search(r"[a-z]{3,}", t): return _pubchem_geom(name=t)
    return None

def _jacobi3(M):
    """Eigenvectors of a symmetric 3×3 matrix (principal axes)."""
    A = [r[:] for r in M]; V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for _ in range(40):
        p, q_ = max(((0, 1), (0, 2), (1, 2)), key=lambda t: abs(A[t[0]][t[1]]))
        if abs(A[p][q_]) < 1e-12: break
        th = .5 * math.atan2(2 * A[p][q_], A[q_][q_] - A[p][p]); c, s = math.cos(th), math.sin(th)
        for k in range(3):
            akp, akq = A[k][p], A[k][q_]; A[k][p], A[k][q_] = c * akp - s * akq, s * akp + c * akq
        for k in range(3):
            apk, aqk = A[p][k], A[q_][k]; A[p][k], A[q_][k] = c * apk - s * aqk, s * apk + c * aqk
        for k in range(3):
            vkp, vkq = V[k][p], V[k][q_]; V[k][p], V[k][q_] = c * vkp - s * vkq, s * vkp + c * vkq
    return [[V[0][i], V[1][i], V[2][i]] for i in range(3)], [A[i][i] for i in range(3)]

def find_symmetry(atoms, tol: float = .2):
    """Every mirror plane and the centre of symmetry of a set of atoms (element, [x, y, z]) — found by TESTING:
    a plane / the centre counts only if reflecting / inverting sends every atom onto an identical atom."""
    n = len(atoms)
    w = [ATW.get(a[0], 1.0) if a[0] in ATW else 1.0 for a in atoms]
    W = sum(w) or 1
    com = [sum(w[i] * atoms[i][1][k] for i in range(n)) / W for k in range(3)]
    R = [_v_sub(a[1], com) for a in atoms]
    E = [a[0] for a in atoms]
    by_el = {}
    for i, e in enumerate(E): by_el.setdefault(e, []).append(i)
    def image(T):
        """the atom each atom lands on, or None at the first atom with no identical partner there"""
        out = []
        for i in range(n):
            p = T(R[i]); best, bd = None, tol
            for j in by_el[E[i]]:
                d = _v_len(_v_sub(p, R[j]))
                if d < bd: best, bd = j, d
            if best is None: return None, i, p
            out.append(best)
        return out, None, None
    size = max([_v_len(r) for r in R] + [1e-6])
    # linear: every atom on one line
    axis = None
    far = max(range(n), key=lambda i: _v_len(R[i])) if n else 0
    if n >= 2 and _v_len(R[far]) > 1e-6:
        u = _v_unit(R[far])
        if all(_v_len(_v_cross(R[i], u)) < tol for i in range(n)): axis = u
    inv, bad_i, bad_p = image(lambda p: _v_mul(p, -1))
    if inv is None:                                               # show the clearest failure: the atom farthest from the centre
        for i in sorted(range(n), key=lambda i: -_v_len(R[i])):
            p = _v_mul(R[i], -1)
            if not any(_v_len(_v_sub(p, R[j])) < tol for j in by_el[E[i]]): bad_i, bad_p = i, p; break
    res = {"com": com, "R": R, "linear": axis is not None, "axis": axis, "centre": inv is not None,
           "inv": inv, "inv_bad": None if inv else (bad_i, bad_p), "planes": [], "planar": None, "fail": None, "size": size}
    # candidate normals
    cand = []
    def add(v):
        u = _v_unit(v)
        if not u: return
        if u[0] < -1e-9 or (abs(u[0]) < 1e-9 and (u[1] < -1e-9 or (abs(u[1]) < 1e-9 and u[2] < 0))): u = _v_mul(u, -1)
        cand.append(u)
    I = [[0.0] * 3 for _ in range(3)]
    for i in range(n):
        x, y, z = R[i]; m_ = w[i]
        I[0][0] += m_ * (y * y + z * z); I[1][1] += m_ * (x * x + z * z); I[2][2] += m_ * (x * x + y * y)
        I[0][1] -= m_ * x * y; I[0][2] -= m_ * x * z; I[1][2] -= m_ * y * z
    I[1][0], I[2][0], I[2][1] = I[0][1], I[0][2], I[1][2]
    axes, _ = _jacobi3(I)
    for a in axes: add(a)
    big = [i for i in range(n) if _v_len(R[i]) > tol * .5]
    for e, ids in by_el.items():                                  # the plane half-way between two identical atoms
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                if abs(_v_len(R[i]) - _v_len(R[j])) < tol: add(_v_sub(R[i], R[j]))
    for x in range(len(big)):                                     # a plane through the centre and two atoms
        for y in range(x + 1, len(big)):
            add(_v_cross(R[big[x]], R[big[y]]))
    for a in axes:
        for i in big: add(_v_cross(a, R[i]))
    # planar molecule: the molecular plane
    if n >= 3 and axis is None:
        for a in axes:
            if all(abs(_v_dot(r, a)) < tol for r in R): res["planar"] = a
    seen, best_fail = [], (-1, None)
    for u in cand:
        if any(abs(_v_dot(u, s)) > .9995 for s in seen): continue
        seen.append(u)
        if len(seen) > 4000: break
        img, bi, bp = image(lambda p, u=u: _v_sub(p, _v_mul(u, 2 * _v_dot(p, u))))
        if img is not None:
            sw = sorted({tuple(sorted((i, img[i]))) for i in range(n) if img[i] != i})
            v = [0.0, 0.0, 0.0]                           # refine: the exact normal is the mean direction joining each mirror pair
            for i, j in sw:
                d = _v_sub(R[i], R[j]); v = _v_add(v, d if _v_dot(d, u) >= 0 else _v_mul(d, -1))
            u2 = _v_unit(v) if sw else u
            if u2 and _v_dot(u2, u) > .95: u = u2
            if any(abs(_v_dot(u, p["n"])) > .985 for p in res["planes"]): continue     # the same plane found twice
            inpl = [i for i in range(n) if abs(_v_dot(R[i], u)) < tol]
            res["planes"].append({"n": u, "in": inpl, "swap": sw})
        else:
            k_ok = sum(1 for i in range(n) if abs(_v_dot(R[i], u)) < tol)
            if k_ok > best_fail[0]: best_fail = (k_ok, (u, bi, bp))
    if axis is not None:                                          # a line: every plane containing it is a mirror plane
        res["planes"] = [p for p in res["planes"] if abs(_v_dot(p["n"], axis)) > .999]   # keep only the perpendicular one (σh)
    res["fail"] = best_fail[1]
    res["sn"] = None
    if not res["planes"] and not res["centre"] and axis is None and n >= 4:
        dirs = [a for a in axes] + [_v_unit(R[i]) for i in big] + \
               [_v_unit(_v_add(R[i], R[j])) for x, i in enumerate(big) for j in big[x + 1:] if E[i] == E[j]]
        tried = []
        for ax in dirs:
            if not ax or any(abs(_v_dot(ax, t)) > .999 for t in tried): continue
            tried.append(ax)
            for m_ in (4, 6, 8):
                th = 2 * math.pi / m_; c_, s_ = math.cos(th), math.sin(th)
                def S_n(p, ax=ax, c_=c_, s_=s_):
                    par = _v_mul(ax, _v_dot(p, ax)); per = _v_sub(p, par); w_ = _v_cross(ax, per)
                    rot = _v_add(_v_mul(per, c_), _v_mul(w_, s_))
                    return _v_sub(rot, par)                # rotate, then reflect through the plane at right angles
                if image(S_n)[0] is not None: res["sn"] = (m_, ax); break
            if res["sn"] or len(tried) > 300: break
    # the molecular plane first, then planes holding most atoms
    res["planes"].sort(key=lambda p: (-(len(p["in"]) == n), -len(p["in"])))
    return res

def _adjacency(n, bonds):
    adj = [[] for _ in range(n)]
    for b in bonds or []:
        i, j = b[0], b[1]
        if 0 <= i < n and 0 <= j < n: adj[i].append(j); adj[j].append(i)
    return adj

def _branch(atoms, adj, centre, start):
    """The atoms of the group attached to 'centre' through 'start'."""
    seen, st = {centre, start}, [start]
    while st:
        x = st.pop()
        for y in adj[x]:
            if y not in seen: seen.add(y); st.append(y)
    seen.discard(centre); return seen

def _group_name(atoms, idx) -> str:
    """CH3, C2H5, OH, COOH, NH2, CHO, CN … for a group of atoms."""
    cnt = {}
    for i in idx: cnt[atoms[i][0]] = cnt.get(atoms[i][0], 0) + 1
    key = tuple(sorted(cnt.items()))
    named = {(("H", 1), ("O", 1)): "OH", (("C", 1), ("H", 1), ("O", 2)): "COOH", (("H", 2), ("N", 1)): "NH2",
             (("C", 1), ("H", 1), ("O", 1)): "CHO", (("C", 1), ("N", 1)): "CN", (("H", 1),): "H", (("H", 1), ("S", 1)): "SH",
             (("C", 1), ("H", 3), ("O", 1)): "OCH3"}
    if key in named: return named[key]
    order = (["C", "H"] if "C" in cnt else []) + sorted(e for e in cnt if e not in ("C", "H") or "C" not in cnt)
    sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    return "".join(e + (str(cnt[e]).translate(sub) if cnt[e] > 1 else "") for e in order if e in cnt)

def _chiral_centres_graph(atoms, bonds):
    """Stereocentres without RDKit: an atom with four bonded groups that are all different (compared as whole branches)."""
    n = len(atoms); adj = _adjacency(n, bonds)
    rank = [atoms[i][0] for i in range(n)]
    for _ in range(8):                                   # refine labels by neighbourhoods (Morgan-style)
        rank = [rank[i] + "(" + ",".join(sorted(rank[j] for j in adj[i])) + ")" for i in range(n)]
        uniq = {r: k for k, r in enumerate(sorted(set(rank)))}; rank = [str(uniq[r]) for r in rank]
    out = []
    for i in range(n):
        if atoms[i][0] not in ("C", "Si", "N", "P", "S") or len(adj[i]) != 4: continue
        sig = []
        for j in adj[i]:
            br = _branch(atoms, adj, i, j)
            sig.append(tuple(sorted(rank[x] for x in br)) + (rank[j],))
        if len(set(sig)) == 4: out.append(i)
    return out

_OPT_RE = re.compile(r"\b(optical(ly)? (in)?activ\w*|optical activity|optical isomer\w*|chiral\w*|achiral\w*|chirality|enantiomer\w*|"
                     r"meso\b|meso[- ]compounds?|superimposable|non[- ]?superimposable|stereocent(re|er)s?|asymmetric (carbon|centre|center)s?|"
                     r"rotat\w* (the )?plane[- ]polari[sz]ed light|plane[- ]polari[sz]ed)\b", re.I)

# ── turning a structure + its symmetry into a narrated 3D animation ──
_SYM_COLS = ["blue", "orange", "purple", "green", "red", "teal", "blue", "orange", "purple", "green", "red", "teal", "blue", "orange", "purple"]

def _sym_names(atoms):
    cnt, out = {}, []
    for e, _ in atoms:
        cnt[e] = cnt.get(e, 0) + 1; out.append(f"{e}{cnt[e]}")
    single = {e for e, c in cnt.items() if c == 1}
    return [x if x.rstrip("0123456789") not in single else x.rstrip("0123456789") for x in out]

def _sym_pretty(t: str) -> str:
    f, q = _sym_formula_charge(t)
    if not f: return t
    s = f.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    if q: s += ("" if abs(q) == 1 else str(abs(q))).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")) + ("⁺" if q > 0 else "⁻")
    return s

def _list_say(xs, k=4):
    xs = list(xs)
    if len(xs) <= k: return ", ".join(xs[:-1]) + (" and " if len(xs) > 1 else "") + xs[-1] if xs else ""
    return ", ".join(xs[:k]) + f" and {len(xs) - k} more"

def symmetry_scene(targets, q: str = "", is_solid: bool = False, optical: bool = False) -> dict | None:
    """targets: [{'name', 'atoms':[(el,[x,y,z])], 'bonds':[(i,j,order)], 'lps':[...], 'shape', 'mesh':{verts,faces}?, 'tol'}]."""
    targets = [t for t in targets if t and t.get("atoms")][:4]
    if not targets: return None
    objs, steps, board, answers, explain = [], [], [], [], []
    want_c = bool(re.search(r"cent(re|er) of (symmetry|inversion)|inversion|point of symmetry|symmetry elements?|elements? of symmetry", q, re.I))
    want_p = bool(re.search(r"planes?|mirror|reflection|σ|sigma|symmetry elements?|elements? of symmetry", q, re.I)) or not want_c
    multi = len(targets) > 1                       # several molecules: each in turn at the centre, the others hidden
    optical = optical and not is_solid
    if optical: want_c = want_p = True             # optical activity is decided by the planes AND the centre
    allhide, halfop, body, opv = [], set(), {}, {}
    for k, T in enumerate(targets):
        atoms = T["atoms"]
        if len(atoms) > 40: return None
        S = find_symmetry(atoms, T.get("tol", .2))
        size = S["size"] or 1
        sc = 1.65 / size if size > 1e-6 else 1
        ox = [0, 0, 0]
        n0 = len(objs)
        P = lambda r: [round(ox[0] + r[0] * sc, 4), round(ox[1] + r[1] * sc, 4), round(ox[2] + r[2] * sc, 4)]
        names = _sym_names(atoms) if not is_solid else [f"V{i+1}" for i in range(len(atoms))]
        lab = len(atoms) <= 14 and not is_solid
        pid = f"m{k}"
        name = T["name"]; pretty = _sym_pretty(name) if not is_solid else name
        if is_solid and T.get("mesh"):
            objs.append({"id": f"{pid}sol", "type": "mesh", "c": ox, "verts": [P(r) for r in S["R"]], "faces": T["mesh"]["faces"],
                         "color": "teal", "opacity": .35, "names": [name]})
            objs[-1]["c"] = [0, 0, 0]
            for i, r in enumerate(S["R"]):
                objs.append({"id": f"{pid}v{i}", "type": "point", "c": P(r), "color": "teal", "opacity": .9,
                             **({"label": f"V{i+1}"} if len(atoms) <= 12 else {})})
        else:
            hr = max(.16, min(.3, .3 * sc)); xr = max(.24, min(.42, .42 * sc))
            for i, (e, _) in enumerate(atoms):
                o = {"id": f"{pid}a{i}", "type": "atom", "c": P(S["R"][i]), "el": e, "r": round(hr if e == "H" else xr, 3), "names": [names[i], e]}
                if lab and (e != "H" or len(atoms) <= 8): o["label"] = names[i]       # crowded molecules: heavy atoms only
                objs.append(o)
            for b in T.get("bonds") or []:
                i, j, o_ = b
                if 0 <= i < len(atoms) and 0 <= j < len(atoms):
                    objs.append({"id": f"{pid}b{i}_{j}", "type": "bond", "a": P(S["R"][i]), "b": P(S["R"][j]), "order": max(1, min(3, o_ or 1))})
            for li, lp in enumerate(T.get("lps") or []):
                objs.append({"id": f"{pid}l{li}", "type": "sphere", "c": P(_v_sub(lp, S["com"])), "r": .2, "color": "pink", "opacity": .55, "names": ["lone pair"]})
        Wp = round(2 * 1.65 + .9, 2)
        hr = max(.16, min(.3, .3 * sc)); xr = max(.24, min(.42, .42 * sc))
        planes = S["planes"][:15]
        pids = []
        ext = []
        if S["linear"]:                                    # draw two of the infinitely many planes that contain the axis
            ax = S["axis"]; perp = _v_unit(_v_cross(ax, [1, 0, 0])) or _v_unit(_v_cross(ax, [0, 1, 0]))
            p2 = _v_unit(_v_cross(ax, perp))
            for j, nn in enumerate((perp, p2, _v_unit(_v_add(perp, p2)))):
                objs.append({"id": f"{pid}x{j}", "type": "plane", "normal": [round(x, 5) for x in nn], "c": ox, "w": Wp, "color": _SYM_COLS[j], "opacity": 0})
                ext.append(f"{pid}x{j}")
        for j, pl in enumerate(planes):
            objs.append({"id": f"{pid}p{j}", "type": "plane", "normal": [round(x, 5) for x in pl["n"]], "c": ox, "w": Wp,
                         "color": _SYM_COLS[(j + len(ext)) % len(_SYM_COLS)], "opacity": 0})
            pids.append(f"{pid}p{j}")
        cid = f"{pid}i"
        objs.append({"id": cid, "type": "point", "c": ox, "color": "red", "opacity": 0, "label": "i (centre)"})
        cen_ids = [cid]
        if S["centre"]:
            prs = sorted({tuple(sorted((i, S["inv"][i]))) for i in range(len(atoms)) if S["inv"][i] != i}, key=lambda t: -_v_len(S["R"][t[0]]))[:4]
            for a_, b_ in prs:
                objs.append({"id": f"{pid}c{a_}_{b_}", "type": "line", "a": P(S["R"][a_]), "b": P(S["R"][b_]), "color": "red", "dash": True, "opacity": 0})
                cen_ids.append(f"{pid}c{a_}_{b_}")
        else:
            bi, bp = S["inv_bad"] if S["inv_bad"] else (None, None)
            if bi is not None:
                objs.append({"id": f"{pid}g", "type": "sphere", "c": P(bp), "r": .2, "color": "red", "opacity": 0, "names": ["empty point"]})
                objs.append({"id": f"{pid}gl", "type": "line", "a": P(S["R"][bi]), "b": P(bp), "color": "red", "dash": True, "opacity": 0})
                cen_ids += [f"{pid}g", f"{pid}gl"]
        star_ids, mir_ids = [], []
        if optical:
            ch = T.get("chiral")
            if ch is None: ch = _chiral_centres_graph(atoms, T.get("bonds") or [])
            T["_chiral"] = [i for i in ch if 0 <= i < len(atoms)]
            achiral = bool(planes or S["centre"] or S["linear"] or S.get("sn"))
            if not achiral and T.get("mirror_same") is True and T["_chiral"]:
                achiral = True                              # meso: the mirror image IS the same molecule (another conformer shows its plane)
            T["_achiral"] = achiral
            for i in T["_chiral"]:
                pos = S["R"][i]
                objs.append({"id": f"{pid}s{i}", "type": "sphere", "c": P(pos), "r": .58, "color": "orange", "opacity": 0, "names": [names[i] + "*"]})
                objs.append({"id": f"{pid}t{i}", "type": "label", "c": P(_v_add(pos, [0, 0, .75 / sc])), "text": f"{names[i]}* chiral", "color": "orange", "opacity": 0})
                star_ids += [f"{pid}s{i}", f"{pid}t{i}"]; opv[f"{pid}s{i}"] = .3
            mv, back = [], []
            if not achiral and not multi:
                # its mirror image: a hidden copy sits on the molecule; in the mirror step the molecule slides left and the copy
                # slides out to the right as its reflection in a mirror between them — they can never be laid on each other
                d = 1.65 + .45
                L_ = lambda r: (lambda p_: [round(p_[0] - d, 4), p_[1], p_[2]])(P(r))
                M = lambda r: (lambda p_: [round(d - p_[0], 4), p_[1], p_[2]])(P(r))
                mir_ids.append(f"{pid}Mp")
                objs.append({"id": f"{pid}Mp", "type": "plane", "normal": [1, 0, 0], "c": [0, 0, 0], "w": Wp, "color": "teal", "opacity": 0})
                opv[f"{pid}Mp"] = .3
                for i, (e, _) in enumerate(atoms):
                    objs.append({"id": f"{pid}Ma{i}", "type": "atom", "c": P(S["R"][i]), "el": e, "r": round(hr if e == "H" else xr, 3), "opacity": 0})
                    mir_ids.append(f"{pid}Ma{i}")
                    mv += [{"id": f"{pid}a{i}", "c": L_(S["R"][i])}, {"id": f"{pid}Ma{i}", "c": M(S["R"][i])}]
                    back += [{"id": f"{pid}a{i}", "c": P(S["R"][i])}, {"id": f"{pid}Ma{i}", "c": P(S["R"][i])}]
                for b in T.get("bonds") or []:
                    i, j, o_ = b
                    if 0 <= i < len(atoms) and 0 <= j < len(atoms):
                        objs.append({"id": f"{pid}Mb{i}_{j}", "type": "bond", "a": P(S["R"][i]), "b": P(S["R"][j]), "order": max(1, min(3, o_ or 1)), "opacity": 0})
                        mir_ids.append(f"{pid}Mb{i}_{j}")
                        mv += [{"id": f"{pid}b{i}_{j}", "a": L_(S["R"][i]), "b": L_(S["R"][j])}, {"id": f"{pid}Mb{i}_{j}", "a": M(S["R"][i]), "b": M(S["R"][j])}]
                        back += [{"id": f"{pid}b{i}_{j}", "a": P(S["R"][i]), "b": P(S["R"][j])}, {"id": f"{pid}Mb{i}_{j}", "a": P(S["R"][i]), "b": P(S["R"][j])}]
                for i in T["_chiral"]:
                    pos = S["R"][i]
                    mv += [{"id": f"{pid}s{i}", "c": L_(pos)}, {"id": f"{pid}t{i}", "c": L_(_v_add(pos, [0, 0, .75 / sc]))}]
                    back += [{"id": f"{pid}s{i}", "c": P(pos)}, {"id": f"{pid}t{i}", "c": P(_v_add(pos, [0, 0, .75 / sc]))}]
            T["_mv"], T["_back"] = mv, back
        T["_star"], T["_mir"] = star_ids, mir_ids
        fail_id = None
        if not planes and not S["linear"] and S["fail"]:
            u, bi, bp = S["fail"]
            fail_id = f"{pid}f"
            objs.append({"id": fail_id, "type": "plane", "normal": [round(x, 5) for x in u], "c": ox, "w": Wp, "color": "red", "opacity": 0})
            objs.append({"id": f"{pid}fg", "type": "sphere", "c": P(_v_sub(bp, [0, 0, 0])), "r": .2, "color": "red", "opacity": 0})
        body[k] = [o["id"] for o in objs[n0:] if o["type"] in ("atom", "bond", "mesh", "point", "sphere") and o["id"] not in cen_ids
                   and not o["id"].startswith(pid + "f") and o["id"] not in star_ids and o["id"] not in mir_ids]
        if multi and k > 0:
            for o in objs[n0:]:
                if o["id"] in body[k]: o["opacity"] = 0
        mine = pids + ext + cen_ids + ([fail_id, f"{pid}fg"] if fail_id else []) + star_ids + mir_ids
        allhide += mine
        halfop.update(pids + ext + ([fail_id] if fail_id else []))
        T["_S"], T["_pids"], T["_ext"], T["_cen"], T["_fail"], T["_names"], T["_pretty"], T["_mine"], T["_ox"] = S, pids, ext, cen_ids, fail_id, names, pretty, mine, ox
    allhide_all = allhide
    cur = [0]
    def mk(ids, yaw, pitch, target, extra=None, zoom=None):
        st = [{"id": x, "opacity": (opv.get(x, .5 if x in halfop else 1) if x in ids else 0)} for x in allhide_all] + list(extra or [])
        if multi:                                   # only the molecule being explained is on screen
            for kk, ids_ in body.items():
                st += [{"id": x, "opacity": (.9 if x.startswith(f"m{kk}v") else (.35 if x.endswith("sol") else (.55 if "l" in x[2:3] else 1))) if kk == cur[0] else 0} for x in ids_]
        return {"set": st + [{"id": "camera", "yaw": yaw, "pitch": pitch, **({"zoom": zoom} if zoom else {})}]}
    yaw = -30
    for k, T in enumerate(targets):
        cur[0] = k
        S, pids, names, pretty, ox = T["_S"], T["_pids"], T["_names"], T["_pretty"], T["_ox"]
        n_at = len(T["atoms"])
        what = "solid" if is_solid else "molecule"
        nm = lambda idx: _list_say([names[i] for i in idx], 4)
        shape = T.get("shape") or ""
        unit = "corner" if is_solid else "atom"
        intro = (f"Here is {'a ' if is_solid else ''}{pretty}" + (f", {shape}" if shape else "") + (" — the real 3D structure." if not is_solid else "."))
        if k == 0:
            intro += (" A plane of symmetry cuts it into two halves that are exact mirror images. A centre of symmetry is a point "
                      "where every atom has an identical atom exactly opposite it, at the same distance.") if not is_solid else \
                     (" A plane of symmetry cuts it into two halves that are exact mirror images; a centre of symmetry is a point "
                      "where every corner has a matching corner exactly opposite it.")
        steps.append({"say": intro, "show": "", "sim": mk([], yaw, 18, ox)})
        np_ = len(pids)
        # planes
        if want_p:
            if S["linear"]:
                yaw += 40
                steps.append({"say": f"{pretty} is linear: all its atoms lie on one line. This plane contains the line, so it reflects the "
                                     f"{what} onto itself.", "show": T["_ext"][0], "sim": mk(T["_ext"][:1], yaw, 20, ox)})
                yaw += 40
                steps.append({"say": f"Turn the plane around the line and it still works — so there are INFINITELY many such planes. "
                                     f"Here are three of them together.", "show": T["_ext"][1], "sim": mk(T["_ext"], yaw, 20, ox)})
                if pids:
                    yaw += 40
                    steps.append({"say": f"It also has one plane at right angles to the line, through the middle, because the two ends are identical.",
                                  "show": pids[0], "sim": mk(pids, yaw, 22, ox)})
                pl_ans = "infinitely many planes of symmetry" + (" (all containing the molecular axis, plus one perpendicular to it)" if pids else " (all containing the molecular axis)")
            elif not pids:
                yaw += 45
                if T["_fail"]:
                    u, bi, bp = S["fail"]
                    land = None
                    for j in range(n_at):
                        if _v_len(_v_sub(bp, S["R"][j])) < .35: land = names[j]
                    steps.append({"say": f"Try a plane through the centre, like this one. Reflect {names[bi]} through it: it lands "
                                         + (f"on {land}, a different atom" if land and land.rstrip('0123456789') != names[bi].rstrip('0123456789') else "on an empty spot")
                                         + " — the two halves are NOT mirror images. Every other plane fails the same way.",
                                  "show": T["_fail"], "sim": mk([T["_fail"], f"{T['_fail']}g"], yaw, 20, ox)})
                steps.append({"say": f"So {'the ' if is_solid else ''}{pretty} has NO plane of symmetry." + (" Its mirror image cannot be laid on top of it — it is chiral." if not is_solid else ""),
                              "show": "", "sim": mk([], yaw + 30, 22, ox)})
                pl_ans = "no plane of symmetry"
            else:
                def say_plane(j, idx, total):
                    pl = S["planes"][j]
                    if len(pl["in"]) == n_at: s = f"the plane of the {what} itself — all {n_at} atoms lie in it, so reflecting changes nothing."
                    else:
                        s = (f"it passes through {nm(pl['in'])}" if pl["in"] else "it passes through the centre between the atoms")
                        sw = [f"{names[a]} ↔ {names[b]}" for a, b in pl["swap"][:3]]
                        if sw: s += f", and swaps {', '.join(sw)}" + (" and the rest in mirror pairs" if len(pl["swap"]) > 3 else "")
                        s += "."
                    return (f"Plane {idx} of {total}: " if total > 1 else "This plane: ") + s
                for j in range(np_):                       # each plane on its own …
                    yaw += 40
                    steps.append({"say": say_plane(j, j + 1, np_), "show": pids[j], "sim": mk([pids[j]], yaw, 26 if j % 2 else 14, ox)})
                if np_ > 1:                                # … then all of them at the same time
                    yaw += 40
                    steps.append({"say": f"Now all {np_} planes of symmetry of {'the ' if is_solid else ''}{pretty} together, at the same time.", "show": "",
                                  "sim": mk(pids, yaw, 24, ox)})
                pl_ans = f"{np_} plane{'s' if np_ != 1 else ''} of symmetry"
        else:
            pl_ans = ""
        # centre of symmetry
        yaw += 40
        if S["centre"]:
            prs = [x for x in T["_cen"] if x[len(f"m{k}"):].startswith("c")]
            ex = [x[len(f"m{k}c"):].split("_") for x in prs][:2]
            ex_s = ", ".join(f"{names[int(a)]} ↔ {names[int(b)]}" for a, b in ex)
            steps.append({"say": f"Now the centre. Start at any {unit} and go straight through the centre point the same distance: "
                                 f"you always meet an identical {unit} ({ex_s}). So {'the ' if is_solid else ''}{pretty} HAS a centre of symmetry (i).",
                          "show": T["_cen"][0], "sim": mk(T["_cen"], yaw, 22, ox)})
            c_ans = "has a centre of symmetry"
        else:
            bi = S["inv_bad"][0] if S["inv_bad"] else None
            if bi is not None:
                land = None
                for j in range(n_at):
                    if j != bi and _v_len(_v_sub(S["inv_bad"][1], S["R"][j])) < .3 * S["size"] / 1.65 * 1.0 + .05: land = names[j]
                steps.append({"say": f"Now the centre. Start at {names[bi]} and go straight through the centre the same distance: "
                                     + (f"you reach {land}, a different {unit}" if land else f"there is no {unit} there — just empty space")
                                     + f". So {'the ' if is_solid else ''}{pretty} has NO centre of symmetry.",
                              "show": T["_cen"][0], "sim": mk(T["_cen"], yaw, 22, ox)})
            c_ans = "no centre of symmetry"
        every = (pids or T["_ext"]) + (T["_cen"] if S["centre"] else [])
        if (pids or T["_ext"]) and want_p and want_c:
            yaw += 40
            steps.append({"say": f"All the symmetry elements of {'the ' if is_solid else ''}{pretty} at the same time: {pl_ans}"
                                 + (" and the centre of symmetry." if S["centre"] else ", and no centre of symmetry."),
                          "show": "", "sim": mk(every, yaw, 24, ox)})
        op_ans = ""
        if optical:
            chs = T.get("_chiral") or []
            adj = _adjacency(n_at, T.get("bonds") or [])
            if chs:
                yaw += 30
                parts = []
                for i in chs[:3]:
                    grp = [_group_name(T["atoms"], _branch(T["atoms"], adj, i, j)) for j in adj[i]]
                    parts.append(f"{names[i]} carries four different groups ({', '.join(grp)})")
                steps.append({"say": f"Look for chiral carbons: " + "; ".join(parts) + (f" — {len(chs)} chiral centres in all" if len(chs) > 3 else "")
                                     + f". So {pretty} has {len(chs)} chiral centre{'s' if len(chs) != 1 else ''}, marked with a star.",
                              "show": T["_star"][0], "sim": mk(T["_star"], yaw, 20, ox)})
            yaw += 40
            if T.get("_achiral"):
                why = ("its plane of symmetry" if pids else "its centre of symmetry" if S["centre"] else
                       f"its S{S['sn'][0]} improper axis" if S.get("sn") else "its symmetry")
                if not pids and not S["centre"] and not S.get("sn") and T.get("mirror_same"):
                    why = "a plane of symmetry in another shape it easily twists into"
                meso = (f" Even though it has {len(chs)} chiral centres, they are mirror images of each other and their rotations cancel — "
                        f"it is a MESO compound." if len(chs) >= 2 else "")
                steps.append({"say": f"Optical activity: because of {why}, {pretty} is the same as its mirror image — it is ACHIRAL, "
                                     f"so it does NOT rotate plane-polarised light: it is optically INACTIVE.{meso}",
                              "show": "", "sim": mk(every + T["_star"], yaw, 24, ox)})
                op_ans = "optically inactive (achiral" + (", meso" if len(chs) >= 2 else "") + ")"
            else:
                if T["_mir"]:
                    steps.append({"say": f"Now hold it up to a mirror: here is its mirror image. Turn them any way you like — they can never be "
                                         f"laid exactly on top of each other, like a left and a right hand.", "show": T["_mir"][0],
                                  "sim": mk(T["_mir"] + T["_star"], 0, 12, ox, extra=T["_mv"], zoom=.62)})
                    yaw = 0
                    steps.append({"say": f"Turn both around: still no match. The two are non-superimposable mirror images — enantiomers.",
                                  "show": "", "sim": mk(T["_mir"] + T["_star"], 0, 70, ox, extra=T["_mv"], zoom=.62)})
                steps.append({"say": f"Optical activity: {pretty} has NO plane of symmetry and NO centre of symmetry"
                                     + (" (and no S4 axis)" if n_at >= 4 else "") + ", so it is CHIRAL and optically ACTIVE: one pure "
                                     f"form rotates plane-polarised light (its mirror-image form turns it the other way by the same angle; a 50:50 "
                                     f"racemic mixture shows no net rotation).", "show": "",
                              "sim": mk(T["_star"], yaw + 40, 22, ox, extra=T["_back"], zoom=1 if T["_mir"] else None)})
                op_ans = "optically active (chiral)"
        ans_k = f"{pretty}: " + "; ".join(x for x in (pl_ans, c_ans, op_ans) if x)
        answers.append(ans_k)
        board.append(r"\text{" + re.sub(r"[{}\\]", "", f"{pretty}: " + ("∞" if S["linear"] else str(len(pids))) + " planes, centre: " + ("yes" if S["centre"] else "no")
                                         + (f", {'inactive' if T.get('_achiral') else 'optically active'}" if optical else "")) + "}")
        explain.append(f"**{pretty}**" + (f" ({T.get('shape')})" if T.get("shape") else "") + f": {pl_ans or 'planes not asked'}; {c_ans}.")
    last = targets[-1]
    steps.append({"say": "Final answer: " + ". ".join(answers) + ".", "show": "",
                  "sim": mk((last["_pids"] or last["_ext"]) + (last["_cen"] if last["_S"]["centre"] else []) + (last["_star"] if optical else []), yaw + 30, 22, [0, 0, 0])})
    s3 = sanitize_scene3d({"scene3d": {"objects": objs, "camera": {"yaw": -30, "pitch": 18, "zoom": 1.0, "spin": 0},
                                       "read": "symmetry: " + "; ".join(answers)}})
    if not s3: return None
    ok = {o["id"] for o in s3["objects"]}
    for st in steps: st["sim"] = {"set": _s3_set(st["sim"]["set"], ok)}
    ans = ". ".join(answers) + "."
    title = ("Symmetry of " + " , ".join(t["_pretty"] for t in targets))[:80]
    opt_info = [{"name": t["_pretty"], "achiral": bool(t.get("_achiral")), "meso": bool(t.get("_achiral") and len(t.get("_chiral") or []) >= 2)}
                for t in targets] if optical else []
    return {"title": title, "kind": "sim", "board": board[:6], "steps": steps, "answer": ans, "opt_info": opt_info,
            "explain": "**Method:** a plane of symmetry must reflect every atom onto an identical atom; a centre of symmetry must send "
                       "every atom, through the centre, onto an identical atom the same distance beyond. Zippy tested every possible "
                       "plane and the centre on the real 3D structure.\n\n" + "\n\n".join(explain) + "\n\n**Answer:** " + ans,
            "sim": {"model": "scene3d", "params": s3, "vectors": [], "facts": ans}}

# ── solids as corner sets: their symmetry is the symmetry of their corners ──
def _prism(n, r=1.2, h=1.5):
    V = [[r * math.cos(2 * math.pi * i / n + math.pi / 2), r * math.sin(2 * math.pi * i / n + math.pi / 2), z] for z in (-h / 2, h / 2) for i in range(n)]
    F = [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return V, F
def _pyramid(n, r=1.3, h=1.9, sx=1.0):
    V = [[sx * r * math.cos(2 * math.pi * i / n + math.pi / n * (n == 4)), r * math.sin(2 * math.pi * i / n + math.pi / n * (n == 4)), -h / 3] for i in range(n)] + [[0, 0, 2 * h / 3]]
    F = [list(range(n))[::-1]] + [[i, (i + 1) % n, n] for i in range(n)]
    return V, F
_SYM_POLY = [
    ("cube", r"\bcubes?\b", lambda: ([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])),
    ("square cuboid", r"square prism|\bcuboid\b.{0,40}\bsquare (base|ends?|faces?)", lambda: ([[x * .9, y * .9, z * 1.5] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])),
    ("cuboid", r"\b(cuboids?|rectangular (box|prism|parallelepiped|block)|brick|match ?box)\b", lambda: ([[x * 1.6, y * 1.0, z * .7] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])),
    ("regular octahedron", r"\boctahedr\w*", lambda: ([[1.4, 0, 0], [-1.4, 0, 0], [0, 1.4, 0], [0, -1.4, 0], [0, 0, 1.4], [0, 0, -1.4]], [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])),
    ("regular tetrahedron", r"\btetrahedr\w*", lambda: ([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])),
    ("hexagonal prism", r"\bhexagonal prism", lambda: _prism(6)), ("pentagonal prism", r"\bpentagonal prism", lambda: _prism(5)),
    ("triangular prism", r"\b(triangular|equilateral) prism|\bprism\b", lambda: _prism(3)),
    ("hexagonal pyramid", r"\bhexagonal pyramid", lambda: _pyramid(6)), ("pentagonal pyramid", r"\bpentagonal pyramid", lambda: _pyramid(5)),
    ("triangular pyramid", r"\btriangular pyramid", lambda: _pyramid(3)),
    ("rectangular pyramid", r"\brectangular (based |base )?pyramid", lambda: _pyramid(4, sx=1.5)),
    ("square pyramid", r"\b(square|regular) (based |base )?pyramid|\bpyramid\b", lambda: _pyramid(4)),
]

def solid_target(name: str, verts, faces=None):
    V = [p for p in (verts or []) if isinstance(p, (list, tuple)) and len(p) >= 3][:40]
    if len(V) < 3: return None
    F = [f for f in (faces or []) if isinstance(f, list) and len(f) >= 3 and all(isinstance(x, int) and 0 <= x < len(V) for x in f)]
    return {"name": name, "atoms": [("V", [float(c) for c in p[:3]]) for p in V], "bonds": [], "lps": [], "mesh": {"faces": F}, "tol": .02}

_SYM_ANY_RE = re.compile(r"\b(planes? of (reflection(al)? )?symmetry|symmetry planes?|mirror planes?|planes? of reflection|reflection(al)? symmetry|"
                         r"cent(re|er)s? of (symmetry|inversion)|inversion cent(re|er)s?|cent(re|er) of symmetry|point of symmetry|"
                         r"symmetry elements?|elements? of symmetry|σ ?[hvd]?\b|sigma planes?)\b", re.I)
_SYM_FILL = re.compile(r"\b(how|many|number|of|find|show|draw|give|tell|me|the|a|an|does|do|is|are|has|have|there|in|for|molecule|molecules|"
                       r"compound|compounds|its|and|with|explain|planes?|cent(re|er)s?|symmetry|symmetric\w*|elements?|point|group|mirror|"
                       r"inversion|reflection\w*|axis|axes|any|it|or|not|which|what|following|all|each|whether|present|possess\w*|ion|"
                       r"animation|animate|visuali[sz]e|3d|structure|also|both|please|can|you|would|could|sigma|σ|check|if|why|this|that)\b", re.I)

def symmetry_targets(q: str, optical: bool = False):
    """The molecules (or solid) a symmetry question is about — any molecule: formula, name or SMILES."""
    q = re.sub(r"\bnicol'?s?\s+prisms?\b", " ", q, flags=re.I)        # a Nicol prism is an instrument, not a solid to analyse
    for name, rx, gen in ([] if optical else _SYM_POLY):
        if re.search(rx, q, re.I):
            V, F = gen(); return [solid_target(name, V, F)], True
    found, seen = [], set()
    for tok in re.findall(r"(?<![\w])((?:[A-Z][a-z]?\d{0,2}){1,6}(?:\s*\^?\(?\d?[+\-−]\)?)?)(?![\w])", q):
        t = tok.strip()
        f, _ = _sym_formula_charge(t)
        if not f or f in seen or not re.search(r"\d|[A-Z][a-z]?[A-Z]", f): continue
        if f in ("I", "A", "SN", "PO") or not all(e in ATW for e, _ in re.findall(r"([A-Z][a-z]?)(\d*)", f)): continue
        g = molecule_geometry(t, optical)
        if g: seen.add(f); found.append({**g, "name": t.replace("−", "-"), "tol": .02 if g.get("shape") else .25})
    if found: return found[:4], False
    rest = _POL_RE.sub(" ", _OPT_RE.sub(" ", _SYM_ANY_RE.sub(" ", q)))
    rest = re.sub(r"\b(optical(ly)?|active|activity|inactive|isomers?|isomerism|compounds?|shows?|exhibits?|light|rotates?|"
                  r"chiral|achiral|carbon|atoms?|experiment|polarimeter|explain\w*|how|enantiomers?|forms?|using|through|by)\b", " ", rest, flags=re.I)
    rest = re.sub(r"[?!.:;]", " ", rest)
    chunks = [c.strip() for c in re.split(r",(?!\d)|\band\b|\bor\b|\bvs\.?\b|\bversus\b", rest) if c.strip()]   # keep "1,2-" locants
    for ch in chunks[:4]:
        name = re.sub(r"\s+", " ", _SYM_FILL.sub(" ", ch)).strip(" -")
        if len(name) < 3: continue
        g = molecule_geometry(name, optical)
        if g: found.append({**g, "name": name, "tol": .02 if g.get("shape") else .25})
    return found[:4], False

def auto_symmetry_any(q: str) -> dict | None:
    """Planes / centre of symmetry of ANY molecule or solid, from its real 3D structure."""
    optical = bool(_OPT_RE.search(q))
    if not _SYM_ANY_RE.search(q) and not _POS_RE.search(q) and not optical: return None
    try:
        tg, solid = symmetry_targets(q, optical)
        if not tg: return None
        sc = symmetry_scene(tg, q, is_solid=solid, optical=optical)
        if sc: print(f"[symmetry] {', '.join(t['name'] for t in tg)}: {sc['answer'][:120]}")
        return sc
    except Exception as e:
        print(f"[symmetry] {e}"); return None

def symmetry_from_spec(spec: dict, q: str = "") -> dict | None:
    optical = bool(_OPT_RE.search(q or "")) or bool(isinstance(spec, dict) and ((spec.get("symmetry") or {}) if isinstance(spec.get("symmetry"), dict) else spec).get("optical"))
    """The AI asked for {'model':'symmetry', ...}: a molecule by name/formula/SMILES, its own atoms, or any solid's corners."""
    if not isinstance(spec, dict): return None
    sp = spec.get("symmetry") if isinstance(spec.get("symmetry"), dict) else spec
    tg, solid = [], False
    mols = sp.get("molecules") or ([sp["molecule"]] if sp.get("molecule") else [])
    for m in (mols if isinstance(mols, list) else [mols])[:4]:
        g = molecule_geometry(str(m), optical)
        if g: tg.append({**g, "name": str(m)[:40], "tol": .02 if g.get("shape") else .25})
    if not tg and isinstance(sp.get("atoms"), list):
        at = []
        for a in sp["atoms"][:40]:
            if isinstance(a, dict) and a.get("el") and _v3(a.get("c")): at.append((str(a["el"])[:2], _v3(a["c"])))
            elif isinstance(a, list) and len(a) >= 4: at.append((str(a[0])[:2], [_num(x, -100, 100, 0) for x in a[1:4]]))
        bd = [(int(b[0]), int(b[1]), int(b[2]) if len(b) > 2 else 1) for b in (sp.get("bonds") or []) if isinstance(b, list) and len(b) >= 2]
        if len(at) >= 2: tg = [{"name": str(sp.get("name") or "the molecule")[:40], "atoms": at, "bonds": bd, "lps": [], "tol": .12}]
    sol = sp.get("solid") if isinstance(sp.get("solid"), dict) else None
    if not tg and sol:
        t = solid_target(str(sol.get("name") or "the solid")[:40], sol.get("verts"), sol.get("faces"))
        if t: tg, solid = [t], True
    if not tg: return None
    return symmetry_scene(tg, q or "planes and centre of symmetry", is_solid=solid, optical=optical)


# ── THE POLARIMETER EXPERIMENT (Nicol prisms): how enantiomers rotate plane-polarised light, drawn and narrated exactly ──
_POL_RE = re.compile(r"\b(polarimeter|polarimetry|nicol'?s?( prism)?|plane[- ]polari[sz]ed|ppl|optical rotation|specific rotation|observed rotation|"
                     r"angle of rotation|dextro\w*|laevo\w*|levo\w*|biot'?s? law|rotat\w* (the )?(plane|ppl|light)|"
                     r"optical activity (experiment|measured|measurement)|measure\w* optical activity)\b", re.I)
_KNOWN_SPEC = {"sucrose": 66.5, "cane sugar": 66.5, "glucose": 52.7, "d-glucose": 52.7, "dextrose": 52.7, "fructose": -92.0, "d-fructose": -92.0}

def _biot_numbers(q: str) -> dict:
    """Numbers of a Biot's-law problem: observed rotation α, specific rotation [α], path length l (dm), concentration c (g/mL)."""
    t = q.replace("−", "-").replace("°", " deg ")
    num = r"([+-]?\d+(?:\.\d+)?)"
    out = {}
    m = re.search(r"specific rotation[^0-9+\-]{0,30}" + num, t, re.I) or re.search(r"\[\s*α\s*\][^0-9+\-]{0,12}" + num, t)
    if m: out["spec"] = float(m.group(1))
    m = re.search(r"(?:observed rotation|angle of rotation|rotat\w+ (?:of|by|through)|rotates?(?: the plane)?(?: of [\w -]+)? by)[^0-9+\-]{0,30}" + num, t, re.I)
    if m: out["alpha"] = float(m.group(1))
    m = re.search(num + r"\s*(dm|cm|mm|m)\b(?:\s*(?:long|tube|path|cell))?", t, re.I)
    if m and re.search(r"tube|path|length|cell|long|\bl\s*=", t, re.I):
        v = float(m.group(1)); u = m.group(2).lower(); out["l"] = v * {"dm": 1, "cm": .1, "mm": .01, "m": 10}[u]
    m = re.search(num + r"\s*g\s*(?:/|per|in)\s*(\d+(?:\.\d+)?)?\s*(ml|cm3|cc|l|litre|liter|dm3)\b", t, re.I)
    if m:
        v = float(m.group(1)); per = float(m.group(2) or 1); u = m.group(3).lower()
        out["c"] = v / per / (1000 if u in ("l", "litre", "liter", "dm3") else 1)
    return out

def polarimeter_scene(name: str = "", verdict: str = "chiral", q: str = "") -> dict:
    """The Nicol-prism polarimeter, narrated. verdict: 'chiral' → (+), then (−), then racemic; 'achiral' / 'meso' → no rotation."""
    nm = (name or "").strip()
    key = nm.lower()
    bn = _biot_numbers(q)
    spec = bn.get("spec") if "spec" in bn else next((v for k, v in _KNOWN_SPEC.items() if re.search(r"\b" + re.escape(k) + r"\b", key + " " + q.lower())), None)
    l, c, alpha = bn.get("l"), bn.get("c"), bn.get("alpha")
    calc = []
    if alpha is None and spec is not None and l and c: alpha = spec * l * c; calc.append(f"α = [α] × l × c = {spec:g} × {l:g} × {c:g} = {alpha:.3g}°")
    if spec is None and alpha is not None and l and c: spec = alpha / (l * c); calc.append(f"[α] = α / (l·c) = {alpha:g} / ({l:g} × {c:g}) = {spec:.4g}°")
    if c is None and alpha is not None and spec and l: c = alpha / (spec * l); calc.append(f"c = α / ([α]·l) = {alpha:g} / ({spec:g} × {l:g}) = {c:.4g} g/mL")
    if l is None and alpha is not None and spec and c: l = alpha / (spec * c); calc.append(f"l = α / ([α]·c) = {alpha:g} / ({spec:g} × {c:g}) = {l:.4g} dm")
    numeric = bool(calc) or (alpha is not None)
    achiral = verdict in ("achiral", "meso")
    who = nm or "the compound"
    St = lambda say, show, sim: {"say": say, "show": show, "sim": sim}
    steps = [
        St("This is a polarimeter, the instrument that measures optical activity. On the left is a sodium lamp: it gives light of one "
           "colour.", "lamp", {"do": "pause"}),
        St("Ordinary light vibrates in EVERY direction across the beam — shown by these little stars. The small arrowheads show the "
           "direction the light travels: from the lamp, towards the observer.", "unpol", {"until": "polarised", "vectors": ["unpol", "dir"]}),
        St("The light enters the polariser, a Nicol prism made of calcite. Watch the ray inside: calcite is doubly refracting, so the "
           "ray splits into two — the ordinary O-ray and the extraordinary E-ray.", "nicol", {"until": "split", "vectors": ["nicol", "dir"]}),
        St("The crystal is cut along a diagonal and glued back with Canada balsam. The O-ray meets the balsam layer beyond its critical "
           "angle, so it is totally reflected out of the side and absorbed. Only the E-ray comes out — vibrating in just ONE plane.",
           "nicol", {"until": "eray", "vectors": ["nicol", "dir"]}),
        St("This is plane-polarised light: the blue ribbon shows its single plane of vibration as it travels to the tube.", "wave",
           {"until": "enter", "vectors": ["dir"]})]
    if achiral or numeric:
        A = 0.0 if achiral else float(alpha if alpha is not None else 20)
        kind = "inactive" if achiral else ("d" if A > 0 else "l")
        prm = {"mode": "single", "alpha": A, "l": l or 1, "c": c or 0, "spec": spec or 0, "name": nm[:40], "kind": kind, "demo": 0}
        if achiral:
            steps += [St(f"The tube holds {who}. It is achiral{' — a meso compound' if verdict == 'meso' else ''}, so the plane passes "
                         "through without turning.", "tube", {"until": "rotated", "vectors": ["dir"]}),
                      St("The analyser lets the most light through when it is lined up with the plane. Here it stays at zero: α = 0 — "
                         "optically inactive.", "analyser", {"until": "matched", "vectors": ["endview"]}),
                      St("Seen by the observer, the plane is exactly where it started: not rotated.", "endview", {"do": "pause", "vectors": ["endview"]})]
            ans = f"{who}: plane-polarised light is not rotated (α = 0) — optically inactive."
        else:
            dirn = "clockwise" if A > 0 else "anticlockwise"
            steps += [St(f"Inside the tube of {who}, the chiral molecules twist the plane a little at a time, all along the tube.", "tube",
                         {"until": "rotated", "vectors": ["dir"]}),
                      St("Seen by the observer, facing the light: the dashed line is where the plane started, the solid line where it ends.",
                         "endview", {"do": "pause", "vectors": ["endview"]}),
                      St("The analyser, a second Nicol prism, passes the most light only when it lines up with the plane. The observer turns it "
                         "until the light is brightest.", "analyser", {"until": "matched", "vectors": ["endview"]}),
                      St(f"The dial reads {abs(A):.3g} degrees {dirn}: α = {A:+.3g}°, so it is {'dextrorotatory, (+)' if A > 0 else 'laevorotatory, (−)'}.",
                         "dial", {"do": "pause", "vectors": ["endview"]})]
            ans = f"α = {A:+.3g}° ({'dextrorotatory, (+)' if A > 0 else 'laevorotatory, (−)'})"
        if calc:
            steps.append(St("Biot's law turns the reading into a property of the substance: specific rotation equals α divided by the tube "
                            f"length in decimetres times the concentration in grams per millilitre. Here: {calc[0]}.", "biot",
                            {"do": "pause", "vectors": ["endview", "biot"]}))
            ans += "; " + calc[0]
        board = [r"[\alpha] = \dfrac{\alpha}{l\,c}"] + [r"\text{" + x + "}" for x in calc[:1]] + \
                [r"\alpha > 0:\ \text{clockwise, dextro } (+)", r"\alpha < 0:\ \text{anticlockwise, laevo } (-)"]
    else:
        A = abs(spec) if spec else 20.0
        prm = {"mode": "enantiomers", "alpha": A, "l": 1, "c": 0, "spec": 0, "name": nm[:40], "demo": 1}
        ex = "" if spec else " — an example value; each compound has its own"
        steps += [
            St(f"The tube holds one pure enantiomer of {who}: the (+)-form. Watch the ribbon — the chiral molecules twist the plane "
               "a little at a time, all along the tube.", "tube", {"until": "rotated", "vectors": ["dir"]}),
            St("Seen by the observer, facing the light: the dashed line is where the plane started; the solid line is where it ends.",
               "endview", {"do": "pause", "vectors": ["endview"]}),
            St("The analyser, a second Nicol prism, lets the most light through only when it lines up with the plane. The observer turns "
               "it until the light is brightest.", "analyser", {"until": "dextro", "vectors": ["endview"]}),
            St(f"The dial reads {A:g} degrees CLOCKWISE{ex}. Clockwise, seen facing the light, means dextrorotatory: the (+), or d, form.",
               "dial", {"do": "pause", "vectors": ["endview"]}),
            St(f"Now the tube is filled with its mirror image, the (−)-form, at the same concentration. It twists the plane by exactly the "
               f"same angle the other way: {A:g} degrees anticlockwise — laevorotatory, the (−) or l form.", "endview",
               {"until": "laevo", "vectors": ["endview"]}),
            St("A racemic mixture — equal amounts of the (+) and (−) forms: every clockwise twist is cancelled by an anticlockwise one, so "
               "the plane comes out unturned. α = 0: optically inactive.", "endview", {"until": "racemic", "vectors": ["endview"]}),
            St("What does the angle depend on? Back to the (+)-form, but in a tube TWICE as long: the light meets twice as many molecules, "
               f"so the angle doubles, to {2 * A:g} degrees.", "length", {"until": "longer", "vectors": ["endview"]}),
            St("Now the normal tube, but TWICE the concentration — twice as many molecules in the same length: again the angle doubles.",
               "tube", {"until": "stronger", "vectors": ["endview"]}),
            St("So α grows with the length l and the concentration c. Dividing them out gives Biot's law: specific rotation [α] = α ÷ (l × c), "
               "with l in decimetres and c in grams per millilitre. It is a fixed property of each compound, and the two enantiomers have "
               "equal and opposite values.", "biot", {"until": "formula", "vectors": ["endview", "biot"]})]
        ans = (f"The (+)-enantiomer{(' of ' + nm) if nm else ''} turns plane-polarised light clockwise (dextrorotatory), the (−)-enantiomer "
               "turns it anticlockwise by exactly the same angle (laevorotatory), and a 50:50 racemic mixture does not rotate it (α = 0). "
               "The angle grows with tube length and concentration: [α] = α / (l·c).")
        board = [r"[\alpha] = \dfrac{\alpha}{l\,c}", r"(+):\ \text{clockwise (dextro)}", r"(-):\ \text{anticlockwise, same angle (laevo)}",
                 r"\text{racemic } (\pm):\ \alpha = 0"]
    steps.append({"say": "Final answer: " + ans, "show": "", "sim": {"until": "end", "vectors": ["endview"] + (["biot"] if (calc or not (achiral or numeric)) else [])}})
    explain = ("**Polarimeter:** sodium lamp → polariser (Nicol prism: the O-ray is totally reflected at the Canada balsam layer, only the "
               "E-ray passes, so the light becomes plane-polarised) → sample tube → analyser (Nicol prism), turned until the light is "
               "brightest; the angle turned is the observed rotation α.\n\n**Sign:** clockwise as seen by the observer → dextrorotatory (+); "
               "anticlockwise → laevorotatory (−). Enantiomers rotate by equal and opposite angles; a racemic mixture gives α = 0.\n\n"
               "**Biot's law:** [α] = α / (l·c), l in dm, c in g/mL." + ("\n\n**Working:** " + "; ".join(calc) if calc else "") + "\n\n**Answer:** " + ans)
    return {"title": ("Polarimeter: " + nm if nm else "Polarimeter — how enantiomers rotate plane-polarised light")[:80], "kind": "sim",
            "board": board[:6], "steps": steps, "answer": ans, "explain": explain,
            "sim": {"model": "polarimeter", "params": prm, "vectors": ["endview"], "facts": ans}}

def auto_polarimeter(q: str) -> dict | None:
    """A question about the experiment itself (polarimeter, Nicol prism, plane-polarised light, Biot's law) — no molecule needed."""
    if not _POL_RE.search(q): return None
    nm = next((k for k in _KNOWN_SPEC if re.search(r"\b" + re.escape(k) + r"\b", q, re.I)), "")
    return polarimeter_scene(nm, "chiral", q)

def auto_symmetry(q: str) -> dict | None:
    if _OPT_RE.search(q) or _POL_RE.search(q):            # optical activity: decided from the planes and centre of the real 3D molecule,
        sc = auto_symmetry_any(q) if _OPT_RE.search(q) else None          # then shown in the polarimeter (Nicol prism) experiment
        info = (sc or {}).pop("opt_info", None) if sc else None
        if sc and info and len(info) == 1:
            v = "meso" if info[0]["meso"] else "achiral" if info[0]["achiral"] else "chiral"
            sc["then"] = polarimeter_scene(info[0]["name"], v, q)
            return sc
        if sc: return sc
        return auto_polarimeter(q)
    if not (_SYM_ANY_RE.search(q) or (_POS_RE.search(q) and (any(re.search(rx, q, re.I) for _, rx in _SYM_SOLIDS + _SYM_MOLS)))): return None
    kind = next((k for k, rx in _SYM_SOLIDS if re.search(rx, q, re.I)), None)
    centre_asked = bool(re.search(r"cent(re|er)|inversion|point of symmetry|elements? of symmetry|symmetry elements?", q, re.I))
    poly = next((nm for nm, rx, _ in _SYM_POLY if re.search(rx, q, re.I)), None)
    if not (kind in ("cylinder", "cone", "sphere") and not centre_asked):
        if not kind or centre_asked or poly not in ("cube", "cuboid", "square cuboid", "square pyramid", "triangular prism", "regular tetrahedron"):
            sc = auto_symmetry_any(q)                       # any molecule / solid: planes AND centre found on the real 3D shape
            if sc: return sc
    ms = _mol_symmetry(q)
    if ms: return ms
    if not kind: return None
    s2 = math.sqrt(2) / 2
    # square planes (their sides' directions are chosen by the page), big enough to cover the solid in every direction
    P = lambda pid, n, c=(0, 0, 0), w=3.2, h=None, col="blue": {"id": pid, "type": "plane", "normal": list(n), "c": list(c),
                                                                  "w": max(w, h or 0), "color": col, "opacity": 0}
    planes, groups, solid, extra = [], [], [], []
    if kind == "cube":
        solid = [{"id": "solid", "type": "box", "c": [0, 0, 0], "size": [2, 2, 2], "color": "teal", "opacity": .35, "names": ["cube"]}]
        planes = [P("pA", (1, 0, 0), w=2.9), P("pB", (0, 1, 0), w=2.9), P("pC", (0, 0, 1), w=2.9),
                  P("pD", (s2, s2, 0), w=3.6, h=2.9, col="orange"), P("pE", (s2, -s2, 0), w=3.6, h=2.9, col="orange"),
                  P("pF", (s2, 0, s2), w=3.6, h=2.9, col="purple"), P("pG", (s2, 0, -s2), w=3.6, h=2.9, col="purple"),
                  P("pH", (0, s2, s2), w=3.6, h=2.9, col="green"), P("pI", (0, s2, -s2), w=3.6, h=2.9, col="green")]
        groups = [(["pA"], "This plane passes through the centre, parallel to two opposite faces. It cuts the cube into two identical halves, each the mirror image of the other — so it is a plane of symmetry."),
                  (["pA", "pB", "pC"], "There are three such planes, one parallel to each pair of opposite faces."),
                  (["pD", "pE"], "Now a diagonal plane: it passes through two opposite vertical edges. Again the two halves are mirror images. There are two of these through the vertical edges."),
                  (["pD", "pE", "pF", "pG", "pH", "pI"], "Doing the same through the other pairs of opposite edges gives six diagonal planes in all."),
                  (["pA", "pB", "pC", "pD", "pE", "pF", "pG", "pH", "pI"], "So a cube has three plus six, that is nine planes of symmetry.")]
        ans = "A cube has 9 planes of symmetry (3 parallel to the faces + 6 diagonal planes through opposite edges)."
        board = [r"\text{parallel to faces: } 3", r"\text{through opposite edges: } 6", r"\text{total} = 3 + 6 = 9"]
    elif kind in ("cuboid", "square_cuboid"):
        sq = kind == "square_cuboid"
        size = [2, 2, 3.2] if sq else [3.2, 2, 1.4]
        solid = [{"id": "solid", "type": "box", "c": [0, 0, 0], "size": size, "color": "teal", "opacity": .35, "names": ["cuboid"]}]
        planes = [P("pA", (1, 0, 0), w=2.6, h=3.8 if sq else 2.2), P("pB", (0, 1, 0), w=3.8, h=3.8 if sq else 2.2), P("pC", (0, 0, 1), w=3.8 if not sq else 2.8)]
        groups = [(["pA"], "This plane through the centre, parallel to a pair of opposite faces, splits the cuboid into two mirror-image halves."),
                  (["pA", "pB", "pC"], "There is one such plane for each pair of opposite faces: three in all.")]
        if sq:
            planes += [P("pD", (s2, s2, 0), w=3.2, h=3.8, col="orange"), P("pE", (s2, -s2, 0), w=3.2, h=3.8, col="orange")]
            groups.append((["pA", "pB", "pC", "pD", "pE"], "Because the ends are squares, the two diagonal planes through opposite long edges are also planes of symmetry: five in all."))
            ans = "A cuboid with square ends has 5 planes of symmetry (3 parallel to the faces + 2 diagonal)."
            board = [r"\text{parallel to faces: } 3", r"\text{diagonal (square ends): } 2", r"\text{total} = 5"]
        else:
            groups.append((["pA", "pB", "pC"], "A diagonal plane does NOT work here: the faces are rectangles, so the two halves would not be mirror images. A cuboid has exactly three planes of symmetry."))
            ans = "A cuboid (all edges different) has 3 planes of symmetry."
            board = [r"\text{one per pair of opposite faces}", r"\text{diagonal planes: none (rectangles)}", r"\text{total} = 3"]
    elif kind == "square_pyramid":
        a, H = 1.2, 1.8
        solid = [{"id": "solid", "type": "mesh", "c": [0, 0, -.6], "verts": [[-a, -a, 0], [a, -a, 0], [a, a, 0], [-a, a, 0], [0, 0, H]],
                  "faces": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [3, 2, 1, 0]], "color": "teal", "opacity": .35, "names": ["pyramid"]}]
        planes = [P("pA", (1, 0, 0), (0, 0, .3), w=3, h=2.6), P("pB", (0, 1, 0), (0, 0, .3), w=3, h=2.6),
                  P("pC", (s2, s2, 0), (0, 0, .3), w=3.6, h=2.6, col="orange"), P("pD", (s2, -s2, 0), (0, 0, .3), w=3.6, h=2.6, col="orange")]
        groups = [(["pA"], "This vertical plane passes through the apex and the midpoints of two opposite base edges. The two halves are mirror images."),
                  (["pA", "pB"], "There are two such planes, one for each pair of opposite base edges."),
                  (["pC", "pD"], "The vertical planes through the apex and opposite corners of the square base, along its diagonals, are planes of symmetry too."),
                  (["pA", "pB", "pC", "pD"], "So a square pyramid has four planes of symmetry, all passing through the apex. The base is not one: the top and bottom differ.")]
        ans = "A regular square pyramid has 4 planes of symmetry (all vertical, through the apex)."
        board = [r"\text{through midpoints of opposite edges: } 2", r"\text{through opposite corners: } 2", r"\text{total} = 4"]
    elif kind == "tri_prism":
        r, Hh = 1.2, 1.4
        V = [[r * math.cos(math.radians(90 + 120 * i)), r * math.sin(math.radians(90 + 120 * i)), z] for z in (-Hh, Hh) for i in range(3)]
        solid = [{"id": "solid", "type": "mesh", "c": [0, 0, 0], "verts": V, "faces": [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]],
                  "color": "teal", "opacity": .35, "names": ["prism"]}]
        nv = [(math.cos(math.radians(120 * i)), math.sin(math.radians(120 * i)), 0) for i in range(3)]
        planes = [P("pA", (0, 0, 1), w=3), P("pB", nv[0], w=3, h=3.4, col="orange"), P("pC", nv[1], w=3, h=3.4, col="orange"), P("pD", nv[2], w=3, h=3.4, col="orange")]
        groups = [(["pA"], "The horizontal plane halfway up cuts the prism into two identical, mirror-image halves."),
                  (["pB"], "A vertical plane through one long edge and the middle of the opposite face is also a plane of symmetry."),
                  (["pB", "pC", "pD"], "The end is an equilateral triangle, which has three lines of symmetry, so there are three such vertical planes."),
                  (["pA", "pB", "pC", "pD"], "Altogether, a prism with equilateral triangular ends has four planes of symmetry.")]
        ans = "A right prism with equilateral-triangle ends has 4 planes of symmetry (1 horizontal + 3 vertical)."
        board = [r"\text{horizontal (half-way): } 1", r"\text{vertical (lines of symmetry of the triangle): } 3", r"\text{total} = 4"]
    elif kind == "tetrahedron":
        V = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        solid = [{"id": "solid", "type": "mesh", "c": [0, 0, 0], "verts": V, "faces": [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
                  "color": "teal", "opacity": .35, "names": ["tetrahedron"]}]
        ids = []
        for k, (i, j) in enumerate([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]):     # plane ⟂ edge ij, through the centre
            n = [V[i][t] - V[j][t] for t in range(3)]; ln = math.sqrt(sum(x * x for x in n)); n = [x / ln for x in n]
            ids.append(f"p{k}"); planes.append(P(f"p{k}", n, w=3.4, col="orange" if k else "blue"))
        groups = [(["p0"], "This plane contains one edge of the tetrahedron and the midpoint of the opposite edge. The two halves are mirror images."),
                  (ids, "A regular tetrahedron has six edges, and each gives one such plane: six planes of symmetry.")]
        ans = "A regular tetrahedron has 6 planes of symmetry (one through each edge and the midpoint of the opposite edge)."
        board = [r"\text{one plane per edge}", r"\text{edges} = 6", r"\text{total} = 6"]
    else:                                                      # round solids: infinitely many
        if kind == "sphere":
            solid = [{"id": "solid", "type": "sphere", "c": [0, 0, 0], "r": 1.3, "color": "teal", "opacity": .35, "names": ["sphere"]}]
        elif kind == "cylinder":
            solid = [{"id": "solid", "type": "cylinder", "c": [0, 0, 0], "r": 1, "h": 2.6, "color": "teal", "opacity": .35, "names": ["cylinder"]}]
        else:
            solid = [{"id": "solid", "type": "cone", "c": [0, 0, 1.2], "axis": [0, 0, -1], "h": 2.4, "angle": 30, "double": False,
                      "color": "teal", "opacity": .35, "names": ["cone"]}]
        cz = 0 if kind != "cone" else 0
        planes = [P("pA", (1, 0, 0), (0, 0, cz), w=3, h=3.2), P("pB", (s2, s2, 0), (0, 0, cz), w=3, h=3.2, col="orange"),
                  P("pC", (0, 1, 0), (0, 0, cz), w=3, h=3.2, col="purple"), P("pD", (-s2, s2, 0), (0, 0, cz), w=3, h=3.2, col="green")]
        if kind == "cylinder": planes.append(P("pH", (0, 0, 1), w=3, col="red"))
        if kind == "sphere": planes.append(P("pH", (0, 0, 1), w=3, col="red"))
        what = {"sphere": "through its centre", "cylinder": "containing its axis", "cone": "containing its axis (through the apex and the centre of the base)"}[kind]
        groups = [(["pA"], f"This plane {what} cuts the {kind} into two mirror-image halves."),
                  (["pB"], "Turn the plane a little about the axis: the halves are still mirror images."),
                  (["pC", "pD"], "It works at every angle, so there are infinitely many such planes.")]
        if kind == "cylinder":
            groups.append((["pH"], "The cylinder also has one more: the horizontal plane halfway up, which swaps the top and the bottom."))
            ans = "A cylinder has infinitely many planes of symmetry: every plane containing its axis, plus the horizontal plane through its middle."
        elif kind == "sphere":
            groups.append((["pA", "pB", "pC", "pD", "pH"], "For a sphere every plane through the centre works, in any direction."))
            ans = "A sphere has infinitely many planes of symmetry: every plane through its centre."
        else:
            groups.append((["pA", "pB", "pC", "pD"], "A horizontal plane is NOT a plane of symmetry: the pointed top and the flat base differ."))
            ans = "A right circular cone has infinitely many planes of symmetry: every plane containing its axis."
        board = [r"\text{plane } " + {"sphere": r"\text{through the centre}", "cylinder": r"\supset \text{axis}", "cone": r"\supset \text{axis}"}[kind],
                 r"\text{any angle} \Rightarrow \infty"] + ([r"+\;1 \text{ horizontal (middle)}"] if kind == "cylinder" else [])
    name = {"cube": "cube", "cuboid": "cuboid", "square_cuboid": "cuboid", "square_pyramid": "square pyramid", "tri_prism": "triangular prism",
            "tetrahedron": "regular tetrahedron", "sphere": "sphere", "cylinder": "cylinder", "cone": "cone"}[kind]
    if _SEP_RE.search(q) and kind not in ("sphere", "cylinder", "cone"):    # each plane on its own, then all together
        desc = {"pA": "parallel to the left and right faces, through the centre", "pB": "parallel to the front and back faces, through the centre",
                "pC": "parallel to the top and bottom faces, through the centre"}
        if kind == "cube":
            desc.update({"pD": "diagonal, through one pair of opposite vertical edges", "pE": "diagonal, through the other pair of opposite vertical edges",
                         "pF": "diagonal, through a pair of opposite front-to-back edges", "pG": "diagonal, through the other pair of front-to-back edges",
                         "pH": "diagonal, through a pair of opposite left-to-right edges", "pI": "diagonal, through the other pair of left-to-right edges"})
        elif kind == "square_cuboid":
            desc.update({"pD": "diagonal, through one pair of opposite long edges", "pE": "diagonal, through the other pair of opposite long edges"})
        elif kind == "square_pyramid":
            desc = {"pA": "vertical, through the apex and the midpoints of two opposite base edges", "pB": "vertical, through the apex and the midpoints of the other two base edges",
                    "pC": "vertical, through the apex and one diagonal of the base", "pD": "vertical, through the apex and the other diagonal of the base"}
        elif kind == "tri_prism":
            desc = {"pA": "horizontal, halfway up, swapping the two triangular ends", "pB": "vertical, through one long edge and the middle of the opposite face",
                    "pC": "vertical, through the second long edge and the middle of its opposite face", "pD": "vertical, through the third long edge and the middle of its opposite face"}
        n_ = len(planes)
        groups = [([p_["id"]], f"Plane {k+1} of {n_}: " + desc.get(p_["id"], "it contains one edge and the midpoint of the opposite edge") +
                   ". The two halves on either side are mirror images.") for k, p_ in enumerate(planes)] + \
                 [([p_["id"] for p_ in planes], f"Here are all {n_} planes of symmetry together.")]
    objs = solid + planes
    allp = [p["id"] for p in planes]
    steps = [{"say": f"Here is a {name}. A plane of symmetry cuts a solid into two halves that are exact mirror images of each other.",
              "show": "solid", "sim": {"set": [{"id": "camera", "yaw": -35, "pitch": 22}]}}]
    yaw = -35
    for i, (ids, say) in enumerate(groups):
        yaw += 40
        ch = [{"id": p, "opacity": .55 if p in ids else 0} for p in allp] + [{"id": "camera", "yaw": yaw, "pitch": 24 if i % 2 else 16}]
        steps.append({"say": say, "show": ids[-1], "sim": {"set": ch}})
    steps.append({"say": "Final answer: " + ans, "show": "", "sim": {"set": [{"id": "camera", "yaw": yaw + 30, "pitch": 26}]}})
    s3 = sanitize_scene3d({"scene3d": {"objects": objs, "camera": {"yaw": -35, "pitch": 22, "zoom": 1.05, "spin": 0},
                                       "read": f"planes of symmetry of a {name}"}})
    if not s3: return None
    ids_ok = {o["id"] for o in s3["objects"]}
    for st in steps: st["sim"] = {"set": _s3_set(st["sim"]["set"], ids_ok)}
    explain = (f"**Given:** a {name}.\n\n**To find:** its planes of symmetry.\n\n**Idea:** a plane of symmetry divides the solid into two "
               "congruent halves that are mirror images of each other.\n\n" +
               "\n\n".join(f"**Step {i+1}:** {say}" for i, (_, say) in enumerate(groups)) + "\n\n**Answer:** " + ans)
    return {"title": f"Planes of symmetry of a {name}", "kind": "sim", "board": board, "steps": steps, "answer": ans, "explain": explain,
            "sim": {"model": "scene3d", "params": s3, "vectors": [], "facts": ans}}

# ── A BALL ON A VERTICAL LOOP (loop-the-loop) — the ball really rides the track, slowing at the top; worked exactly ──
_LOOP_RE = re.compile(r"\b(vertical (circular )?loop|loop[- ]the[- ]loop|loop(ed)? track|circular loop|roller ?coaster|loop of radius|"
                      r"(track|ramp|incline)\b.{0,80}\bloop|\bloop\b.{0,80}\b(track|ramp|incline))", re.I)

def auto_loop(q: str) -> dict | None:
    if not _LOOP_RE.search(q): return None
    if re.search(r"\b(string|rope|thread|whirl\w*|friction(?!less)|rough|rolling|rolls without|cylinder|ring|disc|disk|sphere rolls|current|wire loop|coil)\b", q, re.I):
        return None                                                    # strings, friction, rolling bodies: the AI handles these
    num = r"(\d+(?:\.\d+)?)"
    def find(pats):
        for p_ in pats:
            mm = re.search(p_, q, re.I)
            if mm:
                v = float(mm.group(1)); u = (mm.group(2) or "m").lower() if mm.lastindex and mm.lastindex >= 2 else "m"
                return v / 100 if u == "cm" else v
        return None
    R = find([r"radius\s*(?:of\s*)?(?:r\s*=\s*)?" + num + r"\s*(m|cm)\b", r"\br\s*=\s*" + num + r"\s*(m|cm)\b", num + r"\s*(m|cm)\s*radius"])
    h = find([r"height\s*(?:of\s*)?(?:h\s*=\s*)?" + num + r"\s*(m|cm)\b", r"\bh\s*=\s*" + num + r"\s*(m|cm)\b", num + r"\s*(m|cm)\s*(?:high|above)"])
    vb = find([r"(?:speed|velocity)\s*(?:of\s*)?(?:v\s*=\s*)?" + num + r"\s*(m/s|cm/s|m s)"])
    if vb is not None and re.search(r"cm\s*/\s*s", q, re.I): vb /= 100
    mass = _qnum(r"(?:mass|of)\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(kg)\b", q) or (_qnum(r"(\d+(?:\.\d+)?)\s*(g)\b(?!\s*=)", q) or 0) / 1000 or None
    g = _qnum(r"\bg\s*=\s*(\d+(?:\.\d+)?)", q) or 9.8
    fmt = lambda v: _fmt(v, 2)
    # what happens: does it complete the loop?
    hh = h if h is not None else (vb * vb / (2 * g) if vb is not None else None)      # equivalent release height
    sym = R is None
    Rv = R or 1.0
    comp = True if hh is None else hh >= 2.5 * Rv - 1e-9
    # ---- the picture: ramp → loop → exit, one track; the ball rides it with energy-conserving speed ----
    ybot, cx = 360.0, 420.0
    ratio = (hh / Rv) if hh is not None else 2.5
    Rp = min(88.0, 300.0 / max(ratio, 2.0)); Hp = ratio * Rp; cy = ybot - Rp
    ramp = [(60 + (cx - 60) * t / 24, ybot - Hp * (1 + math.cos(math.pi * t / 24)) / 2) for t in range(25)]
    loop_pts = [(cx + Rp * math.cos(math.pi / 2 - i * 2 * math.pi / 48), cy + Rp * math.sin(math.pi / 2 - i * 2 * math.pi / 48)) for i in range(49)]
    exitp = [(cx + 20 * i, ybot) for i in range(1, 11)]
    track = ramp + loop_pts[1:] + exitp
    gpx = 420.0
    detach_note = ""
    if comp:
        path = track
    else:                                   # it does not make it round: rides up the loop, then leaves the track (or slides back)
        rel = hh / Rv
        if rel <= 1:                         # never above the centre: it rises to height h and slides back
            ang = math.acos(max(-1, min(1, 1 - rel)))       # angle from the bottom
            k = max(1, int(48 * ang / (2 * math.pi)))
            up = ramp + loop_pts[1:k + 1]
            path = up + up[::-1]
            detach_note = f"It only rises to {fmt(hh)} m, below the centre of the loop, so it stops and slides back down."
        else:                                # R < h < 2.5R: the normal force becomes zero and it falls off the track
            cphi = (2 * rel - 2) / 3                         # φ from the top where N = 0
            th_b = math.pi - math.acos(cphi)                 # angle from the bottom
            k = max(1, int(48 * th_b / (2 * math.pi)))
            up = ramp + loop_pts[1:k + 1]
            # projectile from the detach point, tangent velocity, until it is back on the track or the floor
            a = math.pi / 2 - k * 2 * math.pi / 48
            Rc = Rp - 9                                                # the ball's centre rides one radius inside the track
            px, py = cx + Rc * math.cos(a), cy + Rc * math.sin(a)
            v2 = max(1.0, 2 * gpx * (Hp - (ybot - py)))
            vv = math.sqrt(v2); tx, ty = math.sin(a), -math.cos(a)                  # direction of travel (anticlockwise on screen)
            vx, vy = vv * tx, vv * ty
            proj = []
            for i in range(1, 60):
                t = i * 0.03; x_, y_ = px + vx * t, py + vy * t + 0.5 * gpx * t * t
                if y_ >= ybot - 9 or (i > 8 and math.hypot(x_ - cx, y_ - cy) >= Rc + 1): break
                proj.append((x_, y_))
            path = up + proj
            ht = Rv * (1 + cphi)
            detach_note = (f"Above {fmt(ht)} m the track can no longer push on it: the normal force becomes zero and it leaves the track, "
                           "falling inside the loop like a projectile.")
    r2 = lambda p_: [round(p_[0], 1), round(p_[1], 1)]
    def ride(P, r=9.0):                        # the ball's centre sits one radius off the track, on its inner side
        out_ = []
        for i, (x_, y_) in enumerate(P):
            a_, b_ = P[max(0, i - 1)], P[min(len(P) - 1, i + 1)]
            dx, dy = b_[0] - a_[0], b_[1] - a_[1]; L_ = math.hypot(dx, dy) or 1
            out_.append((x_ + dy / L_ * r, y_ - dx / L_ * r))
        return out_
    if comp: path = ride(path)
    else:
        n_up = len(up); rid = ride(up)
        path = rid + (rid[::-1] if path[n_up:] == up[::-1] else path[n_up:])
    vb_px = math.sqrt(2 * gpx * Hp)
    objs = [{"id": "track", "type": "curve", "pts": [r2(p_) for p_ in track], "color": "gray", "names": ["track", "loop", "ramp"]},
            {"id": "floor", "type": "line", "x": 20, "y": ybot + 9, "x2": 630, "y2": ybot + 9, "color": "gray"},
            {"id": "ball", "type": "circle", "x": 60, "y": round(ybot - Hp, 1), "r": 9, "fill": "red", "color": "red",
             "move": {"along": [r2(p_) for p_ in path][:120], "speed": round(vb_px, 1), "g": gpx, "loop": False}, "names": ["ball", "object", "block"]},
            {"id": "O", "type": "dot", "x": cx, "y": round(cy, 1), "color": "black", "names": ["centre"]},
            {"id": "Rl", "type": "line", "x": cx, "y": round(cy, 1), "x2": round(cx + Rp, 1), "y2": round(cy, 1), "dash": True, "color": "black",
             "label": "R" if sym else f"R = {fmt(R)} m", "names": ["radius"]},
            {"id": "hdim", "type": "line", "x": 40, "y": ybot, "x2": 40, "y2": round(ybot - Hp, 1), "dash": True, "color": "blue",
             "label": "h" if h is None and vb is None else f"h = {fmt(hh)} m", "names": ["height", "h"]},
            {"id": "T", "type": "dot", "x": cx, "y": round(cy - Rp, 1), "color": "purple", "names": ["top of the loop", "top"]},
            {"id": "mg", "type": "arrow", "x": cx, "y": round(cy - Rp, 1), "x2": cx, "y2": round(cy - Rp + 46, 1), "color": "orange", "label": "mg",
             "names": ["weight", "mg", "gravity"]},
            {"id": "N", "type": "arrow", "x": cx + 14, "y": round(cy - Rp, 1), "x2": cx + 14, "y2": round(cy - Rp + 34, 1), "color": "teal", "label": "N",
             "names": ["normal force", "N", "reaction"]},
            {"id": "vt", "type": "arrow", "x": cx, "y": round(cy - Rp - 12, 1), "x2": cx - 55, "y2": round(cy - Rp - 12, 1), "color": "green",
             "label": "v_top", "names": ["speed at the top", "v top"]},
            {"id": "vbot", "type": "arrow", "x": cx - 20, "y": ybot + 22, "x2": cx + 40, "y2": ybot + 22, "color": "green", "label": "v_bottom",
             "names": ["speed at the bottom", "v bottom"]}]
    gR = g * Rv
    vt_min, vb_min, h_min = math.sqrt(gR), math.sqrt(5 * gR), 2.5 * Rv
    Rs = "R" if sym else fmt(R)
    st = [{"say": "A ball is let go on a smooth track that runs down a ramp and into a vertical loop. Watch it ride round the loop: "
                  "it slows down as it climbs and speeds up again as it comes down.", "show": "ball"},
          {"say": "The loop has radius R and the ball starts at height h above the bottom.", "show": "Rl", "set": [{"id": "hdim", "opacity": 1}]},
          {"say": "The hardest point is the top of the loop. There, both the weight m g and the push of the track N point straight "
                  "down, towards the centre.", "show": "T", "set": [{"id": "mg", "opacity": 1}, {"id": "N", "opacity": 1}]},
          {"say": "Together they give the centripetal force: m g plus N equals m v squared over R. The track can only push, so N can "
                  "not be negative. The slowest it can go is when N is zero, so v at the top must be at least root g R.", "show": "vt",
           "set": [{"id": "vt", "opacity": 1}]},
          {"say": "Energy is conserved on a smooth track. Going from the bottom to the top it climbs 2 R, so v bottom squared equals "
                  "v top squared plus 4 g R, which gives at least 5 g R: v bottom must be at least root 5 g R.", "show": "vbot",
           "set": [{"id": "vbot", "opacity": 1}]},
          {"say": "Released from rest, m g h equals half m v bottom squared, so h must be at least 5 R over 2: two and a half times "
                  "the radius.", "show": "hdim"}]
    board = [r"\text{top: } mg + N = \frac{mv_t^2}{R},\; N \ge 0 \Rightarrow v_t \ge \sqrt{gR}",
             r"\tfrac12 m v_b^2 = \tfrac12 m v_t^2 + mg(2R) \Rightarrow v_b \ge \sqrt{5gR}",
             r"mgh = \tfrac12 m v_b^2 \Rightarrow h \ge \tfrac{5}{2}R"]
    ans_parts = []
    if sym:
        ans_parts.append("minimum height h = 5R/2 (released from rest); minimum speed at the bottom √(5gR), at the top √(gR)")
    else:
        board.append(f"R = {fmt(R)}\\,\\text{{m}}:\\; h_{{min}} = {fmt(h_min)}\\,\\text{{m}},\\; v_{{b,min}} = \\sqrt{{5\\times{fmt(g)}\\times{fmt(R)}}} = {fmt(vb_min)}\\,\\text{{m/s}},"
                     f"\\; v_{{t,min}} = {fmt(vt_min)}\\,\\text{{m/s}}")
        st.append({"say": f"Here R is {fmt(R)} metres, so the minimum height is {fmt(h_min)} metres, the ball needs at least {fmt(vb_min)} metres "
                          f"per second at the bottom, and at least {fmt(vt_min)} metres per second at the top.", "show": "L4"})
        ans_parts.append(f"h_min = 2.5R = {fmt(h_min)} m; v_bottom ≥ √(5gR) = {fmt(vb_min)} m/s; v_top ≥ √(gR) = {fmt(vt_min)} m/s")
    if hh is not None and not sym:
        if comp:
            vt = math.sqrt(max(0.0, 2 * g * (hh - 2 * Rv)))
            line = (f"h = {fmt(hh)} \\ge {fmt(h_min)}:\\; v_t = \\sqrt{{2g(h-2R)}} = {fmt(vt)}\\,\\text{{m/s}}")
            say = (f"With {'h' if h is not None else 'the given speed, equivalent to h'} = {fmt(hh)} metres, which is at least {fmt(h_min)}, the ball DOES go round. "
                   f"At the top its speed is root of 2 g times h minus 2 R, which is {fmt(vt)} metres per second.")
            if mass:
                Nt = mass * (vt * vt / Rv - g); Nb = mass * (2 * g * hh / Rv + g)
                line += f",\\; N_{{top}} = m(\\tfrac{{v_t^2}}{{R}} - g) = {fmt(Nt)}\\,\\text{{N}},\\; N_{{bottom}} = m(g + \\tfrac{{v_b^2}}{{R}}) = {fmt(Nb)}\\,\\text{{N}}"
                say += f" The track pushes with {fmt(Nt)} newtons at the top and {fmt(Nb)} newtons at the bottom."
                ans_parts.append(f"N_top = {fmt(Nt)} N, N_bottom = {fmt(Nb)} N")
            ans_parts.insert(0, f"it completes the loop (h = {fmt(hh)} m ≥ {fmt(h_min)} m), v_top = {fmt(vt)} m/s")
        else:
            line = f"h = {fmt(hh)} < {fmt(h_min)}:\\;\\text{{it does not complete the loop}}"
            say = f"Here h is only {fmt(hh)} metres, less than {fmt(h_min)}, so the ball does NOT make it round. " + detach_note
            ans_parts.insert(0, f"it does NOT complete the loop (h = {fmt(hh)} m < {fmt(h_min)} m)")
        board.append(line)
        st.append({"say": say, "show": "ball"})
    ans = "; ".join(ans_parts)
    st.append({"say": "So the rule to remember: a ball on a smooth vertical loop needs at least root g R at the top, root 5 g R at the "
                      "bottom, and must start at least two and a half radii high.", "show": ""})
    cv = sanitize_canvas({"canvas": {"objects": objs, "read": "ball on a vertical loop: energy + centripetal force"}})
    if not cv: return None
    ids = {o["id"] for o in cv["objects"]}
    steps = []
    for s_ in st:
        o_ = {"say": s_["say"], "show": s_.get("show", "") if s_.get("show", "") in ids or re.match(r"^L\d+$", s_.get("show", "")) else ""}
        ch = [c for c in s_.get("set", []) if c["id"] in ids]
        if ch: o_["sim"] = {"set": ch}
        steps.append(o_)
    explain = ("**Set-up:** a smooth track: a ramp from height h into a vertical loop of radius R"
               + (f" (R = {fmt(R)} m" + (f", h = {fmt(h)} m" if h is not None else "") + (f", v = {fmt(vb)} m/s at the bottom" if vb is not None else "") + ")" if not sym else "") + ".\n\n"
               "**Step 1 — At the top**, weight and normal force both point to the centre:\n\n$$mg + N = \\frac{mv_t^2}{R}$$\n\n"
               "The track can only push (N ≥ 0), so $$v_t \\ge \\sqrt{gR}$$\n\n"
               "**Step 2 — Energy, bottom to top** (it climbs 2R):\n\n$$\\tfrac12 m v_b^2 = \\tfrac12 m v_t^2 + mg(2R) \\Rightarrow v_b \\ge \\sqrt{5gR}$$\n\n"
               "**Step 3 — Release height** (from rest):\n\n$$mgh = \\tfrac12 m v_b^2 \\Rightarrow h \\ge \\tfrac52 R$$\n\n" +
               ("".join(f"**Step {i+4}:**\n\n$${b}$$\n\n" for i, b in enumerate(board[3:]))) +
               (detach_note + "\n\n" if detach_note else "") + "**Answer:** " + ans + ".")
    return {"title": "Ball on a vertical loop", "kind": "sim", "board": board, "steps": steps, "answer": ans, "explain": explain,
            "sim": {"model": "canvas", "params": cv, "vectors": [], "facts": ans}}

def exact_scene(query: str, language: str) -> dict | None:
    """Problems Zippy draws exactly itself. English narration only (other languages go to the AI, which translates)."""
    if language and not language.lower().startswith("en"): return None
    for name, fn in (("step", auto_step), ("ladder", auto_ladder), ("symmetry", auto_symmetry), ("loop", auto_loop)):
        try:
            sc = fn(query)
            if sc:
                print(f"[scene] exact built-in model: {name}"); return sc
        except Exception as e:
            print(f"[exact] {name}: {e}")
    return None

# ─────────────────────────────────────────────────────────────────────
#  CHEMISTRY — exact data worked out by the app (never from the AI's memory) + an expert method for tough questions
# ─────────────────────────────────────────────────────────────────────
# IUPAC standard atomic weights (conventional values; radioactive elements: mass number of the longest-lived isotope)
ATW = {"H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180,
       "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.95, "K": 39.098, "Ca": 40.078,
       "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
       "Zn": 65.38, "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798, "Rb": 85.468, "Sr": 87.62,
       "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95, "Tc": 98.0, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87,
       "Cd": 112.41, "In": 114.82, "Sn": 118.71, "Sb": 121.76, "Te": 127.60, "I": 126.90, "Xe": 131.29, "Cs": 132.91, "Ba": 137.33,
       "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24, "Pm": 145.0, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25, "Tb": 158.93,
       "Dy": 162.50, "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49, "Ta": 180.95, "W": 183.84,
       "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08, "Au": 196.97, "Hg": 200.59, "Tl": 204.38, "Pb": 207.2, "Bi": 208.98,
       "Po": 209.0, "At": 210.0, "Rn": 222.0, "Fr": 223.0, "Ra": 226.0, "Ac": 227.0, "Th": 232.04, "Pa": 231.04, "U": 238.03}
# how most Indian textbooks and exams round them (used when the question doesn't give its own values)
ATW_SCHOOL = {"H": 1, "C": 12, "N": 14, "O": 16, "Na": 23, "Mg": 24, "Al": 27, "Si": 28, "P": 31, "S": 32, "Cl": 35.5, "K": 39, "Ca": 40,
              "Fe": 56, "Cu": 63.5, "Zn": 65.4, "Ag": 108, "Br": 80, "I": 127, "Ba": 137, "Mn": 55, "Cr": 52, "Co": 59, "Ni": 58.7,
              "Pb": 207, "Hg": 200.6, "Au": 197, "F": 19, "Li": 7, "B": 10.8, "Be": 9, "He": 4, "Ne": 20, "Ar": 40}

CHEM_Q_RE = re.compile(
    r"\b(moles?|molar\w*|molal\w*|normality|stoichiometr\w*|limiting reagent|empirical formula|molecular formula|percentage composition|"
    r"equilibri\w*|k_?c|k_?p|ph|poh|pka|pkb|buffer|hydrolysis|solubility product|k_?sp|common ion|"
    r"enthalp\w*|entrop\w*|gibbs|hess|bond (energy|enthalpy|order|angle|length)|born[- ]haber|lattice energy|"
    r"electrochem\w*|nernst|emf|cell potential|electrode potential|electrolysis|faraday|conductance|conductivity|kohlrausch|"
    r"kinetics|rate (constant|law)|half[- ]life|order of (the )?reaction|arrhenius|activation energy|"
    r"colligative|osmotic|freezing point|boiling point|van'?t hoff|raoult|vapou?r pressure|azeotrope|"
    r"hybridi[sz]\w*|vsepr|molecular orbital|dipole moment|ionization (energy|enthalpy)|ionisation (energy|enthalpy)|electron gain|"
    r"electronegativity|oxidation (state|number)|redox|balance\w*|disproportionation|"
    r"coordination|ligands?|cfse|crystal field|spin[- ]only|magnetic moment|unpaired electrons?|isomer\w*|stereoisomer\w*|optical(ly)? activ\w*|"
    r"iupac|major product|minor product|reagent|mechanism|sn ?[12]|e ?[12]|aldol|cannizzaro|grignard|wurtz|friedel|reimer|kolbe|hofmann|"
    r"diazo\w*|ozonolysis|markovnikov|carbocation|carbanion|aromatic\w*|acidic strength|basic strength|acidity|basicity|"
    r"salt analysis|qualitative analysis|precipitate|metallurgy|lanthan\w*|actin\w*|p[- ]block|d[- ]block|f[- ]block|"
    r"unit cell|packing efficiency|crystal lattice|adsorption|colloid\w*|polymer\w*|biomolecule\w*|chemistry|chemical|reaction|compound)\b", re.I)
_FORMULA_HINT = re.compile(r"\b[A-Z][a-z]?\d*(?:[\[(]?[A-Z][a-z]?\d*[\])]?\d*)+\b")         # case-sensitive: H2SO4, KMnO4, NaCl
CHEM_HARD_RE = re.compile(
    r"\b(major product|final product|products? [a-z] and [a-z]|identify (a|b|c|x|y|z)\b|how many (isomers|stereoisomers|structural isomers|"
    r"geometrical isomers|optical isomers|products|unpaired|lone pairs|sigma|pi|bonds)|total number of|number of (possible )?(isomers|"
    r"stereoisomers|products|unpaired electrons)|correct order|increasing order|decreasing order|arrange|match (the )?(column|list)|"
    r"spin[- ]only|cfse|degree of (dissociation|ionisation|ionization)|buffer|solubility product|nernst|van'?t hoff factor|"
    r"limiting reagent|percentage (yield|purity)|equilibrium constant)\b", re.I)

_FORMULA_TOK = re.compile(r"(?<![\w])(\d*\s*[\[(]?[A-Z][A-Za-z0-9()\[\]·.*]*[A-Za-z0-9)\]])(?![\w])")

def parse_formula(f: str) -> dict | None:
    """'CuSO4·5H2O', 'K4[Fe(CN)6]', 'Ca(OH)2' → element counts. None if it isn't a formula."""
    f = f.strip().replace("·", ".").replace("*", ".")
    parts = [x for x in f.split(".") if x]
    if not parts: return None
    total: dict = {}
    for part in parts:
        m = re.match(r"^(\d+)(.*)$", part); mult = int(m.group(1)) if m else 1; body = m.group(2) if m else part
        stack = [{}]; i = 0
        while i < len(body):
            ch = body[i]
            if ch in "([":
                stack.append({}); i += 1
            elif ch in ")]":
                if len(stack) < 2: return None
                i += 1; n = re.match(r"\d+", body[i:]); k = int(n.group(0)) if n else 1; i += len(n.group(0)) if n else 0
                top = stack.pop()
                for e, c in top.items(): stack[-1][e] = stack[-1].get(e, 0) + c * k
            else:
                m2 = re.match(r"([A-Z][a-z]?)(\d*)", body[i:])
                if not m2 or m2.group(1) not in ATW: return None
                e = m2.group(1); k = int(m2.group(2) or 1)
                stack[-1][e] = stack[-1].get(e, 0) + k; i += len(m2.group(0))
        if len(stack) != 1: return None
        for e, c in stack[0].items(): total[e] = total.get(e, 0) + c * mult
    return total or None

_NOT_FORMULA = {"I", "In", "He", "No", "As", "At", "Be", "Co", "Hi", "Ok", "So", "Ca", "Am", "Ho", "Pa", "Es", "Cm", "Bi", "Po", "Ne", "Os",
                "Fe", "Mo", "Re", "Ti", "Ta", "Tb", "Pb", "Si", "Ga", "Ge", "Ar", "Er", "Nb", "Np", "Sn", "Ce", "Cs", "Pd", "Pt", "Au",
                "Ag", "Cu", "Zn", "Ni", "Na", "Mg", "Al", "Cl", "Br", "Cr", "Mn", "Kr", "Xe", "Rn", "Li", "B", "C", "N", "O", "F", "P",
                "S", "K", "V", "Y", "U", "W", "H"}

def chem_facts(q: str) -> str:
    """Exact numbers for the formulas and ions in a question: molar masses, ion configurations, unpaired electrons."""
    out, seen = [], set()
    qf = re.sub(r"\((?:I{1,3}|IV|VI{0,3}|V|0)\)", "", q)                                  # Cr(III): an oxidation state, not iodine
    qf = re.sub(r"(?<=[\])A-Za-z\d])\s*\^?\{?\d*\s*[+\-−]\}?(?=[\s,.;:)]|$)|[⁰¹²³⁴⁵⁶⁷⁸⁹]*[⁺⁻]", "", qf)   # charges: Mn2+, [Fe(CN)6]3−, SO₄²⁻
    for tok in _FORMULA_TOK.findall(qf)[:30]:
        t = re.sub(r"\s+", "", tok).strip(".")
        t = re.sub(r"(\^?[0-9]*[+\-−]|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)$", "", t)      # drop a written charge
        if t in seen or t in _NOT_FORMULA or len(t) > 40: continue
        comp = parse_formula(t)
        if not comp or (len(comp) < 2 and not re.search(r"\d", t)): continue
        seen.add(t)
        mm = sum(ATW[e] * c for e, c in comp.items())
        sch = sum(ATW_SCHOOL.get(e, ATW[e]) * c for e, c in comp.items())
        out.append(f"M({t}) = {mm:.2f} g/mol" + (f" (with textbook values {'/'.join(f'{e}={ATW_SCHOOL[e]:g}' for e in comp if e in ATW_SCHOOL)}: {sch:.2f})"
                                                  if abs(sch - mm) > 0.05 else ""))
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−", "0123456789+--")
    for m in re.finditer(r"\b([A-Z][a-z]?)\s*(?:\^\s*\{?\s*(\d?)\s*([+\-])\s*\}?|(\d?)([+\-])(?![\w\d])|([⁰¹²³⁴⁵⁶⁷⁸⁹]*[⁺⁻])|\((I{1,3}|IV|VI{0,3}|V)\))",
                         q.replace("−", "-")):
        sym = m.group(1)
        if sym not in EL_SYM: continue
        Z = EL_SYM.index(sym)
        if m.group(7):
            qv = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7}[m.group(7)]
        else:
            raw = (m.group(2) or "") + (m.group(3) or "") if m.group(3) else ((m.group(4) or "") + (m.group(5) or "") if m.group(5) else (m.group(6) or "").translate(sup))
            mm = re.match(r"^(\d*)([+\-])$", raw)
            if not mm: continue
            qv = int(mm.group(1) or 1) * (1 if mm.group(2) == "+" else -1)
        if not (21 <= Z <= 30 or 39 <= Z <= 48 or 57 <= Z <= 80) or qv <= 0 or qv > 4: continue    # transition-metal ions
        key = f"{sym}{qv}+"
        if key in seen: continue
        seen.add(key)
        cfg = el_config(Z, qv)
        occ = cfg["occ"]
        unp = sum((e if e <= 2 * l + 1 else 2 * (2 * l + 1) - e) for (n, l), e in occ.items())
        dn = sum(e for (n, l), e in occ.items() if l == 2 and n == max((nn for (nn, ll) in occ if ll == 2), default=0))
        std = " ".join(f"{n}{'spdf'[l]}{e}" for (n, l), e in sorted(occ.items()) if (n, l) not in ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1)) or Z < 21)
        out.append(f"{key}: d{dn}, outer configuration {std}; as a free ion (or with weak-field ligands) {unp} unpaired electron(s), "
                   f"spin-only μ = √(n(n+2)) = {math.sqrt(unp * (unp + 2)):.2f} BM — strong-field ligands (CN⁻, CO, en, NH₃ with Co³⁺…) may pair them")
    return "\n".join(out[:14])

CHEM_RULES = """
## CHEMISTRY — work like a careful examiner
- Use the EXACT DATA block (worked out by the app) for molar masses and ion configurations; if the question gives its own atomic
  masses or constants, use THOSE instead.
- Constants: R = 8.314 J/(mol·K) = 0.0821 L·atm/(mol·K); F = 96485 C/mol; N_A = 6.022×10²³; h = 6.626×10⁻³⁴ J s; 2.303RT/F = 0.0591 V at 298 K;
  Kw = 1.0×10⁻¹⁴ at 298 K; 1 atm = 1.013 bar; STP molar volume 22.4 L (old) / 22.7 L (IUPAC, 1 bar) — say which you use.
- Equations: balance atoms AND charge (redox: ion–electron method); state physical states where they matter.
- Numericals: write the formula, substitute with units, compute carefully (logs: log 2 = 0.301, log 3 = 0.477), keep sensible
  significant figures, and check the answer is chemically reasonable (pH 0–14 for usual solutions, ΔG < 0 when K > 1, etc.).
- Organic: name every reagent's role, go through the mechanism (carbocation rearrangements, Markovnikov vs peroxide effect,
  SN1/SN2/E1/E2 by substrate/base/solvent, stereochemistry: inversion/racemisation, cis/trans, R/S), give the MAJOR product with reason.
- Inorganic: oxidation state → d-electron count → ligand field strength → pairing → hybridisation/geometry → magnetic moment;
  count isomers systematically (geometrical first, then optical for each) and list them; remember the standard exceptions
  (Cr, Cu configurations; inert pair effect; anomalous behaviour of the first member of a group).
- Orders/trends: give the order AND the reason for each place, flagging known exceptions.
"""

CHEM_SOLVER = ("You are an expert chemistry examiner (JEE Advanced / NEET / olympiad level). Solve the question rigorously and correctly.\n"
               "1. Identify exactly what is asked and every given value (with units); note the data the app supplies under EXACT DATA.\n"
               "2. Physical chemistry: state the law/equation, substitute with units, calculate carefully.\n"
               "3. Organic: identify each reagent's role, work through the mechanism step by step (intermediates, rearrangements, "
               "stereochemistry), and justify the MAJOR product.\n"
               "4. Inorganic: oxidation state → electron configuration → ligand field → pairing → hybridisation/geometry → magnetism; "
               "count isomers systematically and list them.\n"
               "5. For multiple-choice / multiple-correct questions, judge EVERY option on its own line as ✅ True or ❌ False with the reason.\n"
               "6. Check: atoms and charge balanced, units consistent, value chemically reasonable, known exceptions considered.\n"
               "Use LaTeX in $..$ / $$..$$ and \\ce{..} for formulas. End with a line: **Final answer:** ….")

def is_chem(q: str) -> bool:
    if re.search(r"\b(code|python|javascript|program)\b", q, re.I): return False
    if CHEM_Q_RE.search(q): return True
    return any((c := parse_formula(t)) and len(c) >= 2 for t in _FORMULA_HINT.findall(q)[:10])

def is_hard_chem(q: str) -> bool:
    return is_chem(q) and bool(CHEM_HARD_RE.search(q) or HARD_RE.search(q) or (len(q) > 260 and SOLVE_RE.search(q)))

# ── Arithmetic check: the solver lists its key calculations; the app recomputes each one exactly ──
CHECK_TAIL = ("\n\nAt the very end add a block exactly like this, one line per key calculation, using only numbers (never letters), "
              "+ - * / ^ ( ), ln(), log10(), exp(), sqrt(), sin(), cos(), tan() (radians), pi:\n"
              "```check\nname = expression => the value you stated\n```")

def _safe_eval(expr: str):
    import ast, operator as op
    expr = expr.replace("^", "**").replace("×", "*").replace("−", "-").replace("÷", "/")
    expr = re.sub(r"(\d)\s*\*\s*10\s*\*\*\s*\(?\s*(-?\d+)\s*\)?", r"\1e\2", expr)
    fns = {"ln": math.log, "log": math.log10, "log10": math.log10, "exp": math.exp, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
           "tan": math.tan, "abs": abs}
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos}
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.Name) and n.id in ("pi", "e"): return math.pi if n.id == "pi" else math.e
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 400: raise ValueError("too big")
            return ops[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops: return ops[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns and len(n.args) == 1:
            return fns[n.func.id](ev(n.args[0]))
        raise ValueError("not allowed")
    return float(ev(ast.parse(expr, mode="eval")))

def check_arithmetic(text: str) -> tuple[str, list[str]]:
    """Strip the ```check block and return (clean text, mistakes found)."""
    m = re.search(r"```check\s*\n([\s\S]*?)```", text or "")
    if not m: return text, []
    errs = []
    for line in m.group(1).splitlines()[:25]:
        mm = re.match(r"\s*([^=]{1,40}?)\s*=\s*(.+?)\s*=>\s*(.+?)\s*$", line)
        if not mm: continue
        name, expr, stated = mm.groups()
        sv = re.search(r"-?\d+(?:\.\d+)?(?:\s*(?:e|×\s*10\^?)\s*\(?-?\d+\)?)?", stated.replace(",", ""))
        if not sv: continue
        try:
            stated_v = _safe_eval(re.sub(r"\s*×\s*10\^?\(?(-?\d+)\)?", r"e\1", sv.group(0)))
            true_v = _safe_eval(expr)
        except Exception:
            continue
        if not math.isfinite(true_v): continue
        tol = max(abs(true_v) * 0.01, 1e-12)
        if abs(true_v - stated_v) > tol:
            errs.append(f"{name.strip()}: {expr.strip()} = {true_v:.6g}, not {stated.strip()}")
    clean = (text[:m.start()] + text[m.end():]).rstrip()
    return clean, errs

ANIM_FAIL_NOTE = ("_The animation is still being built and checked — it will appear below as soon as it passes Zippy's "
                  "correctness check._")

def _is_animated(sc: dict | None) -> bool:
    """A real moving picture (simulation, custom/3D animation, traced graph or figure), not just a board of equations."""
    return bool(sc and (sc.get("sim") or sc.get("graph") or sc.get("geometry")))

def _scene_body(sc: dict, limit: int = 9000) -> str:
    """The animation as the reviewer (and the repairer) sees it: what is drawn, where, how it moves, and what is said."""
    sim = sc.get("sim") or {}
    show = {k: sc.get(k) for k in ("title", "kind", "board", "answer", "graph", "geometry")}
    show["steps"] = [{k: st.get(k) for k in ("say", "show", "sim", "g", "calc") if st.get(k)} for st in sc.get("steps") or []]
    if sim:
        s2 = json.loads(json.dumps(sim, ensure_ascii=False))
        s2.pop("facts", None)
        prm = s2.get("params") if isinstance(s2.get("params"), dict) else None
        if prm and isinstance(prm.get("objects"), list):            # custom animation: what each object is, where, and how it moves
            prm["objects"] = [{k: o.get(k) for k in ("id", "type", "label", "text", "x", "y", "x2", "y2", "w", "h", "r", "q", "angle",
                                                     "color", "move", "kind", "ri", "expr", "pts", "on", "c", "a", "b", "axis", "normal",
                                                     "tilt", "rot", "size", "double", "plane", "of", "ex", "ey", "ez", "tr", "xr", "yr",
                                                     "el", "order", "verts", "faces", "opacity", "names") if o.get(k) is not None}
                              for o in prm["objects"][:70]]
        show["sim"] = s2
    if sc.get("explain"): show["explain"] = str(sc["explain"])[:1500]
    body = json.dumps(show, ensure_ascii=False)
    if len(body) > limit:
        show.pop("explain", None); body = json.dumps(show, ensure_ascii=False)
    return body if len(body) <= limit else body[:limit] + "…"

_REVIEW_SYS = ("You are a strict senior examiner in physics, chemistry, biology and mathematics. A student will watch this animated "
               "explanation, so it must contain NO mistakes. Check it against the question and against correct textbook science:\n"
               "• facts, definitions, formulas, numbers, units, signs and the final answer;\n"
               "• the order of the steps (cause before effect, each stage in its real sequence);\n"
               "• the picture: every labelled part is the right thing, in a sensible place, TOUCHING what it should touch (a ladder's "
               "foot on the floor and its top on the wall, a block on its surface, a string on its pulley), and anything that moves goes "
               "the RIGHT way (conventional current + to − outside a cell, electrons the opposite way; field lines N→S and away from + "
               "charge; blood, light rays, particles, reactions and graphs in their true direction and shape);\n"
               "• every step talks about something that is actually in the picture, and what it says matches what is shown.\n"
               "• 3D scenes (model scene3d): every solid, plane and point sits where it should in space (a cutting plane really "
               "passes through the solid it cuts; a section is the right curve for the plane's tilt — circle, ellipse, parabola, "
               "hyperbola; vectors start at the right point and point the right way; the camera turns to show the part being "
               "explained), and every step changes the 3D scene;\n"
               "Ignore style, wording, colours, missing extras and small layout choices — report ONLY definite errors a teacher would "
               "mark wrong. Each error must say exactly WHAT to change (which object id / step number / value, and to what).\n"
               "Then give a verdict: \"fix\" when the animation is basically right and only some parts need correcting (the usual "
               "case), or \"redo\" ONLY when it is wrong at its core — it explains a different concept or problem, uses a model that "
               "cannot show this at all, or most of the picture is wrong — so repairing it would be pointless.\n"
               'Reply with ONLY JSON: {"ok": true} or {"ok": false, "verdict": "fix"|"redo", "errors": ["step 3: … → …", "object P: … → …"]}')

def _review_full(query: str, sc: dict, language: str) -> tuple[list[str], bool]:
    """A strict examiner checks the finished animation against the question before anyone sees it.
    Returns (the definite mistakes, whether it is wrong at its core and must be built again from scratch)."""
    if (sc.get("sim") or {}).get("facts"): return [], False   # built from exact, computed facts: nothing to guess
    try:
        raw, used = llm_patient([{"role": "system", "content": _REVIEW_SYS},
                                 {"role": "user", "content": f"QUESTION: {query[:1500]}\n\nANIMATION (JSON):\n{_scene_body(sc)}"}],
                                "chat", max_tokens=750, temperature=0.0, json_mode=True, max_wait=15)
    except Exception as e:
        print(f"[review] skipped: {e}"); return [], False
    d = _parse_json(raw)
    if not isinstance(d, dict): return [], False
    errs = [str(e).strip()[:240] for e in (d.get("errors") or []) if str(e).strip()][:6]
    if d.get("ok") is True and not errs: return [], False
    redo = str(d.get("verdict") or "").lower().strip() == "redo" and bool(errs)
    print(f"[review] {len(errs)} problem(s){' — REDO' if redo else ''} via {used}: {'; '.join(errs)[:300]}")
    return errs, redo

def _review_scene(query: str, sc: dict, language: str) -> list[str]:
    return _review_full(query, sc, language)[0]

def _confirm_errors(query: str, sc: dict, errs: list[str]) -> list[str]:
    """Reviewers sometimes complain about things that are fine. When complaints survive a fix, a second examiner keeps
    only the real ones — so a correct animation is never thrown away because of a false alarm."""
    if not errs: return []
    system = ("You double-check another examiner's complaints about an animated explanation. For EACH complaint decide, using only the "
              "question and correct textbook science, whether it is a REAL error a teacher would mark wrong. A complaint is NOT real if the "
              "animation already does what it asks, if it only wants extra detail or a different (equally correct) style, or if the "
              "complaint itself is scientifically wrong. Reply with ONLY JSON: {\"real\": [numbers of the real complaints, from 1]}")
    lst = "\n".join(f"{i+1}. {e}" for i, e in enumerate(errs))
    try:
        raw, _ = llm_patient([{"role": "system", "content": system},
                              {"role": "user", "content": f"QUESTION: {query[:1500]}\n\nANIMATION (JSON):\n{_scene_body(sc, 7000)}\n\nCOMPLAINTS:\n{lst}"}],
                             "chat", max_tokens=200, temperature=0.0, json_mode=True, max_wait=15)
    except Exception as e:
        print(f"[confirm] skipped: {e}"); return errs
    d = _parse_json(raw)
    if not isinstance(d, dict) or not isinstance(d.get("real"), list): return errs
    keep = [errs[int(i) - 1] for i in d["real"] if isinstance(i, (int, float)) and 1 <= int(i) <= len(errs)]
    if len(keep) < len(errs): print(f"[confirm] {len(errs) - len(keep)} false alarm(s) dropped, {len(keep)} real")
    return keep

_CHANGE_RE = re.compile(r"\b(only|just the|instead|slow(er|ly)?|faster|zoom\w*|from (the )?(top|side|above|below|front|back)|top view|"
                        r"side view|colou?r(ed|s)?\b|without|bigger|larger|smaller|highlight\w*|rotat(e|ing) (it|the)|turn (it|the)|"
                        r"change (it|the|to)|differently|also show|add (a|an|the)|remove|hide|label (the|each|all)|name (the|each)|mark (the|each)|"
                        r"show (me )?(the )?(bond angles?|lone pairs?|distances?|axis|axes|cent(re|er)|forces?|graph)|compare|versus|vs)\b", re.I)

_MOTION_RE = re.compile(r"\b(mov\w*|travel\w*|tracks?|paths?|orbit\w*|spiral\w*|helix|helical|loops?|roll\w*|slid\w*|falls?|falling|"
                        r"trajector\w*|rotat\w*|revolv\w*|spin\w*|flow\w*|circular motion|swing\w*|oscillat\w*|bounc\w*|projectile|"
                        r"race|runs?|running|drives?|cycloid|figure[- ]?(8|eight)|zig ?zag|wav\w*)\b", re.I)

def _plan_scene(query: str, language: str, need3d: bool) -> str:
    """Think before drawing: a short animation plan — what is on screen and where, the EXACT path of anything that moves
    (as an equation the page can draw), how its speed changes, and the order in which the parts appear. The builder
    then follows it. One small call; it is what lets the AI 'imagine' motions it has no ready-made model for."""
    system = ("You are an expert science/maths animator planning an animation BEFORE it is built. Think it through carefully, "
              "then write a compact plan. Canvas is 640×400 px (y down) for 2D; world units with z up for 3D.\n"
              "Plan:\n1. CONCEPT: the one idea the animation must make clear, and the correct science/maths behind it.\n"
              "2. MODEL: canvas (2D custom) or scene3d (3D) — or a ready model if one obviously fits.\n"
              "3. OBJECTS: each with an id, what it is, and its exact position/size (px or world units). Tracks and paths "
              "given as EQUATIONS: 2D polar r(t) in px with t in radians (a spiral: polar '12+9*t', tr [0, 18.85]) or fx(t), fy(t) "
              "(px from an origin, y up); 3D ex(t), ey(t), ez(t). Check the numbers fit the screen.\n"
              "4. MOTION: what moves, ON which path id, which direction, where it starts, how its speed changes and WHY "
              "(e.g. slower when higher — energy; faster when closer — Kepler).\n"
              "5. STEPS (4–7): for each, what the voice says (one idea) and which object ids appear or change in it — parts "
              "appear one by one in the order they are explained; the last step shows everything.\n"
              "Be precise and physically correct. Plain text, at most 220 words.")
    try:
        raw, used = llm_patient([{"role": "system", "content": system},
                                 {"role": "user", "content": f"Plan an animation for: {query[:1500]}" + (" (it must be 3D)" if need3d else "")}],
                                "chat", max_tokens=700, temperature=0.3, max_wait=20, reasoning="medium")
        plan = (raw or "").strip()
        if len(plan) > 80:
            print(f"[plan] {len(plan)} chars via {used}")
            return plan[:2200]
    except Exception as e:
        print(f"[plan] skipped: {e}")
    return ""

def make_scene(query: str, language: str, ctx: str = "", solution: str = "", explicit: bool = False, budget: float = 100,
               max_rounds: int = 4, seed: dict | None = None, seed_errs: list | None = None, progress=None,
               give_best: bool = False, no_exact: bool = False, edit: str = "") -> dict | None:
    """A visual explanation that gets better every round until it is right.
    Each round: REPAIR the best version so far (keeping everything that is right) → strict review → second opinion on
    complaints that survive a fix. Only when the reviewer says the animation is wrong at its core ("redo") is it thrown
    away and designed again from scratch — with every earlier mistake listed so none comes back. Repairs, redesigns and
    3D scenes are thought through first (reasoning on). The best version is always kept, so a round never makes it worse.
    give_best: when the rounds or the time run out, return the best version (with '_errs' = what is still flagged)."""
    say = progress or (lambda s: None)
    ex = None if no_exact else exact_scene(query, language)
    if ex:                                                # drawn exactly from the geometry: nothing to check or fix …
        if not _CHANGE_RE.search(query): return ex
        # … unless the user asked for something the ready-made animation doesn't do ('only', 'from the top', 'label …'):
        # the AI gets the exact animation and edits it to match the request, keeping every number and position
        say("Adapting the animation to exactly what you asked…")
        req = ("THE USER ASKED FOR THIS — apply it exactly, keeping everything else (all numbers, positions, equations and "
               f"facts in this animation are correct; do not change them): {query[:400]}")
        out = make_scene(query, language, ctx, solution, explicit, budget=min(budget, 90), max_rounds=2, seed=ex, seed_errs=[req],
                         progress=progress, give_best=True, no_exact=True)
        if out and not out.get("_errs") and out is not ex: return out
        print("[scene] could not adapt the exact animation — showing it as it is")
        return ex
    t0 = time.time()
    need3d = bool(WANTS_3D_RE.search(query)) or bool(re.search(r"\b(" + _S3_SEC + r")\b", query, re.I))
    need_mech = needs_mechanism(query) and not need3d
    def good(x):                                    # a real animation — and a 3D one when 3D was asked for
        if need_mech: return is_mechanism_scene(x)   # how something forms: only a moving mechanism will do
        return _is_animated(x) and (not WANTS_3D_RE.search(query) or ((x.get("sim") or {}).get("model") in _3D_MODELS))
    note3d = ("\n\n(This needs a 3D ANIMATION: use kind 'sim' with model 'scene3d' (or 'space' for spinning / rolling rigid "
              "bodies, 'molecule' for molecules) — never a flat 2D drawing. PLAN IT FIRST: list every object with its exact "
              "coordinates, sizes and angles, check that each one sits where it must (a cutting plane passes through the solid, "
              "vectors start at the right point), then write the steps — every step changes the 3D scene with 'set' (move or tilt "
              "objects, grow curves, turn the camera to the part being explained).)" if need3d else "")
    force_note = ("\n\n(The user EXPLICITLY asked for an ANIMATION. A board of equations alone is NOT enough: use kind 'sim' with a "
                  "model that fits, or the CUSTOM ANIMATION / 3D ANIMATION tools, so the picture really moves step by step as the voice "
                  "explains it. Every object, label, direction and step must be scientifically correct.)")
    base_q = query + (force_note if explicit else "") + note3d + (MECH_NOTE if need_mech else "")
    simple = ("\n\n(Keep it simple and complete: valid JSON in the schema, 4-6 steps, board of 2-5 lines, "
              "and a sim, graph or geometry that shows this exact problem.)")
    best, best_errs, best_redo = (seed, list(seed_errs or []), False) if seed else (None, None, False)
    history: list[str] = list(seed_errs or [])           # every mistake ever found: no version may bring one back
    edit_pending = bool(edit and seed)                    # the student asked to change the animation they are looking at
    if edit_pending: history = []
    stale, builds, redos, last_body = 0, 0, 0, ""
    fresh = best is None                                  # build from scratch (first time, or after a 'redo' verdict)
    plan = ""
    if fresh and (explicit or need3d or _MOTION_RE.search(query)) and budget > 40 and not need_mech:
        say("Thinking through the animation: what to draw, how it moves, in what order…")
        plan = _plan_scene(query, language, need3d)
    plan_note = ("\n\nYOUR ANIMATION PLAN (worked out first — follow it: same objects, positions, path equations, motion "
                 "and step order; fix it only where it is wrong):\n" + plan) if plan else ""
    def left(): return budget - (time.time() - t0)
    def better(sc_, e_, r_):
        if best is None: return True
        if (explicit or need_mech) and good(sc_) != good(best): return good(sc_)
        if best_redo != r_: return best_redo              # a sound design beats one that is wrong at its core
        return len(e_) <= len(best_errs)                   # a tie goes to the newer, repaired version
    for rnd in range(max_rounds + 1):
        if left() < 12: break
        if fresh:                                         # 1a. design it (again) from scratch, thinking it through
            say("Building the animation…" if best is None else "The checker found it wrong at its core — redesigning it from scratch…")
            avoid = ("\n\nEARLIER VERSIONS WERE WRONG. Think it through again from the science and avoid ALL of these mistakes: "
                     + " | ".join(history)[:1800]) if history else ""
            sc = _make_scene(base_q + plan_note + avoid + (simple if builds >= 2 else ""), language, ctx, solution,
                             force=builds >= 1 and explicit, think="high" if (history or need3d) else "")
            builds += 1
            if sc is None:
                if builds >= 3 and left() < 40: break
                time.sleep(min(6, max(0, left() - 12)))    # the free models are busy: wait a moment, then try again
                continue
            fresh = False
        else:                                             # 1b. repair the best version: keep what's right, fix what's flagged
            if not best_errs: break
            if edit_pending:                              # an edit: first apply the STUDENT's change to the version they saw
                say("Applying your change to the animation…")
                fix = ("\n\nTHE STUDENT WATCHED YOUR PREVIOUS ANIMATION (given below) AND ASKED FOR THIS CHANGE: " + edit[:600] +
                       "\nApply it FULLY — add the stages, arrows, objects, steps and board lines it needs, change what it asks to "
                       "change, remove what it asks to remove — and keep everything else that is right. The steps must narrate "
                       "the new parts as they happen. Every fact must still be scientifically correct.")
            else:
                say(f"Improving it: fixing {len(best_errs)} problem{'s' if len(best_errs) != 1 else ''} the checker found (round {rnd})…")
                fix = ("\n\nA STRICT REVIEWER CHECKED YOUR PREVIOUS ANIMATION (given below) AND FOUND THESE MISTAKES. Think about why each "
                       "one is wrong and what the correct science is, then fix every one: " + " | ".join(best_errs) +
                       ("\nMistakes found in earlier versions that must NOT come back: " + " | ".join(h for h in history if h not in best_errs)[:1500]
                        if len(history) > len(best_errs) else ""))
            sc = _make_scene(base_q + fix, language, ctx, solution, force=edit_pending or ((explicit or need_mech) and not good(best)), prev=best, think="medium")
            if sc is None:
                stale += 1
                if stale >= 2: break
                continue
            if edit_pending:                              # the edited version replaces the old one, whatever the checker says next
                edit_pending = False
                best, best_errs, best_redo = None, None, False
        # 2. check it (skip when nothing changed)
        body = _scene_body(sc)
        if body == last_body:
            stale += 1
            if stale >= 2: break
            continue
        last_body = body
        say("Checking every fact, label and direction…")
        errs, redo = _review_full(query, sc, language)
        if errs and not redo and best is not None and best_errs and len(errs) >= len(best_errs):
            errs = _confirm_errors(query, sc, errs)          # complaints survived a fix: a second opinion drops false alarms
        if need_mech and not is_mechanism_scene(sc):
            errs = errs + ["the student asked HOW it forms, but this only shows a still structure — use the molecule 'mechanism' "
                           "mode with at least 2 stages and curved arrows so the electrons, bonds and atoms actually move"]
        elif explicit and not good(sc):
            errs = errs + ["it is not an animation — use kind 'sim' (canvas / scene3d / a model) so the picture moves step by step"]
        history += [e for e in errs if e not in history]
        if better(sc, errs, redo):
            stale = 0 if (best is None or len(errs) < len(best_errs) or (best_redo and not redo)) else stale + 1
            best, best_errs, best_redo = sc, errs, redo
        else:
            stale += 1
        if not best_errs:
            say("Passed the check ✓")
            print(f"[scene] passed the check after {rnd + 1} round(s), {time.time() - t0:.0f}s")
            return best
        if redo and redos < 2:                            # the AI judged it wrong at its core: design it again
            redos += 1; fresh = True; last_body = ""
            continue
        if stale >= 2:
            print("[scene] no progress for 2 rounds — stopping this pass")
            break
    if best is None: return None
    if not best_errs: return best
    if give_best:
        best = dict(best); best["_errs"] = best_errs
        return best
    print("[scene] still has mistakes — not shown yet"); return None

def finish_scene(sc: dict | None) -> dict | None:
    """Last pass before a scene leaves the server: internal fields go, and a picture the checker still had doubts about says so."""
    if not sc: return sc
    errs = sc.pop("_errs", None)
    if errs:
        note = ("> ⚠️ **Checker's note:** Zippy rebuilt this animation several times. Its reviewer still flags: " +
                "; ".join(str(e) for e in errs[:3]) + ". Read the worked steps with this in mind.\n\n")
        sc["explain"] = note + str(sc.get("explain") or "")
    return sc


_NUMW = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5, "both": 2}
def _system_feedback(cand: dict, query: str) -> str:
    """Does the drawing hold what the question describes? A wedge, an incline, a pulley, a spring, a string, the right number of bodies,
    a movable wedge drawn movable, nothing overlapping, and steps that point at parts that exist. Mistakes go back to the AI to fix."""
    sd = cand.get("sim") if isinstance(cand, dict) and isinstance(cand.get("sim"), dict) else None
    if not sd: return ""
    q = query.lower(); errs = []
    model = str(sd.get("model") or "")
    many = re.search(r"\b(pulley|atwood|two blocks|three blocks|blocks? [a-c]\b|connected by|tied|string|rope|wedge of mass|free to (move|slide)|movable wedge|on top of|stacked)\b", q)
    if model in ("incline", "projectile", "pendulum", "spring", "circular") and many and not re.search(r"\bsimple pendulum\b", q):
        return (f"the question has several bodies or a link ({many.group(0)}) but model '{model}' can only show one body — "
                "use model 'system' and draw every body, string, pulley and surface where it really is")
    if model != "system": return ""
    sy = sd.get("system") if isinstance(sd.get("system"), dict) else (sd.get("params") if isinstance(sd.get("params"), dict) else sd)
    raw = [b for b in (sy.get("bodies") or []) if isinstance(b, dict)]
    bad = sorted({str(b.get("shape")) for b in raw if b.get("shape") and str(b["shape"]).lower().strip() not in SYS_SHAPES | set(SYS_ALIAS)})
    if bad: errs.append(f"unknown shapes {bad[:4]} — use box, circle, rod, point, wedge, or polygon with 'pts' (world points) for any other outline")
    out = sanitize_system(sy, query)
    if not out: return "the system has no valid bodies — give each body an id, shape, mass and position in metres"
    B, L, S = out["bodies"], out["links"], out["surfaces"]
    sloped = [f for f in S if abs(f["to"][1] - f["from"][1]) > 1e-3 and abs(f["to"][0] - f["from"][0]) > 1e-3]
    polys = [b for b in B if b["shape"] == "polygon"]
    if re.search(r"\bwedge\b", q) and not polys:
        errs.append("the question has a wedge but your drawing has none — add it as a body: {\"id\":\"W\",\"shape\":\"wedge\",\"m\":M,\"x\":left end of base,"
                    "\"y\":0,\"w\":base,\"theta\":angle,\"rise\":\"right\"} (or 'pts' with its corners) and rest the block on its slope")
    elif re.search(r"\b(incline\w*|inclined plane|ramp|slope)\b", q) and not polys and not sloped:
        errs.append("the question has an incline but your drawing has no slope — add a sloped surface or a 'wedge' body and put the block on it, turned to its angle")
    if re.search(r"\bwedge\b", q) and polys and re.search(r"\b(wedge of mass|mass (of the )?wedge|smooth (horizontal )?(floor|surface|table)|free to (move|slide)|frictionless (floor|surface|table)|wedge (moves|slides|recoils))\b", q) \
            and all(b.get("fixed") for b in polys):
        errs.append("the wedge can move (it has a mass and the floor is smooth) — make it a free body (\"fixed\":false) standing on the floor")
    if re.search(r"\bpulleys?\b|\batwood\b", q) and not any(l["type"] == "pulley" for l in L):
        errs.append("the question has a pulley but your drawing has none — add a link of type 'pulley' with its 'pulley' point, joining the two bodies")
    if re.search(r"\bsprings?\b", q) and not any(l["type"] == "spring" for l in L):
        errs.append("the question has a spring but your drawing has none — add a link of type 'spring' with k")
    if re.search(r"\b(string|rope|thread|cord|tied|connected by)\b", q) and not any(l["type"] in ("string", "pulley", "rod") for l in L):
        errs.append("the question has a string but your drawing has none — add a 'string' (or 'pulley') link between the bodies it joins")
    if re.search(r"\b(roll\w*|ball|sphere|cylinder|disc|disk|wheel|ring)\b", q) and not any(b["shape"] not in ("box", "block", "polygon", "rod", "plank", "beam") for b in B):
        errs.append("the question has a round body (ball/cylinder/disc/ring) but you drew only blocks — use shape circle/disc/sphere/ring")
    m = re.search(r"\b(two|three|four|five|both|[2-5])\s+(blocks|masses|bodies|boxes|balls|spheres|particles|objects|carts|trolleys)\b", q)
    need = _NUMW.get(m.group(1), 0) if m else len(set(re.findall(r"\bm_?([1-5])\b|\bm([₁₂₃₄₅])", q)))
    movers = [b for b in B if not (b.get("fixed") and b["shape"] == "polygon")]
    if need and len(movers) < need: errs.append(f"the question has {need} bodies but your drawing has {len(movers)} — draw every one of them")
    for i, a in enumerate(B):                                         # boxes that sit inside each other
        for b in B[i + 1:]:
            if a["shape"] in ("box", "block") and b["shape"] in ("box", "block") and not a.get("angle") and not b.get("angle"):
                ox = min(a["x"] + a.get("w", .5) / 2, b["x"] + b.get("w", .5) / 2) - max(a["x"] - a.get("w", .5) / 2, b["x"] - b.get("w", .5) / 2)
                oy = min(a["y"] + a.get("h", .5) / 2, b["y"] + b.get("h", .5) / 2) - max(a["y"] - a.get("h", .5) / 2, b["y"] - b.get("h", .5) / 2)
                if ox > .05 and oy > .05: errs.append(f"bodies {a['id']} and {b['id']} overlap — place them side by side or one on top of the other")
    ids = {b["id"] for b in B} | {l["id"] for l in L} | {f["id"] for f in S} | {f["id"] for f in out["forces"]} | {"angle", "pulley", "floor", "slope", "status"}
    for j, st in enumerate(cand.get("steps") or []):
        sh = str(st.get("show") or "") if isinstance(st, dict) else ""
        if sh and not re.match(r"^L\d+$", sh) and sh not in ids and not SYS_VEC.match(sh) and not re.match(r"^(rough_|mark|angle_)", sh):
            errs.append(f"step {j+1} shows '{sh}', which is not a body, link, surface or force id ({', '.join(sorted(ids))[:120]})")
    return "; ".join(list(dict.fromkeys(errs))[:6])

def _make_scene(query: str, language: str, ctx: str = "", solution: str = "", force: bool = False, prev: dict | None = None,
                think: str = "") -> dict | None:
    system = (f"You are an excellent maths teacher making a short animated visual explanation. Today is {today_str()}.\n"
              "Reply with ONLY JSON:\n"
              '{"title":"short title","kind":"graph|geometry|board",'
              '"graph":{"x":[xmin,xmax],"y":[ymin,ymax],"fns":[{"id":"f","expr":"x^2-4","label":"y = x^2 - 4","roots":true}],'
              '"points":[{"id":"P","on":"f","x":2,"label":"(2, 0)"},{"id":"Q","x":1,"y":3,"label":"Q"}],'
              '"shade":{"id":"A","fn":"f","from":0,"to":2},"lines":[{"id":"t","from":[0,-4],"to":[3,5],"label":"tangent"}]},'
              '"geometry":{"points":{"A":[0,0],"B":[4,0],"C":[0,3]},"segments":[["A","B","4 cm"]],"angles":[["B","A","C","90°"]],'
              '"circles":[{"id":"c1","center":"O","r":3}]},'
              '"sim":{"model":"pendulum","params":{"L":1,"theta0":20},"vectors":["v"]},'
              '"board":["LaTeX line 1","LaTeX line 2"],'
              '"steps":[{"say":"one or two short spoken sentences","show":"id to point at",'
              '"sim":{"do":"play|slow|pause|reset","rate":0.3,"until":"extreme","vectors":["v","mg"]},'
              '"g":{"draw":"f","trace":{"fn":"f","from":-2,"to":3,"slow_at":0,"tangent":true,"speed":"slow"},'
              '"tangent":{"fn":"f","at":1},"values":{"fn":"f","xs":[0,1,2,3]},"zoom":[0.5,1.5]}}],'
              '"answer":"final answer"}\n'
              "Use kind 'sim' (include only \"sim\") for motion, forces and optics. Models, their params, ids and events: "
              "pendulum{L m,theta0 deg,g} ids bob,string,pivot,path,mean,extreme, vectors v,mg,T,a,mgsin,mgcos, events extreme,mean; "
              "spring{k N/m,m kg,A m} ids mass,spring,eq,extreme,wall, vectors v,F,a, events extreme,mean; "
              "projectile{v0 m/s,angle deg,h0 m,g} ids ball,path,apex,H,R, vectors v,vx,vy,g, events apex,land; "
              "incline{angle deg,mu,m kg,g} ids block,incline,angle, vectors mg,N,f,mgsin,mgcos,a, events bottom; "
              "circular{r m,v m/s} ids obj,circle,center, vectors v,ac,r, events top,bottom; "
              "lens{type convex|concave,f cm,u cm,h cm} and mirror{type concave|convex,f cm,u cm,h cm} ids object,image,F,F2,2F,C,P,ray1,ray2,ray3 "
              "(f and u as positive distances; the page applies the sign convention). The page computes the motion exactly. "
              "Steps control it: first let it run ('play') while introducing; to explain a moment use {\"do\":\"slow\",\"until\":event} "
              "and point 'show' at the part (it pauses there, zooms and circles it); turn on the vectors that prove the point; "
              "finish with {\"do\":\"play\"} and show '' to zoom out. A vector of length zero is drawn as '= 0'. "
              "WAVES & LIGHT: model 'wave', params {mode: standing|interference|photoelectric, …}. standing {n harmonic, L m, v m/s}: a "
              "string vibrating in its nth harmonic, nodes and antinodes marked, layer 'components' shows the two opposite travelling waves "
              "that add up; parts string, node, antinode, lambda, components, h1…h4; calc lambda, f. interference {lam nm, d mm (slit gap), "
              "D m (to the screen)}: Young's double slit — waves spread from both slits, the intensity pattern grows on the screen; layer "
              "'paths' draws the lines of constructive interference, layer 'photons' builds the same pattern one photon at a time (event "
              "'built': wave–particle duality); parts source, slits, waves, screen, pattern, bright, dark, beta; calc beta (mm). "
              "photoelectric {lam nm, phi eV work function, I intensity}: photons hit a metal; electrons come out only if hf > φ, with "
              "KEmax = hf − φ (event 'eject'), and the KEmax–f graph (slope h, threshold f₀); layer 'classical' lists what classical wave "
              "theory wrongly predicted; parts light, photon, metal, electron, KE, graph, threshold, classical; calc E, KE, f0.\n"
              "For anything with SEVERAL bodies, strings, pulleys, springs between bodies, rotation/rolling, rods, torques, collisions or "
              "orbits use model 'system' and describe the real set-up (metres, kg, N, y up): "
              '{"model":"system","system":{"bodies":[{"id":"A","shape":"box|circle|rod|point","m":2,"x":0,"y":0.25,"w":0.5,"h":0.5,"r":0.2,"L":1,'
              '"angle":0,"inertia":"disc|sphere|ring|shell","label":"m_1","fixed":false,"vx":0,"vy":0,"w0":0}],'
              '"surfaces":[{"id":"floor","from":[-3,0],"to":[3,0],"mu":0}],'
              '"links":[{"id":"s","type":"string|rod|spring|pulley|pivot","a":"A","b":"B","pulley":[2,0.25],"r":0.12,"at":[0,1],"atA":[x,y],"atB":[x,y],"k":100,"L0":1}],'
              '"forces":[{"id":"F","on":"A","fx":10,"fy":0,"label":"F = 10 N"}],"vectors":["mg","N","f","T","F","a"],"components":false,'
              '"gravity":"normal|mutual","G":1,"duration":4}}. '
              "Rules: a block resting on a surface has its centre exactly half its height above it (on a ramp from (0,0) at angle θ, a block "
              "of height h at distance d along it sits at (d cosθ − (h/2) sinθ, d sinθ + (h/2) cosθ) with angle θ); a pulley sits at the "
              "table corner level with the block's centre, hanging blocks directly below the pulley's side; pivot = a fixed hinge at 'at'; "
              "rolling bodies are circles with the right inertia (solid cylinder 'disc', solid sphere 'sphere', ring 'ring') and enough "
              "friction to roll; gravity 'mutual' for planets/n-body with starting velocities. The page simulates it exactly and measures "
              "tension, normal reaction and friction itself; vectors ids can name one body, e.g. 'T_s', 'N_A', 'mg_B', and 'components' "
              "shows force components (along/perpendicular to a ramp). Begin on the free-body diagram (forces only), then say when it "
              "starts moving. Never draw a system with fewer bodies than the question has.\n"
              "DRAW WHAT THE QUESTION HAS, FREELY: a body can be ANY rigid outline — wedges, inclined blocks, ramps that move, steps, "
              "trapezia, prisms: {\"id\":\"W\",\"shape\":\"wedge\",\"m\":4,\"x\":-1.2,\"y\":0,\"w\":2.4,\"theta\":30,\"rise\":\"right\"} "
              "(x = left end of its base, y = base height) or {\"shape\":\"polygon\",\"pts\":[[0,0],[2.4,0],[2.4,1.39]]} with the "
              "corners in metres (world points; convex — make a concave object from several bodies). A wedge with a mass on a smooth "
              "floor is a FREE body (it recoils / is pushed); a ramp fixed to the ground is \"fixed\":true. Put a block on the slope at "
              "its real place — the page turns it to the slope and rests it on the face, and the physics (normal reaction on the "
              "slope, the wedge's recoil, friction between them) is simulated exactly. Every object in the question must be in the "
              "picture: wedge, incline, pulley, spring, string, each block and ball — the page checks and sends it back if one is "
              "missing or drawn wrong.\n"
              "A force that acts only for a while (\"acts for 4 s and is then removed\"): add \"t_off\":4 (and \"t_on\" for one that "
              "starts later) — the arrow disappears at that moment and the motion changes exactly. "
              "Speed-dependent forces: {\"id\":\"R\",\"on\":\"A\",\"drag\":8,\"label\":\"R = −8v\"} is F = −k v (drag2 is −k v|v|, air "
              "resistance); give the body its starting velocity vx. Friction zones: split the floor into surfaces, e.g. smooth "
              "[{\"id\":\"smooth\",\"from\":[-1,0],\"to\":[3,0],\"mu\":0},{\"id\":\"rough\",\"from\":[3,0],\"to\":[12,0],\"mu\":0.4}] — "
              "the page draws the rough part, slows down and shows the friction force f = μmg the moment the block enters it. "
              "Make floors long enough for the whole motion and set 'duration' to cover it (the stage fits the motion and the "
              "camera follows a block that travels far). System events for 'until': rough (enters a rough part), stop (comes to "
              "rest), mark (passes a point the page marked: for one body slowing down on a level floor it marks where the asked "
              "speed is reached and where it stops, worked out exactly — use {\"until\":\"mark\"} to stop there and explain), "
              "end. Live values for 'calc': v, a, x, t, f (of the first moving body), v_<id>, a_<id>, f_<id>, N_<id>, "
              "T_<link>, F_<force id> (e.g. F_R for R = −8v).\n"
              "For 3D problems (rolling cones/discs on an axle about a point, precession, gyroscopes and spinning tops, rods or "
              "bodies rotating about a tilted axis, angular momentum vectors in 3D, orbits in 3D) use model 'space': "
              '{"model":"space","space":{"parts":[{"id":"small","shape":"disc|ring|sphere|shell|cylinder|cone|rod|point","m":1,"r":1,"h":1,'
              '"at":4.9,"from":0,"to":9.8,"label":"m"}],"motion":{"type":"roll|precess|rotate|top|nbody","spin":1,"tilt":30,"Omega":1,'
              '"steady":true},"units":{"L":"a","m":"m","w":"ω"},"vectors":["w","W","Wt","L","Lz","Lcm","Lco","vcm","tau"]}}. '
              "Every part sits on ONE axis through the fixed point O: 'at' = distance of its centre (a cone's apex) from O along "
              "the axis; a rod runs 'from'..'to'. 'roll' = rolls on the floor without slipping about O (the page finds the tilt "
              "and Ω = ω sin θ itself); 'precess'/'rotate' = set tilt (degrees above the floor) and Ω about the vertical, 'spin' "
              "about the axis; 'top' = heavy top (tilt from the vertical, spin; steady:false shows nutation); 'nbody' = "
              "{\"bodies\":[{\"m\",\"pos\":[x,y,z],\"vel\":[x,y,z]}],\"G\"}. Use units 1 for symbols (a=1, m=1, ω=1) and give "
              "'units' so the page reports results as multiples like '8.5 m a² ω'. The page computes Ω, ω, L, L_z, L_cm "
              "exactly; ids to point at: w (spin), W (Ω), Wt (net ω), L, Lz, Lcm, Lco (L of the CM about O), vcm, tau, cm, O, "
              "c_<part> (its contact point), and each part's id.\n"
              "CHEMISTRY — molecular shapes, VSEPR, lone pairs, bond angles, hybridisation, dipole moments, resonance, benzene/"
              "aromaticity, atomic and hybrid orbitals: use model 'molecule'. Only NAME the molecules — the page computes the "
              "geometry, lone pairs, measured bond angles and dipoles itself: "
              '{"model":"molecule","molecule":{"mols":["CH4","NH3","H2O"],"vectors":["lp","angle"]}} (1–3 formulas, ions like '
              '"NH4+", "SO4^2-"; several = side by side, the lone pairs visibly squeeze the bond angle 109.5° → 107° → 104.5°), '
              '{"model":"molecule","molecule":{"mode":"benzene","vectors":["kekule"]}}, or '
              '{"model":"molecule","molecule":{"mode":"orbital","orbital":"s|px|py|pz|dxy|dyz|dxz|dx2-y2|dz2|sp|sp2|sp3|sp3d|sp3d2"}}. '
              "SYMMETRY (planes of symmetry, centre of symmetry / inversion, symmetry elements) of ANY molecule or ANY solid: never place "
              "planes yourself — ask the engine, which builds the real 3D structure, TESTS every possible plane and the centre, draws "
              "each plane that works, and says clearly when there is none (showing a plane that fails and why): "
              '{"model":"symmetry","symmetry":{"molecules":["SF6","cis-1,2-dichloroethene","C6H6"]}} (names, formulas or SMILES, up '
              'to 4, side by side), or your own coordinates {"model":"symmetry","symmetry":{"name":"…","atoms":[["Pt",0,0,0],["Cl",2.3,0,0],…],'
              '"bonds":[[0,1]]}} (Å), or any solid by its corners {"model":"symmetry","symmetry":{"solid":{"name":"…","verts":[[x,y,z],…],'
              '"faces":[[0,1,2],…]}}}. The engine writes the steps itself. OPTICAL ACTIVITY / chirality / meso: the same tool with '
              '"optical":true — it marks the chiral centres, tests planes and centre, shows the mirror image, and gives the verdict. '
              "POLARIMETER / NICOL PRISM / plane-polarised light / optical rotation / specific rotation (Biot's law): "
              '{"model":"polarimeter","params":{"mode":"enantiomers|single","alpha":20,"l":1,"c":0.5,"name":"…","kind":"d|l|rac|inactive"},'
              '"vectors":["nicol","endview","biot"]} — lamp → polariser Nicol (layer nicol: how the O-ray is totally reflected at the '
              'Canada balsam and only the E-ray passes) → sample tube where the plane of vibration twists → analyser turned until brightest. '
              "Mode enantiomers runs the (+)-form, then the (−)-form, then the racemic mixture; demo:1 then adds a tube twice as long "
              "and twice the concentration (the angle doubles each time) and the Biot's-law card. It STOPS at every stage until a step "
              "asks for a later one: steps use {\"until\":stage} in this order — polarised, split (the ray splits inside the Nicol), eray "
              "(only the E-ray leaves), enter (light reaches the tube), rotated, then matched (single) or dextro, laevo, racemic, then "
              "longer, stronger, formula, end — or {\"do\":\"pause\"} to talk about what is on screen. Zoom on one part per step with "
              "show: lamp, unpol, polariser, nicol, wave, tube, length, endview, analyser, dial, eye, biot, status. Layers: nicol, endview, "
              "biot, unpol, dir (direction arrowheads along the beam). "
              "Layers ('vectors', also per step): lp (lone pairs), angle, dipole (net μ), bonddip, hybrid; benzene: kekule "
              "(the two resonance structures), ring (the inner circle), porb (p orbitals), pi (π clouds above and below), "
              "current (electrons circulating — only in an applied magnetic field, the ring current), length; orbital: nodes. "
              "Step 'sim' may use {\"until\":\"squeezed\"} to stop when the lone pairs have squeezed the angle. ELECTRON-PAIR "
              "REPULSION is shown by layer 'repel' (on by default): the electron pairs start bunched together and visibly push each other "
              "apart into the VSEPR shape (event 'spread': {\"until\":\"spread\"}), with double arrows between neighbouring pairs, thickest "
              "for lone pair–lone pair, then lone pair–bond pair, thinnest bond pair–bond pair; then the lone pairs squeeze the angle. "
              "Teach in that order: count the electron pairs, watch them repel and spread out, name the shape, then the lone-pair squeeze. "
              "Parts: m0_rep, m0_rep_ll, m0_rep_lb, m0_rep_bb, m0_lp0, m0_ang, m0_c. Say the limits of VSEPR when asked (it cannot "
              "give energies, magnetism or why Drago molecules differ; it treats pairs as points). Be chemically exact: "
              "lone-pair repulsion lp–lp > lp–bp > bp–bp; Drago's rule for PH3/H2S (~90–93°, almost pure p); benzene's circle means "
              "the 6 π electrons are delocalised over all six carbons — the double bonds do NOT flip back and forth and nothing "
              "spins; the resonance structures are imaginary limits of one real hybrid with all C–C = 139 pm; the electrons only "
              "circulate (ring current) when a magnetic field is applied, which is why benzene's protons appear downfield (~7.3 ppm) "
              "in NMR.\n"
              "ANY ORGANIC COMPOUND (methylbenzene/toluene, phenol, aniline, aspirin, ethanol, acetic acid, glucose…) — to draw it, compare "
              "it, or show its functional groups: "
              '{"model":"molecule","molecule":{"mode":"organic","mols":[{"name":"methylbenzene","smiles":"Cc1ccccc1"}],"vectors":["ring"]}} '
              "— give the usual NAME and a correct SMILES (1–3 molecules, side by side). The page builds every atom and every hydrogen "
              "itself, draws aromatic rings with the circle (layer 'kekule' shows the alternating double bonds instead) and finds the "
              "functional groups. Parts for 'show': ring1, ring2…, methyl, hydroxyl, carboxyl, carbonyl, aldehyde, ester, ether, nitro, "
              "amino, amide, halogen, nitrile, alkene, alkyne, mol (with m0_, m1_… in front when there are several molecules). Layers: "
              "ring, kekule, hydrogens. Use 'benzene' mode only for benzene's own resonance/aromaticity story.\n"
              "WHERE IS THE ELECTRON — orbitals as probability, the quantum model of the atom, the uncertainty principle: model 'quantum'. "
              '{"model":"quantum","params":{"mode":"cloud","orbital":"1s|2s|2p|3s|3p|3d"},"vectors":["plot"]}: dots appear one by one, '
              "each the electron's position found by ONE measurement; thousands build the cloud, and the radial probability graph "
              "P(r) fills in under the theory curve (most probable distance a₀ = 52.9 pm for 1s; radial nodes for 2s, 3s…). Layers: "
              "plot, bohr (the Bohr orbit, to contrast), nodes. Parts: cloud, nucleus, latest, plot, rmp, bohr, node, count; event "
              "'built'. Or {\"model\":\"quantum\",\"params\":{\"mode\":\"packet\"}}: Heisenberg — a wave packet whose position spread "
              "Δx squeezes while the momentum spread Δp widens (and back), Δx·Δp = ħ/2 shown live; parts wave, dx, pdist, dp, "
              "product; events narrow, wide. Be exact: an electron has no definite path; Δx·Δp ≥ ħ/2 (= h/4π); the cloud is |ψ|²; "
              "the Bohr radius is only the MOST PROBABLE distance for 1s, not an orbit.\n"
              "THE ATOM OF ANY ELEMENT (carbon atom, structure of sodium, electronic configuration of Fe, shells of Cl⁻, Cu²⁺ …): model "
              "'atom', params {mode: element, Z: atomic number, q: charge of an ion}. The page builds the REAL arrangement from the periodic "
              "table — protons and neutrons, every electron on the right shell (K 2, L 8 …), the configuration with the Aufbau exceptions "
              "(Cr, Cu …), the orbital boxes by Pauli and Hund — so never use 'bohr' or a one-electron picture for an atom with more than one "
              "electron. Event 'filled'; parts nucleus, shell1…shell7, electron, order, config, core, boxes, valence, block.\n"
              "MODELS OF THE ATOM — Dalton, Thomson, Rutherford, Bohr and why each failed: model 'atom', params {mode: dalton|thomson|"
              "rutherford|collapse|bohr, Z (1 H, 2 He⁺, 3 Li²⁺ — Bohr's model is ONLY for one-electron atoms), ni, nf}. dalton: solid indivisible spheres combining in whole-number "
              "ratios (C + O → CO, CO₂; event 'combine'); thomson: plum pudding, α particles all pass almost straight (event 'through'); "
              "rutherford: the gold-foil experiment simulated with the real Coulomb force — most α particles fly straight through empty "
              "space, a few are turned, about one bounces back (event 'bounce' stops on it); layer 'predict' overlays Thomson's straight-"
              "through prediction; parts nucleus, atom, star (the bounced α), setup, count, predict; collapse: why Rutherford's atom fails "
              "— the orbiting electron radiates (waves) and spirals into the nucleus (event 'crash'), predicting a continuous spectrum where "
              "hydrogen shows sharp lines (parts electron, waves, nucleus, spectrum, time); bohr: orbits rₙ = n²a₀/Z drawn to scale, the "
              "energy ladder Eₙ = −13.6Z²/n² eV, the electron absorbs a photon and jumps up nf → ni (event 'absorb'), then falls back emitting "
              "a photon of exactly λ = 1/(R Z²(1/nf² − 1/ni²)) in its real colour, which appears as a line on the spectrum (event 'emit'); "
              "Balmer nf = 2, Lyman nf = 1, Paschen nf = 3; parts nucleus, electron, photon, ladder, jump, spectrum, line, n1…n4. Calc "
              "quantities: n, E, dE, lambda, r. Tell the story across steps: what the model said, the evidence, and what it could NOT explain "
              "(Bohr: only one-electron atoms, no fine structure, Zeeman effect, breaks the uncertainty principle).\n"
              "MOLECULAR ORBITAL THEORY (MOT, LCAO, bond order, magnetism, why O₂ is paramagnetic, why He₂ does not exist): model 'mo', "
              "params {molecule: H2|He2|Li2|Be2|B2|C2|N2|O2|F2|Ne2, ions like O2-, O2+, N2+, O2^2-}. The page draws the MO energy diagram "
              "(the right order: π2p below σ2p up to N₂ because of s–p mixing, σ2p below π2p for O₂, F₂), then moves every electron from the "
              "two atoms into the MOs one at a time (Aufbau, Pauli, Hund), and shows bond order = ½(Nb − Na) and the unpaired electrons "
              "(event 'filled'). Layers: shapes (bonding/antibonding lobe pictures with nodes), vbt (the Lewis/valence-bond picture of O₂ "
              "that wrongly predicts all electrons paired). Parts: sigma1s, sigma1s_star, sigma2s, sigma2s_star, pi2p, sigma2p, pi2p_star, "
              "sigma2p_star, bo, mag, vbt. Calc: bo, nb, na, unpaired.\n"
              "REACTION MECHANISMS — how a reaction happens, curved arrows / electron pushing, SN1, SN2, E1, E2, electrophilic or "
              "nucleophilic addition, electrophilic aromatic substitution (nitration, halogenation, Friedel–Crafts), esterification, "
              "hydrolysis, aldol, Grignard, acid–base proton transfer…: model 'molecule' with mode 'mechanism'. The page draws every "
              "species with all its hydrogens, lone pairs and charges, then animates each curved arrow — the electron pair flows "
              "along it from a lone pair or a bond, the breaking bond fades, the new bond forms — and the atoms glide into the next "
              'structure: {"model":"molecule","molecule":{"mode":"mechanism","stages":['
              '{"label":"Backside attack","mols":[{"name":"hydroxide ion","smiles":"[OH-:1]"},{"name":"bromomethane","smiles":"[CH3:2][Br:3]"}],'
              '"arrows":[{"from":"lp:1","to":"1-2"},{"from":"2-3","to":"3"}]},'
              '{"label":"Products","mols":[{"name":"methanol","smiles":"[OH:1][CH3:2]"},{"name":"bromide ion","smiles":"[Br-:3]"}]}]}}. '
              "Rules: 2–5 stages; each stage lists EVERY species present at that point (spectators, counter-ions, water too) so atoms "
              "and charge balance exactly from stage to stage; the arrows on a stage turn it into exactly the next stage (the last "
              "stage, the products, has none). SMILES must be correct (right hydrogens, charges like [OH-], [OH2+], [CH3+], [O-], "
              "[NH3+], [Br-]) with an atom-map number on EVERY heavy atom, the same number for the same atom in every stage; write a "
              "hydrogen that moves as its own atom with a number, e.g. hydronium [H:6][OH2+:7], and write benzene rings in Kekulé "
              "form (C1=CC=CC=C1) so π bonds can move. Arrow 'from': \"lp:N\" (a lone pair on atom N) or \"N-M\" (the electrons of "
              "bond N–M); 'to': \"N\" (the pair goes onto atom N: that bond breaks) or \"N-M\" (a new bond, or an extra π bond, between "
              "N and M); add \"fish\":true for a one-electron (radical) half-arrow. Arrows always start on electrons — never on a "
              "positive atom or a proton. Steps: first {\"do\":\"pause\"} on the reactants (name the nucleophile and the electrophile, "
              "the δ+ atom, the leaving group); then {\"until\":\"arrows\"} while you say what each arrow does (\"the lone pair on oxygen "
              "attacks the carbon\", \"the C–Br bond breaks and both electrons go to bromine\"); then {\"until\":\"stage\"} as you name "
              "what has formed (the intermediate, the carbocation, the product); repeat for each stage. Parts for 'show': arrow1, "
              "arrow2… (on the stage being shown), aN (the atom numbered N), lpN (its lone pairs), mol0, mol1…, label. Be exact: "
              "rate-determining step, SN2 inversion of configuration (Walden), SN1 racemisation, carbocation stability (3° > 2° > 1°), "
              "Markovnikov, Zaitsev, why a group is a good leaving group.\n"
              "CARBANIONS and anything where a PROTON IS REMOVED (deprotonation, enolate formation, acidity of a C–H, "
              "heterolysis of a C–H bond): write the hydrogen that leaves as its OWN numbered atom on its carbon, e.g. acetone "
              "[CH3:2][C:3](=[O:4])[CH2:5][H:6]. Stage 1 arrows: the base's lone pair → that H ({\"from\":\"lp:1\",\"to\":\"1-6\"}) "
              "and the C–H bond's electron pair → onto the carbon ({\"from\":\"5-6\",\"to\":\"5\"}). Stage 2: the carbanion "
              "[CH2-:5] (the page draws its new lone pair, glowing, and the − charge) and the base now holding the proton "
              "([OH:1][H:6] = water); the page moves the proton visibly away. Heterolysis with no base: [CH3:1][H:2] → [CH3-:1] + "
              "[H+:2] with ONE arrow {\"from\":\"1-2\",\"to\":\"1\"} — both bonding electrons stay on carbon, the proton leaves "
              "with none. When it applies, add a resonance stage (enolate: carbon's lone pair → the C–C bond, {\"from\":\"lp:5\","
              "\"to\":\"3-5\"}, and the C=O π pair → onto O, {\"from\":\"3-4\",\"to\":\"4\"}). Say clearly: WHICH electrons move "
              "(the two from the C–H bond), WHERE they end up (a lone pair on carbon), why carbon becomes negative (it now owns 5 "
              "valence electrons: 3 bonds + 1 lone pair), its shape (sp³, pyramidal like NH₃; sp² and planar when conjugated) and "
              "what stabilises it (−I / −M groups, resonance, more s-character). A carbocation is the opposite: the bond's pair "
              "leaves WITH the leaving group, so carbon is left with only 6 electrons.\n"
              "CARBOCATIONS — show HOW they form, never just the final ion. (a) Heterolysis (SN1/E1 step 1): tert-butyl bromide "
              "[CH3:1][C:2]([CH3:3])([CH3:4])[Br:5], ONE arrow {\"from\":\"2-5\",\"to\":\"5\"} (the C–Br pair goes onto Br, the "
              "more electronegative atom) → stage 2 [CH3:1][C+:2]([CH3:3])[CH3:4] + [Br-:5]. (b) From an alcohol with acid: "
              "stage 1 [CH3:1][C:2]([CH3:3])([CH3:4])[OH:5] + [H:6][O+:7]([H:8])[H:9], arrows {\"from\":\"lp:5\",\"to\":\"5-6\"} "
              "and {\"from\":\"6-7\",\"to\":\"7\"}; stage 2 the oxonium ion [CH3:1][C:2]([CH3:3])([CH3:4])[OH+:5][H:6] + water "
              "[O:7]([H:8])[H:9], arrow {\"from\":\"2-5\",\"to\":\"5\"}; stage 3 [CH3:1][C+:2]([CH3:3])[CH3:4] + water [OH:5][H:6] "
              "+ [O:7]([H:8])[H:9]. (c) From an alkene + H–X: propene [CH2:1]=[CH:2][CH3:5] + [H:3][Br:4]; the C=C π pair → the H "
              "({\"from\":\"1-2\",\"to\":\"1-3\"}) and the H–Br pair → Br ({\"from\":\"3-4\",\"to\":\"4\"}) → stage 2 "
              "[CH2:1]([H:3])[CH+:2][CH3:5] + [Br-:4]: H adds to the CH2 end, so the + sits on the MORE substituted carbon (Markovnikov). Then say: the carbon that lost the pair has only 6 valence electrons and an EMPTY p "
              "orbital, it is sp² and planar (120°), and stability is 3° > 2° > 1° > methyl (hyperconjugation, +I) with allylic / "
              "benzylic ions stabilised by resonance; add a rearrangement stage (1,2-hydride or methyl shift) when it applies.\n"
              "Use 'board' or 'graph' kinds for other chemistry (equilibria, kinetics graphs, electrochemistry, titration curves, "
              "MO diagrams). Energy-profile (reaction-coordinate) diagrams: kind 'graph', x = progress of reaction 0 to 10, this "
              "expr with the three energy levels put in as numbers — R reactants, T transition state (the peak, exactly at x = 5), "
              "P products: 'T - (T-R)*(1-exp(-(x-5)^2/2))/(1+exp(3*(x-5))) - (T-P)*(1-exp(-(x-5)^2/2))/(1+exp(-3*(x-5)))' "
              "(so Ea = T − R and ΔH = P − R exactly; a catalyst = a second curve with a lower T); points 'on' the curve at x = 0.5 "
              "(reactants), 5 (transition state), 9.5 (products), and lines for Ea (from (2,R) to (2,T)) and ΔH (from (8,R) to (8,P)).\n"
              "FLUIDS: model 'fluid' with params.setup = 'pipe' (continuity + Bernoulli, Venturi: A1, A2 in cm², v1 m/s, rho), "
              "'tank' (Torricelli efflux: H water height, h hole depth below surface, m), 'buoyancy' (floating/sinking block: "
              "side m, rho_b, rho_l) or 'viscous' (Stokes' law, terminal velocity: r mm, rho_b sphere density, rho_l, eta Pa·s). "
              "The page computes v2, P1−P2 and the manometer Δh, √(2gh) and the range, the submerged fraction, and v_t exactly. "
              "ids: v1, v2, P1, P2, A1, A2, throat, dh, hole, jet, range, h, surface, block, sub, mg, B, ball, W, Fv, vt.\n"
              "THERMODYNAMICS: model 'thermo' with params {process: isothermal|adiabatic|isobaric|isochoric|carnot, n (mol), "
              "T1 (K), V1, V2 (L), T2 (K: the final temperature for isochoric, the cold reservoir for carnot), gamma}. A piston "
              "and gas run next to a live P–V diagram; the page computes P, T, W (shaded area), Q and ΔU exactly. ids: gas, "
              "piston, heat, wall, curve, point, W. Suggest plots like [\"T\",\"W\"] when useful.\n"
              "Any 'sim' may add \"plots\": up to 3 quantities drawn live against time, e.g. [\"x_A\",\"v_A\",\"a_A\"] (system: "
              "x_,y_,vx_,vy_,v_,a_,w_<body>, T_<link>), [\"theta\",\"v\"] (pendulum), [\"x\",\"v\",\"F\"] (spring), [\"y\",\"vy\"] "
              "(projectile), [\"Lz\",\"Omega\"] (space) — use them for motion-graph questions (x–t, v–t, a–t) and say "
              "\"look at the velocity–time graph\" to point at one.\n"
              "LIVE CALCULATIONS — any sim step may add \"calc\": up to 3 formulas shown beside the motion, each with its value "
              "worked out live by the page from the simulation: [{\"f\":\"v = \\\\sqrt{2gL(1-\\\\cos\\\\theta_0)}\",\"q\":\"v\",\"u\":\"m/s\"},"
              "{\"f\":\"T = mg\\\\cos\\\\theta + \\\\frac{mv^2}{L}\",\"q\":\"T\",\"u\":\"N\"}]. q is a quantity the page knows: "
              "pendulum theta, v, speed, a, at, ac, h, T, KE, PE, E, period; spring x, v, a, F, KE, PE, E, period; projectile "
              "x, y, h, t, vx, vy, v; incline s, v, a, t; system x_/v_/a_<body>, T_<link>; fluid v, y, B, Fv; thermo P, V, T, "
              "W, Q, U. Use them whenever a step calculates something, e.g. at the extreme position show v = 0 and T, at the "
              "bottom show v and T. Say the result in words too.\n"
              "ANIMATED GRAPHS — for kind 'graph' every step may carry 'g' (graph actions, all timed to that step's voice): "
              "draw = a curve id (or list) that draws itself from its first point during this step (curves you draw later stay "
              "hidden until then — draw the main curve in step 1); trace = a point travels along the curve from 'from' to 'to' "
              "showing live x and y (tangent:true also shows the moving tangent and its slope — use it for rate of change, "
              "increasing/decreasing, maxima/minima, concavity; slow_at = the x where it slows down, e.g. a turning point); "
              "tangent = the tangent and slope at one x; values = put in several x values one by one, each point labelled "
              "(x, y) with a small x/y table filling up (use it to show HOW y changes, e.g. y = x² at x = 0, 1, 2, 3); "
              "zoom = [xa, xb] zooms the camera onto that part (e.g. near a root or a turning point). Use them generously so "
              "the graph explains itself while the voice speaks, and make each step's words describe exactly what is moving. "
              "The page computes every y and slope exactly, so just give x positions.\n"
              "THE VOICE: every 'say' is read aloud by a human-sounding voice, so write it as natural spoken English — "
              "words, not symbols or LaTeX: 'x equals ten minus five, all divided by four, which is one point two five metres', "
              "'v squared', 'the square root of two g h', 'minus eight v'. Never put /, ^, *, −, ⇒, $ or \\frac in 'say' "
              "(formulas belong on the board; the board line appears beside the animation as you say it). "
              "TEACH, don't just calculate: for each step say WHAT is happening in the animation and WHY (e.g. 'the "
              "retarding force always points against the motion, so it slows the block; and because it depends on speed, "
              "it gets weaker as the block slows'), then the maths. Name the arrows and parts you talk about (velocity, the "
              "retarding force, friction, tension, weight) — the camera slows down, zooms in on them and circles them as "
              "you say them. 5-8 steps for a problem.\n"
              "CUSTOM ANIMATION — when NO model above fits the concept (circuits, electric and magnetic fields, induction, motors, "
              "transformers, nuclear decay and fission, semiconductors, equilibrium, electrochemical cells, electrolysis, unit cells, "
              "periodic trends, gas laws and kinetic theory, bonding, phase changes, optics of prisms, acids and bases, biology processes, "
              "machines, anything else the user wants animated…): FIRST think through the science and write down for yourself the exact "
              "facts the picture must show (counts, charges, directions, order of events, which way things move and why) — check each "
              "against the textbook — THEN design it with kind 'sim' and model "
              "'canvas': {\"model\":\"canvas\",\"canvas\":{\"objects\":[…],\"read\":\"one-line summary\"}}. The frame is 640 wide × 400 "
              "high, x right, y DOWN; keep everything inside 20..620 × 40..370 and leave room for labels; no two objects on top of each "
              "other unless meant. Each object: {\"id\":\"short_id\",\"type\":…,\"names\":[\"words the voice will use for it\"],…}. Types: "
              "rect{x,y,w,h,color,fill,label}, circle{x,y,r}, ellipse{x,y,rx,ry}, line/wire{x,y,x2,y2,dash,move:{flow:true}}, "
              "curve{pts:[[x,y]…],closed}, polygon{pts:[[x,y]…],fill,label,angle} (ANY outline you need — wedges, ramps, prisms, "
              "containers, vessels, landscapes, apparatus; up to 80 points), path{d:'M10,20 C…' an SVG path in frame units, x,y offset, "
              "angle} for smooth outlines (flasks, lenses, organs, curved tracks), arc{x,y,r,a1,a2 degrees clockwise from +x,label:'θ'} "
              "to mark angles, arrow{x,y,x2,y2,label} (forces, velocities, current, directions), text{x,y,text,size}, "
              "APPARATUS drawn properly — use these, never a hand-made path: flask{x centre,y base,w,h,kind:conical|round|volumetric,"
              "level 0–1,fill} (level glides: liquid rises/falls), testtube{x centre,y top,w,h,level,fill}, burette{x centre,y top,h,level,"
              "on:true opens the tap and it drips}, beaker. LIGHT that really refracts: give a glass shape (polygon / rect / circle) "
              "\"ri\": its refractive index (1.5 glass, 1.33 water) and add ray{x,y,angle (degrees, 0 = right, 90 = down),white:true "
              "for white light, or wl in nm,label}; the page traces it EXACTLY — Snell's law at every face, total internal reflection, "
              "and white light spreading into violet…red (dispersion) — and grows it from the source. So a prism is a polygon with ri "
              "plus a white ray aimed at one face; changing the ray's angle in a step re-traces it live. Aim with \"aim\":[x,y] (a point "
              "the ray heads for) instead of guessing an angle. Prism set-up that shows the spectrum: apex up, the ray coming from the "
              "left rising slightly (about 10–15° up toward the middle of the left face) so it crosses to the right face and fans out "
              "violet (bent most) to red; a ray that meets a face beyond the critical angle reflects inside instead — use that on "
              "purpose for total internal reflection. A line with \"mirror\":true reflects rays (plane mirrors, periscopes); a line with "
              "\"stop\":true (or id 'screen') catches them — put a screen where the spectrum lands. "
              "label{x,y,text} (a boxed tag), battery/resistor/capacitor/switch{on}/bulb{glow 0–1}/coil{n turns} drawn BETWEEN "
              "(x,y) and (x2,y2) so a circuit is a closed loop of these plus wires, meter{x,y,text:'A'|'V'|'G'}, magnet{x,y,w,h,angle}, "
              "charge{x,y,q (+ or − number),r}, field{charges:[ids]} (the page TRACES the real electric/magnetic field lines from those "
              "charges and magnets), electron/proton/neutron/dot{x,y} or moving {n:copies,move:{along:[[x,y]…],speed}} (e.g. electrons "
              "drifting round a circuit — speed < 0 reverses). An object that TRAVELS ROUND A TRACK (a ball in a vertical loop, a car "
              "on a circular road, a planet on its orbit, a bead on a wire): draw the track as a circle/ellipse/curve, then give the "
              "moving dot \"move\":{\"on\":\"<track id>\",\"speed\":px per s,\"g\":300} — it follows that exact shape round and "
              "round (a circle starts at its lowest point, going up the right-hand side); with g it slows going up and speeds up "
              "coming down, as energy conservation says (speed = its speed at the lowest point); a track made of a ramp + a loop is "
              "one curve{pts} (up to 120 points) with the dot moving on it. ANY OTHER TRACK SHAPE (a spiral, a figure-8, a cycloid, a "
              "wavy road, a rose curve): draw it from its EQUATION and let the page compute it exactly — curve{x,y (its origin, px), "
              "polar:'r in t' (r in px, t = the angle in radians, counter-clockwise; e.g. an outward spiral polar:'12+9*t', "
              "tr:[0,18.85] = three turns), or fx:'…',fy:'…' in t (px from the origin, y measured UP; e.g. a figure-8 fx:'120*sin(t)',"
              "fy:'60*sin(2*t)', tr:[0,6.283])} — then the moving object rides it with move:{on:'<curve id>',speed}. A ROUTE MADE OF PIECES (a straight "
              "road into a spiral, round to its centre, then out along another straight road; a ramp into a loop and out): draw each "
              "piece (line / curve / circle) so that each one ENDS where the next one BEGINS (work out the end points from the "
              "equations), then move:{on:['in','spiral','out'],speed} — the object rides them in that order and the page turns each "
              "piece the right way round by itself (so a spiral is followed inward if the route comes in at its outer end). Start the "
              "object where the story starts (move.start 0–1 along the track; dir:-1 to travel the other way). nucleus{x,y,Z,N}, atom{x,y,r,text:'Na' (its symbol, or 'Cl-' for an ion — "
              "the page puts the correct number of electrons on every shell itself),spin}, "
              "lattice{x,y,size,kind:sc|bcc|fcc}, beaker{x,y,w,h,level 0–1,fill}, particles{x,y,w,h,n,speed,temp,split,open} (a gas: "
              "particles really move; raise temp and they speed up; split:true with open later = diffusion), wave{x,y,x2,amp,wl,speed}, "
              "photon{x,y,x2,y2,wl nm}, spring{x,y,x2,y2}, graph{x,y,w,h,expr in x,xr:[a,b],yr:[a,b],xl,yl,at:x of a moving dot}. Colours: "
              "blue red green orange purple gray yellow black pink teal brown cyan gold. Every step changes the picture as it is "
              "explained: \"sim\":{\"set\":[{\"id\":\"S1\",\"on\":true},{\"id\":\"B1\",\"glow\":1},{\"id\":\"e\",\"move\":{\"speed\":80}},"
              "{\"id\":\"N1\",\"opacity\":0},{\"id\":\"g\",\"at\":5}]} — numbers glide smoothly (positions, opacity, glow, level, temp, "
              "amp, at…), so make things appear (opacity 0 → 1), move, grow, light up, decay, react. Step 1 shows the set-up; the middle "
              "steps change ONE thing each while saying why; 'show' names the object id being talked about — the page then reveals "
              "the parts ONE BY ONE, each in the first step that names it, and shows EVERYTHING together at the end and in the still "
              "picture, so every part must be named by 'show' or 'set' in the step that explains it. Values you show must be "
              "worked out correctly (put the working on the board).\n"
              "3D ANIMATION — when the idea needs DEPTH and no model above fits (conic sections as cuts of a double cone, solids, "
              "cross-sections, volumes, planes and lines in space, vectors and cross products, surfaces z = f(x, y), helices, magnetic "
              "fields around wires, crystal lattices and voids, 3D shapes of molecules and complexes, chirality): FIRST think through what "
              "the 3D picture must show and how it should change, THEN use kind 'sim' with model 'scene3d': {\"model\":\"scene3d\",\"scene3d\":"
              "{\"objects\":[…],\"camera\":{\"yaw\":-35,\"pitch\":22,\"zoom\":1,\"spin\":10},\"read\":\"one-line summary\"}}. World units, z UP; "
              "the page frames everything, lights and shades every face, turns the view slowly (spin, degrees per second; 0 = still) and "
              "lets the student drag to turn it. Objects {\"id\",\"type\",\"names\":[words the voice uses],\"label\",\"color\",\"opacity\" 0–1}: "
              "sphere{c:[x,y,z],r}, cone{c: apex,axis:[0,0,1],h: height of each nappe,angle: half-angle °,double: true}, cylinder{c,r,h,axis}, "
              "box{c,size:[x,y,z]}, plane{c,tilt: ° from horizontal,rot: ° about z (or normal:[x,y,z]),w,h} (use opacity .35 so things show "
              "through), section{plane: plane id,of: cone/cylinder/sphere id} — the page computes the EXACT cut, draws it boldly and names "
              "it (circle, ellipse, parabola, hyperbola) with its eccentricity e, live as the plane moves; surface{expr in x and y,xr,yr,c}, "
              "curve{pts:[[x,y,z]…]} or curve{ex,ey,ez in t,tr:[t0,t1],t1 (grow it by gliding t1)} (a helix: ex:'cos(t)',ey:'sin(t)',"
              "ez:'0.15*t', tr:[0,18.85]; a conical spiral: ex:'0.1*t*cos(t)',ey:'0.1*t*sin(t)',ez:'0.1*t'); ANY object (a sphere, a "
              "point, a small box) RIDES a curve (or several curves/lines in a row: \"on\":[\"in\",\"helix\",\"out\"]) with \"move\":{\"on\":\"<curve id>\",\"speed\": world units per s,\"g\": 9.8 to slow "
              "going up and speed up coming down,\"start\":0–1,\"dir\":-1 to reverse}, line{a,b,dash}, arrow{a,b,label} "
              "(vectors, forces, fields), point{c,label}, label{c,text}, axes{len}, atom{c,el:'C',r} and bond{a,b,order} for molecules, "
              "lattice{c,size,kind:sc|bcc|fcc}, mesh{verts:[[x,y,z]…],faces:[[0,1,2]…]} for any polyhedron. Every step changes the scene "
              "while it is explained: \"sim\":{\"set\":[{\"id\":\"cut\",\"tilt\":40},{\"id\":\"camera\",\"yaw\":20,\"pitch\":10,\"zoom\":1.4},"
              "{\"id\":\"P\",\"c\":[1,0,2]},{\"id\":\"s1\",\"opacity\":1},{\"id\":\"helix\",\"t1\":12}]} — numbers and [x,y,z] glide smoothly. "
              "CONIC SECTIONS, the classic film: a double cone (angle 35, h 3) and a plane centred on the axis ABOVE the apex (c:[0,0,1.4], w 6), with a section of the two; "
              "steps tilt the plane: 0 (horizontal) → circle, 25 → ellipse, 55 = 90 − cone angle → parabola (plane parallel to a "
              "generator), 75 → hyperbola (cuts both nappes); turn the camera to look at each cut. Name the part you talk about ('show' "
              "= its id). Values you state must be worked out correctly (board).\n"
              "Write the 'say' text as a teacher speaking: one idea per sentence, and name each part as you talk about it "
              "(\"the velocity\", \"gravity, mg\", \"the tension\", \"at the highest point\", \"the ray parallel to the axis\") — "
              "the page points at whatever you name, at the moment you say it.\n"
              "EXPLAIN THE USER'S OWN QUESTION — never a different or generic example, never drift to a side topic. Step 1 says "
              "what is given (with the user's numbers) and what we must find (or, for a 'why' question, states that exact "
              "question). The middle steps solve it with those exact numbers — the board shows the formula, then the numbers "
              "substituted, then the result. The last step states the final answer to exactly what was asked, with units. "
              "The animation, board, steps and answer all show the same problem. Also give \"explain\": a short written "
              "step-by-step solution shown under the video for students who want to read it (markdown, maths in $..$): "
              "**Given:** … (own line), **To find:** … (own line), then **Step 1 — <what we do>** on its own line, a plain sentence of "
              "why, then the formula with the numbers put in as a display line $$…$$; **Step 2 — …** and so on for every stage — put a "
              "blank line (\\n\\n) between every part, never one long paragraph (e.g. while the force acts / after it is removed), and "
              "**Answer:** …. Simple words, one idea per step.\n"
              "Rules: kind 'graph' for functions/equations/calculus/coordinates (include only \"graph\"); 'geometry' for "
              "shapes, angles, triangles, circles, heights and distances (include only \"geometry\", coordinates must match "
              "the given lengths and angles exactly); 'board' when a picture would not help. 'board' is always present: "
              "2-8 lines of correct working or key equations in LaTeX without $ signs. 4-8 steps; each step points at ONE thing: a graph/"
              "figure id (fn, point, shade, line id; geometry point 'A', segment 'AB', angle 'BAC', circle id) or a board "
              "line 'L1', 'L2'…. 'expr' is plain maths for a computer: x, + - * / ^, sqrt(), sin(), cos(), tan(), ln(), "
              "log(), abs(), exp(), pi, e — never LaTeX. Pick axis ranges that show the important part. Use 'on' for points "
              "on a curve (the page computes y). Steps speak naturally, like a friendly teacher; maths in steps may use $..$. "
              f"Work the answer out carefully and double-check it. Language: {language or 'English'}.")
    system = _scene_manual(system, f"{query} {ctx[-600:]} {solution[:1500]}", force=force)
    custom = "CUSTOM ANIMATION" in system or "3D ANIMATION" in system   # no model of its own: think it through, then design the picture
    user = "QUESTION TO EXPLAIN: " + query + \
           (f"\n\n(Earlier conversation — background only; use its topic only if the question above does not name one):\n{ctx}" if ctx else "") + \
           (f"\n\nA careful worked solution (already checked). Build the visual explanation from it — same set-up, same "
            f"numbers, same final answer (only change something if it is definitely wrong):\n{solution[:5000]}" if solution else "")
    if prev:                                              # a repair: start from the last version and change only what is wrong
        user += ("\n\nYOUR PREVIOUS ANIMATION (the page's cleaned-up form of it). Keep everything in it that is right — same set-up, "
                 "same object ids where they are fine — and change ONLY what the reviewer flagged. Reply with the complete corrected JSON "
                 "in the schema above (for model 'canvas' put the objects under \"canvas\", for 'scene3d' under \"scene3d\"):\n" + _scene_body(prev, 8000))
    # when the simulator can work the problem exactly, the explanation must agree with it
    pend = auto_pendulum(query) or auto_wedge(query) or auto_stack(query) or auto_train(query)
    pre = None if pend else auto_motion(query)
    elem = None if pend else auto_element(query)
    if elem:
        user += ("\n\nEXACT FACTS about this atom, worked out by the app from the periodic table (your board, steps, explain and answer "
                 "MUST use exactly these — never other shell numbers, never another configuration, never a hydrogen-like single "
                 "electron): " + elem["facts"] + ". THE PICTURE is already built — use kind 'sim' with model 'atom', params {\"mode\":"
                 "\"element\"}: the nucleus (protons and neutrons), the shells K, L, M… drawn as rings with every electron on its own "
                 "shell, and beside it the configuration and the orbital box diagram. The electrons are added ONE BY ONE in the Aufbau "
                 "order and each one also drops into its orbital box (Pauli: two per box with opposite spins; Hund: one in each box "
                 "first) — event 'filled' when all are placed; after that they orbit. Parts for 'show': nucleus, shell1 (K), shell2 (L), "
                 "shell3 (M), shell4 (N)…, electron (the newest electron), order (the filling order), config, core (the noble-gas "
                 "short form), boxes (orbital diagram), valence, block. Layers ('vectors'): boxes, order. Teach in this order: "
                 "protons and neutrons in the nucleus and why the atom is neutral; then {\"until\":\"filled\"} while you explain how the "
                 "electrons fill the shells (2 in K, up to 8 in L …) and the subshells (1s, 2s, 2p …); then the configuration; then "
                 "the orbital boxes and the unpaired electrons; then the valence electrons and what they mean for bonding.")
    if is_chem(query) and not elem:
        cf = chem_facts(query)
        if cf: user += "\n\nEXACT DATA (worked out by the app — use these numbers): " + cf.replace("\n", "; ")
    key = None; key_unit = "m"
    if pend:
        key, key_unit = pend["key"], pend["unit"]
        user += ("\n\nEXACT RESULTS worked out by the simulator (your board, steps, explain and answer MUST agree with these): "
                 + pend["facts"] + ". THE PICTURE is already built: a pendulum model whose bob hangs tilted at the equilibrium angle "
                 "and swings about it. Its parts for 'show': bob, string, pivot, path, mean (the tilted equilibrium line), extreme, angle, "
                 "field; vectors: T, mg, qE (the extra force — electric force or pseudo-force), geff (effective gravity, dashed), v, a. "
                 "Teach: why the bob tilts (qE and mg add to an effective weight), the equilibrium angle, then why the period uses g_eff."
                 if pend["sim"]["model"] == "pendulum" else
                 "\n\nEXACT RESULTS worked out by the simulator (your board, steps, explain and answer MUST agree with these): " + pend["facts"] +
                 ". THE PICTURE is already built — use model 'wedge' (do not draw your own): the wedge on a smooth floor, the block on its "
                 "incline, the force F pushing the wedge to the left; the page solves both bodies exactly and the camera rides with the wedge. "
                 "Parts for 'show': wedge, block, slope, angle, F, N, mg, Nx (N sinθ), Ny (N cosθ), ma (pseudo-force on the block in the "
                 "wedge's frame), a (the acceleration), f (friction), status (what the block is doing relative to the wedge). Step 'sim' may use "
                 "{\"do\":\"pause\",\"vectors\":[\"mg\",\"N\"]} for the free-body diagram, {\"do\":\"play\",\"vectors\":[\"mg\",\"N\",\"F\",\"a\"]} "
                 "to let it move, and \"F\": a multiple of F_min to show what a different force does (0.6 → the block slides down, 1.4 → it "
                 "slides up, then 1 again). Teach in order: the free-body diagram of the block (only mg and N on a smooth incline), why N "
                 "must have a horizontal part to give the block the wedge's acceleration, N cosθ = mg and N sinθ = ma ⇒ a = g tanθ, then the "
                 "whole system F = (M + m)a. Use the question's symbols in the answer (e.g. F_min = (M + m) g tanθ)."
                 if pend["sim"]["model"] == "wedge" else
                 "\n\nEXACT RESULTS worked out by the simulator (your board, steps, explain and answer MUST agree with these — every "
                 "number): " + pend["facts"] + ". THE PICTURE is already built: the upper block resting on a long lower block on the floor, "
                 + ("a row of blocks on the floor, " + ("touching; when paused they pull apart a little so each block's own forces "
                    "show — the push between neighbours appears as an equal and opposite pair N₁, N₂…" if pend.get("kind") == "contact" else
                    "joined by strings; tensions T on each block") + ", F on the end block. Parts for 'show': the block ids, F, the strings S1, S2…; "
                    "vectors N, T, F, f, mg, a. Teach: the whole row first (a = F/M), then each contact force / tension as the force needed to "
                    "accelerate everything ahead of it (or behind it). Write the answer as plain text with every value."
                    if pend.get("kind") else "")
                 + ("" if pend.get("kind") else
                 "the force F on the block the question says. Parts for 'show': the block ids, F, floor; vectors mg, N, f (friction "
                 "between the blocks — forward on one, backward on the other: Newton's third law), F, a. Teach: why friction is what "
                 "drags the other block, the largest friction possible, the largest common acceleration, F_max, then what happens at "
                 "the given force (together or slipping) and each acceleration. Write the answer as plain text, e.g. "
                 "'F_max = 20 N; at F = 25 N: a_A = 4 m/s², a_B = 5.67 m/s²'."))
    if pre:
        tmp = {"model": "system", "system": pre}
        try: annotate_motion(tmp, query)
        except Exception: tmp = {}
        if tmp.get("facts"):
            key = tmp.get("key")
            user += ("\n\nEXACT RESULTS worked out by the simulator (your board, steps, explain and answer MUST agree with "
                     "these; do not confuse time with distance; add every stage of the motion): " + tmp["facts"] + ".")
    # the numbers in the question must appear in the explanation; if they don't, it drifted — ask once more
    qnums = {(n.rstrip("0").rstrip(".") if "." in n else n) for n in re.findall(r'(?<![\w.])\d+(?:\.\d+)?', query)} - {"0", "1", "2"}
    d = None
    for attempt in range(2):
        try:
            raw, used = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    "chat", max_tokens=6500 if (custom or think) else 4200, temperature=0.25 if not attempt else 0.15, json_mode=True,
                                    **({"reasoning": think or "medium"} if (custom or think) else {}))
        except Exception as e:
            print(f"[scene] {e}"); break
        cand = _parse_json(raw)
        if not isinstance(cand, dict):
            print("[scene] unreadable reply — asking for a shorter one")
            user += "\n\nKeep it compact: 4-6 steps, short sentences, and a short 'explain'. Reply with complete JSON only."
            continue
        d = cand
        if attempt == 0:                                    # a reaction mechanism must be chemically right: balanced, every arrow real
            mfb = _mech_feedback(cand)
            sfb = "" if pend else _system_feedback(cand, query)
            fb = mfb or _canvas_feedback(cand) or _scene3d_feedback(cand) or sfb
            if fb:
                print(f"[scene] needs fixing: {fb[:300]}")
                user += ("\n\nYOUR ANIMATION HAS MISTAKES — fix them and reply with the complete JSON again: " + fb + "." +
                         (" Check every SMILES (correct hydrogens and charges), use the same atom number for the same atom in "
                          "every stage, and make each stage's arrows produce exactly the next stage." if mfb else
                          " Draw every object of the question as it really is and where it really is (shapes, surfaces, links, sizes in "
                          "metres), rest each body on what holds it, and point steps only at ids you defined." if sfb else
                          " Use only object ids you defined, keep everything inside the 640×400 frame, and let every step change the picture."))
                continue
        if key and attempt == 0:
            said = json.dumps({k_: cand.get(k_) for k_ in ("answer", "explain", "board")}, ensure_ascii=False)
            final = json.dumps({k_: cand.get(k_) for k_ in ("answer",)}, ensure_ascii=False)        # the answer line itself must carry every result
            miss = [k_ for k_ in ((pend or {}).get("keys") or []) if not re.search(r'(?<![\d.])' + re.escape(k_) + r'(?!\d)', final)] or \
                   [k_ for k_ in ([] if (pend or {}).get("keys") else [key]) if not re.search(r'(?<![\d.])' + re.escape(k_) + r'(?!\d)', said)]
            if miss and pend and pend.get("keys"):
                print(f"[scene] answer misses exact results {miss} — asking again")
                user += f"\n\nYOUR ANSWER WAS WRONG OR INCOMPLETE. The exact results are: {pend['facts']}. Redo it so every one of these numbers appears."
                continue
            if miss:
                print(f"[scene] answer disagrees with the exact result ({key}) — asking again")
                user += f"\n\nYOUR ANSWER WAS WRONG. The correct final answer is {key} {key_unit}. Redo the working so it reaches exactly this."
                continue
        if len(qnums) < 2: break
        body = json.dumps(cand, ensure_ascii=False)
        hit = sum(1 for n in qnums if re.search(r'(?<![\d.])' + re.escape(n) + r'(?![\d])', body))
        if hit >= max(1, len(qnums) // 2): break
        print(f"[scene] drifted ({hit}/{len(qnums)} of the question's numbers used) — asking again")
        user += ("\n\nIMPORTANT: your last answer did not solve THIS question. Use exactly these values: "
                 + ", ".join(sorted(qnums)) + ", and answer exactly what is asked.")
    if not isinstance(d, dict): return None
    kind = d.get("kind") if d.get("kind") in ("graph", "geometry", "board", "sim") else "board"
    board = []
    for x in (d.get("board") or []):
        for part in re.split(r'"\s*,\s*"', str(x)):
            part = part.strip().strip('"').strip("$").strip()
            if part: board.append(part)
    board = [_board_line(x) for x in board[:10]]
    sim = None
    sd = d.get("sim") if kind == "sim" else None
    if isinstance(sd, dict) and sd.get("model") == "symmetry":     # planes / centre of symmetry: found exactly by the engine, never guessed
        ss = symmetry_from_spec(sd, query)
        if ss: return ss
        sd = None
    if isinstance(sd, dict) and sd.get("model") in ("molecule", "chem", "chemistry"):
        md = sanitize_molecule(sd.get("molecule") or sd)
        if md: sim = {"model": "molecule", "molecule": md, "vectors": md["vectors"]}
    elif isinstance(sd, dict) and sd.get("model") == "scene3d":
        s3 = sanitize_scene3d(sd)
        if s3: sim = {"model": "scene3d", "params": s3, "vectors": []}
    elif isinstance(sd, dict) and sd.get("model") == "canvas":
        cvd = sanitize_canvas(sd)
        if cvd: sim = {"model": "canvas", "params": cvd, "vectors": []}
    elif isinstance(sd, dict) and sd.get("model") == "space":
        spd = sanitize_space(sd.get("space") or sd)
        if spd: sim = {"model": "space", "space": spd, "vectors": spd["vectors"]}
    elif isinstance(sd, dict) and sd.get("model") == "system":
        sysd = sanitize_system(sd.get("system") or sd, query)
        if sysd: sim = {"model": "system", "system": sysd, "vectors": sysd["vectors"]}
    elif isinstance(sd, dict) and sd.get("model") in SIM_SPEC:
        spec = SIM_SPEC[sd["model"]]; prm = {}
        for k, (lo, hi, dflt) in spec[0].items():
            try: prm[k] = max(lo, min(hi, float((sd.get("params") or {}).get(k, dflt))))
            except Exception: prm[k] = dflt
        if sd["model"] in ("lens", "mirror"):
            prm["type"] = "concave" if "concave" in str((sd.get("params") or {}).get("type", "")).lower() else "convex"
        if sd["model"] == "fluid":
            st = str((sd.get("params") or {}).get("setup") or sd.get("setup") or "pipe").lower()
            prm["setup"] = next((k for k, w in (("tank", "tank|torricelli|efflux|hole"), ("buoyancy", "buoy|float|archimedes"),
                                                ("viscous", "viscous|stokes|terminal"), ("pipe", "pipe|venturi|bernoulli|continuity")) if re.search(w, st)), "pipe")
        if sd["model"] == "quantum":
            pp = sd.get("params") or {}
            md_ = str(pp.get("mode") or sd.get("mode") or "cloud").lower()
            prm["mode"] = "packet" if re.search(r"packet|uncertain|heisenberg|momentum", md_) else "cloud"
            ob = re.sub(r"[^0-9a-z]", "", str(pp.get("orbital") or sd.get("orbital") or "1s").lower())[:3]
            prm["orbital"] = ob if ob in ("1s", "2s", "2p", "3s", "3p", "3d") else "1s"
        if sd["model"] in ("atom", "mo", "wave"): _sim_strings(sd["model"], prm, sd, query)
        if sd["model"] == "polarimeter":
            pp = sd.get("params") or {}
            prm["mode"] = "enantiomers" if str(pp.get("mode") or sd.get("mode") or "").lower().startswith("enan") else "single"
            k_ = str(pp.get("kind") or "").lower()
            if k_ in ("d", "l", "rac", "inactive"): prm["kind"] = k_
            if pp.get("name"): prm["name"] = re.sub(r"[<>]", "", str(pp["name"]))[:40]
        if sd["model"] == "thermo":
            pr = str((sd.get("params") or {}).get("process") or sd.get("process") or "isothermal").lower()
            prm["process"] = next((k for k in ("isothermal", "adiabatic", "isobaric", "isochoric", "carnot") if k[:5] in pr), "carnot" if "cycle" in pr else "isothermal")
        sim = {"model": sd["model"], "params": prm, "vectors": [v for v in (sd.get("vectors") or []) if v in spec[3]][:6]}
    if sim and sim.get("model") in ("pendulum", "spring", "circular", "lens", "mirror") and not re.search(
            {"pendulum": r'pendulum|\bbob\b', "spring": r'spring|harmonic|\bshm\b', "circular": r'circular|centripetal|revolv',
             "lens": r'\blens', "mirror": r'mirror'}[sim["model"]], query, re.I) and auto_motion(query):
        print(f"[scene] the AI drew a {sim['model']} for a different problem — using the motion described instead"); sim = None
    if pend and pend["sim"]["model"] == "system":
        sim = json.loads(json.dumps(pend["sim"])); kind = "sim"
    elif pend and pend.get("wedge"):                     # a block on a movable wedge: the exact wedge model, whatever the AI drew
        sim = json.loads(json.dumps(pend["sim"])); kind = "sim"
        sim["facts"] = pend["facts"]
        sim["autocalc"] = [{"f": "a = g\\tan\\theta", "q": "a", "u": "m/s²"}, {"f": "F_{min} = (M+m)\\,a", "q": "Fmin", "u": "N"},
                           {"f": "N = mg/\\cos\\theta", "q": "N", "u": "N"}] if not pend["sim"]["params"]["mu"] else \
                          [{"f": "F_{min}", "q": "Fmin", "u": "N"}, {"f": "F_{max}", "q": "Fmax", "u": "N"}, {"f": "a", "q": "a", "u": "m/s²"}]
    elif pend:                                           # exactly as the question says, whatever the AI drew
        sim = json.loads(json.dumps(pend["sim"])); kind = "sim"
        sim["facts"] = pend["facts"]; sim["key"] = pend["key"]
        sim["autocalc"] = [{"f": "g_{eff}", "q": "geff", "u": "m/s²"}, {"f": "\\theta_{eq}", "q": "theta_eq", "u": "°"},
                           {"f": "T = 2\\pi\\sqrt{L/g_{eff}}", "q": "period", "u": "s"}]
    if sim and sim.get("model") in ("atom", "mo", "wave", "quantum") and not elem and not re.search(
            r"\b(" + _ATOM_RE + "|" + _MO_RE + "|" + _WAVE_RE + r"|atoms?|atomic|electrons?|orbitals?|quantum|uncertaint\w*|photons?|light|waves?|spectr\w*)\b",
            f"{query} {ctx[-300:]}", re.I):
        print(f"[scene] the AI drew a '{sim['model']}' model for a question that is not about it — dropped"); sim = None
    if elem:                                             # the atom of an element: the exact arrangement, whatever the AI drew
        sim = json.loads(json.dumps(elem["sim"])); kind = "sim"; sim["facts"] = elem["facts"]
    if not sim and kind in ("sim", "board"):            # a single body moving with a speed-dependent force / friction: build it exactly
        sysd = auto_motion(query)
        if sysd: sim = {"model": "system", "system": sysd, "vectors": sysd["vectors"]}; kind = "sim"
    if sim and sim.get("model") == "system":
        try: annotate_motion(sim, query)
        except Exception as e: print(f"[scene] marks: {e}")
    def step_of(st):
        o = {"say": str(st.get("say", "")).strip()[:400], "show": str(st.get("show", "")).strip()[:16]}
        a = st.get("sim")
        if sim and sim["model"] == "molecule" and isinstance(a, dict):
            act = {k: a[k] for k in ("do",) if a.get(k) in ("play", "slow", "pause", "reset")}
            if a.get("rate") is not None: act["rate"] = _num(a["rate"], .05, 3, 1)
            if a.get("until") in ("squeezed", "flip", "arrows", "stage", "end", "spread"): act["until"] = a["until"]
            if isinstance(a.get("vectors"), list): act["vectors"] = [v for v in a["vectors"] if v in MOL_LAYERS][:8]
            if act: o["sim"] = act
        elif sim and sim["model"] == "scene3d" and isinstance(a, dict):
            act = {k: a[k] for k in ("do",) if a.get(k) in ("play", "pause")}
            if a.get("until") == "settled": act["until"] = "settled"
            cs = _s3_set(a.get("set"), {o["id"] for o in sim["params"]["objects"]})
            if cs: act["set"] = cs
            if act: o["sim"] = act
        elif sim and sim["model"] == "canvas" and isinstance(a, dict):
            act = {k: a[k] for k in ("do",) if a.get(k) in ("play", "pause")}
            if a.get("until") == "settled": act["until"] = "settled"
            cs = _cv_set(a.get("set"), {o["id"] for o in sim["params"]["objects"]})
            if cs: act["set"] = cs
            if act: o["sim"] = act
        elif sim and sim["model"] == "space" and isinstance(a, dict):
            act = {k: a[k] for k in ("do",) if a.get(k) in ("play", "slow", "pause", "reset")}
            if a.get("rate") is not None: act["rate"] = _num(a["rate"], .05, 3, 1)
            if a.get("until") == "turn": act["until"] = "turn"
            if isinstance(a.get("vectors"), list): act["vectors"] = [v for v in a["vectors"] if isinstance(v, str) and SPACE_VEC.match(v)][:8]
            if act: o["sim"] = act
        elif sim and sim["model"] == "system" and isinstance(a, dict):
            act = {k: a[k] for k in ("do",) if a.get(k) in ("play", "slow", "pause", "reset")}
            if a.get("rate") is not None: act["rate"] = _num(a["rate"], .05, 3, 1)
            if a.get("until") in ("mark", "rough", "stop", "end"): act["until"] = a["until"]
            if isinstance(a.get("vectors"), list): act["vectors"] = [v for v in a["vectors"] if isinstance(v, str) and SYS_VEC.match(v)][:12]
            if act: o["sim"] = act
        elif sim and isinstance(a, dict):
            spec = SIM_SPEC[sim["model"]]; act = {}
            if a.get("do") in ("play", "slow", "pause", "reset"): act["do"] = a["do"]
            try:
                if a.get("rate") is not None: act["rate"] = max(0.05, min(3.0, float(a["rate"])))
            except Exception: pass
            if a.get("until") in spec[2]: act["until"] = a["until"]
            if isinstance(a.get("vectors"), list): act["vectors"] = [v for v in a["vectors"] if v in spec[3]][:6]
            if sim["model"] == "wedge" and a.get("F") is not None: act["F"] = _num(a.get("F"), 0, 5, 1)
            if act: o["sim"] = act
        cl = st.get("calc")
        if sim and isinstance(cl, list):
            cc = []
            for c in cl[:3]:
                if not isinstance(c, dict) or not str(c.get("f") or "").strip(): continue
                one = {"f": str(c["f"]).strip().strip("$")[:90]}
                if isinstance(c.get("q"), str) and re.match(r'^[A-Za-z]{1,7}(_[A-Za-z]\w{0,11})?$', c["q"]): one["q"] = c["q"]
                if isinstance(c.get("u"), str) and c["u"].strip(): one["u"] = c["u"].strip()[:10]
                cc.append(one)
            if cc: o["calc"] = cc
        ga = st.get("g")
        if kind == "graph" and isinstance(ga, dict):
            gg, sid = {}, lambda v: str(v)[:12] if isinstance(v, str) and _SCENE_IDS.match(str(v)) else None
            dr = ga.get("draw")
            dr = [sid(x) for x in (dr if isinstance(dr, list) else [dr])] if dr else []
            if [x for x in dr if x]: gg["draw"] = [x for x in dr if x][:4]
            num = lambda v: float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None
            tr = ga.get("trace")
            if isinstance(tr, dict):
                t = {"fn": sid(tr.get("fn")) or "f"}
                for k in ("from", "to", "slow_at"):
                    if num(tr.get(k)) is not None: t[k] = num(tr[k])
                if tr.get("tangent"): t["tangent"] = True
                if tr.get("speed") == "slow": t["speed"] = "slow"
                gg["trace"] = t
            tg = ga.get("tangent")
            if isinstance(tg, dict) and num(tg.get("at")) is not None: gg["tangent"] = {"fn": sid(tg.get("fn")) or "f", "at": num(tg["at"])}
            vl = ga.get("values")
            if isinstance(vl, dict) and isinstance(vl.get("xs"), list):
                xs = [num(x) for x in vl["xs"] if num(x) is not None][:8]
                if xs: gg["values"] = {"fn": sid(vl.get("fn")) or "f", "xs": xs}
            zm = ga.get("zoom")
            if isinstance(zm, list) and len(zm) == 2 and all(num(x) is not None for x in zm) and zm[0] < zm[1]: gg["zoom"] = [num(zm[0]), num(zm[1])]
            if gg: o["g"] = gg
        return o
    steps = [step_of(st) for st in (d.get("steps") or []) if isinstance(st, dict) and str(st.get("say", "")).strip()][:10]
    if (len(board) < 2 and not sim) or len(steps) < 2: return None
    if sim and sim.get("model") == "molecule" and (sim.get("molecule") or {}).get("mode") == "mechanism":
        # the voice and the arrows go together: reactants first, then each stage's arrows, then what they make
        n_tr = len(sim["molecule"]["stages"]) - 1
        if n_tr > 0 and not any((st.get("sim") or {}).get("until") in ("arrows", "stage", "end") for st in steps):
            evs = ["arrows", "stage"] * n_tr if len(steps) - 1 >= 2 * n_tr else ["stage"] * n_tr
            steps[0]["sim"] = {**{k_: v_ for k_, v_ in (steps[0].get("sim") or {}).items() if k_ != "until"}, "do": "pause"}
            free = steps[1:]
            for j, ev in enumerate(evs[:len(free)]):
                free[j]["sim"] = {**{k_: v_ for k_, v_ in (free[j].get("sim") or {}).items() if k_ not in ("do", "until")}, "until": ev}
            if len(free) < len(evs) and free: free[-1]["sim"]["until"] = "end"
        last = None
        for st in steps:                                    # 'arrows' twice with nothing formed between: the second one moves on
            u = (st.get("sim") or {}).get("until")
            if u == "arrows" and last == "arrows": st["sim"]["until"] = u = "stage"
            if u: last = u
    if sim and sim.get("model") == "system" and (sim.get("system") or {}).get("marks") and steps:
        bid = next((b["id"] for b in sim["system"]["bodies"] if not b.get("fixed")), "B")
        s0 = steps[0]; a0 = s0.get("sim") or {}
        if not a0.get("until") and re.search(r'\b(given|initial|starts?|begins?|at first|v_?0|v₀|moving at|speed of)\b', s0["say"], re.I):
            s0["sim"] = {**{k_: v_ for k_, v_ in a0.items() if k_ != "do"}, "do": "pause", "vectors": sorted(set((a0.get("vectors") or []) + ["v", "F"]))}
            if not s0.get("show") or s0["show"] in ("", bid): s0["show"] = "v_" + bid          # zoom in on the initial velocity
            if len(steps) > 1 and not any((st.get("sim") or {}).get("do") in ("play", "slow") or (st.get("sim") or {}).get("until") for st in steps[1:2]):
                steps[1]["sim"] = {**(steps[1].get("sim") or {}), "until": "mark"}
    out = {"title": str(d.get("title") or "Visual explanation").strip()[:90], "kind": kind, "board": board, "steps": steps,
           "answer": str(d.get("answer") or "").strip()[:200]}
    ex = d.get("explain")
    if isinstance(ex, list): ex = "\n".join(str(x) for x in ex)
    if isinstance(ex, str) and ex.strip(): out["explain"] = tidy_explain(ex)[:4000]
    g = d.get("graph") if kind == "graph" else None
    if isinstance(g, dict):
        def rng(v, dflt):
            try:
                a, b = float(v[0]), float(v[1]); return [a, b] if a < b and b - a < 1e6 else dflt
            except Exception: return dflt
        fns = [{"id": str(f.get("id") or f"f{i}")[:12], "expr": str(f.get("expr") or "")[:90], "label": str(f.get("label") or "")[:50],
                "roots": bool(f.get("roots"))} for i, f in enumerate(g.get("fns") or []) if isinstance(f, dict) and f.get("expr")][:4]
        pts = []
        for p_ in (g.get("points") or [])[:8]:
            if not isinstance(p_, dict): continue
            try:
                q_ = {"id": str(p_.get("id") or "P")[:12], "x": float(p_["x"]), "label": str(p_.get("label") or "")[:30]}
                if p_.get("on"): q_["on"] = str(p_["on"])[:12]
                elif p_.get("y") is not None: q_["y"] = float(p_["y"])
                else: continue
                pts.append(q_)
            except Exception: continue
        lines = []
        for l_ in (g.get("lines") or [])[:4]:
            try: lines.append({"id": str(l_.get("id") or "l")[:12], "from": [float(l_["from"][0]), float(l_["from"][1])],
                               "to": [float(l_["to"][0]), float(l_["to"][1])], "label": str(l_.get("label") or "")[:30]})
            except Exception: continue
        sh = g.get("shade")
        if isinstance(sh, dict):
            try: sh = {"id": str(sh.get("id") or "A")[:12], "fn": str(sh.get("fn") or (fns[0]["id"] if fns else ""))[:12],
                       "fn2": str(sh.get("fn2") or "")[:12], "from": float(sh["from"]), "to": float(sh["to"])}
            except Exception: sh = None
        else: sh = None
        if fns or pts:
            out["graph"] = {"x": rng(g.get("x"), [-5, 5]), "y": rng(g.get("y"), [-5, 5]), "fns": fns, "points": pts, "lines": lines,
                            **({"shade": sh} if sh else {})}
    geo = d.get("geometry") if kind == "geometry" else None
    if isinstance(geo, dict) and isinstance(geo.get("points"), dict):
        P = {}
        for k, v in list(geo["points"].items())[:14]:
            try:
                if _SCENE_IDS.match(str(k)): P[str(k)] = [float(v[0]), float(v[1])]
            except Exception: continue
        segs = [[str(x[0]), str(x[1]), str(x[2]) if len(x) > 2 else ""] for x in (geo.get("segments") or [])
                if isinstance(x, list) and len(x) >= 2 and str(x[0]) in P and str(x[1]) in P][:20]
        angs = [[str(x[0]), str(x[1]), str(x[2]), str(x[3]) if len(x) > 3 else ""] for x in (geo.get("angles") or [])
                if isinstance(x, list) and len(x) >= 3 and all(str(x[i]) in P for i in range(3))][:8]
        circ = []
        for c in (geo.get("circles") or [])[:3]:
            try:
                if str(c.get("center")) in P: circ.append({"id": str(c.get("id") or "c")[:12], "center": str(c["center"]), "r": float(c["r"])})
            except Exception: continue
        if len(P) >= 2: out["geometry"] = {"points": P, "segments": segs, "angles": angs, "circles": circ}
    if not sim and kind in ("sim", "board"):            # the question is about a moving system: show it anyway
        auto = next((m for m, rx in (("pendulum", r'pendulum|\bbob\b'), ("spring", r'\bspring|simple harmonic|\bshm\b'),
                                      ("projectile", r'projectile|thrown|launched|trajectory'), ("incline", r'inclined? plane|\bincline|block on (a|an|the) (slope|ramp)'),
                                      ("circular", r'circular motion|centripetal'), ("lens", r'\blens(es)?\b'), ("mirror", r'\bmirrors?\b'),
                                      ("atom", _ATOM_RE), ("mo", _MO_RE), ("wave", _WAVE_RE))
                     if re.search(rx, query, re.I)), None)         # only THIS question, never an earlier topic
        if auto:
            spec = SIM_SPEC[auto]
            sim = {"model": auto, "params": {k: v[2] for k, v in spec[0].items()}, "vectors": spec[3][:1]}
            if auto in ("lens", "mirror"):
                sim["params"]["type"] = "concave" if re.search(r'concave', query, re.I) else "convex"
            if auto in ("atom", "mo", "wave"): _sim_strings(auto, sim["params"], {}, query); sim["vectors"] = []
            out["kind"] = "sim"
    if sim:
        pl = (sd or {}).get("plots") if isinstance(sd, dict) else None
        if isinstance(pl, list):
            sim["plots"] = [x for x in pl if isinstance(x, str) and re.match(r'^[A-Za-z]{1,6}(_[A-Za-z]\w{0,11})?$', x)][:3]
        out["sim"] = sim
    elif kind == "sim": out["kind"] = "board"
    if out["kind"] not in ("board", "sim") and "graph" not in out and "geometry" not in out: out["kind"] = "board"
    print(f"[scene] {out['kind']} · {len(steps)} steps via {used}")
    return out


# ─────────────────────────────────────────────────────────────────────
#  MIND MAPS — the model writes a short indented outline (cheapest format);
#  the page draws it
# ─────────────────────────────────────────────────────────────────────
MM_RE = re.compile(r'\b(mind ?-?maps?|concept ?maps?|mindmaps?|spider ?(diagram|map)|topic ?map)\b', re.I)

def parse_outline(text: str, max_nodes: int = 90) -> dict | None:
    """'Root\n- A\n  - A1\n- B' → {"t": "Root", "c": [{"t": "A", "c": [{"t": "A1"}]}, {"t": "B"}]}"""
    lines = [l.rstrip() for l in (text or "").replace("\t", "  ").split("\n") if l.strip() and not l.strip().startswith("```")]
    root, stack, count = None, [], 0
    for l in lines:
        m = re.match(r'^(\s*)(?:[-*•+]|\d+[.)])\s+(.*)$', l)
        label = re.sub(r'\*\*|__|`|^#+\s*', '', (m.group(2) if m else l.strip())).strip().strip(":").strip()
        label = re.sub(r'\s+', ' ', label)[:60]
        if not label: continue
        if root is None and not m:
            root = {"t": re.sub(r'^(title|topic|mind ?map)\s*:\s*', '', label, flags=re.I), "c": []}; stack = [(-1, root)]; continue
        if root is None:
            root = {"t": "Mind map", "c": []}; stack = [(-1, root)]
        if not m: continue
        depth = len(m.group(1)) // 2
        while len(stack) > 1 and stack[-1][0] >= depth: stack.pop()
        if len(stack) > 4: continue                      # keep it readable: 4 levels
        node = {"t": label, "c": []}
        stack[-1][1]["c"].append(node); stack.append((depth, node)); count += 1
        if count >= max_nodes: break
    def tidy(n):
        n["c"] = [tidy(c) for c in n["c"]]
        if not n["c"]: n.pop("c")
        return n
    return tidy(root) if root and root.get("c") else None

def make_mindmap(query: str, language: str, extra: str = "", ctx: str = "", expand: str = "", have: list | None = None) -> dict | None:
    if expand:
        system = (f"Add 3-6 sub-points under the branch “{expand[:80]}” of a mind map about “{query[:80]}”. "
                  "Reply with ONLY a list, one point per line starting with '- ' (use '  - ' for at most one deeper level). "
                  f"Labels 1-6 words, exam-useful, accurate. Language: {language or 'English'}." +
                  (f" Don't repeat: {', '.join(have[:12])}." if have else ""))
        user = expand
    else:
        system = ("Make an accurate, exam-useful mind map. Reply with ONLY an indented outline: first line = central topic; "
                  "then '- ' main branches (4-7), each with '  - ' sub-points (2-5), and optionally '    - ' details "
                  "(only where they really help). Labels 1-6 words, no sentences, no numbering, no extra text. "
                  f"Write in {language or 'English'}.")
        user = query + (f"\n\nConversation so far (use its topic if the request doesn't name one):\n{ctx}" if ctx else "") + \
               (f"\n\nBase it on this material:\n{extra[:3500]}" if extra else "")
    try:
        raw, _ = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             "chat", max_tokens=380 if expand else 900, temperature=0.35)
    except Exception as e:
        print(f"[mindmap] {e}"); return None
    if expand:
        tree = parse_outline("X\n" + raw)
        return {"c": tree["c"]} if tree else None
    tree = parse_outline(raw)
    if not tree: return None
    return {"title": tree["t"], "root": tree, "layout": _mm_layout(query, tree)}

def _mm_layout(query: str, tree: dict) -> str:
    """A layout that suits the topic, so every mind map does not look the same (the page can switch it)."""
    br = tree.get("c") or []
    top = f"{query} {tree.get('t', '')}"
    allt = top + " " + " ".join(b.get("t", "") for b in br)
    deep = any(any(y.get("c") for y in (b.get("c") or [])) for b in br)
    yrs = sum(1 for b in br if re.search(r"\b(1[0-9]{3}|20[0-9]{2}|[0-9]{3,4}\s*(bc|bce|ad|ce)|\d+(st|nd|rd|th) century|era|age|phase)\b", b.get("t", ""), re.I))
    if re.search(r"\b(causes?|effects?|factors?|reasons?|problems?|why|impacts?|consequences|issues|risks?|challenges|advantages|disadvantages)\b", top, re.I) and len(br) <= 8 and not deep:
        return "fishbone"
    if yrs >= max(2, len(br) * .5) or re.search(r"\b(history|timeline|chronolog\w*|evolution of|revolution|war|freedom struggle|independence|dynast\w*|reign|life of|biography|milestones)\b", allt, re.I):
        return "timeline"
    if re.search(r"\b(types?|kinds?|classification|classif\w*|kingdoms?|hierarch\w*|organi[sz]ation|categor\w*|taxonom\w*|branches of|parts of|structure of|family tree|levels?)\b", allt, re.I):
        return "tree"
    if re.search(r"\b(process|steps?|how to|method|procedure|workflow|algorithm|plan|strategy|stages?|cycle)\b", top, re.I): return "logic"
    if len(br) >= 7 and not deep: return "radial"
    return "balanced"

# ─────────────────────────────────────────────────────────────────────
#  FLOWCHARTS — the AI writes a short outline once; the page draws it in many formats and edits it for free
# ─────────────────────────────────────────────────────────────────────
FLOW_RE = re.compile(r'\b(flow ?-?charts?|flow diagrams?|process (flow|diagram|chart)|decision trees?|swim ?-?lanes?|'
                     r'workflow (diagram|chart)|algorithm (diagram|chart)|activity diagram)\b', re.I)
FLOW_SHAPES = {"start", "end", "step", "decision", "io", "doc", "db", "sub", "note"}
FLOW_FORMATS = {"classic", "horizontal", "tree", "swimlane", "steps", "roadmap", "timeline", "cycle"}
FLOW_THEMES = {"ink", "blue", "color"}
FLOW_DSL = ("Write it in EXACTLY this format, nothing else:\n"
            "TITLE: short title\n"
            "FORMAT: the design that suits THIS content best (or the one the user asked for): classic (algorithms, decisions, "
            "loops), horizontal (wide left-to-right processes), tree (decision trees, classification, if-else branching), "
            "swimlane (several people/systems/departments), steps (short procedures), roadmap (long procedures, projects, "
            "study plans), timeline (stages in order, history, life stages), cycle (cyclic processes: water cycle, Krebs, "
            "life cycles)\n"
            "THEME: ink|blue|color   (only if the user asked for colours/style; else omit)\n"
            "LANES: Name 1 | Name 2   (only for swimlanes: who/what does each step)\n"
            "NODES:\n"
            "1 | start | Start\n"
            "2 | io | Enter marks | Student\n"
            "3 | decision | Marks ≥ 40?\n"
            "EDGES:\n"
            "1 > 2\n"
            "3 > 4 | Yes\n"
            "Node line = id | shape | text (2-8 words) | lane (only with LANES). Shapes: start, end, step, decision "
            "(a question; its edges are labelled, e.g. Yes/No), io (input/output), doc, db (stored data), sub (sub-process), "
            "note. Edge line = from > to | optional label; loops back are allowed. Every decision has 2+ labelled exits.")

def parse_flow(text: str) -> dict | None:
    out = {"title": "Flowchart", "nodes": [], "edges": []}
    sec, seen = "", set()
    for raw in (text or "").splitlines():
        l = raw.strip().strip("`").strip()
        if not l: continue
        m = re.match(r'^(TITLE|FORMAT|THEME|LANES|NODES|EDGES)\s*:?\s*(.*)$', l, re.I)
        if m:
            k, v = m.group(1).upper(), m.group(2).strip()
            if k == "TITLE" and v: out["title"] = re.sub(r'\*\*', '', v)[:80]
            elif k == "FORMAT" and v.lower().split()[0:1] and v.lower().split()[0] in FLOW_FORMATS: out["format"] = v.lower().split()[0]
            elif k == "THEME" and v.lower().split()[0:1] and v.lower().split()[0] in FLOW_THEMES: out["theme"] = v.lower().split()[0]
            elif k == "LANES" and v: out["lanes"] = [x.strip()[:24] for x in v.split("|") if x.strip()][:6]
            sec = k if k in ("NODES", "EDGES") else sec
            if k in ("NODES", "EDGES") and not v: continue
            if k not in ("NODES", "EDGES"): continue
            l = v
        l = re.sub(r'^[-*•]\s*', '', l)
        e = re.match(r'^([A-Za-z0-9_]{1,6})\s*(?:->|→|>)\s*([A-Za-z0-9_]{1,6})\s*(?:\|\s*(.*))?$', l)
        if e and sec != "NODES" or (e and "|" not in l.split(">")[0]):
            if e: out["edges"].append({"a": e.group(1), "b": e.group(2), **({"l": e.group(3).strip()[:24]} if e.group(3) and e.group(3).strip() else {})})
            continue
        parts = [x.strip() for x in l.split("|")]
        if len(parts) >= 3 and re.match(r'^[A-Za-z0-9_]{1,6}$', parts[0]) and parts[0] not in seen:
            shp = parts[1].lower()
            shp = {"process": "step", "action": "step", "input": "io", "output": "io", "data": "io", "document": "doc",
                   "database": "db", "storage": "db", "subprocess": "sub", "terminal": "start", "stop": "end", "finish": "end",
                   "begin": "start", "condition": "decision", "question": "decision", "if": "decision"}.get(shp, shp)
            n = {"id": parts[0], "s": shp if shp in FLOW_SHAPES else "step", "t": re.sub(r'\*\*', '', parts[2])[:90]}
            if len(parts) > 3 and parts[3] and out.get("lanes"):
                ln = next((x for x in out["lanes"] if x.lower() == parts[3].lower()), None)
                if ln: n["lane"] = ln
            out["nodes"].append(n); seen.add(parts[0])
    ids = {n["id"] for n in out["nodes"]}
    out["edges"] = [e for e in out["edges"] if e["a"] in ids and e["b"] in ids and e["a"] != e["b"]][:120]
    out["nodes"] = out["nodes"][:60]
    if out.get("lanes") and not any(n.get("lane") for n in out["nodes"]): out.pop("lanes")
    return out if len(out["nodes"]) >= 2 else None

def make_flow(query: str, language: str, ctx: str = "", current: str = "", extra: str = "", focus: list | None = None) -> dict | None:
    if current:
        part = ""
        if focus:
            part = (f" The user selected node(s) {', '.join(str(x) for x in focus[:12])}: change ONLY those nodes and the arrows "
                    "touching them (you may add new nodes connected to them, or remove them and reconnect their neighbours). "
                    "Every other node must keep its id, shape and text exactly.")
        system = ("You edit flowcharts. Apply the user's change to the flowchart below and keep everything else exactly the same "
                  "(same ids where possible)." + part + " Reply with the FULL updated flowchart. " + FLOW_DSL +
                  f" Language: {language or 'English'}.")
        user = f"Current flowchart:\n{current[:3500]}\n\nChange: {query[:600]}"
    else:
        system = ("You make clear, correct, exam-useful flowcharts. Follow every requirement the user states (layout, lanes, "
                  "number of steps, level of detail, style). 6-16 nodes unless they ask otherwise. " + FLOW_DSL +
                  f" Language: {language or 'English'}.")
        user = query + (f"\n\nConversation so far (use its topic if the request doesn't name one):\n{ctx}" if ctx else "") + \
               (f"\n\nBase it on this material:\n{extra[:3000]}" if extra else "")
    try:
        raw, _ = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             "chat", max_tokens=900, temperature=0.3)
    except Exception as e:
        print(f"[flow] {e}"); return None
    return parse_flow(raw)

class FlowRequest(BaseModel):
    prompt: str
    current: str = ""
    language: str = "English"
    focus: list[str] = []              # ids of the boxes the change is limited to (empty = the whole chart)

@app.post("/flowchart")
def flowchart(req: FlowRequest):
    q = (req.prompt or "").strip()[:600]
    if not q: raise HTTPException(400, "empty")
    out = make_flow(q, req.language, current=(req.current or "")[:3500], focus=[str(x)[:6] for x in req.focus[:12]])
    if not out: raise HTTPException(503, "busy")
    return out

class MindmapRequest(BaseModel):
    topic: str
    language: str = "English"
    expand: str = ""
    have: list[str] = []
    material: str = ""
    edit: str = ""                     # what the user wants changed, in their words
    current: str = ""                  # the map (or just the chosen branch) as an indented outline
    focus: str = ""                    # path to the chosen branch ("Topic > Branch > Point"); empty = the whole map

def edit_mindmap(edit: str, current: str, focus: str, language: str) -> dict | None:
    """Apply the user's change. With a focus, only that branch is sent and only that branch comes back, so the rest of
    the map cannot change by accident."""
    scope = (f"This is ONE BRANCH of a bigger mind map (path: {focus[:200]}). Change only this branch as asked; its first line is "
             "the branch itself (rename it only if asked). " if focus else
             "This is the WHOLE mind map; its first line is the central topic. Change exactly what is asked — a branch, a few "
             "points, the order, the level of detail, or everything — and keep every other line word for word. ")
    system = ("You edit mind maps. " + scope +
              "Reply with ONLY the full updated outline in the same format: first line = the top item, then '- ' items, "
              "'  - ' sub-items, '    - ' details (2 spaces per level, at most 4 levels). Labels 1-8 words, accurate, exam-useful, "
              f"no numbering, no extra text. Language: {language or 'English'}.")
    try:
        raw, _ = llm_patient([{"role": "system", "content": system},
                              {"role": "user", "content": f"CURRENT OUTLINE:\n{current[:5000]}\n\nCHANGE: {edit[:600]}"}],
                             "chat", max_tokens=1400, temperature=0.25)
    except Exception as e:
        print(f"[mindmap edit] {e}"); return None
    lines = [l for l in (raw or "").split("\n") if l.strip() and not l.strip().startswith("```")]
    if lines and re.match(r"^\s*[-*•]", lines[0]): lines[0] = re.sub(r"^\s*[-*•]\s*", "", lines[0])   # a top line written as a bullet
    tree = parse_outline("\n".join(lines), max_nodes=140)
    if not tree:                                     # the branch may have lost all its points (or never had any)
        first = re.sub(r"\*\*|^#+\s*", "", lines[0]).strip() if lines else ""
        return {"root": {"t": first[:80]}} if first and focus else None
    return {"root": tree}

@app.post("/mindmap")
def mindmap(req: MindmapRequest):
    topic = (req.topic or "").strip()[:300]
    if req.edit.strip() and req.current.strip():
        out = edit_mindmap(req.edit.strip(), req.current, req.focus.strip(), req.language)
        if not out: raise HTTPException(503, "busy")
        if not req.focus.strip(): out["title"] = out["root"]["t"]
        return out
    if not topic: raise HTTPException(400, "empty")
    out = make_mindmap(topic, req.language, (req.material or "")[:3500], expand=(req.expand or "")[:120], have=req.have[:20])
    if not out: raise HTTPException(503, "busy")
    return out


# ─────────────────────────────────────────────────────────────────────
#  TIMETABLE — one small call; the page keeps the timetable on the device
# ─────────────────────────────────────────────────────────────────────
class TimetableRequest(BaseModel):
    prompt: str
    current: str = ""
    title: str = ""
    language: str = "English"

TT_DAY = {d: i for i, d in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
TT_TIME = re.compile(r'^\s*(\d{1,2})[:.](\d{2})\s*(am|pm)?\s*$', re.I)

def _tt_time(t: str) -> int | None:
    m = TT_TIME.match(str(t or ""))
    if not m: return None
    h, mi = int(m.group(1)), int(m.group(2))
    if m.group(3): h = h % 12 + (12 if m.group(3).lower() == "pm" else 0)
    return h * 60 + mi if 0 <= h <= 24 and 0 <= mi < 60 else None

@app.post("/timetable")
def timetable(req: TimetableRequest):
    prompt = (req.prompt or "").strip()[:500]
    if not prompt: raise HTTPException(400, "empty")
    current = "\n".join((req.current or "").splitlines()[:120])
    n_est = max(20, len(current.splitlines()) + 25)
    system = ("You plan realistic, professional weekly timetables. Reply with ONLY JSON: "
              '{"title":"short professional title","slots":[["Mon","17:00","17:45","Mathematics","Ch 3 · practice set"]]}. '
              "EVERY slot has an exact start and end time: 24-hour HH:MM, starting on :00, :15, :30 or :45; no overlaps within a day; "
              "study sessions 30-90 min with 10-15 min breaks between long blocks; use the times, days and limits the user gives "
              "(school hours, tuition, exam dates, wake-up / sleep times) and keep the same subject at a consistent time where it helps. "
              "Activity names are proper titles, 1-3 words (Mathematics, Physics Revision, Break, Mock Test); notes ≤ 6 words naming "
              "the exact task (chapter, exercise, topic) or empty. No emojis. "
              "Only include school hours, meals, sleep or play if the user mentions them or asks for a full-day routine. "
              f"Write titles and notes in {req.language or 'English'}. "
              "If a current timetable is given, apply the user's change and return the FULL updated timetable.")
    user = prompt + (f"\n\nCurrent timetable{(' “' + req.title[:60] + '”') if req.title else ''}:\n{current}" if current else "")
    try:
        raw, used = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                "chat", max_tokens=min(3200, 200 + n_est * 26), temperature=0.35, json_mode=True)
    except Exception as e:
        print(f"[timetable] {e}"); raise HTTPException(503, "busy")
    d = _parse_json(raw) or {}
    rows = d.get("slots") or []
    if not rows:                                  # cut off → keep every complete row
        rows = [json.loads(m) for m in re.findall(r'\[\s*"[A-Za-z]{3}"\s*,\s*"[^"]*"\s*,\s*"[^"]*"\s*,\s*"[^"]*"(?:\s*,\s*"[^"]*")*\s*\]', raw or "")]
    out, seen = [], set()
    for r in rows:
        if isinstance(r, dict): r = [r.get("day"), r.get("start") or r.get("s"), r.get("end") or r.get("e"), r.get("title") or r.get("subject"), r.get("note", ""), r.get("emoji", "")]
        if not isinstance(r, list) or len(r) < 4: continue
        day = TT_DAY.get(str(r[0]).strip().lower()[:3]); a, b = _tt_time(r[1]), _tt_time(r[2])
        title = re.sub(r'\s+', ' ', str(r[3] or "")).strip()[:40]
        if day is None or a is None or b is None or b <= a or not title: continue
        if any(day == x["day"] and a < x["_b"] and x["_a"] < b for x in out): continue      # drop overlaps
        key = (day, a, title.lower())
        if key in seen: continue
        seen.add(key)
        emoji = str(r[5]).strip()[:4] if len(r) > 5 and r[5] and not re.search(r'[A-Za-z0-9]', str(r[5])) else ""
        out.append({"day": day, "s": f"{a // 60:02d}:{a % 60:02d}", "e": f"{b // 60:02d}:{b % 60:02d}", "title": title,
                    "note": str(r[4] or "").strip()[:60] if len(r) > 4 else "", "sticker": emoji, "_a": a, "_b": b})
    for x in out: x.pop("_a"); x.pop("_b")
    if not out: raise HTTPException(503, "unusable")
    out.sort(key=lambda x: (x["day"], x["s"]))
    print(f"[timetable] {len(out)} slots via {used}")
    return {"title": str(d.get("title") or "").strip()[:60], "slots": out}


# ─────────────────────────────────────────────────────────────────────
#  PODCAST — pasted / scanned / uploaded material (or just a topic) becomes a two-host conversation;
#  the page speaks each line with the male and the female neural voice (/tts)
# ─────────────────────────────────────────────────────────────────────
class PodcastRequest(BaseModel):
    text: str
    language: str = "English"
    length: str = "medium"            # short | medium | long
    style: str = "explain"            # explain | revise | story | debate
    host_m: str = "Arjun"
    host_f: str = "Meera"
    title: str = ""

POD_LEN = {"short": (10, 14, "about 3 minutes"), "medium": (20, 26, "about 6 minutes"), "long": (34, 42, "about 10 minutes")}
POD_STYLE = {
    "explain": "a friendly explainer: one host knows the topic well and explains, the other asks the questions a curious student "
               "would ask, reacts naturally, and sums things up in her own words",
    "revise": "a fast exam-revision show: key definitions, facts, formulas and common mistakes, with quick 'quiz each other' moments",
    "story": "a story-style episode: open with a real-life hook or a short story, then unpack the ideas through examples",
    "debate": "a friendly debate: the hosts look at the topic from two sides, weigh the evidence fairly, and agree on what is true",
}

def _pod_clean(t: str) -> str:
    t = re.sub(r"```[\s\S]*?```", " ", str(t or ""))
    t = re.sub(r"\$\$?([^$]+)\$\$?", lambda m: re.sub(r"\\[a-z]+|[{}\\_^]", " ", m.group(1)), t)
    t = re.sub(r"\*\*|__|[#*_`>|~]|==|\[!\w+\]", " ", t)
    t = re.sub(r"\[(?:laughs?|music|pause|sfx|sound)[^\]]*\]|\((?:laughs?|music|pause)[^)]*\)", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 460:
        cut = max(t.rfind(". ", 0, 460), t.rfind("? ", 0, 460), t.rfind("! ", 0, 460))
        t = t[:cut + 1] if cut > 120 else t[:460].rsplit(" ", 1)[0] + "…"
    return t

def _pod_lines(raw: str, hm: str, hf: str) -> tuple[str, list]:
    d = _parse_json(raw) or {}
    items = d.get("lines") or d.get("script") or d.get("dialogue") or _salvage(raw, "t")
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict): continue
        sp = str(it.get("s") or it.get("speaker") or it.get("host") or "").strip()
        tx = _pod_clean(it.get("t") or it.get("text") or it.get("line") or "")
        if not tx: continue
        who = "F" if sp.upper().startswith("F") or sp.lower() == hf.lower() or sp.lower() in ("female", "host 2", "b") else "M"
        out.append({"s": who, "t": tx})
    if len(out) < 4:                                     # plain "Name: words" lines
        out = []
        for m in re.finditer(r"^\s*\**\s*(" + re.escape(hm) + "|" + re.escape(hf) + r"|M|F|Host ?1|Host ?2)\s*\**\s*[:：-]\s*(.+)$", raw or "", re.I | re.M):
            sp = m.group(1).lower(); tx = _pod_clean(m.group(2))
            if tx: out.append({"s": "F" if sp in (hf.lower(), "f", "host 2", "host2") else "M", "t": tx})
    return str(d.get("title") or "").strip(), out

@app.post("/podcast")
def podcast(req: PodcastRequest):
    text = re.sub(r"[ \t]+", " ", (req.text or "")).strip()
    if len(text) < 3: raise HTTPException(400, "empty")
    text = text[:11000]
    lo, hi, mins = POD_LEN.get(req.length, POD_LEN["medium"])
    hm = re.sub(r"[^\w .'-]", "", req.host_m or "Arjun").strip()[:20] or "Arjun"
    hf = re.sub(r"[^\w .'-]", "", req.host_f or "Meera").strip()[:20] or "Meera"
    topic_only = len(text) < 300 and "\n" not in text.strip()
    style = POD_STYLE.get(req.style, POD_STYLE["explain"])
    system = (f"You write scripts for an educational audio podcast with two hosts: {hm} (male, speaker \"M\") and {hf} (female, "
              f"speaker \"F\"). Style: {style}. Length: {lo}-{hi} lines ({mins} of audio). Today is {today_str()}.\n"
              "Reply with ONLY JSON: {\"title\":\"catchy episode title\",\"summary\":\"one sentence\",\"lines\":[{\"s\":\"M\",\"t\":\"what he says\"},"
              "{\"s\":\"F\",\"t\":\"what she says\"}]}\n"
              "Rules: the hosts take turns (a speaker may occasionally say two lines in a row); open with a short warm welcome that names "
              "the show 'Zippy Podcast' and the topic; cover EVERY important idea of the material in a sensible order, with one vivid "
              "example or analogy for the hard ones; close with a quick recap of the 3-5 key points and a friendly sign-off. "
              + ("Use accurate, up-to-date textbook knowledge about the topic. " if topic_only else
                 "Stay FAITHFUL to the material: never add facts that contradict it, never invent numbers, names or dates; you may add "
                 "simple everyday examples. ")
              + "Each line is natural SPOKEN language, 1-3 sentences, under 60 words: contractions, short reactions ('Oh, interesting!', "
              "'Wait, so…', 'Exactly.') but no filler loops. Write numbers, units and formulas as words ('v squared', 'two point five "
              "metres per second'); no markdown, no emojis, no stage directions, no sound effects, no LaTeX. "
              f"Write everything in {req.language or 'English'} (the hosts keep their names).")
    user = (f"TOPIC: {text}" if topic_only else f"MATERIAL{(' — ' + req.title[:80]) if req.title else ''}:\n{text}")
    room = min(5200, hi * 110 + 400)
    title, lines = "", []
    for attempt in range(2):
        try:
            raw, used = llm_patient([{"role": "system", "content": system}, {"role": "user", "content": user}], "chat",
                                    max_tokens=room, temperature=0.7, json_mode=attempt == 0)
        except Exception as e:
            print(f"[podcast] {e}"); raise HTTPException(503, "busy")
        title, lines = _pod_lines(raw, hm, hf)
        if len(lines) >= 4 and {"M", "F"} <= {x["s"] for x in lines}: break
        print(f"[podcast] unusable reply (attempt {attempt + 1})")
        system += f"\nIf JSON is hard, write one line per turn as '{hm}: …' or '{hf}: …'."
    if len(lines) < 4: raise HTTPException(503, "unusable")
    print(f"[podcast] {len(lines)} lines via {used}")
    return {"title": (title or req.title or "Zippy Podcast")[:90], "hosts": {"M": hm, "F": hf}, "lines": lines[:60]}


@app.post("/ocr")
def ocr(req: OcrRequest):
    imgs = _img_parts([{"data": req.image, "mime": req.mime}])
    if not imgs: return {"text": "", "engine": "none"}
    b64, mime = imgs[0]
    text, engine = run_ocr(b64, mime, req.language or "")
    print(f"[ocr] {engine}: {len(text)} chars")
    return {"text": text, "engine": engine}


@app.post("/image")
def image_start(req: ImageRequest):
    prompt = (req.prompt or "").strip()[:1000]
    if not prompt: return {"error": "empty prompt"}
    w = max(256, min(1024, req.width // 64 * 64)); h = max(256, min(1024, req.height // 64 * 64))
    jid = uuid.uuid4().hex[:16]
    with JOBS_LOCK:
        JOBS[jid] = {"status": "queued", "stage": "Queued…", "progress": 5, "image": None, "error": None,
                     "created": time.time()}
    threading.Thread(target=_run_image_job, args=(jid, prompt, w, h), daemon=True).start()
    return {"id": jid}

@app.get("/image/{jid}")
def image_status(jid: str):
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if not j: return {"status": "missing", "error": "This image job expired. Tap Regenerate."}
        return {k: j[k] for k in ("status", "stage", "progress", "image", "error")}


# ─────────────────────────────────────────────────────────────────────
#  BACKGROUND ANIMATIONS — a hard problem's worked answer goes out at once; its animation is built,
#  checked and fixed here (this can take minutes), and the page collects it when it is ready.
# ─────────────────────────────────────────────────────────────────────
SCENE_JOBS: dict[str, dict] = {}

JOB_ROUNDS = int(os.getenv("ANIM_JOB_ROUNDS", "4"))     # repair rounds per background run before pausing to save quota
JOB_SECONDS = float(os.getenv("ANIM_JOB_SECONDS", "180"))

def _run_scene_job(jid: str, query: str, lang: str, ctx: str, solution: str, explicit: bool, autoplay: bool,
                   seed: dict | None = None, seed_errs: list | None = None, edit: str = ""):
    """Builds, checks and improves the animation for a fixed number of rounds. If it passes → done. If not → 'paused':
    the best version so far is shown with what the checker still flags, and the page offers 'Continue building',
    which carries on from exactly that version (nothing is thrown away, no quota spent until the user asks)."""
    job = SCENE_JOBS[jid]
    def note(s):
        with JOBS_LOCK: job["note"] = s
    try:
        sc = make_scene(query, lang, ctx, solution=solution, explicit=explicit, budget=JOB_SECONDS, max_rounds=JOB_ROUNDS,
                        seed=seed, seed_errs=seed_errs, progress=note, give_best=True, edit=edit,
                        no_exact=bool(edit) or "CHANGE THE STUDENT ASKED FOR" in query)
        if sc is None and seed: sc = {**seed, "_errs": list(seed_errs or [])}
        if sc and not sc.get("_errs"):
            if solution: sc["solution"] = solution[:9000]
            if autoplay: sc["autoplay"] = True
            with JOBS_LOCK: job.update(status="done", scene=_brand_all(finish_scene(sc)))
            print(f"[scene job] {jid} passed in {time.time() - job['created']:.0f}s")
            return
        errs = list((sc or {}).get("_errs") or [])
        keep = {k: v for k, v in sc.items() if k != "_errs"} if sc else None
        shown = None
        if keep:
            shown = finish_scene({**keep, "_errs": errs})
            if solution: shown["solution"] = solution[:9000]
            shown = _brand_all(shown)
        with JOBS_LOCK:
            job.update(status="paused", scene=shown, errs=errs, seed=keep,
                       error=("Stopped to save quota — the checker still flags " + str(len(errs)) + " problem" + ("s" if len(errs) != 1 else "")
                              if keep else "Stopped to save quota — the free AI services were too busy to build it"))
        print(f"[scene job] {jid} paused with {len(errs)} problem(s) left")
    except Exception as e:
        print(f"[scene job] {jid}: {e}")
        with JOBS_LOCK: job.update(status="paused", scene=None, errs=list(seed_errs or []), seed=seed,
                                   error="Stopped — something went wrong while building it")

def start_scene_job(query: str, lang: str, ctx: str, solution: str, explicit: bool, autoplay: bool,
                    seed: dict | None = None, seed_errs: list | None = None, edit: str = "") -> str:
    jid = uuid.uuid4().hex[:16]
    with JOBS_LOCK:
        cut = time.time() - 60 * 60
        for k in [k for k, v in SCENE_JOBS.items() if v["created"] < cut]: SCENE_JOBS.pop(k, None)
        SCENE_JOBS[jid] = {"status": "working", "scene": None, "error": None, "created": time.time(), "note": "",
                           "args": (query, lang, ctx, solution, explicit, autoplay)}
    threading.Thread(target=_run_scene_job, args=(jid, query, lang, ctx, solution, explicit, autoplay, seed, seed_errs, edit), daemon=True).start()
    return jid

class SceneEditRequest(BaseModel):
    scene: dict                        # the animation as the page shows it (the version the student wants changed)
    edit: str                          # what to change, in the student's words
    query: str = ""                    # the question the animation answers
    language: str = "English"

_SCENE_KEYS = ("title", "kind", "board", "steps", "answer", "explain", "sim", "graph", "geometry")

@app.post("/scene/edit")
def scene_edit(req: SceneEditRequest):
    """'Change this animation': start from the exact version on screen, apply the student's change, check it again.
    Runs as a background job like any other animation, so the page shows progress and the result the same way."""
    edit = re.sub(r"\s+", " ", req.edit or "").strip()[:600]
    if len(edit) < 2: return {"error": "Say what you would like to change in the animation."}
    sc = {k: req.scene.get(k) for k in _SCENE_KEYS if req.scene.get(k) is not None}
    try: size = len(json.dumps(sc, ensure_ascii=False))
    except Exception: return {"error": "This animation could not be read — ask the question again to rebuild it."}
    if size > 250_000 or not isinstance(sc.get("steps"), list) or not isinstance(sc.get("board"), list):
        return {"error": "This animation could not be read — ask the question again to rebuild it."}
    if isinstance(sc.get("explain"), str):                 # the checker's old warning is not part of the animation
        sc["explain"] = re.sub(r"^> ⚠️ \*\*Checker's note:\*\*.*?\n\n", "", sc["explain"], flags=re.S)
    base = (req.query or sc.get("title") or "").strip()[:1500]
    query = f"{base}\n\nCHANGE THE STUDENT ASKED FOR (the animation must now do this): {edit}"
    lang = (req.language or "English").strip()[:40]
    jid = start_scene_job(query, lang, "", "", True, False, seed=sc,
                          seed_errs=["the student's change is not in the animation yet: " + edit[:300]], edit=edit)
    print(f"[scene edit] {jid}: {edit[:100]}")
    return {"jid": jid}

@app.post("/scene/{jid}/continue")
def scene_continue(jid: str):
    """'Continue building': carry on improving from the best version of a paused job (a new job id)."""
    with JOBS_LOCK:
        j = SCENE_JOBS.get(jid)
        if not j or not j.get("args"): return {"error": "This animation expired. Ask again to rebuild it."}
        if j["status"] == "working": return {"jid": jid}
        args, seed, errs = j["args"], j.get("seed"), j.get("errs")
    return {"jid": start_scene_job(*args, seed=seed, seed_errs=errs)}

@app.post("/scene/{jid}/retry")
def scene_retry(jid: str):
    return scene_continue(jid)

@app.get("/scene/{jid}")
def scene_status(jid: str):
    with JOBS_LOCK:
        j = SCENE_JOBS.get(jid)
        if not j: return {"status": "missing", "error": "This animation expired. Ask again to rebuild it."}
        return {"status": j["status"], "scene": j["scene"], "error": j["error"], "note": j.get("note", ""), "errs": j.get("errs") or [],
                "elapsed": round(time.time() - j["created"])}


@app.post("/chat")
def chat(req: ChatRequest):
    # Plain completion (used for chat titles) — cheapest path
    if req.mode == "raw":
        try:
            r, _ = llm([{"role": "user", "content": req.message[:2000]}], "fast", max_tokens=40, temperature=0.4, max_attempts=4, budget=15)
            return _out(r)
        except RuntimeError as e:
            return _busy(e)

    q = (req.query or _extract_query(req.message)).strip()
    q = re.sub(r'^(mm+|um+|uh+|hmm+|hm+|err+|ah+|oh+)\s+', '', q, flags=re.I).strip()
    _REQ.code_ok = bool(CODEY_RE.search(q) or re.search(r'\b(code|program|script|python|matplotlib|javascript|java|c\+\+)\b', q, re.I))   # only then may an answer contain animation code
    lang = (req.language or "English").strip()
    saver = req.saver if req.saver in ("max", "balanced", "quality") else "max"
    rules = client_rules(req.prefs)
    recent, memory = smart_history(req.history, q, saver)
    history = recent
    lang_tail = f"\n\n[{req.prefs.get('lang_rule')}]" if req.prefs.get("lang_rule") and lang.lower() != "english" else ""
    if not q and not req.images:
        return _out("Didn't catch that — say again? 😊")

    # ── 1. Images attached → look at them ──
    solve = bool(SOLVE_RE.search(q)) and not CODEY_RE.search(q)
    practice = bool(PRACTICE_RE.search(q))
    if req.images:
        reply = run_vision(req.message + lang_tail, req.images, history, (STEPS_FORMAT if solve else "") +
                           ("\n" + rules if rules else ""))
        if reply:
            return _out(reply, "Looked at your image(s).", steps=solve and "### Step" in reply)
        # Vision models busy → read the text in the photo with dedicated OCR, then answer from it.
        notes = []
        for i, (b64, mime) in enumerate(_img_parts(req.images)):
            t, eng = run_ocr(b64, mime, lang)
            if t:
                q_lbl = "low confidence — some words may be wrong" if eng == "ocr-low-confidence" else "accurate"
                notes.append(f"TEXT READ FROM IMAGE {i + 1} (OCR, {q_lbl}):\n{t}")
        if notes:
            msg = (req.message + "\n\n[The photo itself could not be viewed right now, but the text in it was read "
                   "with OCR:]\n\n" + "\n\n".join(notes) + "\n\nAnswer using this text, quoting it exactly when "
                   "asked to read it. If the user asks about visual details other than text, say briefly that only "
                   "the text could be read this time.")
            msgs = [{"role": "system", "content": make_system(rules=rules, memory=memory, q=q) + (STEPS_FORMAT if solve else "")}] + \
                   history + \
                   [{"role": "user", "content": msg}]
            try:
                reply, _ = llm_patient(msgs, "chat", max_tokens=2000, temperature=0.3)
                return _out(reply, "Read the text in your image with OCR.", steps=solve and "### Step" in reply)
            except RuntimeError:
                pass
        return _out("", vision_failed=True, ocr_tried=True)

    # ── 1b. "Are you ChatGPT?" / "how much quota is left?" — answered exactly, never by an engine's guess ──
    if IDENTITY_Q_RE.search(q) and len(q) < 160:
        count_saved(); return _out(IDENTITY_MODEL_REPLY)
    if wants_quota(q) and not re.search(r'\b(implement\w*|code|coding|write|python|javascript|function|how to (add|set|build|make)|'
                                        r'middleware|express|flask|fastapi|django|nginx|redis|algorithm)\b', q, re.I):
        try:
            return _out(quota_report(probe=True), "Read the live limits the AI providers report.")
        except Exception as e:
            print(f"[quota] {e}")

    # ── 2. Image generation ──
    is_img, prev = wants_image(q, history)
    if is_img:
        prompt = write_image_prompt(q, prev)
        if not prompt:
            return _out("I can't create that image, but I'm happy to make something else — try describing a "
                        "different scene. 🎨")
        return _out("", "Prepared an image prompt.", image_prompt=prompt)

    # ── 3. Flashcards / quiz (school topics use the newest textbook found online) ──
    def school_material() -> tuple[str, list]:
        if req.material: return req.material[:4500], []          # the reader already picked the right parts
        extra = req.message if "ATTACHED FILE CONTENT" in req.message else ""
        srcs = []
        if CURRIC_RE.search(q):
            res = run_search(curriculum_query(q), None)
            if res:
                extra = (extra + "\n\n" if extra else "") + build_context(q, res) + \
                        "\nUse the NEWEST textbook chapter shown above for this session."
                srcs = sources_from(res)
        return extra, srcs

    hist_ok = [h for h in (req.history or []) if isinstance(h, dict) and h.get("content") and h.get("role") in ("user", "assistant")]
    study_ctx = (history_digest(hist_ok[-4:]) if not has_own_topic(q) or TOPIC_REF_RE.search(q) or FOLLOWUP_RE.search(q)
                 else topic_line(hist_ok)) if hist_ok else ""
    if FLOW_RE.search(q) and not CODEY_RE.search(q):
        fl = make_flow(q, lang, study_ctx)
        if fl: return _out("", "Made a flowchart.", [], flow=fl)
    if MM_RE.search(q) and not CODEY_RE.search(q):
        extra, msrc = school_material()
        mm = make_mindmap(q, lang, extra, study_ctx)
        if mm: return _out("", "Made a mind map.", msrc, mindmap=mm)
    cards_wanted = bool(FLASH_RE.search(q)) and not CODEY_RE.search(q)
    quiz_wanted = bool(QUIZ_RE.search(q)) and not QUIZ_NOT_RE.search(q) and \
        (not cards_wanted or bool(re.search(r'\b(questions?|mcqs?|quiz+e?s?|tests?)\b', FLASH_RE.sub(" ", q), re.I)))
    if cards_wanted or quiz_wanted:
        extra, ssrc = school_material()
        deck = make_flashcards(q, lang, extra, study_ctx) if cards_wanted else None
        quiz = make_quiz(q, lang, extra, study_ctx) if quiz_wanted else None
        if (deck or not cards_wanted) and (quiz or not quiz_wanted):
            bits = ([f"{len(quiz['questions'])}-question quiz"] if quiz else []) + ([f"{len(deck['cards'])} flashcards"] if deck else [])
            extra_out = {k: v for k, v in (("quiz", quiz), ("flashcards", deck)) if v}
            return _out("", "Made " + " and ".join(bits) + ".", ssrc, **extra_out)
        if deck and not quiz: return _out("", f"Made {len(deck['cards'])} flashcards.", ssrc, flashcards=deck)
        if quiz and not deck: return _out("", f"Built a {len(quiz['questions'])}-question quiz.", ssrc, quiz=quiz)
        # builders busy → plain text in a fixed format below; the page turns it into the quiz / cards
        if not memory and study_ctx: memory = study_ctx

    plain_q = not req.images and "ATTACHED FILE CONTENT" not in req.message and not quiz_wanted and not cards_wanted
    if plain_q and re.search(r"\b[a-z]{1,3}\d", q):          # 'ch4', 'nh3', 'h2o' typed in lower case → CH4, NH3, H2O
        q2 = fix_formula_case(q)
        if q2 != q: print(f"[chem] formula case fixed: {q[:60]} → {q2[:60]}"); q = q2
    if plain_q:
        q2 = fix_chem_words(q)
        if q2 != q: print(f"[chem] words fixed: {q[:60]} → {q2[:60]}"); q = q2
    # "give animation", "animate it", "show it as a simulation": animate the problem asked just before
    scene_q = q
    if re.search(r'\b(animat\w*|simulat\w*|visuali[sz]\w*|visual|show (it|me|this|that)|demo|video)\b', q, re.I):
        bare = re.sub(r'\b(give|show|make|create|do|draw|can|could|would|you|please|pls|plz|me|us|the|a|an|it|this|that|in|as|with|of|for|'
                      r'now|also|again|one|its|is|to|and|same|above|question|problem|answer|animat\w*|simulat\w*|visuali[sz]\w*|visual|'
                      r'diagram|video|demo|explain|explanation|by|using|an?|voice|voiced|audio|sound|narrat\w*|speech|speak\w*|spoken|talk\w*|'
                      r'read|aloud|out|loud|how|works?|working|happens?|step|steps|simple|simply|clear|clearly|detail|detailed|'
                      r'proper|properly|correct|correctly|full|fully|whole|better|good|nice|kindly|teach|understand|together|'
                      r'along|plus|neat|moving|picture|explainer|lesson|so|i|can|my|want|need|let|see|let\'s)\b', " ", re.sub(r'[^\w\s]', ' ', q), flags=re.I).strip()
        if not bare:
            ups = [m.strip() for m in re.findall(r'(?:^|\n)User: (.*?)(?=\nAssistant:|\nUser:|$)', req.message, re.S)]
            prev = next((u for u in reversed(ups[:-1]) if len(u) > 12), "")
            if not prev:                                   # the page may send earlier turns only as history
                prev = next((str(h["content"]).strip() for h in reversed(hist_ok) if h["role"] == "user" and len(str(h["content"]).strip()) > 12
                             and not ANIM_ASK_RE.fullmatch(str(h["content"]).strip())), "")
            if prev: scene_q = prev[:1500] + " — explain it with an animation"
    explicit_anim = plain_q and wants_animation(scene_q)          # the user asked for an animation in words: they must get one
    voice = bool(VOICE_ASK_RE.search(q))                         # "…with voice": start the narrated animation by itself
    visual = plain_q and (explicit_anim or scene_wanted(scene_q if scene_q != q else (q if has_own_topic(q) and "Visual explanation" not in study_ctx else (q + " " + study_ctx))))
    anim_failed = False
    anim_job = None                                # the animation keeps being built and fixed in the background
    if visual:
        ex = exact_scene(scene_q, lang)
        if ex:
            if voice or explicit_anim: ex["autoplay"] = True
            return _out("", "Drew it exactly from the geometry.", [], scene=ex)
    if plain_q and (is_hard(q) or is_hard_chem(q)):  # very hard: think carefully first, then draw from the checked solution
        sol = careful_solve(q, lang, study_ctx)
        if sol and visual:                           # long reasoning + a checked animation won't fit in one request
            jid = start_scene_job(q, lang, study_ctx, sol, explicit_anim, voice or explicit_anim)
            return _out(sol, "Solved carefully. The animation is being built and checked.", [], study=True, steps=False, scene_job=jid)
        if sol:
            return _out(sol, "Solved with careful reasoning.", [], study=True, steps=False)
    if visual:
        sc = make_scene(scene_q, lang, study_ctx, explicit=explicit_anim, budget=60, max_rounds=2, give_best=True)
        if sc and not sc.get("_errs"):
            if voice or explicit_anim: sc["autoplay"] = True
            return _out("", "Made a visual explanation.", [], scene=finish_scene(sc))
        # not right yet (or the AI was busy): answer in words now and keep improving the animation in the background,
        # starting from the best version so far — the page collects it when it passes the check
        anim_job = start_scene_job(scene_q, lang, study_ctx, "", explicit_anim, voice or explicit_anim,
                                   seed={k: v for k, v in sc.items() if k != "_errs"} if sc else None,
                                   seed_errs=(sc or {}).get("_errs"))
        anim_failed = True
        if scene_q != q:                             # "animate it": answer the earlier question in words meanwhile
            req.message = req.message + f"\n\n(The user wants this explained: {scene_q[:1200]})"

    # ── 4. Instant replies ──
    tl = re.sub(r'[^\w\s]', '', q.lower()).strip()
    if lang.lower() == "english":
        if tl in IDENTITY: count_saved(); return _out(IDENTITY[tl])
        if tl in SOCIAL:   count_saved(); return _out(SOCIAL[tl])

    # ── 5. Search if needed ──
    think = decide_search(q, req.search)
    curric = bool(CURRIC_RE.search(q))
    akey = answer_key(q, req) if (not think.get("needs_search") or curric) and not quiz_wanted else None
    hit = ANSWER_CACHE.get(akey) if akey else None
    if hit and time.time() - hit[0] < 12 * 3600:
        ANSWER_CACHE.move_to_end(akey)
        print("[cache] saved answer reused"); count_saved()
        return _out(hit[1]["reply"], "Answered from a saved copy — no AI quota used.", hit[1]["sources"],
                    study=hit[1]["study"], steps=hit[1]["steps"], cached=True, **({"scene_job": anim_job} if anim_job else {}))
    reasoning = think.get("reasoning", "")
    ctx, sources = "", []
    if think.get("needs_search"):
        sq = (think.get("search_query") or "").strip() or q
        results = run_search(sq[:200], req.domains or None)
        ctx = build_context(sq, results, {"max": 2500, "balanced": 3500}.get(saver, 5000))
        sources = sources_from(results)

    # ── 6. Answer ──
    study = bool(STUDY_RE.search(q)) or quiz_wanted
    sysmsg = make_system(ctx, study=study and not quiz_wanted, curric=curric, rules=rules, memory=memory, q=q)
    if quiz_wanted:
        sysmsg += "\n## QUIZ\n" + QUIZ_TEXT_FORMAT + "\n"
    if cards_wanted:
        sysmsg += "\n## FLASHCARDS\n" + CARDS_TEXT_FORMAT + "\n"
    if practice:
        sysmsg += PRACTICE_FORMAT
    elif solve and not quiz_wanted:
        sysmsg += STEPS_FORMAT
    chem_q = is_chem(q) and not quiz_wanted and not cards_wanted
    if chem_q:
        sysmsg += CHEM_RULES
        cf = chem_facts(q)
        if cf: sysmsg += "\n## EXACT DATA (worked out by the app — use these numbers)\n" + cf + "\n"
    msgs = [{"role": "system", "content": sysmsg}]
    msgs += history
    msgs.append({"role": "user", "content": req.message + lang_tail})
    codey = CODEY_RE.search(q)
    # Cheapest model that can do the job well: small fast models (much bigger free daily limits) for simple chat,
    # the big model only for study, maths, code, school books, files and live data.
    heavy = bool(codey or solve or practice or curric or quiz_wanted or ctx or len(q) > 220 or (chem_q and (solve or study)) or
                 "ATTACHED FILE CONTENT" in req.message)
    role = "chat" if saver == "quality" or heavy or (study and (saver == "balanced" or len(q) > 60)) else "fast"
    try:
        reply, used = llm_patient(msgs, role, max_tokens=reply_budget(req.prefs, saver, study, solve, bool(codey)),
                                  temperature=0.3 if solve else 0.5 if study else 0.6)
        if anim_job: reply = reply.rstrip() + "\n\n" + ANIM_FAIL_NOTE
        out = {"reply": reply, "sources": sources, "study": bool(study and not codey),
               "steps": bool(solve and not practice and "### Step" in reply)}
        if akey and not codey and not anim_failed and len(reply) > 40:
            ANSWER_CACHE[akey] = (time.time(), out)
            while len(ANSWER_CACHE) > 300: ANSWER_CACHE.popitem(last=False)
        return _out(reply, reasoning, sources, study=out["study"], steps=out["steps"], **({"scene_job": anim_job} if anim_job else {}))
    except RuntimeError as e:
        if anim_job: return _out("_Building the animation and checking it — it will appear below._",
                                 "The animation is being built and checked.", [], scene_job=anim_job)
        return _busy(e)
