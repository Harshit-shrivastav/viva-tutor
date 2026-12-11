"""Optional Gemini layer.

Everything here returns None when the key is missing, the network is down or the
free quota is spent, and every caller has a deterministic fallback. The key is
read from the environment or Streamlit secrets and never written anywhere.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
PREFERRED = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

_state = {"model": None, "blocked_until": 0.0, "last_error": "", "calls": 0,
          "available": [], "dead": set(), "cooldown": {}}
_cache: dict = {}


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        return str(st.secrets.get("GEMINI_API_KEY", "")).strip() or None
    except Exception:
        return None


def _request(url: str, payload=None, timeout: int = 15):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="GET" if data is None else "POST")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _discover(key: str):
    try:
        listing = _request(f"{API_BASE}/models?key={key}&pageSize=200")
    except Exception as exc:
        _state["last_error"] = f"model list failed: {exc}"
        return None
    names = []
    for model in listing.get("models", []):
        methods = model.get("supportedGenerationMethods", [])
        if "generateContent" in methods:
            names.append(model.get("name", "").split("/")[-1])
    _state["available"] = names
    return _pick(names)


def _pick(names, ignore_cooldown: bool = False):
    now = time.time()
    live = [n for n in names if n not in _state["dead"]]
    if not ignore_cooldown:
        live = [n for n in live if _state["cooldown"].get(n, 0) < now]
    for wanted in PREFERRED:
        if wanted in live:
            return wanted
    return live[0] if live else None


def available() -> bool:
    if not api_key():
        return False
    if time.time() < _state["blocked_until"]:
        return False
    return True


def status() -> dict:
    key = api_key()
    if not key:
        return {"on": False, "model": "", "reason": "no key configured"}
    if time.time() < _state["blocked_until"]:
        return {"on": False, "model": _state["model"] or "", "reason": _state["last_error"] or "quota"}
    if not _state["available"]:
        _discover(key)
    model = _pick(_state["available"]) or _state["model"]
    _state["model"] = model
    if not model:
        return {"on": False, "model": "", "reason": _state["last_error"] or "no model"}
    return {"on": True, "model": model, "reason": ""}


def generate(prompt: str, system: str = "", json_mode: bool = False, temperature: float = 0.4,
             max_tokens: int = 2400) -> str | None:
    key = api_key()
    if not key or time.time() < _state["blocked_until"]:
        return None
    if not _state["available"]:
        _discover(key)
    model = _pick(_state["available"]) or _state["model"]
    _state["model"] = model
    if not model:
        return None
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    url = f"{API_BASE}/models/{model}:generateContent?key={key}"
    for attempt in range(2):
        try:
            _state["calls"] += 1
            data = _request(url, payload)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode()[:300]
            except Exception:
                pass
            if exc.code in (429, 403):
                _state["blocked_until"] = time.time() + 120
                _state["last_error"] = f"http {exc.code}"
                return None
            if exc.code in (500, 502, 503, 504):
                _state["cooldown"][model] = time.time() + 90
                _state["last_error"] = f"{model} busy ({exc.code})"
                model = _pick(_state["available"])
                if not model and attempt == 0:
                    time.sleep(1.2)
                    model = _pick(_state["available"], ignore_cooldown=True)
                _state["model"] = model
                if not model:
                    return None
                url = f"{API_BASE}/models/{model}:generateContent?key={key}"
                continue
            if exc.code == 404 and "no longer available" in body:
                _state["dead"].add(model)
                _state["last_error"] = f"{model} retired"
                model = _pick(_state["available"])
                _state["model"] = model
                if not model:
                    return None
                url = f"{API_BASE}/models/{model}:generateContent?key={key}"
                continue
            _state["last_error"] = f"http {exc.code} {body}"
            if attempt == 0:
                time.sleep(0.8)
                continue
            return None
        except Exception as exc:
            _state["last_error"] = str(exc)[:200]
            if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
                return None
            if attempt == 0:
                time.sleep(0.8)
                continue
            return None
        try:
            candidate = data["candidates"][0]
            parts = candidate["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except Exception:
            _state["last_error"] = "empty candidate"
            return None
        if text:
            return text
        reason = candidate.get("finishReason", "")
        _state["last_error"] = f"empty text ({reason})"
        if reason == "MAX_TOKENS" and attempt == 0:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens * 3
            continue
        return None
    return None


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def generate_json(prompt: str, system: str = "", temperature: float = 0.3, max_tokens: int = 1600):
    raw = generate(prompt, system=system, json_mode=True, temperature=temperature, max_tokens=max_tokens)
    if not raw:
        return None
    raw = _strip_fences(raw)
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"[\[{].*[\]}]", raw, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def cached_generate_json(cache_key: str, prompt: str, system: str = "", temperature: float = 0.3):
    if cache_key in _cache:
        return _cache[cache_key]
    result = generate_json(prompt, system=system, temperature=temperature)
    if result is not None:
        _cache[cache_key] = result
    return result
