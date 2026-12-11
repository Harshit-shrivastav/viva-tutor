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
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
]

_state = {"model": None, "blocked_until": 0.0, "last_error": "", "calls": 0}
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


def _request(url: str, payload=None, timeout: int = 30):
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
    for wanted in PREFERRED:
        if wanted in names:
            return wanted
    return names[0] if names else None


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
    model = _state["model"] or _discover(key)
    _state["model"] = model
    if not model:
        return {"on": False, "model": "", "reason": _state["last_error"] or "no model"}
    return {"on": True, "model": model, "reason": ""}


def generate(prompt: str, system: str = "", json_mode: bool = False, temperature: float = 0.4,
             max_tokens: int = 1200) -> str | None:
    key = api_key()
    if not key or time.time() < _state["blocked_until"]:
        return None
    model = _state["model"] or _discover(key)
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
            _state["last_error"] = f"http {exc.code} {body}"
            if attempt == 0:
                time.sleep(0.8)
                continue
            return None
        except Exception as exc:
            _state["last_error"] = str(exc)[:200]
            if attempt == 0:
                time.sleep(0.8)
                continue
            return None
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception:
            _state["last_error"] = "empty candidate"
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
