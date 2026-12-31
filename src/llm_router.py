#!/usr/bin/env python3
import argparse
import base64
import inspect
import json
import os
import subprocess
import uuid
from pathlib import Path

import httpx

try:
    import keyring
except ImportError:
    keyring = None

try:
    from desktop_input import SENSITIVE_WINDOW_TERMS, redact_text
except ImportError:
    SENSITIVE_WINDOW_TERMS = ("bitwarden", "keepass", "pinentry", "polkit", "hyprlock")

    def redact_text(value):
        return str(value)


_THOUGHT_SIG_CACHE = {}

STATE_DIR = Path.home() / ".local" / "state" / "navya"
CLOUD_CFG_PATH = STATE_DIR / "cloud_config.json"
KEY_FALLBACK_PATH = STATE_DIR / "cloud_key.secret"
KEYRING_SERVICE = "navya"
KEYRING_USER = "cloud_api_key"
LOCAL_FALLBACK_MODEL = os.environ.get("NAVYA_CHAT_MODEL", "qwen3.5:4b")

PROVIDER_PRESETS = {
    "vertex": (
        "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
        "gemini-3.5-flash-lite",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        "gemini-3.5-flash-lite",
    ),
    "groq": (
        "https://api.groq.com/openai/v1/chat/completions",
        "llama-3.3-70b-versatile",
    ),
    "nvidia": (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "meta/llama-3.3-70b-instruct",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "google/gemini-2.5-flash",
    ),
    "openai": (
        "https://api.openai.com/v1/chat/completions",
        "gpt-4o-mini",
    ),
}


def _ensure_state_dir():
    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(STATE_DIR, 0o700)


def load_cloud_config():
    defaults = {
        "mode": "local",
        "provider": "gemini",
        "base_url": PROVIDER_PRESETS["gemini"][0],
        "model": PROVIDER_PRESETS["gemini"][1],
    }
    if not CLOUD_CFG_PATH.exists():
        return defaults
    try:
        data = json.loads(CLOUD_CFG_PATH.read_text())
        if isinstance(data, dict):
            defaults.update({k: v for k, v in data.items() if k in defaults})
    except Exception:
        pass
    return defaults


def save_cloud_config(cfg):
    _ensure_state_dir()
    safe = {
        "mode": "cloud" if cfg.get("mode") == "cloud" else "local",
        "provider": str(cfg.get("provider") or "openai"),
        "base_url": str(cfg.get("base_url") or PROVIDER_PRESETS["openai"][0]),
        "model": str(cfg.get("model") or PROVIDER_PRESETS["openai"][1]),
    }
    CLOUD_CFG_PATH.write_text(json.dumps(safe, indent=2) + "\n")
    os.chmod(CLOUD_CFG_PATH, 0o600)
    return safe


def detect_provider(api_key):
    key = str(api_key or "").strip()
    if key.startswith("AQ.") or key.startswith("AIza"):
        prov = "gemini"
    elif key.startswith("gsk_"):
        prov = "groq"
    elif key.startswith("nvapi-"):
        prov = "nvidia"
    elif key.startswith("sk-or-"):
        prov = "openrouter"
    else:
        prov = "openai"
    base_url, model = PROVIDER_PRESETS[prov]
    base_url = os.environ.get("NAVYA_CLOUD_BASE_URL", "").strip() or base_url
    model = os.environ.get("NAVYA_CLOUD_MODEL", "").strip() or model
    return prov, base_url, model


def get_api_key():
    env_key = os.environ.get("NAVYA_CLOUD_API_KEY", "").strip()
    if env_key:
        return env_key
    if keyring is not None:
        try:
            val = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
            if val and str(val).strip():
                return str(val).strip()
        except Exception:
            pass
    if KEY_FALLBACK_PATH.is_file():
        try:
            return KEY_FALLBACK_PATH.read_text().strip()
        except Exception:
            pass
    return ""


def has_api_key():
    return bool(get_api_key())


def save_api_key(raw_key):
    key = str(raw_key or "").strip()
    if len(key) < 12 or any(ch.isspace() for ch in key):
        return False, "Invalid API key format."
    saved_where = "keyring"
    stored = False
    if keyring is not None:
        try:
            keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key)
            stored = True
        except Exception:
            stored = False
    if not stored:
        _ensure_state_dir()
        KEY_FALLBACK_PATH.write_text(key + "\n")
        os.chmod(KEY_FALLBACK_PATH, 0o600)
        saved_where = "local vault (0600)"
    else:
        KEY_FALLBACK_PATH.unlink(missing_ok=True)
    prov, base_url, model = detect_provider(key)
    cfg = load_cloud_config()
    cfg.update({"mode": "cloud", "provider": prov, "base_url": base_url, "model": model})
    save_cloud_config(cfg)
    return True, f"{prov} ({model}) via {saved_where}"


def clear_api_key():
    if keyring is not None:
        try:
            keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
        except Exception:
            pass
    KEY_FALLBACK_PATH.unlink(missing_ok=True)
    set_mode("local")


def get_mode():
    return load_cloud_config().get("mode", "local")


def set_mode(mode):
    cfg = load_cloud_config()
    cfg["mode"] = "cloud" if mode == "cloud" else "local"
    return save_cloud_config(cfg)


def _active_window_is_sensitive():
    try:
        res = subprocess.run(["hyprctl", "activewindow", "-j"], capture_output=True, text=True, timeout=2)
        if res.returncode != 0 or not res.stdout.strip():
            return False, ""
        data = json.loads(res.stdout)
        hay = (str(data.get("class", "")) + " " + str(data.get("title", ""))).lower()
        for term in SENSITIVE_WINDOW_TERMS:
            if term in hay:
                return True, term
    except Exception:
        pass
    return False, ""


def python_tools_to_openai_schemas(tools):
    if not tools:
        return []
    type_map = {str: "string", int: "integer", float: "number", bool: "boolean"}
    schemas = []
    for fn in tools:
        sig = inspect.signature(fn)
        props = {}
        required = []
        for pname, param in sig.parameters.items():
            ptype = type_map.get(param.annotation, "string")
            props[pname] = {"type": ptype}
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": fn.__name__,
                    "description": (inspect.getdoc(fn) or fn.__name__)[:500],
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required,
                    },
                },
            }
        )
    return schemas


def _msg_to_dict(m):
    if isinstance(m, dict):
        return dict(m)
    role = getattr(m, "role", "assistant")
    content = getattr(m, "content", "") or ""
    out = {"role": role, "content": content}
    tcs = getattr(m, "tool_calls", None) or []
    if tcs:
        norm = []
        for idx, tc in enumerate(tcs):
            fn = getattr(tc, "function", None)
            if fn is not None:
                norm.append(
                    {
                        "id": getattr(tc, "id", None) or f"call_{idx}",
                        "name": getattr(fn, "name", ""),
                        "arguments": dict(getattr(fn, "arguments", None) or {}),
                    }
                )
        if norm:
            out["tool_calls"] = norm
    return out


def _encode_image_b64(img_item):
    if isinstance(img_item, (bytes, bytearray)):
        return base64.b64encode(img_item).decode("ascii")
    s = str(img_item or "")
    p = Path(s)
    if p.is_file():
        return base64.b64encode(p.read_bytes()).decode("ascii")
    return s


def sanitize_messages_for_cloud(messages):
    sensitive, sens_term = _active_window_is_sensitive()
    out = []
    call_counter = 0
    for raw in messages:
        m = _msg_to_dict(raw)
        role = m.get("role", "user")
        text = redact_text(m.get("content", "") or "")

        if role == "tool":
            call_id = m.get("tool_call_id") or m.get("id") or f"call_{call_counter}"
            out.append({"role": "tool", "tool_call_id": call_id, "tool_name": m.get("tool_name", "tool"), "content": text})
            continue

        if role == "assistant" and m.get("tool_calls"):
            oai_tcs = []
            for tc in m["tool_calls"]:
                call_counter += 1
                if isinstance(tc, dict) and "function" in tc:
                    fn_name = tc["function"].get("name", "")
                    fn_args = tc["function"].get("arguments", {})
                    cid = tc.get("id") or f"call_{call_counter}"
                else:
                    fn_name = tc.get("name", "")
                    fn_args = tc.get("arguments", {})
                    cid = tc.get("id") or f"call_{call_counter}"
                args_str = fn_args if isinstance(fn_args, str) else json.dumps(fn_args)
                oai_tcs.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": redact_text(args_str)},
                    }
                )
            out.append({"role": "assistant", "content": text or None, "tool_calls": oai_tcs})
            continue

        images = m.get("images") or []
        if images:
            if sensitive:
                out.append(
                    {
                        "role": role,
                        "content": f"{text}\n[Screenshot blocked from cloud upload: sensitive window ({sens_term}) focused.]",
                    }
                )
            else:
                parts = [{"type": "text", "text": text}]
                for img in images:
                    b64 = _encode_image_b64(img)
                    if b64:
                        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                out.append({"role": role, "content": parts})
        else:
            out.append({"role": role, "content": text})
    return out


def _cache_thought_sig(tc_id, sig):
    if not tc_id or not sig:
        return
    if len(_THOUGHT_SIG_CACHE) > 256:
        for old_k in list(_THOUGHT_SIG_CACHE.keys())[:64]:
            _THOUGHT_SIG_CACHE.pop(old_k, None)
    _THOUGHT_SIG_CACHE[tc_id] = sig


def _to_vertex_payload(messages, tools, temperature):
    sanitized = sanitize_messages_for_cloud(messages)
    sys_parts = []
    contents = []
    for m in sanitized:
        role = m.get("role", "user")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                sys_parts.append({"text": content})
            continue
        if role == "tool":
            fn_resp = {
                "functionResponse": {
                    "name": m.get("tool_name", "tool"),
                    "response": {"result": str(content or "")},
                }
            }
            if (
                contents
                and contents[-1].get("role") == "user"
                and contents[-1].get("parts")
                and "functionResponse" in contents[-1]["parts"][0]
            ):
                contents[-1]["parts"].append(fn_resp)
            else:
                contents.append({"role": "user", "parts": [fn_resp]})
            continue
        v_role = "model" if role == "assistant" else "user"
        parts = []
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    parts.append({"text": item.get("text", "")})
                elif item.get("type") == "image_url":
                    url = item.get("image_url", {}).get("url", "")
                    if "base64," in url:
                        parts.append({"inlineData": {"mimeType": "image/png", "data": url.split("base64,", 1)[1]}})
        elif isinstance(content, str) and content:
            parts.append({"text": content})
        if role == "assistant" and m.get("tool_calls"):
            for tc_idx, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                cid = tc.get("id") or ""
                part_obj = {"functionCall": {"name": fn.get("name", ""), "args": parsed_args}}
                sig = tc.get("thought_signature") or _THOUGHT_SIG_CACHE.get(cid, "")
                if sig:
                    part_obj["thoughtSignature"] = sig
                elif tc_idx == 0:
                    part_obj["thoughtSignature"] = "skip_thought_signature_validator"
                parts.append(part_obj)
        if parts:
            contents.append({"role": v_role, "parts": parts})

    payload = {
        "contents": contents or [{"role": "user", "parts": [{"text": "Hello"}]}],
        "generationConfig": {"temperature": temperature},
    }
    if sys_parts:
        payload["systemInstruction"] = {"parts": sys_parts}
    if tools:
        decls = []
        for s_item in python_tools_to_openai_schemas(tools):
            fn = s_item["function"]
            decls.append(
                {
                    "name": fn["name"],
                    "description": fn["description"],
                    "parameters": fn["parameters"],
                }
            )
        payload["tools"] = [{"functionDeclarations": decls}]
    return payload


def _call_vertex_api(cfg, api_key, messages, tools, cancel_event, on_token, temperature):
    model = cfg["model"]
    prov = cfg.get("provider", "gemini")
    url = cfg["base_url"].format(model=model)
    stream_url = url.replace(":generateContent", ":streamGenerateContent")
    payload = _to_vertex_payload(messages, tools, temperature)

    if prov == "gemini":
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        params = {"alt": "sse"}
    else:
        headers = {"Content-Type": "application/json"}
        params = {"alt": "sse", "key": api_key}

    text_parts = []
    tool_calls = []
    cancelled = False

    with httpx.Client(timeout=httpx.Timeout(12.0, read=45.0)) as hc:
        with hc.stream("POST", stream_url, params=params, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="ignore")[:240]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                for cand in evt.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        if part.get("thought") is True:
                            continue
                        if "text" in part and part["text"]:
                            text_parts.append(part["text"])
                            if on_token is not None:
                                on_token(part["text"])
                        if "functionCall" in part:
                            fc = part["functionCall"]
                            name = fc.get("name", "")
                            args = dict(fc.get("args") or {})
                            if name:
                                tc_id = fc.get("id") or f"{prov}_{uuid.uuid4().hex[:10]}"
                                sig = part.get("thoughtSignature") or part.get("thought_signature") or ""
                                _cache_thought_sig(tc_id, sig)
                                tool_calls.append(
                                    {
                                        "id": tc_id,
                                        "name": name,
                                        "arguments": args,
                                        "thought_signature": sig,
                                    }
                                )

    return {
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "cancelled": cancelled,
        "backend": "cloud",
        "provider": prov,
        "fallback_reason": None,
    }


def _probe_google_endpoint(prov, base_url, model, key):
    url = base_url.format(model=model)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "Reply with only OK."}]}],
        "generationConfig": {"maxOutputTokens": 32, "temperature": 0.0},
    }
    if prov == "gemini":
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        params = None
    else:
        headers = {"Content-Type": "application/json"}
        params = {"key": key}
    with httpx.Client(timeout=httpx.Timeout(12.0)) as hc:
        return hc.post(url, params=params, headers=headers, json=payload)


def verify_cloud_connection():
    cfg = load_cloud_config()
    key = get_api_key()
    if not key:
        return False, "No API key saved."
    prov = cfg.get("provider", "gemini")
    mod = cfg.get("model", "")
    try:
        if prov in ("gemini", "vertex"):
            resp = _probe_google_endpoint(prov, cfg["base_url"], mod, key)
            if resp.status_code == 200:
                return True, f"Connected to {prov} ({mod})."
            if key.startswith("AQ."):
                alt = "vertex" if prov == "gemini" else "gemini"
                alt_url = PROVIDER_PRESETS[alt][0]
                alt_resp = _probe_google_endpoint(alt, alt_url, mod, key)
                if alt_resp.status_code == 200:
                    cfg["provider"] = alt
                    cfg["base_url"] = alt_url
                    save_cloud_config(cfg)
                    return True, f"Connected to {alt} ({mod})."
            body = redact_text(resp.text[:180])
            return False, f"HTTP {resp.status_code} ({prov}): {body}"

        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if prov == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/navya-linux"
            headers["X-Title"] = "Navya Linux Assistant"
        payload = {
            "model": mod,
            "messages": [{"role": "user", "content": "Reply with only OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        with httpx.Client(timeout=httpx.Timeout(12.0)) as hc:
            resp = hc.post(cfg["base_url"], headers=headers, json=payload)

        if resp.status_code == 200:
            return True, f"Connected to {prov} ({mod})."
        body = redact_text(resp.text[:180])
        return False, f"HTTP {resp.status_code} ({prov}): {body}"
    except Exception as exc:
        return False, redact_text(str(exc))[:140]


def _stream_local_ollama(client, messages, model, tools, cancel_event, on_token, num_ctx, temperature):
    opts = {
        "num_ctx": num_ctx,
        "temperature": temperature,
        "top_p": 0.85,
        "presence_penalty": 0.0,
    }
    kwargs = {"model": model, "messages": messages, "stream": True, "options": opts}
    if tools:
        kwargs["tools"] = tools

    try:
        stream = client.chat(**kwargs, think=False)
    except TypeError:
        stream = client.chat(**kwargs)

    text_parts = []
    tool_calls = []
    cancelled = False
    try:
        for chunk in stream:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
            if msg is None:
                continue
            delta = msg.get("content", "") if isinstance(msg, dict) else (getattr(msg, "content", "") or "")
            if delta:
                text_parts.append(delta)
                if on_token is not None:
                    on_token(delta)
            tcs = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
            if tcs:
                for idx, tc in enumerate(tcs):
                    if isinstance(tc, dict):
                        fn = tc.get("function", {})
                        name = fn.get("name", "")
                        args = fn.get("arguments", {}) or {}
                    else:
                        fn = getattr(tc, "function", None)
                        name = getattr(fn, "name", "") if fn else ""
                        args = dict(getattr(fn, "arguments", None) or {}) if fn else {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    if name:
                        tool_calls.append({"id": f"local_{len(tool_calls) + idx + 1}", "name": name, "arguments": args})
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    return {
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "cancelled": cancelled,
        "backend": "local",
        "provider": "ollama",
        "fallback_reason": None,
    }


def _stream_cloud_api(cfg, api_key, messages, tools, cancel_event, on_token, temperature):
    if cfg.get("provider") in ("gemini", "vertex"):
        return _call_vertex_api(cfg, api_key, messages, tools, cancel_event, on_token, temperature)

    base_url = cfg["base_url"]
    model = cfg["model"]
    provider = cfg["provider"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/navya-linux"
        headers["X-Title"] = "Navya Linux Assistant"

    oai_msgs = []
    for m in sanitize_messages_for_cloud(messages):
        if m.get("role") == "tool":
            oai_msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            oai_msgs.append(m)

    payload = {
        "model": model,
        "messages": oai_msgs,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        payload["tools"] = python_tools_to_openai_schemas(tools)

    text_parts = []
    tc_accum = {}
    cancelled = False

    with httpx.Client(timeout=httpx.Timeout(12.0, read=45.0)) as hc:
        with hc.stream("POST", base_url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="ignore")[:240]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    if on_token is not None:
                        on_token(content)
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tc_accum.setdefault(idx, {"id": f"cloud_{idx + 1}", "name": "", "args_str": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["args_str"] += fn["arguments"]

    tool_calls = []
    for idx in sorted(tc_accum):
        slot = tc_accum[idx]
        if not slot["name"]:
            continue
        try:
            args = json.loads(slot["args_str"]) if slot["args_str"].strip() else {}
        except Exception:
            args = {}
        tool_calls.append({"id": slot["id"], "name": slot["name"], "arguments": args})

    return {
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "cancelled": cancelled,
        "backend": "cloud",
        "provider": provider,
        "fallback_reason": None,
    }


def chat_stream(
    client,
    messages,
    model=None,
    tools=None,
    cancel_event=None,
    on_token=None,
    force_local=False,
    num_ctx=8192,
    temperature=0.2,
):
    cfg = load_cloud_config()
    want_cloud = (cfg.get("mode") == "cloud") and (not force_local)
    fallback_reason = None

    if want_cloud:
        api_key = get_api_key()
        if not api_key:
            fallback_reason = "No cloud API key saved"
        else:
            try:
                return _stream_cloud_api(cfg, api_key, messages, tools, cancel_event, on_token, temperature)
            except Exception as exc:
                fallback_reason = redact_text(str(exc))[:140]

    res = _stream_local_ollama(
        client=client,
        messages=messages,
        model=model or LOCAL_FALLBACK_MODEL,
        tools=tools,
        cancel_event=cancel_event,
        on_token=on_token,
        num_ctx=num_ctx,
        temperature=temperature,
    )
    res["fallback_reason"] = fallback_reason
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Navya Smart Tunnel CLI")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--set-mode", choices=["local", "cloud"])
    ap.add_argument("--save-key-stdin", action="store_true")
    ap.add_argument("--clear-key", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    if args.save_key_stdin:
        raw = input().strip()
        ok, info = save_api_key(raw)
        if ok:
            cok, cmsg = verify_cloud_connection()
            if not cok:
                clear_api_key()
            print(json.dumps({"ok": cok, "message": cmsg if cok else f"Auth failed: {cmsg}"}))
        else:
            print(json.dumps({"ok": False, "message": info}))
    elif args.clear_key:
        clear_api_key()
        print(json.dumps({"ok": True, "message": "API key cleared."}))
    elif args.set_mode:
        if args.set_mode == "cloud" and not has_api_key():
            print(json.dumps({"ok": False, "message": "No API key saved."}))
        else:
            cfg = set_mode(args.set_mode)
            print(json.dumps({"ok": True, "config": cfg}))
    elif args.test:
        ok, msg = verify_cloud_connection()
        print(json.dumps({"ok": ok, "message": msg}))
    else:
        cfg = load_cloud_config()
        print(json.dumps({"config": cfg, "has_key": has_api_key()}))
