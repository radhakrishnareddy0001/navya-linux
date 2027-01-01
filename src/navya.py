#!/usr/bin/env python3
import collections
import datetime
import fcntl
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
try:
    import onnxruntime as _ort
    _ort.set_default_logger_severity(3)
except Exception:
    pass
import ollama
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model

from agent import run_agent
from executor import route_command
from system_memory import SystemMemory
from tts import pick_wake_wav, preload_tts_async, synthesize_to_wav
import queue
import llm_router
try:
    from voice_auth import VoiceAuthenticator
except Exception:
    VoiceAuthenticator = None

ROOT = Path(__file__).resolve().parent.parent
HUD_SCRIPT = ROOT / "src" / "hud.py"
INTRO_WAV = pick_wake_wav()
PIPER_BIN = ROOT / ".venv" / "bin" / "piper"
PIPER_MODEL = ROOT / "assets" / "en_US-ryan-medium.onnx"
CHATS_DIR = ROOT / "chats"

CHAT_MODEL = os.environ.get("NAVYA_CHAT_MODEL", "qwen3.5:4b")

SAMPLE_RATE = 16000
BLOCK_SIZE = 512
IDLE_TIMEOUT = 45.0
SPEECH_END_SILENCE = 1.0
MAX_UTTERANCE_SEC = 20.0
NUM_BARS = 16

VAD_START_PROB = 0.55
VAD_END_PROB = 0.35
VAD_START_HITS = 2

AGENT_TRIGGER_PATTERNS = (
    r"\b(open|launch|close|restart|kill|enable|disable|install|uninstall|update)\b",
    r"\b(click|type|press|scroll|drag|navigate|go\s+to)\b",
    r"\b(start|stop)\s+(the\s+)?(service|daemon|app|server|ollama|wifi|bluetooth|recording|timer|brave|kitty|obsidian)\b",
    r"\bplay\s+.+\b(youtube|video|song|music|track|spotify)\b|\bplay\s+(music|video|youtube)\b",
    r"\b(list|read|show|check|edit|write|create|delete|remove|move|rename|copy)\s+(my\s+|the\s+|this\s+|all\s+)?(files?|folders?|dir(?:ector(?:y|ies))?|windows?|tabs?|processes|apps?|packages|configs?|settings?|notes?|logs?|pdf|document|[\w.~/-]+\.[a-z0-9]{1,6})\b",
    r"\b(delete|remove|move|rename|copy)\b.*\b(file|folder|directory|[\w.~/-]+\.[a-z0-9]{1,6})\b",
    r"\b(delete|remove|move|rename|copy)[a-z0-9_.-]+\.[a-z0-9]{1,6}\b",
    r"\b(find|locate|similar)\b.*\b(file|folder|directory|dot\s+[a-z0-9]{2,4})\b",
    r"\b(home|downloads?|desktop|documents?)\s+(folder|directory)\b",
    r"\b(change|set|modify|switch)\s+(my\s+|the\s+)?(wallpaper|volume|brightness|workspace|window|tab|theme|config|settings?|wifi|bluetooth|audio|display|monitor|screen)\b",
    r"\bsearch\s+(on\s+|in\s+)?(youtube|google|brave|browser|web|files?|folder)\b",
    r"\b(mouse|cursor|keyboard|screenshot|my\s+screen|on\s+screen|windows?|focus|tab|browser|brave|youtube|whatsapp|gemini)\b",
    r"\b(run|execute)\s+(a\s+|the\s+|this\s+|that\s+)?(command|script|bash|shell|tool|it|df|ls|ps|sleep|uptime|free|du|nvidia|pacman|systemctl|ping|grep|find|cat|head|tail|mv|cp|rm|chmod|git|python|ollama)\b",
    r"\b(terminal|bash|fish|shell|sudo|pkexec|systemctl|pacman|paru)\b",
    r"\b(storage|disk|space|ram|vram|cpu|gpu|temp(?:erature)?|uptime|battery|brightness|volume|audio|wifi|bluetooth|network|ip\s+address|processes|service)\b",
    r"\b(remember\s+(that|this|to)|forget\s+(that|this|my)|scan\s+(my\s+)?system|learn\s+(my\s+)?system)\b",
)


def is_agent_request(user_text):
    lower = re.sub(r"[^a-z0-9 ./~_-]+", " ", user_text.lower())
    return any(re.search(pat, lower) for pat in AGENT_TRIGGER_PATTERNS)


def get_runtime_dir():
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg:
        candidate = Path(xdg) / "navya"
    else:
        candidate = Path.home() / ".local" / "state" / "navya"

    if candidate.is_symlink():
        raise RuntimeError(f"Refusing symlink runtime directory: {candidate}")
    candidate.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(candidate)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f"Unsafe runtime directory ownership or type: {candidate}")
    os.chmod(candidate, 0o700)
    return candidate


def resolve_input_device():
    override = os.environ.get("NAVYA_MIC_DEVICE")
    if override is not None and override.strip() != "":
        return int(override) if override.isdigit() else override
    devices = sd.query_devices()
    for preferred in ("pipewire", "default"):
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0 and dev["name"].lower() == preferred:
                return idx
    return None


def compute_fft_bars(chunk, sample_rate, gain=14.0):
    if chunk.size == 0:
        return [0.06] * NUM_BARS
    mono = chunk[:, 0] if chunk.ndim > 1 else chunk
    windowed = mono * np.hanning(len(mono))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sample_rate)
    band_edges = np.geomspace(80.0, min(4200.0, sample_rate / 2.0), NUM_BARS + 1)
    bars = []
    for i in range(NUM_BARS):
        mask = (freqs >= band_edges[i]) & (freqs < band_edges[i + 1])
        val = float(np.mean(spectrum[mask])) if np.any(mask) else 0.0
        level = min(1.0, max(0.06, np.log1p(val * gain) / 2.0))
        bars.append(round(level, 3))
    return bars


class HudBridge:
    def __init__(self, on_event=None):
        self._on_event = on_event
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            ["/usr/bin/python", str(HUD_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        if self.proc.stdout is not None:
            threading.Thread(target=self._read_events, name="hud-events", daemon=True).start()

    def _read_events(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if self._on_event is not None:
                try:
                    self._on_event(evt)
                except Exception:
                    pass

    def _write_json(self, payload):
        if self.proc.poll() is not None or self.proc.stdin is None:
            return
        with self._lock:
            try:
                self.proc.stdin.write(json.dumps(payload) + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass

    def send(self, state=None, label=None, bars=None, caption=None):
        payload = {}
        if state is not None:
            payload["state"] = state
        if label is not None:
            payload["label"] = label
        if bars is not None:
            payload["bars"] = bars
        if caption is not None:
            payload["caption"] = caption
        if payload:
            self._write_json(payload)

    def set_mode(self, mode, detail=""):
        self._write_json({"cmd": "set_mode", "mode": mode, "detail": detail})

    def prompt_api_key(self, message="Paste API key & press Enter (Esc to cancel)"):
        self._write_json({"cmd": "prompt_api_key", "message": message})

    def cancel_api_key(self):
        self._write_json({"cmd": "cancel_api_key"})

    def close(self):
        if self.proc.poll() is not None:
            return
        try:
            self._write_json({"cmd": "quit"})
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


def ollama_ready():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.5) as r:
            return r.status == 200
    except Exception:
        return False


def start_ollama(runtime_dir):
    if ollama_ready():
        return None
    env = os.environ.copy()
    env.update(
        {
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_KEEP_ALIVE": "0",
        }
    )
    log_path = runtime_dir / "ollama.log"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    log_fd = os.open(log_path, flags, 0o600)
    try:
        proc = subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=log_fd,
            stderr=subprocess.STDOUT,
        )
    finally:
        os.close(log_fd)
    for _ in range(40):
        if ollama_ready():
            break
        time.sleep(0.15)
    return proc


def stop_ollama(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=4.0)
    except subprocess.TimeoutExpired:
        proc.kill()


def save_chat_history(messages):
    if not messages:
        return
    CHATS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(CHATS_DIR, 0o700)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = CHATS_DIR / f"chat_{ts}.json"
    payload = json.dumps({"timestamp": ts, "messages": messages}, indent=2).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(out, flags, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    saved = sorted(CHATS_DIR.glob("chat_*.json"))
    for old in saved[:-5]:
        old.unlink(missing_ok=True)


MIN_AUDIO_PEAK = 0.035
MIN_AUDIO_RMS = 0.010
MIN_SPEECH_SEC = 0.35
POST_SPEECH_COOLDOWN = 0.65
VOICE_BARGE_IN_ENABLED = os.environ.get("NAVYA_VOICE_BARGE_IN", "0").strip() == "1"

HALLUCINATION_PHRASES = frozenset({
    "thank you",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "you",
    "okay",
    "ok",
    "hmm",
    "uh",
    "um",
    "subtitles by",
    "subscribe",
})


def trim_speech_for_auth(audio, sr=SAMPLE_RATE):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    win = 320
    hop = 160
    if arr.size < win:
        return arr
    n_frames = 1 + (arr.size - win) // hop
    rms = np.empty(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        seg = arr[idx * hop : idx * hop + win]
        rms[idx] = float(np.sqrt(np.mean(seg * seg)))
    max_r = float(np.max(rms)) if rms.size else 0.0
    if max_r < 0.015:
        return arr
    thresh = max(0.025, max_r * 0.22)
    keep = rms >= thresh
    if not np.any(keep):
        return arr
    # Keep 1-frame padding around voiced frames, drop all dead silence
    padded = keep.copy()
    padded[1:] |= keep[:-1]
    padded[:-1] |= keep[1:]
    chunks = [arr[idx * hop : (idx + 1) * hop] for idx in range(n_frames) if padded[idx]]
    voiced = np.concatenate(chunks) if chunks else arr
    return voiced if voiced.size >= int(sr * 0.28) else arr


class LiveMicListener:
    def __init__(self, hud, input_device, vad_model, input_queue, stop_event, on_barge_in):
        self.hud = hud
        self.input_device = input_device
        self.vad_model = vad_model
        self.input_queue = input_queue
        self.stop_event = stop_event
        self.on_barge_in = on_barge_in
        self.mode = "idle"
        self.backend_tag = "LOCAL"
        self.last_activity = time.monotonic()
        self.cooldown_until = 0.0
        self._reset_buffers = False
        self._thread = None

    def set_mode(self, mode):
        prev = self.mode
        self.mode = mode
        if mode in ("speaking", "paused"):
            self._reset_buffers = True
        elif mode == "idle":
            if prev in ("speaking", "paused", "thinking"):
                self.cooldown_until = time.monotonic() + POST_SPEECH_COOLDOWN
                self._reset_buffers = True
            self.last_activity = time.monotonic()

    def set_backend_tag(self, tag):
        self.backend_tag = str(tag or "LOCAL").upper()

    def start(self):
        self._thread = threading.Thread(target=self._run, name="live-mic", daemon=True)
        self._thread.start()

    def _open_stream(self):
        candidates = []
        if self.input_device is not None:
            candidates.append(self.input_device)
        candidates.append(None)
        last_err = None
        for dev in candidates:
            try:
                st = sd.InputStream(
                    device=dev,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=BLOCK_SIZE,
                )
                st.start()
                print(f"[mic] live ready (Silero VAD + noise gate) | device={dev}", flush=True)
                return st
            except Exception as exc:
                last_err = exc
                print(f"[mic] failed device={dev}: {exc}", flush=True)
        raise RuntimeError(f"Could not open any microphone: {last_err}")

    def _emit_clip(self, recorded, was_barge_in):
        if not recorded:
            return
        audio = np.concatenate(recorded).astype(np.float32)
        dur = len(audio) / float(SAMPLE_RATE)
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)))
        if dur < MIN_SPEECH_SEC or peak < MIN_AUDIO_PEAK or rms < MIN_AUDIO_RMS:
            print(f"[mic] dropped noise (dur={dur:.2f}s peak={peak:.4f} rms={rms:.4f})", flush=True)
            return
        gain = min(6.0, 0.85 / peak)
        audio = np.clip(audio * gain, -1.0, 1.0)
        self.input_queue.put(("voice", audio, was_barge_in))

    def _run(self):
        pre_roll = collections.deque(maxlen=16)
        vad_ring = collections.deque(maxlen=16)
        recorded = []
        speaking = False
        was_barge_in = False
        speech_hits = 0
        speech_prob = 0.0
        speech_start = 0.0
        silence_start = None
        last_hud_push = 0.0
        block_idx = 0

        try:
            stream = self._open_stream()
        except Exception as exc:
            print(f"[mic] {exc}", flush=True)
            self.hud.send(state="listening", label="Mic Error", caption=str(exc)[:110])
            return

        self.hud.send(state="listening", label=f"Listening · {self.backend_tag}", bars=[0.06] * NUM_BARS)
        try:
            while not self.stop_event.is_set():
                data, _ = stream.read(BLOCK_SIZE)
                mono = data[:, 0].copy()
                now = time.monotonic()
                block_idx += 1

                cur_mode = self.mode
                ignore_audio = (
                    cur_mode == "paused"
                    or (cur_mode == "speaking" and not VOICE_BARGE_IN_ENABLED)
                    or (now < self.cooldown_until)
                )
                if self._reset_buffers or ignore_audio:
                    speaking = False
                    was_barge_in = False
                    recorded.clear()
                    speech_hits = 0
                    speech_prob = 0.0
                    silence_start = None
                    pre_roll.clear()
                    vad_ring.clear()
                    self._reset_buffers = False
                    continue

                block_rms = float(np.sqrt(np.mean(mono * mono)))
                vad_ring.append(mono)
                if len(vad_ring) == 16 and block_idx % 2 == 0:
                    window = np.concatenate(vad_ring).astype(np.float32)
                    probs = np.ravel(self.vad_model(window))
                    speech_prob = float(np.max(probs[-2:])) if probs.size else 0.0

                if cur_mode == "idle" and now - last_hud_push >= 0.04:
                    if speaking or (speech_prob >= 0.35 and block_rms >= MIN_AUDIO_RMS):
                        bars = compute_fft_bars(mono, SAMPLE_RATE, gain=15.0)
                    else:
                        bars = [0.06] * NUM_BARS
                    self.hud.send(state="listening", label=f"Listening · {self.backend_tag}", bars=bars)
                    last_hud_push = now

                if not speaking:
                    pre_roll.append(mono)
                    if cur_mode == "speaking":
                        thresh, need_hits, min_rms = 0.85, 6, 0.025
                    elif cur_mode == "thinking":
                        thresh, need_hits, min_rms = 0.72, 4, 0.015
                    else:
                        thresh, need_hits, min_rms = 0.62, 3, MIN_AUDIO_RMS

                    if speech_prob >= thresh and block_rms >= min_rms:
                        speech_hits += 1
                        if speech_hits >= need_hits:
                            speaking = True
                            was_barge_in = cur_mode in ("thinking", "speaking")
                            speech_start = now
                            silence_start = None
                            self.last_activity = now
                            recorded = list(pre_roll)
                            if was_barge_in:
                                print(f"[live] voice barge-in triggered (vad={speech_prob:.2f} rms={block_rms:.3f})", flush=True)
                                self.on_barge_in()
                            else:
                                print(f"[mic] speech started (vad={speech_prob:.2f} rms={block_rms:.3f})", flush=True)
                    else:
                        speech_hits = 0
                else:
                    recorded.append(mono)
                    self.last_activity = now
                    if speech_prob >= VAD_END_PROB and block_rms >= (MIN_AUDIO_RMS * 0.6):
                        silence_start = None
                    else:
                        if silence_start is None:
                            silence_start = now
                        elif now - silence_start >= SPEECH_END_SILENCE:
                            print(f"[mic] speech ended (vad={speech_prob:.2f})", flush=True)
                            self._emit_clip(recorded, was_barge_in)
                            recorded = []
                            speaking = False
                            was_barge_in = False
                            speech_hits = 0
                            continue
                    if now - speech_start >= MAX_UTTERANCE_SEC:
                        print("[mic] max utterance reached", flush=True)
                        self._emit_clip(recorded, was_barge_in)
                        recorded = []
                        speaking = False
                        was_barge_in = False
                        speech_hits = 0
        except Exception as exc:
            print(f"[mic] stream stopped: {exc}", flush=True)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass


def clean_reply_for_speech(text):
    cleaned = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL)
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def ask_navya(client, messages, hud, cancel_event=None):
    mem_ctx = SystemMemory().render_context()
    cfg = llm_router.load_cloud_config()
    prov = cfg.get("provider", "cloud")
    mode_desc = f"CLOUD ({prov})" if cfg.get("mode") == "cloud" else "LOCAL offline"
    system_msg = {
        "role": "system",
        "content": (
            f"You are Navya, Admin personal Linux assistant on CachyOS Hyprland ({mode_desc} mode). "
            "You hear Admin via the local microphone/Whisper pipeline and reply aloud via TTS. Address the user as Admin and answer general knowledge, concepts, programming, and explanations directly and clearly in 1 to 3 concise spoken sentences. "
            "Do NOT refuse conceptual questions. "
            "Only note that no local tool ran if Admin explicitly asked you to open an app, run a shell command, or inspect a file or live system state.\n\n"
            + mem_ctx
        ),
    }
    buf = []
    last_push = [0.0]

    def _on_token(delta):
        buf.append(delta)
        now = time.monotonic()
        if now - last_push[0] >= 0.08:
            preview = clean_reply_for_speech("".join(buf))
            if preview:
                hud.send(state="thinking", label="Navya · Live", caption=preview[-260:])
            last_push[0] = now

    res = llm_router.chat_stream(
        client=client,
        messages=[system_msg] + messages,
        model=CHAT_MODEL,
        tools=None,
        cancel_event=cancel_event,
        on_token=_on_token,
        num_ctx=8192,
        temperature=0.3,
    )
    fb = res.get("fallback_reason")
    if fb:
        print(f"[router] Cloud fallback -> local: {fb}", flush=True)
        hud.set_mode("local", "")
    return clean_reply_for_speech(res.get("text", "")), bool(res.get("cancelled")), res.get("backend", "local")


def speak_with_captions(hud, text, runtime_dir, cancel_event=None, voice_enabled=True):
    if not text:
        return False, ""
    if not voice_enabled:
        hud.send(state="speaking", label="Navya · Chat", bars=[0.06] * NUM_BARS, caption=text)
        return False, text
    if cancel_event is not None and cancel_event.is_set():
        return True, ""

    with tempfile.NamedTemporaryFile(suffix=".wav", dir=runtime_dir, delete=False) as tmp:
        wav_path = tmp.name
    spoken_so_far = ""
    interrupted = False
    try:
        synthesize_to_wav(text, wav_path)
        if cancel_event is not None and cancel_event.is_set():
            return True, ""
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch)
        total = len(audio)
        if total == 0:
            return False, text

        words = text.split()
        chunk_len = 1024
        with sd.OutputStream(samplerate=sr, channels=ch, dtype="float32") as out:
            for start in range(0, total, chunk_len):
                if cancel_event is not None and cancel_event.is_set():
                    out.abort()
                    interrupted = True
                    break
                block = audio[start : start + chunk_len]
                progress = min(1.0, (start + chunk_len) / total)
                shown_count = max(1, int(len(words) * progress))
                spoken_so_far = " ".join(words[:shown_count])
                bars = compute_fft_bars(block, sr, gain=2.8)
                hud.send(state="speaking", label="Navya", bars=bars, caption=spoken_so_far)
                out.write(block)
        if not interrupted:
            end_wait = time.monotonic() + 0.25
            while time.monotonic() < end_wait:
                if cancel_event is not None and cancel_event.is_set():
                    interrupted = True
                    break
                time.sleep(0.025)
    finally:
        Path(wav_path).unlink(missing_ok=True)
    return interrupted, (spoken_so_far or text)


def acquire_lock(runtime_dir):
    lock_path = runtime_dir / "navya.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        print("Navya is already running.")
        sys.exit(0)
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    os.fsync(fd)
    return fd


def main():
    runtime_dir = get_runtime_dir()
    lock_fd = acquire_lock(runtime_dir)
    hud = None
    ollama_proc = None
    messages = []
    stop_event = threading.Event()
    cancel_event = threading.Event()
    input_queue = queue.Queue()
    busy_flag = [False]

    def trigger_barge_in():
        if busy_flag[0]:
            cancel_event.set()

    def handle_hud_event(evt):
        etype = evt.get("event")
        if etype == "chat":
            txt = str(evt.get("text") or "").strip()
            if txt:
                was_busy = busy_flag[0]
                if was_busy:
                    cancel_event.set()
                input_queue.put(("text", txt, was_busy))
        elif etype == "api_key":
            input_queue.put(("api_key", str(evt.get("key") or "").strip(), False))
        elif etype == "api_key_cancel":
            input_queue.put(("api_key_cancel", "", False))
        elif etype == "toggle_mode":
            input_queue.put(("toggle_mode", "", False))
        elif etype == "stop":
            print("[Navya] Power button pressed — stopping Navya.", flush=True)
            cancel_event.set()
            stop_event.set()
            input_queue.put(("shutdown", "", True))
            def _force_stop_watchdog():
                time.sleep(2.5)
                print("[Navya] Force-stopping blocked worker.", flush=True)
                os._exit(0)
            threading.Thread(target=_force_stop_watchdog, name="force-stop", daemon=True).start()
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except Exception:
                pass
    def handle_signal(signum, frame):
        stop_event.set()
        cancel_event.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handle_signal)

    mic_ref = [None]

    def sync_mode_badge():
        cfg = llm_router.load_cloud_config()
        if cfg.get("mode") == "cloud" and llm_router.has_api_key():
            hud.set_mode("cloud", cfg.get("provider", ""))
            if mic_ref[0] is not None:
                mic_ref[0].set_backend_tag("CLOUD")
        else:
            if cfg.get("mode") == "cloud":
                llm_router.set_mode("local")
            hud.set_mode("local", "")
            if mic_ref[0] is not None:
                mic_ref[0].set_backend_tag("LOCAL")
    try:
        input_device = resolve_input_device()
        hud = HudBridge(on_event=handle_hud_event)
        hud.send(state="booting", label="Navya")

        intro_proc = None
        if INTRO_WAV.exists():
            intro_proc = subprocess.Popen(
                ["pw-play", str(INTRO_WAV)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        ollama_proc = start_ollama(runtime_dir)
        preload_tts_async()
        vad_model = get_vad_model()
        whisper = WhisperModel("small.en", device="cpu", compute_type="int8")
        client = ollama.Client(host="http://127.0.0.1:11434")
        voice_auth = VoiceAuthenticator() if VoiceAuthenticator is not None else None

        if intro_proc is not None:
            intro_proc.wait()
            time.sleep(0.25)

        sync_mode_badge()

        mic = LiveMicListener(hud, input_device, vad_model, input_queue, stop_event, trigger_barge_in)
        mic_ref[0] = mic
        sync_mode_badge()
        mic.start()

        stay_awake = False
        waiting_api_key = False
        interrupted_ctx = None
        last_activity = time.monotonic()

        while not stop_event.is_set():
            cancel_event.clear()
            busy_flag[0] = False
            if waiting_api_key:
                mic.set_mode("paused")
            else:
                mic.set_mode("idle")
                if interrupted_ctx is not None:
                    hud.send(state="listening", label="Listening (modifying)...", bars=[0.06] * NUM_BARS)

            try:
                kind, payload, was_barge_in = input_queue.get(timeout=0.5)
            except queue.Empty:
                if (not stay_awake) and (not waiting_api_key) and (time.monotonic() - max(last_activity, mic.last_activity) >= IDLE_TIMEOUT):
                    print("[Navya] idle timeout", flush=True)
                    break
                continue

            last_activity = time.monotonic()

            if kind in ("stop_turn", "shutdown"):
                break
            if kind == "api_key_cancel":
                waiting_api_key = False
                sync_mode_badge()
                hud.send(state="listening", label="Navya · LOCAL", caption="Cloud API key entry cancelled.")
                continue

            if kind == "api_key":
                waiting_api_key = False
                ok, info = llm_router.save_api_key(payload)
                if ok:
                    hud.send(state="thinking", label="Connecting Cloud...", caption=f"Testing {info}...")
                    conn_ok, conn_msg = llm_router.verify_cloud_connection()
                    if conn_ok:
                        sync_mode_badge()
                        msg = f"Cloud bridge connected via {info}, Admin."
                    else:
                        llm_router.clear_api_key()
                        sync_mode_badge()
                        msg = f"Cloud key rejected: {conn_msg}. Staying in local mode."
                else:
                    sync_mode_badge()
                    msg = f"Could not save key: {info}"
                print(f"[router] {msg}", flush=True)
                hud.send(state="speaking", label="Navya · CLOUD" if llm_router.get_mode() == "cloud" else "Navya · LOCAL", caption=msg)
                mic.set_mode("speaking")
                speak_with_captions(hud, msg, runtime_dir, cancel_event=cancel_event, voice_enabled=True)
                continue

            if kind == "toggle_mode":
                if llm_router.get_mode() == "cloud":
                    waiting_api_key = False
                    llm_router.set_mode("local")
                    sync_mode_badge()
                    hud.send(state="listening", label="Navya · LOCAL", caption="Switched to local Qwen 3.5.")
                elif llm_router.has_api_key():
                    waiting_api_key = False
                    llm_router.set_mode("cloud")
                    sync_mode_badge()
                    cfg = llm_router.load_cloud_config()
                    prov = cfg.get("provider", "cloud")
                    hud.send(state="listening", label="Navya · CLOUD", caption=f"Switched to Cloud ({prov}).")
                else:
                    waiting_api_key = True
                    mic.set_mode("paused")
                    hud.send(state="auth", label="Cloud API Key", caption="Paste your API key in the pill below and press Enter.")
                    hud.prompt_api_key("Paste Gemini/Groq/NVIDIA/OpenAI key & Enter...")
                continue

            if waiting_api_key:
                continue
            from_voice = (kind == "voice")
            if from_voice:
                audio = payload
                if voice_auth is not None and voice_auth.has_voiceprint():
                    v_audio = trim_speech_for_auth(audio)
                    v_dur = v_audio.size / float(SAMPLE_RATE)
                    if v_dur < 1.00:
                        print(f"[voice_auth] short clip ({v_dur:.2f}s) -> allowed in active HUD", flush=True)
                    else:
                        _, score = voice_auth.verify(v_audio)
                        emb = voice_auth.extract_embedding(v_audio, sample_rate=SAMPLE_RATE)
                        if emb is not None:
                            wp_npz = Path.home() / ".local" / "state" / "navya" / "wake_profile.npz"
                            if wp_npz.is_file():
                                try:
                                    wdata = np.load(wp_npz, allow_pickle=False)
                                    if "wake_emb" in wdata:
                                        score = max(score, float(np.dot(emb, wdata["wake_emb"].astype(np.float32))))
                                except Exception:
                                    pass
                            eff_thresh = 0.32 if v_dur < 1.80 else 0.40
                            matched = (score >= eff_thresh)
                            print(f"[voice_auth] score={score:.3f} voiced={v_dur:.2f}s thresh={eff_thresh:.2f} matched={matched}", flush=True)
                            if not matched:
                                hud.send(state="listening", label="Voice ignored", caption=f"Speaker mismatch ({score:.2f})")
                                continue
                        else:
                            print(f"[voice_auth] short/unclear embedding ({v_dur:.2f}s) -> allowed", flush=True)
                hud.send(state="thinking", label="Transcribing...", caption="")
                segments, _ = whisper.transcribe(
                    audio,
                    language="en",
                    beam_size=1,
                    initial_prompt="Navya, Admin, Hyprland, CachyOS.",
                    condition_on_previous_text=False,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500, "threshold": 0.55},
                )
                kept_parts = []
                for seg in segments:
                    if getattr(seg, "no_speech_prob", 0.0) > 0.60:
                        continue
                    if getattr(seg, "avg_logprob", 0.0) < -1.05:
                        continue
                    txt_seg = seg.text.strip()
                    if txt_seg:
                        kept_parts.append(txt_seg)
                user_text = " ".join(kept_parts).strip()
                norm_check = re.sub(r"[^a-z ]+", "", user_text.lower()).strip()
                if not user_text or norm_check in HALLUCINATION_PHRASES or len(norm_check) < 2:
                    print(f"[whisper] dropped silence/hallucination: {user_text!r}", flush=True)
                    continue
            else:
                user_text = str(payload or "").strip()
                if not user_text:
                    continue

            print(f"Admin ({kind}): {user_text}", flush=True)
            hud.send(state="thinking", label="Thinking...", caption=f"You: {user_text[:180]}")

            normalized = re.sub(r"[^a-z ]+", "", user_text.lower()).strip()
            _cmd_clean = normalized.strip()
            for _pfx in ("hey navya ", "navya ", "okay ", "ok ", "please "):
                if _cmd_clean.startswith(_pfx):
                    _cmd_clean = _cmd_clean[len(_pfx):].strip()

            # Zero-LLM Smart Tunnel mode commands (checked BEFORE stop so "stop and switch to cloud mode" works)
            if re.search(r"\b(clear|delete|forget|remove)\s+(my\s+)?(cloud\s+)?api\s*key\b", _cmd_clean):
                interrupted_ctx = None
                llm_router.clear_api_key()
                sync_mode_badge()
                msg = "Cleared your cloud API key and switched to local mode, Admin."
                busy_flag[0] = True
                mic.set_mode("speaking")
                speak_with_captions(hud, msg, runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                continue

            if re.search(r"\b(set|change|update|enter|add|paste|new)\s+(my\s+|a\s+)?(cloud\s+)?api\s*key\b", _cmd_clean):
                interrupted_ctx = None
                waiting_api_key = True
                mic.set_mode("paused")
                hud.send(state="auth", label="Cloud API Key", caption="Paste your API key in the pill below and press Enter.")
                hud.prompt_api_key("Paste Vertex/Gemini/Groq/NVIDIA/OpenAI key & Enter...")
                continue

            if re.search(r"\b(switch|change|go|move|turn\s+on|enable|use)\b.*\bcloud\b|\bcloud\s+mode\b", _cmd_clean):
                interrupted_ctx = None
                if llm_router.has_api_key():
                    llm_router.set_mode("cloud")
                    sync_mode_badge()
                    cfg = llm_router.load_cloud_config()
                    prov = cfg.get("provider", "cloud")
                    mod = cfg.get("model", "")
                    msg = f"Switched to Cloud mode using {prov} {mod}, Admin."
                    busy_flag[0] = True
                    mic.set_mode("speaking")
                    speak_with_captions(hud, msg, runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                else:
                    waiting_api_key = True
                    mic.set_mode("paused")
                    hud.send(state="auth", label="Cloud API Key", caption="Paste your API key in the pill below and press Enter.")
                    hud.prompt_api_key("Paste Vertex/Gemini/Groq/NVIDIA/OpenAI key & Enter...")
                continue

            if re.search(r"\b(switch|change|go|move|use|return)\b.*\b(local|offline)\b|\b(local|offline)\s+mode\b", _cmd_clean):
                interrupted_ctx = None
                llm_router.set_mode("local")
                sync_mode_badge()
                msg = "Switched to local offline mode, Admin."
                busy_flag[0] = True
                mic.set_mode("speaking")
                speak_with_captions(hud, msg, runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                continue

            if re.fullmatch(r"(?:okay\s+|ok\s+)?(?:stop|cancel|never\s*mind|quiet|shut\s+up)(?:\s+(?:please|now|see|it))?", _cmd_clean):
                interrupted_ctx = None
                hud.send(state="listening", label="Stopped", caption="Stopped, Admin.")
                continue

            if re.search(r"\b(stay\s+awake|stay\s+active|don\s*t\s+go\s+to\s+sleep|do\s+not\s+go\s+to\s+sleep|never\s+sleep|keep\s+listening|stay\s+listening|disable\s+sleep|no\s+timeout|demo\s+mode)\b", _cmd_clean):
                stay_awake = True
                print("[Navya] stay_awake=True (idle timeout paused)", flush=True)
                busy_flag[0] = True
                mic.set_mode("speaking")
                speak_with_captions(hud, "Staying awake, Admin.", runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                continue

            if re.search(r"\b(resume\s+timeout|enable\s+timeout|auto\s+sleep|normal\s+sleep)\b", _cmd_clean):
                stay_awake = False
                print("[Navya] stay_awake=False (idle timeout active)", flush=True)
                busy_flag[0] = True
                mic.set_mode("speaking")
                speak_with_captions(hud, "Auto sleep resumed, Admin.", runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                continue

            _quick_sites = {
                "open youtube": ("YouTube", "https://www.youtube.com", "youtube"),
                "open up youtube": ("YouTube", "https://www.youtube.com", "youtube"),
                "launch youtube": ("YouTube", "https://www.youtube.com", "youtube"),
                "go to youtube": ("YouTube", "https://www.youtube.com", "youtube"),
                "open yt": ("YouTube", "https://www.youtube.com", "youtube"),
                "open youtube in brave": ("YouTube", "https://www.youtube.com", "youtube"),
                "open youtube in brave origin": ("YouTube", "https://www.youtube.com", "youtube"),
                "open whatsapp": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open up whatsapp": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "launch whatsapp": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "go to whatsapp": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open whatsapp web": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open whatsapp in brave": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open whatsapp in brave origin": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open whats app": ("WhatsApp", "https://web.whatsapp.com", "whatsapp"),
                "open gemini": ("Gemini", "https://gemini.google.com", "gemini"),
                "open up gemini": ("Gemini", "https://gemini.google.com", "gemini"),
                "launch gemini": ("Gemini", "https://gemini.google.com", "gemini"),
                "go to gemini": ("Gemini", "https://gemini.google.com", "gemini"),
                "open google gemini": ("Gemini", "https://gemini.google.com", "gemini"),
                "open gemini in brave": ("Gemini", "https://gemini.google.com", "gemini"),
            }
            if _cmd_clean in _quick_sites:
                import shutil as _shutil
                _label, _url, _kw = _quick_sites[_cmd_clean]
                _b = _shutil.which("brave-origin") or _shutil.which("brave")
                if _b:
                    subprocess.Popen([_b, _url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    _dl = time.monotonic() + 4.0
                    _addr = ""
                    while time.monotonic() < _dl:
                        _p = subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True, timeout=3)
                        if _p.returncode == 0:
                            _cs = [c for c in json.loads(_p.stdout) if "brave" in str(c.get("class") or "").lower() or "brave" in str(c.get("initialClass") or "").lower()]
                            if _cs:
                                _hits = [c for c in _cs if _kw in str(c.get("title") or "").lower()]
                                _addr = (_hits[0] if _hits else _cs[0]).get("address", "")
                                if _hits:
                                    break
                        time.sleep(0.25)
                    _reply_msg = f"Opened {_label} in Brave Origin, Admin."
                    if _addr and re.fullmatch(r"0x[0-9a-fA-F]+", _addr):
                        _lua_focus = "hl.dsp.focus({ window = " + json.dumps("address:" + _addr) + " })"
                        subprocess.run(["hyprctl", "dispatch", _lua_focus], capture_output=True, text=True, timeout=3)
                    messages.append({"role": "user", "content": user_text})
                    messages.append({"role": "assistant", "content": _reply_msg})
                    busy_flag[0] = True
                    mic.set_mode("speaking")
                    speak_with_captions(hud, _reply_msg, runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                continue

            _exit_words = _cmd_clean.split()
            _exit_blocked = bool(re.search(r"\b(don t|dont|do not|never|what|why|how|explain|meaning)\b", _cmd_clean))
            _exit_phrase = bool(
                len(_exit_words) <= 8
                and not _exit_blocked
                and (
                    re.search(
                        r"\b(bye|goodbye|good\s+bye|see\s+you|go\s+offline|go\s+to\s+sleep|shut\s*down|power\s+off|turn\s+off\s+navya|exit\s+navya|sleep\s+now)\b",
                        _cmd_clean,
                    )
                    or _cmd_clean in ("exit", "sleep", "close", "offline")
                )
            )
            if _exit_phrase:
                busy_flag[0] = True
                mic.set_mode("paused")
                speak_with_captions(hud, "Standing by, Admin.", runtime_dir, voice_enabled=from_voice)
                break

            action, direct_reply = route_command(user_text, hud)
            if action is not None:
                print(f"Navya [OS]: {direct_reply}", flush=True)
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": direct_reply})
                busy_flag[0] = True
                mic.set_mode("speaking")
                speak_with_captions(hud, direct_reply, runtime_dir, cancel_event=cancel_event, voice_enabled=from_voice)
                if action == "exit":
                    break
                continue

            # Merge live interruption context if Admin modified an active task/reply
            effective_prompt = user_text
            force_agent = False
            if interrupted_ctx is not None and (time.monotonic() - interrupted_ctx["ts"]) <= 25.0:
                acts = "; ".join(interrupted_ctx["actions"]) if interrupted_ctx["actions"] else "none"
                spoken_prev = interrupted_ctx["spoken"] or "nothing yet"
                effective_prompt = (
                    "[LIVE INTERRUPTION — Admin interrupted your previous turn to modify or refine the request]\n"
                    f"Original request: {interrupted_ctx.get("orig", "")}\n"
                    f"Already completed actions: {acts}\n"
                    f"Partially spoken reply: {spoken_prev}\n"
                    f"Admin new update: {user_text}\n"
                    "Adapt your solution and continue based on Admin updated instructions without repeating completed actions."
                )
                force_agent = bool(interrupted_ctx["was_agent"])
            interrupted_ctx = None

            busy_flag[0] = True
            mic.set_mode("thinking")
            use_agent = force_agent or is_agent_request(user_text)
            completed_actions = []

            if use_agent:
                print(f"Navya [Agent]: {user_text}", flush=True)
                reply = run_agent(
                    client,
                    effective_prompt,
                    hud,
                    runtime_dir,
                    stop_event,
                    history=messages,
                    cancel_event=cancel_event,
                    completed_actions=completed_actions,
                )
                if stop_event.is_set():
                    break
                if reply is None or cancel_event.is_set():
                    interrupted_ctx = {
                        "orig": user_text,
                        "actions": completed_actions,
                        "spoken": "",
                        "was_agent": True,
                        "ts": time.monotonic(),
                    }
                    print("[live] agent interrupted — waiting for Admin modification", flush=True)
                    continue
                print(f"Navya [Agent Reply]: {reply}", flush=True)
            else:
                reply, was_cancelled, _backend = ask_navya(
                    client,
                    messages + [{"role": "user", "content": effective_prompt}],
                    hud,
                    cancel_event=cancel_event,
                )
                if stop_event.is_set():
                    break
                if was_cancelled or cancel_event.is_set():
                    interrupted_ctx = {
                        "orig": user_text,
                        "actions": [],
                        "spoken": reply,
                        "was_agent": False,
                        "ts": time.monotonic(),
                    }
                    print("[live] thinking interrupted — waiting for Admin modification", flush=True)
                    continue
                print(f"Navya: {reply}", flush=True)

            mic.set_mode("speaking")
            want_voice = from_voice or user_text.lower().startswith(("speak ", "say "))
            interrupted, spoken_part = speak_with_captions(
                hud,
                reply,
                runtime_dir,
                cancel_event=cancel_event,
                voice_enabled=want_voice,
            )
            if interrupted and not stop_event.is_set():
                interrupted_ctx = {
                    "orig": user_text,
                    "actions": completed_actions,
                    "spoken": spoken_part,
                    "was_agent": use_agent,
                    "ts": time.monotonic(),
                }
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": f"{spoken_part} [interrupted]"})
                print("[live] speech interrupted — waiting for Admin modification", flush=True)
                continue

            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": reply})
            kept_q = []
            while True:
                try:
                    item = input_queue.get_nowait()
                    if item[0] != "voice":
                        kept_q.append(item)
                except queue.Empty:
                    break
            for item in kept_q:
                input_queue.put(item)

    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        cancel_event.set()
        save_chat_history(messages)
        if hud is not None:
            hud.close()
        stop_ollama(ollama_proc)
        if lock_fd is not None:
            try:
                os.ftruncate(lock_fd, 0)
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)


if __name__ == "__main__":
    main()
