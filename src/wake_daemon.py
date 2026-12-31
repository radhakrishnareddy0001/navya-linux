#!/usr/bin/env python3
import collections
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
try:
    import onnxruntime as _ort
    _ort.set_default_logger_severity(3)
except Exception:
    pass
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model

from voice_auth import VoiceAuthenticator, load_voice_config

ROOT = Path(__file__).resolve().parent.parent
TOGGLE_SCRIPT = ROOT / "scripts" / "toggle-navya.sh"
SAMPLE_RATE = 16000
BLOCK_SIZE = 512
WAKE_RE = re.compile(r"\b(navya|navia|naviya|navy|hey\s+nav\w*)\b", re.IGNORECASE)


def _runtime_dir():
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    d = (Path(xdg) / "navya") if xdg else (Path.home() / ".local" / "state" / "navya")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def navya_is_running():
    lock_path = _runtime_dir() / "navya.lock"
    if not lock_path.exists():
        return False
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def resolve_mic():
    devices = sd.query_devices()
    for preferred in ("pipewire", "default"):
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0 and dev["name"].lower() == preferred:
                return idx
    return None


def main():
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))

    vad_model = get_vad_model()
    whisper = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    voice_auth = VoiceAuthenticator()
    print("[wake] Navya always-on wake daemon started.", flush=True)

    while not stop[0]:
        if navya_is_running():
            time.sleep(0.6)
            continue

        mic_dev = resolve_mic()
        pre_roll = collections.deque(maxlen=16)
        vad_ring = collections.deque(maxlen=16)
        recorded = []
        speaking = False
        hits = 0
        prob = 0.0
        start_t = 0.0
        silence_t = None
        block_idx = 0

        try:
            with sd.InputStream(
                device=mic_dev,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCK_SIZE,
            ) as stream:
                while not stop[0]:
                    if block_idx % 20 == 0 and navya_is_running():
                        break
                    data, _ = stream.read(BLOCK_SIZE)
                    mono = data[:, 0].copy()
                    now = time.monotonic()
                    block_idx += 1

                    vad_ring.append(mono)
                    if len(vad_ring) == 16 and block_idx % 2 == 0:
                        probs = np.ravel(vad_model(np.concatenate(vad_ring).astype(np.float32)))
                        prob = float(np.max(probs[-2:])) if probs.size else 0.0

                    if not speaking:
                        pre_roll.append(mono)
                        if prob >= 0.62:
                            hits += 1
                            if hits >= 3:
                                speaking = True
                                start_t = now
                                silence_t = None
                                recorded = list(pre_roll)
                        else:
                            hits = 0
                    else:
                        recorded.append(mono)
                        if prob >= 0.35:
                            silence_t = None
                        else:
                            if silence_t is None:
                                silence_t = now
                            elif now - silence_t >= 0.55 or now - start_t >= 3.5:
                                audio = np.concatenate(recorded)
                                recorded = []
                                speaking = False
                                hits = 0
                                peak = float(np.max(np.abs(audio)))
                                if peak < 0.015:
                                    continue
                                audio = (audio / peak) * 0.9

                                cfg = load_voice_config()
                                voice_auth.load_voiceprint()
                                if cfg.get("enabled", True) and voice_auth.has_voiceprint():
                                    matched, score = voice_auth.verify(audio)
                                    if not matched:
                                        print(f"[wake] ignored non-Admin voice (score={score:.2f})", flush=True)
                                        continue

                                segs, _ = whisper.transcribe(
                                    audio,
                                    beam_size=1,
                                    initial_prompt="Hey Navya, Navya.",
                                    condition_on_previous_text=False,
                                )
                                txt = " ".join(s.text.strip() for s in segs).strip()
                                if WAKE_RE.search(txt):
                                    print(f"[wake] wake word heard ({txt!r}) -> launching Navya!", flush=True)
                                    break
        except Exception as exc:
            print(f"[wake] mic error: {exc}", flush=True)
            time.sleep(2.0)
            continue

        if not stop[0] and not navya_is_running():
            subprocess.Popen(
                [str(TOGGLE_SCRIPT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(3.0)


if __name__ == "__main__":
    main()
