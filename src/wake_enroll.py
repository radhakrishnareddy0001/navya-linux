#!/usr/bin/env python3
import json
import os
import re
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

from voice_auth import VoiceAuthenticator, ensure_speaker_model

SAMPLE_RATE = 16000
STATE_DIR = Path.home() / ".local" / "state" / "navya"
WAKE_PROFILE_JSON = STATE_DIR / "wake_profile.json"
WAKE_PROFILE_NPZ = STATE_DIR / "wake_profile.npz"
NUM_SAMPLES = 5


def resolve_mic():
    override = os.environ.get("NAVYA_MIC_DEVICE", "").strip()
    if override:
        return int(override) if override.isdigit() else override
    devices = sd.query_devices()
    for preferred in ("pipewire", "default"):
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0 and dev["name"].lower() == preferred:
                return idx
    return None


def trim_silence(audio, sr=SAMPLE_RATE):
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < int(sr * 0.30):
        return arr
    win = 320
    hop = 160
    n_frames = max(1, 1 + (arr.size - win) // hop)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = arr[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg)))
    max_r = float(np.max(rms)) if rms.size else 0.0
    if max_r < 0.010:
        return np.array([], dtype=np.float32)
    thresh = max(0.012, max_r * 0.14)
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return np.array([], dtype=np.float32)
    start_i = max(0, int(active[0]) - 2) * hop
    end_i = min(arr.size, (int(active[-1]) + 3) * hop + win)
    return arr[start_i:end_i]


def extract_wake_features(audio, sr=SAMPLE_RATE):
    arr = trim_silence(audio, sr=sr)
    if arr.size < int(sr * 0.28):
        return None
    pre = np.empty_like(arr)
    pre[0] = arr[0]
    pre[1:] = arr[1:] - 0.97 * arr[:-1]

    win = 400
    hop = 160
    if pre.size < win:
        return None
    n_frames = 1 + (pre.size - win) // hop
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    edges = np.geomspace(120.0, 6200.0, 21)
    masks = [(freqs >= edges[b]) & (freqs < edges[b + 1]) for b in range(20)]

    feats = np.zeros((n_frames, 20), dtype=np.float32)
    for i in range(n_frames):
        frame = pre[i * hop : i * hop + win] * hann
        power = (np.abs(np.fft.rfft(frame)) ** 2) + 1e-10
        for b, m in enumerate(masks):
            feats[i, b] = float(np.log(np.mean(power[m]))) if np.any(m) else -20.0

    mu = np.mean(feats, axis=0, keepdims=True)
    sd_val = np.std(feats, axis=0, keepdims=True) + 1e-5
    feats = (feats - mu) / sd_val

    if feats.shape[0] > 75:
        stride = max(2, feats.shape[0] // 75)
        feats = feats[::stride]

    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6
    return (feats / norms).astype(np.float32)


def dtw_distance(feat_a, feat_b):
    if feat_a is None or feat_b is None:
        return 1.0
    n, m = feat_a.shape[0], feat_b.shape[0]
    if n < 5 or m < 5:
        return 1.0
    ratio = max(n / float(m), m / float(n))
    if ratio > 2.2:
        return 1.0
    cost = 1.0 - np.clip(feat_a @ feat_b.T, -1.0, 1.0)
    band = max(abs(n - m) + 6, int(max(n, m) * 0.35))
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        row_c = cost[i - 1]
        for j in range(j_lo, j_hi + 1):
            prev = min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            dp[i, j] = row_c[j - 1] + prev
    return float(dp[n, m] / float(n + m))


def normalize_phrase(text):
    return re.sub(r"[^a-z ]+", "", str(text or "").lower()).strip()


def record_take(seconds=2.2, device=None):
    frames = int(seconds * SAMPLE_RATE)
    buf = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device)
    sd.wait()
    return buf[:, 0].copy()


def main():
    ensure_speaker_model(print)
    auth = VoiceAuthenticator()
    print("Loading Whisper base.en (unbiased) for pronunciation profiling...", flush=True)
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    mic = resolve_mic()

    print("", flush=True)
    print("=== Navya Wake-Word Calibration (5 takes) ===", flush=True)
    print("Sit at your normal desk distance and say ONLY: Hey Navya", flush=True)
    print("", flush=True)

    embs = []
    templates = []
    heard_tokens = set(["navya", "navia", "naviya", "naviaa", "naavya"])
    heard_phrases = set(["hey navya", "hey navia"])

    idx = 0
    while idx < NUM_SAMPLES:
        input(f"[{idx + 1}/{NUM_SAMPLES}] Press Enter, wait a beat, then say Hey Navya...")
        print("  Listening (2.2s)...", flush=True)
        raw = record_take(2.2, device=mic)
        trimmed = trim_silence(raw)
        dur = trimmed.size / float(SAMPLE_RATE)
        peak = float(np.max(np.abs(trimmed))) if trimmed.size else 0.0
        rms = float(np.sqrt(np.mean(trimmed * trimmed))) if trimmed.size else 0.0

        if dur < 0.35 or peak < 0.035 or rms < 0.010:
            print(f"  Too quiet/short (dur={dur:.2f}s peak={peak:.3f} rms={rms:.3f}) — retrying.", flush=True)
            continue

        gain = min(5.0, 0.85 / peak)
        norm_audio = np.clip(trimmed * gain, -1.0, 1.0)
        emb = auth.extract_embedding(norm_audio, sample_rate=SAMPLE_RATE)
        feat = extract_wake_features(norm_audio, sr=SAMPLE_RATE)
        if emb is None or feat is None:
            print("  Could not extract clear speech features — retrying.", flush=True)
            continue

        segs, _ = whisper.transcribe(
            norm_audio,
            language="en",
            beam_size=2,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        txt = " ".join(s.text.strip() for s in segs).strip()
        norm_txt = normalize_phrase(txt)
        words = norm_txt.split()
        print(f"  Captured ({dur:.2f}s, rms={rms:.3f}) | Unbiased Whisper heard: {txt!r}", flush=True)

        if not words or len(words) > 4:
            print("  Did not hear a clean short wake phrase — retrying.", flush=True)
            continue

        embs.append(emb)
        templates.append(feat)
        if len(words) >= 2 and words[0] in ("hey", "hi", "hay", "he", "a"):
            heard_phrases.add("hey " + words[1])
            if len(words[1]) >= 4:
                heard_tokens.add(words[1])
        elif len(words) == 1 and len(words[0]) >= 4:
            heard_tokens.add(words[0])

        idx += 1

    mean_emb = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
    mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-6)

    self_scores = [float(np.dot(e, mean_emb)) for e in embs]
    min_voice = min(self_scores)
    voice_thresh = round(max(0.62, min(0.78, min_voice - 0.09)), 3)

    pair_dists = []
    for i in range(len(templates)):
        for j in range(i + 1, len(templates)):
            pair_dists.append(dtw_distance(templates[i], templates[j]))
    max_dtw = max(pair_dists) if pair_dists else 0.22
    dtw_thresh = round(max(0.24, min(0.42, max_dtw * 1.38)), 3)

    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(STATE_DIR, 0o700)

    npz_dict = {"wake_emb": mean_emb}
    for i, t in enumerate(templates):
        npz_dict[f"tpl_{i}"] = t
    tmp_npz = WAKE_PROFILE_NPZ.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **npz_dict)
    tmp_npz.replace(WAKE_PROFILE_NPZ)
    os.chmod(WAKE_PROFILE_NPZ, 0o600)

    profile = {
        "num_templates": len(templates),
        "voice_threshold": voice_thresh,
        "dtw_threshold": dtw_thresh,
        "wake_tokens": sorted(heard_tokens),
        "wake_phrases": sorted(heard_phrases),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    WAKE_PROFILE_JSON.write_text(json.dumps(profile, indent=2) + chr(10))
    os.chmod(WAKE_PROFILE_JSON, 0o600)

    print("", flush=True)
    print(f"Saved wake profile! voice_threshold={voice_thresh}, dtw_threshold={dtw_thresh}", flush=True)
    print(f"Learned pronunciation tokens: {profile["wake_tokens"]}", flush=True)


if __name__ == "__main__":
    main()
