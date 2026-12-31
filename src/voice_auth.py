#!/usr/bin/env python3
import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None

try:
    import sounddevice as sd
except ImportError:
    sd = None

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SPEAKER_MODEL_NAME = "wespeaker_en_voxceleb_resnet34.onnx"
SPEAKER_MODEL_PATH = MODELS_DIR / SPEAKER_MODEL_NAME
SPEAKER_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
)

STATE_DIR = Path.home() / ".local" / "state" / "navya"
VOICEPRINT_PATH = STATE_DIR / "voiceprint.npy"
VOICE_CFG_PATH = STATE_DIR / "voice_config.json"

SAMPLE_RATE = 16000
DEFAULT_THRESHOLD = 0.58

CALIBRATION_PROMPTS = [
    "Hey Navya, check my system status.",
    "Hey Navya, open Brave and search Linux tutorials.",
    "Hey Navya, switch to cloud mode.",
    "Hey Navya, what is on my screen right now?",
]


def load_voice_config():
    cfg = {"enabled": True, "threshold": DEFAULT_THRESHOLD, "wake_word": "navya"}
    if VOICE_CFG_PATH.exists():
        try:
            data = json.loads(VOICE_CFG_PATH.read_text())
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if k in cfg})
        except Exception:
            pass
    return cfg


def save_voice_config(cfg):
    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(STATE_DIR, 0o700)
    VOICE_CFG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
    os.chmod(VOICE_CFG_PATH, 0o600)
    return cfg


def ensure_speaker_model(progress_cb=None):
    if SPEAKER_MODEL_PATH.is_file() and SPEAKER_MODEL_PATH.stat().st_size > 1_000_000:
        return SPEAKER_MODEL_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = SPEAKER_MODEL_PATH.with_suffix(".onnx.tmp")
    if progress_cb:
        progress_cb("Downloading WeSpeaker voiceprint model (~25 MB)...")
    urllib.request.urlretrieve(SPEAKER_MODEL_URL, tmp_path)
    tmp_path.replace(SPEAKER_MODEL_PATH)
    return SPEAKER_MODEL_PATH


class VoiceAuthenticator:
    def __init__(self):
        self._extractor = None
        self._ref = None
        self.load_voiceprint()

    def _get_extractor(self):
        if self._extractor is not None:
            return self._extractor
        if sherpa_onnx is None:
            raise RuntimeError("sherpa-onnx is not installed in .venv.")
        model_path = ensure_speaker_model()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=2,
            debug=False,
            provider="cpu",
        )
        if not cfg.validate():
            raise RuntimeError("Invalid sherpa-onnx speaker extractor config.")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        return self._extractor

    def has_voiceprint(self):
        return VOICEPRINT_PATH.is_file()

    def load_voiceprint(self):
        if not VOICEPRINT_PATH.is_file():
            self._ref = None
            return False
        try:
            vec = np.load(VOICEPRINT_PATH).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                self._ref = vec / norm
                return True
        except Exception:
            self._ref = None
        return False

    def extract_embedding(self, audio_float32, sample_rate=SAMPLE_RATE):
        arr = np.asarray(audio_float32, dtype=np.float32).reshape(-1)
        if arr.size < int(sample_rate * 0.45):
            return None
        extractor = self._get_extractor()
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=arr.tolist())
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        emb = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-6:
            return None
        return emb / norm

    def enroll_clips(self, clips, sample_rate=SAMPLE_RATE):
        vecs = []
        for clip in clips:
            emb = self.extract_embedding(clip, sample_rate=sample_rate)
            if emb is not None:
                vecs.append(emb)
        if not vecs:
            return False, "No usable voice audio captured."
        mean_vec = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        if norm <= 1e-6:
            return False, "Failed to compute voiceprint norm."
        mean_vec = mean_vec / norm
        STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(STATE_DIR, 0o700)
        tmp = VOICEPRINT_PATH.with_suffix(".tmp.npy")
        np.save(tmp, mean_vec)
        tmp.replace(VOICEPRINT_PATH)
        os.chmod(VOICEPRINT_PATH, 0o600)
        self._ref = mean_vec
        return True, f"Saved calibrated voiceprint from {len(vecs)} samples."

    def clear_voiceprint(self):
        VOICEPRINT_PATH.unlink(missing_ok=True)
        self._ref = None

    def verify(self, audio_float32, sample_rate=SAMPLE_RATE, threshold=None):
        cfg = load_voice_config()
        if not cfg.get("enabled", True):
            return True, 1.0
        if self._ref is None and not self.load_voiceprint():
            return True, 1.0
        emb = self.extract_embedding(audio_float32, sample_rate=sample_rate)
        if emb is None:
            return False, 0.0
        score = float(np.dot(emb, self._ref))
        thresh = float(threshold if threshold is not None else cfg.get("threshold", DEFAULT_THRESHOLD))
        return score >= thresh, score


def record_clip(seconds=3.2, sample_rate=SAMPLE_RATE, device=None):
    if sd is None:
        raise RuntimeError("sounddevice is not installed.")
    frames = int(seconds * sample_rate)
    buf = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=device)
    sd.wait()
    return buf[:, 0].copy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Navya Voice Calibration Utility")
    ap.add_argument("--calibrate", action="store_true", help="Record 4 prompts and save Admin voiceprint")
    ap.add_argument("--test", action="store_true", help="Record 3s clip and print similarity score")
    args = ap.parse_args()

    va = VoiceAuthenticator()
    if args.calibrate:
        ensure_speaker_model(print)
        clips = []
        for idx, prompt in enumerate(CALIBRATION_PROMPTS, 1):
            input(f"[{idx}/{len(CALIBRATION_PROMPTS)}] Press Enter, then say: {prompt}")
            print("  Recording (3.2s)...", flush=True)
            clips.append(record_clip(3.2))
        ok, msg = va.enroll_clips(clips)
        print(msg)
    elif args.test:
        input("Press Enter and speak for 3 seconds to test voice match...")
        clip = record_clip(3.0)
        matched, score = va.verify(clip)
        print(f"Match={matched} | score={score:.3f}")
    else:
        print("Voiceprint saved:", va.has_voiceprint(), "| config:", load_voice_config())
