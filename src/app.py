#!/usr/bin/env python3
import json
import subprocess
import threading
from pathlib import Path

import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, GLib, Gtk

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / ".venv" / "bin" / "python")
LLM_ROUTER = str(ROOT / "src" / "llm_router.py")
TOGGLE_SH = str(ROOT / "scripts" / "toggle-navya.sh")
AUDIT_LOG = Path.home() / "Downloads" / "navya_agent_audit.log"


def _run_json(args, stdin_text=None, timeout=20):
    res = subprocess.run(
        args,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (res.stdout or "").strip()
    try:
        return json.loads(out)
    except Exception:
        return {"ok": res.returncode == 0, "message": (res.stderr or out or "Command finished").strip()}


class NavyaControlApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="dev.navya.control")
        self.win = None

    def do_activate(self):
        if self.win is not None:
            self.win.present()
            return

        css = Gtk.CssProvider()
        css.load_from_string("\n".join([
            "window { background-color: #111118; color: #f2f2f7; }",
            ".card { background-color: #1a1a24; border: 1px solid rgba(255,255,255,0.09); border-radius: 14px; padding: 14px; }",
            ".title { font-size: 20px; font-weight: 800; color: #ffffff; }",
            ".subtitle { font-size: 12px; color: #9fa3b8; }",
            ".section { font-size: 13px; font-weight: 700; color: #cdd6f4; }",
            ".primary-btn { background: #3b82f6; color: #ffffff; border-radius: 10px; padding: 8px 14px; font-weight: 700; }",
            ".danger-btn { background: #dc2626; color: #ffffff; border-radius: 10px; padding: 8px 14px; font-weight: 700; }",
            ".soft-btn { background: #262636; color: #e5e7eb; border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 7px 12px; font-weight: 600; }",
            "entry { background: #12121b; color: #ffffff; border: 1px solid rgba(255,255,255,0.14); border-radius: 10px; padding: 6px 10px; }",
            "textview, textview text { background: #0d0d14; color: #cbd5e1; font-family: monospace; font-size: 11px; }",
        ]))
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        self.win = Gtk.ApplicationWindow(application=self)
        self.win.set_title("Navya Control Center")
        self.win.set_default_size(640, 680)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        root.set_margin_top(16)
        root.set_margin_bottom(16)
        root.set_margin_start(16)
        root.set_margin_end(16)

        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        titles = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        t_lbl = Gtk.Label(label="Navya", xalign=0)
        t_lbl.add_css_class("title")
        s_lbl = Gtk.Label(label="Local-first hybrid voice & desktop agent · CachyOS Hyprland", xalign=0)
        s_lbl.add_css_class("subtitle")
        titles.append(t_lbl)
        titles.append(s_lbl)
        titles.set_hexpand(True)

        launch_btn = Gtk.Button(label="Launch / Toggle HUD")
        launch_btn.add_css_class("primary-btn")
        launch_btn.connect("clicked", self._on_launch_hud)

        kill_btn = Gtk.Button(label="Emergency Stop")
        kill_btn.add_css_class("danger-btn")
        kill_btn.connect("clicked", self._on_emergency_stop)

        hdr.append(titles)
        hdr.append(launch_btn)
        hdr.append(kill_btn)
        root.append(hdr)

        cloud_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        cloud_card.add_css_class("card")
        c_title = Gtk.Label(label="Smart Tunnel · Local / Cloud Bridge", xalign=0)
        c_title.add_css_class("section")
        self.cloud_status = Gtk.Label(label="Checking mode...", xalign=0)
        self.cloud_status.add_css_class("subtitle")

        mode_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_local = Gtk.Button(label="Local (Qwen 3.5)")
        btn_local.add_css_class("soft-btn")
        btn_local.connect("clicked", lambda *_: self._set_mode("local"))
        btn_cloud = Gtk.Button(label="Cloud Mode")
        btn_cloud.add_css_class("soft-btn")
        btn_cloud.connect("clicked", lambda *_: self._set_mode("cloud"))
        btn_test = Gtk.Button(label="Test Bridge")
        btn_test.add_css_class("soft-btn")
        btn_test.connect("clicked", self._on_test_cloud)
        btn_clear = Gtk.Button(label="Clear Key")
        btn_clear.add_css_class("soft-btn")
        btn_clear.connect("clicked", self._on_clear_key)
        for b in (btn_local, btn_cloud, btn_test, btn_clear):
            mode_row.append(b)

        key_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.key_entry = Gtk.Entry()
        self.key_entry.set_hexpand(True)
        self.key_entry.set_visibility(False)
        self.key_entry.set_placeholder_text("Paste Vertex (AQ.), Gemini (AIza), Groq, NVIDIA, OpenRouter, or OpenAI key...")
        self.key_entry.connect("activate", self._on_save_key)
        save_key_btn = Gtk.Button(label="Save & Connect")
        save_key_btn.add_css_class("primary-btn")
        save_key_btn.connect("clicked", self._on_save_key)
        key_row.append(self.key_entry)
        key_row.append(save_key_btn)

        cloud_card.append(c_title)
        cloud_card.append(self.cloud_status)
        cloud_card.append(mode_row)
        cloud_card.append(key_row)
        root.append(cloud_card)

        voice_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        voice_card.add_css_class("card")
        v_title = Gtk.Label(label="Voice Calibration & Always-On Wake Word", xalign=0)
        v_title.add_css_class("section")
        self.voice_status = Gtk.Label(label="Checking voiceprint...", xalign=0)
        self.voice_status.add_css_class("subtitle")
        self.cal_prompt = Gtk.Label(label="", xalign=0)
        self.cal_prompt.set_wrap(True)

        v_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.cal_btn = Gtk.Button(label="Calibrate My Voice (4 phrases)")
        self.cal_btn.add_css_class("primary-btn")
        self.cal_btn.connect("clicked", self._on_calibrate_voice)

        self.wake_btn = Gtk.Button(label="Toggle Always-On Daemon")
        self.wake_btn.add_css_class("soft-btn")
        self.wake_btn.connect("clicked", self._on_toggle_wake)

        v_row.append(self.cal_btn)
        v_row.append(self.wake_btn)
        voice_card.append(v_title)
        voice_card.append(self.voice_status)
        voice_card.append(self.cal_prompt)
        voice_card.append(v_row)
        root.append(voice_card)

        log_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        log_card.add_css_class("card")
        log_card.set_vexpand(True)
        l_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        l_title = Gtk.Label(label="Security Audit Log (~/Downloads/navya_agent_audit.log)", xalign=0)
        l_title.add_css_class("section")
        l_title.set_hexpand(True)
        ref_btn = Gtk.Button(label="Refresh")
        ref_btn.add_css_class("soft-btn")
        ref_btn.connect("clicked", lambda *_: self._refresh_log())
        l_hdr.append(l_title)
        l_hdr.append(ref_btn)

        self.log_view = Gtk.TextView()
        self.log_view.set_editable(False)
        self.log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_child(self.log_view)
        log_card.append(l_hdr)
        log_card.append(scroll)
        root.append(log_card)

        self.win.set_child(root)
        self.win.present()
        self._refresh_all()
        GLib.timeout_add_seconds(3, self._refresh_log)

    def _refresh_all(self):
        self._refresh_cloud()
        self._refresh_voice()
        self._refresh_log()

    def _refresh_cloud(self):
        def _work():
            data = _run_json([VENV_PY, LLM_ROUTER, "--status"])
            cfg = data.get("config", {})
            has_k = data.get("has_key", False)
            mode_s = str(cfg.get("mode", "local")).upper()
            prov_s = cfg.get("provider", "local")
            model_s = cfg.get("model", "")
            key_s = "Yes" if has_k else "No"
            txt = f"Mode: {mode_s} | Provider: {prov_s} ({model_s}) | Key saved: {key_s}"
            GLib.idle_add(self.cloud_status.set_text, txt)
        threading.Thread(target=_work, daemon=True).start()

    def _refresh_voice(self):
        def _work():
            vp = (Path.home() / ".local/state/navya/voiceprint.npy").is_file()
            svc = subprocess.run(["systemctl", "--user", "is-active", "navya-wake.service"], capture_output=True, text=True)
            active = svc.stdout.strip() == "active"
            vp_s = "Calibrated (Admin locked)" if vp else "Not calibrated yet"
            wk_s = "RUNNING" if active else "STOPPED"
            txt = f"Voiceprint: {vp_s} | Wake Daemon: {wk_s}"
            GLib.idle_add(self.voice_status.set_text, txt)
            GLib.idle_add(self.wake_btn.set_label, "Stop Always-On Daemon" if active else "Start Always-On Daemon")
        threading.Thread(target=_work, daemon=True).start()

    def _refresh_log(self):
        buf = self.log_view.get_buffer()
        if AUDIT_LOG.is_file():
            try:
                lines = AUDIT_LOG.read_text(errors="ignore").splitlines()[-45:]
                buf.set_text("\n".join(lines))
            except Exception as exc:
                buf.set_text(str(exc))
        else:
            buf.set_text("No audit entries yet.")
        return True

    def _on_launch_hud(self, _btn):
        subprocess.Popen([TOGGLE_SH], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def _on_emergency_stop(self, _btn):
        subprocess.run(["pkill", "-TERM", "-f", "navya-linux/src/navya.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-TERM", "-f", "navya-linux/src/hud.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["systemctl", "--user", "stop", "navya-wake.service"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.cloud_status.set_text("Emergency Stop executed — HUD, agent, and wake daemon stopped.")
        self._refresh_voice()

    def _set_mode(self, mode):
        def _work():
            res = _run_json([VENV_PY, LLM_ROUTER, "--set-mode", mode])
            if not res.get("ok"):
                GLib.idle_add(self.cloud_status.set_text, res.get("message", "Could not switch mode."))
            else:
                self._refresh_cloud()
        threading.Thread(target=_work, daemon=True).start()

    def _on_save_key(self, _widget):
        key = self.key_entry.get_text().strip()
        self.key_entry.set_text("")
        if not key:
            return
        self.cloud_status.set_text("Saving and testing cloud bridge...")
        def _work():
            res = _run_json([VENV_PY, LLM_ROUTER, "--save-key-stdin"], stdin_text=key + "\n")
            GLib.idle_add(self.cloud_status.set_text, res.get("message", "Done."))
            if res.get("ok"):
                self._refresh_cloud()
        threading.Thread(target=_work, daemon=True).start()

    def _on_test_cloud(self, _btn):
        self.cloud_status.set_text("Testing cloud bridge...")
        def _work():
            res = _run_json([VENV_PY, LLM_ROUTER, "--test"])
            GLib.idle_add(self.cloud_status.set_text, res.get("message", "Test finished."))
        threading.Thread(target=_work, daemon=True).start()

    def _on_clear_key(self, _btn):
        def _work():
            _run_json([VENV_PY, LLM_ROUTER, "--clear-key"])
            self._refresh_cloud()
        threading.Thread(target=_work, daemon=True).start()

    def _on_calibrate_voice(self, _btn):
        self.cal_btn.set_sensitive(False)
        def _work():
            script = "\n".join([
                "import sys, time",
                "sys.path.insert(0, \"/home/radha_krishna/Projects/navya-linux/src\")",
                "import voice_auth as va",
                "print(\"STATUS:Downloading/loading WeSpeaker voiceprint model...\", flush=True)",
                "va.ensure_speaker_model()",
                "auth = va.VoiceAuthenticator()",
                "clips = []",
                "for i, phrase in enumerate(va.CALIBRATION_PROMPTS, 1):",
                "    print(f\"PROMPT:Speak [{i}/4] now (3.2s): {phrase}\", flush=True)",
                "    time.sleep(0.4)",
                "    clips.append(va.record_clip(3.2))",
                "ok, msg = auth.enroll_clips(clips)",
                "print(\"DONE:\" + msg, flush=True)",
            ])
            proc = subprocess.Popen([VENV_PY, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("STATUS:") or line.startswith("PROMPT:") or line.startswith("DONE:"):
                    GLib.idle_add(self.cal_prompt.set_text, line.split(":", 1)[1])
            proc.wait()
            GLib.idle_add(self.cal_btn.set_sensitive, True)
            self._refresh_voice()
        threading.Thread(target=_work, daemon=True).start()

    def _on_toggle_wake(self, _btn):
        def _work():
            svc = subprocess.run(["systemctl", "--user", "is-active", "navya-wake.service"], capture_output=True, text=True)
            if svc.stdout.strip() == "active":
                subprocess.run(["systemctl", "--user", "disable", "--now", "navya-wake.service"])
            else:
                subprocess.run(["systemctl", "--user", "enable", "--now", "navya-wake.service"])
            self._refresh_voice()
        threading.Thread(target=_work, daemon=True).start()


if __name__ == "__main__":
    NavyaControlApp().run(None)
