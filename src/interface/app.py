"""CustomTkinter dashboard for HandVision AI (dark theme, purple/blue/cyan accents)."""
from __future__ import annotations

import queue
import threading
import tkinter.messagebox as messagebox
import webbrowser

import customtkinter as ctk
from PIL import Image

from src.controls.drawing import PALETTE, THICKNESSES
from src.engine import HandVisionEngine, Mode
from src.training.collect_data import DatasetCollector
from src.utils import config

C = config
PREVIEW = (config.FRAME_W, config.FRAME_H)


def _hex(bgr) -> str:
    return "#{:02x}{:02x}{:02x}".format(bgr[2], bgr[1], bgr[0])


class HandVisionApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("HandVision AI")
        self.geometry("1320x820")
        self.minsize(1180, 760)
        self.configure(fg_color=C.BG)

        self._q: queue.Queue = queue.Queue()
        self.engine = HandVisionEngine(on_message=lambda m: self._q.put(("log", m)))
        self._training = False
        self._was_collecting = False
        self._blank = ctk.CTkImage(Image.new("RGB", PREVIEW, C.PANEL), size=PREVIEW)
        self._frame_img = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()
        self._refresh_counts()
        self._log("Welcome to HandVision AI. Press 'Start Tracking' to begin.")
        if not self.engine.classifier.loaded:
            self._log("No trained gesture model yet - using rule-based recognition. See the Dataset/Model tabs.")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._tick)

    # ------------------------------------------------------------------ layout
    def _card(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color=C.PANEL, corner_radius=14, **kw)

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self, fg_color=C.PANEL, corner_radius=0, width=340)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        ctk.CTkLabel(side, text="HandVision AI", font=ctk.CTkFont(size=26, weight="bold"),
                     text_color=C.CYAN).pack(anchor="w", padx=20, pady=(20, 0))
        ctk.CTkLabel(side, text="Real-time hand tracking & gesture control", text_color=C.MUTED,
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=20, pady=(0, 10))

        tabs = ctk.CTkTabview(side, fg_color=C.PANEL_ALT, segmented_button_selected_color=C.PURPLE,
                              segmented_button_selected_hover_color=C.BLUE,
                              segmented_button_unselected_color=C.PANEL, corner_radius=12)
        tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        for name in ("Control", "Draw", "Dataset", "Model"):
            tabs.add(name)
        self._tab_control(tabs.tab("Control"))
        self._tab_draw(tabs.tab("Draw"))
        self._tab_dataset(tabs.tab("Dataset"))
        self._tab_model(tabs.tab("Model"))

    def _btn(self, parent, text, cmd, color=None, **kw):
        return ctk.CTkButton(parent, text=text, command=cmd, fg_color=color or C.PURPLE,
                             hover_color=C.BLUE, corner_radius=10, height=34, **kw)

    def _tab_control(self, t) -> None:
        self.btn_start = self._btn(t, "Start Tracking", self._toggle_tracking)
        self.btn_start.pack(fill="x", padx=8, pady=(8, 10))
        self.sw_mouse = ctk.CTkSwitch(t, text="Mouse control", progress_color=C.CYAN,
                                      command=lambda: self._mode_switch(Mode.MOUSE))
        self.sw_draw = ctk.CTkSwitch(t, text="Drawing mode", progress_color=C.CYAN,
                                     command=lambda: self._mode_switch(Mode.DRAW))
        self.sw_sys = ctk.CTkSwitch(t, text="System control (volume, scroll, slides)", progress_color=C.PURPLE,
                                    command=lambda: self._mode_switch(Mode.SYSTEM))
        self._switches = {Mode.MOUSE: self.sw_mouse, Mode.DRAW: self.sw_draw, Mode.SYSTEM: self.sw_sys}
        for sw in self._switches.values():
            sw.pack(anchor="w", padx=12, pady=6)

        ctk.CTkLabel(t, text="Control hand", text_color=C.MUTED).pack(anchor="w", padx=12, pady=(12, 0))
        ctk.CTkOptionMenu(t, values=["Any", "Right", "Left"], fg_color=C.PANEL, button_color=C.PURPLE,
                          command=lambda v: setattr(self.engine, "control_hand", v)).pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(t, text="Recognizer", text_color=C.MUTED).pack(anchor="w", padx=12, pady=(8, 0))
        ctk.CTkOptionMenu(t, values=["Auto", "Rules", "Model"], fg_color=C.PANEL, button_color=C.PURPLE,
                          command=lambda v: setattr(self.engine, "recognizer", v)).pack(fill="x", padx=12, pady=4)
        self.lbl_thr = ctk.CTkLabel(t, text=f"Confidence threshold: {self.engine.classifier.threshold:.2f}",
                                    text_color=C.MUTED)
        self.lbl_thr.pack(anchor="w", padx=12, pady=(8, 0))
        thr = ctk.CTkSlider(t, from_=0.3, to=0.95, number_of_steps=65, progress_color=C.CYAN,
                            button_color=C.PURPLE, command=self._on_threshold)
        thr.set(self.engine.classifier.threshold)
        thr.pack(fill="x", padx=12, pady=4)
        self._btn(t, "Save snapshot", self._snapshot, C.BLUE).pack(fill="x", padx=12, pady=(14, 4))

    def _tab_draw(self, t) -> None:
        ctk.CTkLabel(t, text="Brush colour", text_color=C.MUTED).pack(anchor="w", padx=12, pady=(8, 4))
        row = ctk.CTkFrame(t, fg_color="transparent")
        row.pack(padx=8)
        for i, (name, bgr) in enumerate(PALETTE):
            ctk.CTkButton(row, text="", width=30, height=30, corner_radius=15, fg_color=_hex(bgr),
                          hover_color=_hex(bgr), command=lambda i=i: self.engine.canvas.set_color(i)
                          ).grid(row=0, column=i, padx=2)
        self.lbl_thick = ctk.CTkLabel(t, text=f"Brush thickness: {self.engine.canvas.thickness}", text_color=C.MUTED)
        self.lbl_thick.pack(anchor="w", padx=12, pady=(14, 0))
        s = ctk.CTkSlider(t, from_=1, to=30, number_of_steps=29, progress_color=C.CYAN, button_color=C.PURPLE,
                          command=self._on_thickness)
        s.set(self.engine.canvas.thickness)
        s.pack(fill="x", padx=12, pady=4)
        self._btn(t, "Clear canvas", self.engine.canvas.clear, C.BLUE).pack(fill="x", padx=12, pady=(12, 4))
        self._btn(t, "Save drawing as PNG", self._save_drawing).pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(t, justify="left", text_color=C.MUTED, wraplength=270, text=(
            "Gestures:\nPointing finger = draw\nPeace sign = pen up\nThree fingers = erase\n"
            "Rock sign = next colour\nFour fingers = next brush size\nOpen palm (hold 1.5 s) = clear")
        ).pack(anchor="w", padx=12, pady=12)

    def _tab_dataset(self, t) -> None:
        ctk.CTkLabel(t, text="Gesture label", text_color=C.MUTED).pack(anchor="w", padx=12, pady=(8, 0))
        self.cmb_gesture = ctk.CTkComboBox(t, values=config.GESTURES, fg_color=C.PANEL, button_color=C.PURPLE)
        self.cmb_gesture.set(config.GESTURES[0])
        self.cmb_gesture.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(t, text="Samples to record", text_color=C.MUTED).pack(anchor="w", padx=12, pady=(6, 0))
        self.ent_samples = ctk.CTkEntry(t, fg_color=C.PANEL)
        self.ent_samples.insert(0, "300")
        self.ent_samples.pack(fill="x", padx=12, pady=4)
        self.btn_collect = self._btn(t, "Start recording", self._toggle_collect)
        self.btn_collect.pack(fill="x", padx=12, pady=(8, 4))
        self.bar = ctk.CTkProgressBar(t, progress_color=C.CYAN)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=12, pady=6)
        ctk.CTkLabel(t, text="Stored samples", text_color=C.MUTED).pack(anchor="w", padx=12)
        self.txt_counts = ctk.CTkTextbox(t, height=170, fg_color=C.PANEL, text_color=C.TEXT)
        self.txt_counts.pack(fill="both", expand=True, padx=12, pady=(2, 8))

    def _tab_model(self, t) -> None:
        self.btn_train = self._btn(t, "Train model", self._train)
        self.btn_train.pack(fill="x", padx=12, pady=(10, 4))
        self._btn(t, "Reload model", self.engine.reload_model, C.BLUE).pack(fill="x", padx=12, pady=4)
        self._btn(t, "Open confusion matrix", self._open_cm, C.BLUE).pack(fill="x", padx=12, pady=4)
        self.lbl_metrics = ctk.CTkLabel(t, justify="left", anchor="w", text_color=C.TEXT, wraplength=270,
                                        text="No training run in this session.")
        self.lbl_metrics.pack(fill="x", padx=12, pady=12)

    def _build_main(self) -> None:
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)
        main.grid_columnconfigure(0, weight=1)
        cards = ctk.CTkFrame(main, fg_color="transparent")
        cards.grid(row=0, column=0, sticky="ew")
        self._vals = {}
        for i, (key, title, color) in enumerate([("status", "TRACKING", C.CYAN), ("gesture", "GESTURE", C.PURPLE),
                                                  ("mode", "MODE", C.BLUE), ("conf", "MODEL CONFIDENCE", C.CYAN),
                                                  ("fps", "FPS", C.PURPLE)]):
            cards.grid_columnconfigure(i, weight=1)
            card = self._card(cards)
            card.grid(row=0, column=i, padx=5, sticky="ew")
            ctk.CTkLabel(card, text=title, text_color=C.MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14, pady=(10, 0))
            lbl = ctk.CTkLabel(card, text="-", text_color=color, font=ctk.CTkFont(size=19, weight="bold"))
            lbl.pack(anchor="w", padx=14, pady=(0, 10))
            self._vals[key] = lbl

        pv = self._card(main)
        pv.grid(row=1, column=0, pady=12, sticky="n")
        self.preview = ctk.CTkLabel(pv, text="Camera off", image=self._blank, compound="center",
                                    text_color=C.MUTED, font=ctk.CTkFont(size=18))
        self.preview.pack(padx=8, pady=8)
        self.lbl_hands = ctk.CTkLabel(main, text="Hands: none", text_color=C.MUTED, anchor="w")
        self.lbl_hands.grid(row=2, column=0, sticky="ew", padx=6)
        self.log = ctk.CTkTextbox(main, height=130, fg_color=C.PANEL, text_color=C.TEXT, state="disabled")
        self.log.grid(row=3, column=0, sticky="ew", pady=(8, 0))

    # ------------------------------------------------------------------ actions
    def _log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _toggle_tracking(self) -> None:
        if self.engine.running:
            self.engine.stop()
        else:
            self.engine.start()

    def _mode_switch(self, mode: Mode) -> None:
        sw = self._switches[mode]
        if sw.get():
            if mode is Mode.SYSTEM and not messagebox.askokcancel(
                    "Enable system control",
                    "System control lets hand gestures change volume, scroll, press keys and change "
                    "brightness.\n\nMake sure the right window has focus. Enable it?"):
                sw.deselect()
                return
            for m, other in self._switches.items():
                if m is not mode:
                    other.deselect()
            self.engine.set_mode(mode)
        else:
            self.engine.set_mode(Mode.IDLE)

    def _on_threshold(self, v: float) -> None:
        self.engine.classifier.threshold = float(v)
        self.lbl_thr.configure(text=f"Confidence threshold: {v:.2f}")

    def _on_thickness(self, v: float) -> None:
        self.engine.canvas.set_thickness(int(v))
        self.lbl_thick.configure(text=f"Brush thickness: {int(v)}")

    def _save_drawing(self) -> None:
        try:
            self._log(f"Drawing saved: {self.engine.canvas.save()}")
        except Exception as exc:  # noqa: BLE001
            self._log(f"Could not save drawing: {exc}")

    def _snapshot(self) -> None:
        p = self.engine.save_snapshot()
        self._log(f"Snapshot saved: {p}" if p else "Start tracking first - nothing to capture")

    def _toggle_collect(self) -> None:
        if self.engine.get_state().get("collect"):
            self.engine.stop_collection()
            return
        try:
            n = int(self.ent_samples.get())
        except ValueError:
            self._log("Samples must be a whole number")
            return
        self.engine.start_collection(self.cmb_gesture.get(), n)

    def _refresh_counts(self) -> None:
        counts = DatasetCollector.counts()
        self.txt_counts.configure(state="normal")
        self.txt_counts.delete("1.0", "end")
        for g in sorted(set(counts) | set(config.GESTURES)):
            self.txt_counts.insert("end", f"{g:<18}{counts.get(g, 0):>6}\n")
        self.txt_counts.configure(state="disabled")

    def _train(self) -> None:
        if self._training:
            return
        self._training = True
        self.btn_train.configure(state="disabled", text="Training...")

        def work() -> None:
            from src.training.train_model import train
            try:
                m = train(progress=lambda s: self._q.put(("log", s)))
                self._q.put(("trained", m))
            except Exception as exc:  # noqa: BLE001
                self._q.put(("log", f"Training failed: {exc}"))
                self._q.put(("trained", None))

        threading.Thread(target=work, daemon=True).start()

    def _open_cm(self) -> None:
        if config.CONFUSION_MATRIX_PNG.exists():
            webbrowser.open(config.CONFUSION_MATRIX_PNG.as_uri())
        else:
            self._log("No confusion matrix yet - train a model first")

    # ------------------------------------------------------------------ polling loop
    def _tick(self) -> None:
        try:
            while True:
                kind, payload = self._q.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "trained":
                    self._training = False
                    self.btn_train.configure(state="normal", text="Train model")
                    if payload:
                        self.engine.reload_model()
                        cv = f"\nCV accuracy {payload['cv_accuracy']:.1%}" if payload["cv_accuracy"] else ""
                        self.lbl_metrics.configure(text=(
                            f"Accuracy {payload['accuracy']:.1%}\nPrecision {payload['precision']:.1%}\n"
                            f"Recall {payload['recall']:.1%}\nF1-score {payload['f1']:.1%}{cv}"))
        except queue.Empty:
            pass

        st = self.engine.get_state()
        running = st["running"]
        alive = self.engine.running
        if st["error"] and not alive:
            messagebox.showerror("Tracking error", st["error"])
            self.engine.clear_error()
        want = "Stop Tracking" if alive else "Start Tracking"
        if self.btn_start.cget("text") != want:
            self.btn_start.configure(text=want, fg_color="#DC2626" if alive else C.PURPLE)
        self._vals["status"].configure(text="ACTIVE" if running else "STOPPED")
        self._vals["gesture"].configure(text=st["gesture"] if running else "-")
        self._vals["mode"].configure(text=st["mode"])
        conf = st["confidence"]
        self._vals["conf"].configure(text=f"{conf:.0%}" if conf is not None else ("rules" if running and st["hands"] else "-"))
        self._vals["fps"].configure(text=f"{st['fps']:.0f}" if running else "-")
        self.lbl_hands.configure(text="Hands: " + (" | ".join(
            f"{h['label']} {h['score']:.0%} - {h['gesture']}" for h in st["hands"]) or "none"))

        if st["mode"] == Mode.IDLE.value:
            for sw in self._switches.values():
                if sw.get():
                    sw.deselect()

        col = st["collect"]
        if col:
            self.bar.set(col["count"] / max(col["target"], 1))
            self.btn_collect.configure(text="Stop recording", fg_color="#DC2626")
        elif self._was_collecting or running is False:
            self.btn_collect.configure(text="Start recording", fg_color=C.PURPLE)
            if self._was_collecting:
                self.bar.set(0)
                self._refresh_counts()
        self._was_collecting = bool(col)

        frame = self.engine.get_frame()
        if running and frame is not None:
            img = Image.fromarray(frame)
            self._frame_img = ctk.CTkImage(img, size=(img.width, img.height))
            self.preview.configure(image=self._frame_img, text="")
        elif not running:
            self.preview.configure(image=self._blank, text="Camera off")
        self.after(30, self._tick)

    def _on_close(self) -> None:
        self.engine.stop()
        self.destroy()


def run() -> None:
    HandVisionApp().mainloop()
