"""
Chord Trainer + live model scoring.

Shows WHEN to play WHICH chord (same seed = same order/timing for every
guitar), optionally listens to the guitar, runs your model in real time
(see my_model.py) and scores it against the schedule.

Install:  pip install numpy sounddevice
Run:      python chord_trainer.py

Scoring rule: a prediction only counts if its WHOLE audio window lies inside
the "stable" part of a slot (after the transition, before the chord ends).
So WINDOW_S in my_model.py must be <= seconds per chord - transition.

Outputs go to ./chord_runs/ (relative to where you launch the script):
  <name>_schedule.csv     ground-truth timeline
  <name>_predictions.csv  every model prediction + whether it was valid/correct
  <name>_slots.csv        per-chord-slot result (votes, majority, accuracy)
  <name>_summary.txt      overall / per-chord accuracy + confusion matrix
"""

import csv
import os
import random
import threading
import time
import tkinter as tk
from collections import Counter, defaultdict
from datetime import datetime
from tkinter import ttk, messagebox

try:
    import numpy as np
    import sounddevice as sd
except ImportError:
    np = sd = None

try:
    import my_model
except Exception as exc:  # noqa: BLE001
    my_model = None
    MODEL_IMPORT_ERROR = exc
else:
    MODEL_IMPORT_ERROR = None

DEFAULT_CHORDS = "C, D, E, G, A, Am, Dm, Em, F"


def build_sequence(chords, rounds, seed):
    """Deterministic chord order: each round is a shuffle of all chords,
    with no chord repeated back-to-back across round boundaries."""
    rng = random.Random(seed)
    seq = []
    for _ in range(rounds):
        block = chords[:]
        rng.shuffle(block)
        if seq and len(chords) > 1 and block[0] == seq[-1]:
            block[0], block[-1] = block[-1], block[0]
        seq.extend(block)
    return seq


def list_input_devices():
    if sd is None:
        return ["default"]
    out = ["default"]
    try:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                out.append(f"{i}: {d['name']}")
    except Exception:  # noqa: BLE001
        pass
    return out


class ChordTrainer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Chord Trainer")
        self.geometry("800x760")
        self.minsize(700, 700)

        self.running = False
        self.seq = []
        self.t0 = 0.0
        self.t0_epoch = 0.0
        self.dur = 4.0
        self.trans = 1.0
        self.last_idx = -1
        self.guitar = ""
        self.seed = 0

        # model / audio state
        self.model = None
        self.use_model = False
        self.stream = None
        self.pred_thread = None
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()
        self.buf = None
        self.preds = []          # (t_start_epoch, t_end_epoch, label, conf)
        self.model_error = None
        self.sr = 22050
        self.win = 1.0
        self.hop = 0.25

        self._build_ui()

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        cfg = ttk.LabelFrame(self, text="Setup", padding=10)
        cfg.pack(fill="x", padx=12, pady=(12, 6))

        self.v_guitar = tk.StringVar(value="Guitar 1")
        self.v_chords = tk.StringVar(value=DEFAULT_CHORDS)
        self.v_rounds = tk.IntVar(value=3)
        self.v_dur = tk.DoubleVar(value=4.0)
        self.v_trans = tk.DoubleVar(value=1.0)
        self.v_countin = tk.IntVar(value=5)
        self.v_seed = tk.IntVar(value=42)
        self.v_beep = tk.BooleanVar(value=True)
        self.v_model = tk.BooleanVar(value=False)
        self.v_device = tk.StringVar(value="default")

        for r, (label, var, w) in enumerate([
            ("Guitar name", self.v_guitar, 22),
            ("Chords (comma separated)", self.v_chords, 44),
        ]):
            ttk.Label(cfg, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(cfg, textvariable=var, width=w).grid(
                row=r, column=1, columnspan=5, sticky="we", padx=6, pady=2)

        small = [
            ("Rounds", self.v_rounds), ("Sec / chord", self.v_dur),
            ("Transition (s)", self.v_trans), ("Count-in (s)", self.v_countin),
            ("Seed", self.v_seed),
        ]
        for i, (label, var) in enumerate(small):
            col = (i % 3) * 2
            row = 2 + i // 3
            ttk.Label(cfg, text=label).grid(row=row, column=col, sticky="w", pady=2)
            ttk.Spinbox(cfg, textvariable=var, width=8, from_=0, to=9999,
                        increment=1 if label in ("Rounds", "Count-in (s)", "Seed") else 0.5
                        ).grid(row=row, column=col + 1, sticky="w", padx=6, pady=2)
        ttk.Checkbutton(cfg, text="Beep on chord change", variable=self.v_beep
                        ).grid(row=3, column=4, columnspan=2, sticky="w")

        ttk.Checkbutton(cfg, text="Run my model live (mic / audio input)",
                        variable=self.v_model).grid(row=4, column=0, columnspan=2,
                                                    sticky="w", pady=(6, 0))
        ttk.Label(cfg, text="Input device").grid(row=4, column=2, sticky="e", pady=(6, 0))
        ttk.Combobox(cfg, textvariable=self.v_device, values=list_input_devices(),
                     width=32, state="readonly").grid(row=4, column=3, columnspan=3,
                                                      sticky="we", padx=6, pady=(6, 0))
        cfg.columnconfigure(5, weight=1)

        self.lbl_status = ttk.Label(self, text="Ready", font=("Helvetica", 14))
        self.lbl_status.pack(pady=(10, 0))

        self.lbl_chord = tk.Label(self, text="-", font=("Helvetica", 130, "bold"),
                                  fg="#1a1a1a", bg=self.cget("bg"))
        self.lbl_chord.pack(expand=True, fill="both")

        self.lbl_next = ttk.Label(self, text="", font=("Helvetica", 20))
        self.lbl_next.pack()

        self.lbl_pred = tk.Label(self, text="", font=("Helvetica", 22, "bold"),
                                 bg=self.cget("bg"))
        self.lbl_pred.pack(pady=(6, 0))
        self.lbl_acc = ttk.Label(self, text="", font=("Helvetica", 14))
        self.lbl_acc.pack()

        self.lbl_time = ttk.Label(self, text="", font=("Helvetica", 14))
        self.lbl_time.pack(pady=(4, 0))

        self.bar_slot = ttk.Progressbar(self, maximum=1.0)
        self.bar_slot.pack(fill="x", padx=40, pady=(8, 2))
        self.bar_total = ttk.Progressbar(self, maximum=1.0)
        self.bar_total.pack(fill="x", padx=40, pady=(2, 8))

        btns = ttk.Frame(self)
        btns.pack(pady=(0, 14))
        self.btn_start = ttk.Button(btns, text="Start", command=self.start)
        self.btn_start.pack(side="left", padx=6)
        self.btn_stop = ttk.Button(btns, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)

        self.bind("<space>", lambda e: self.stop() if self.running else self.start())

    # ------------------------------------------------------- control
    def start(self):
        try:
            chords = [c.strip() for c in self.v_chords.get().split(",") if c.strip()]
            rounds = int(self.v_rounds.get())
            self.dur = float(self.v_dur.get())
            self.trans = float(self.v_trans.get())
            countin = int(self.v_countin.get())
            self.seed = int(self.v_seed.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid input", "Check the numeric fields.")
            return
        if not chords or rounds < 1 or self.dur <= 0 or self.trans < 0 or self.trans >= self.dur:
            messagebox.showerror("Invalid input",
                                 "Need at least one chord, 1+ round, and 0 <= transition < sec/chord.")
            return

        self.use_model = self.v_model.get()
        if self.use_model and not self._start_model():
            return

        self.guitar = self.v_guitar.get().strip() or "guitar"
        self.seq = build_sequence(chords, rounds, self.seed)
        now = time.perf_counter()
        self.t0 = now + countin
        self.t0_epoch = time.time() + countin
        self.last_idx = -1
        self.preds = []
        self.model_error = None
        self.lbl_pred.config(text="", fg="#1a1a1a")
        self.lbl_acc.config(text="")
        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._tick()

    def stop(self, finished=False):
        if not self.running:
            return
        self.running = False
        elapsed = time.perf_counter() - self.t0
        self._stop_model()
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.lbl_chord.config(text="Done" if finished else "-", fg="#1a1a1a")
        self.lbl_next.config(text="")

        base = self._base_path()
        self._save_schedule(base + "_schedule.csv")
        msg = f"{'Finished' if finished else 'Stopped'} - saved in {os.path.dirname(base)}/"
        if self.use_model:
            n_done = len(self.seq) if finished else max(0, min(len(self.seq), int(elapsed // self.dur)))
            summary = self._save_results(base, n_done)
            msg += f"  |  {summary}"
        if self.model_error:
            msg += f"  |  MODEL ERROR: {self.model_error}"
        self.lbl_status.config(text=msg)

    # ------------------------------------------------------- model
    def _start_model(self):
        if np is None or sd is None:
            messagebox.showerror("Missing packages", "Run:  pip install numpy sounddevice")
            return False
        if my_model is None:
            messagebox.showerror("my_model.py", f"Could not import my_model.py:\n{MODEL_IMPORT_ERROR}")
            return False
        self.sr = int(my_model.SAMPLE_RATE)
        self.win = float(my_model.WINDOW_S)
        self.hop = float(my_model.HOP_S)
        if self.win > self.dur - self.trans:
            messagebox.showerror(
                "Window too long",
                f"WINDOW_S ({self.win}s) must be <= sec/chord - transition "
                f"({self.dur - self.trans:.2f}s), or no prediction can fit in the stable part.")
            return False
        try:
            self.model = my_model.load_model()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("load_model() failed", str(exc))
            return False

        dev_txt = self.v_device.get()
        device = None if dev_txt == "default" else int(dev_txt.split(":")[0])
        size = int(self.sr * self.win)
        self.buf = np.zeros(size, dtype="float32")

        def cb(indata, frames, t, status):
            mono = indata[:, 0] if indata.ndim > 1 else indata
            with self.lock:
                self.buf = np.concatenate((self.buf, mono.astype("float32")))[-size:]

        try:
            self.stream = sd.InputStream(samplerate=self.sr, channels=1, device=device,
                                         dtype="float32", callback=cb)
            self.stream.start()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Audio input failed", str(exc))
            self.stream = None
            return False

        self.stop_evt.clear()
        self.pred_thread = threading.Thread(target=self._predict_loop, daemon=True)
        self.pred_thread.start()
        return True

    def _stop_model(self):
        self.stop_evt.set()
        if self.pred_thread:
            self.pred_thread.join(timeout=2)
            self.pred_thread = None
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def _predict_loop(self):
        nxt = time.perf_counter() + self.win  # let the buffer fill first
        while not self.stop_evt.is_set():
            if self.stop_evt.wait(max(0.0, nxt - time.perf_counter())):
                break
            nxt += self.hop
            with self.lock:
                audio = self.buf.copy()
            t_end = time.time()
            try:
                out = my_model.predict(self.model, audio, self.sr)
            except Exception as exc:  # noqa: BLE001
                self.model_error = f"{type(exc).__name__}: {exc}"
                self.stop_evt.set()
                break
            label, conf = (out if isinstance(out, (tuple, list)) else (out, None))
            with self.lock:
                self.preds.append((t_end - self.win, t_end, str(label).strip(), conf))

    # ------------------------------------------------------- scoring
    def _assign_preds(self):
        """Return per-slot lists of (label, conf) for VALID predictions only
        (whole audio window inside the stable part of the slot)."""
        with self.lock:
            preds = list(self.preds)
        slots = [[] for _ in self.seq]
        for ts, te, lab, conf in preds:
            rel_end = te - self.t0_epoch
            rel_start = ts - self.t0_epoch
            if rel_end <= 0:
                continue
            i = int((rel_end - 1e-9) // self.dur)
            if i >= len(self.seq):
                continue
            s = i * self.dur
            if rel_start >= s + self.trans - 1e-9 and rel_end <= s + self.dur + 1e-9:
                slots[i].append((lab, conf))
        return slots

    def _live_accuracy(self):
        slots = self._assign_preds()
        total = sum(len(s) for s in slots)
        correct = sum(1 for i, s in enumerate(slots) for lab, _ in s if lab == self.seq[i])
        return correct, total

    def _save_results(self, base, n_done):
        slots = self._assign_preds()[:n_done]
        expected = self.seq[:n_done]

        # predictions log
        with self.lock:
            preds = list(self.preds)
        with open(base + "_predictions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["window_start_epoch", "window_end_epoch", "window_end_s", "pred",
                        "confidence", "slot_index", "expected", "valid", "correct"])
            for ts, te, lab, conf in preds:
                rel_end = te - self.t0_epoch
                rel_start = ts - self.t0_epoch
                i = int((rel_end - 1e-9) // self.dur) if rel_end > 0 else -1
                if 0 <= i < len(self.seq):
                    s = i * self.dur
                    valid = rel_start >= s + self.trans - 1e-9 and rel_end <= s + self.dur + 1e-9
                    exp = self.seq[i]
                else:
                    valid, exp = False, ""
                w.writerow([f"{ts:.3f}", f"{te:.3f}", f"{rel_end:.3f}", lab,
                            "" if conf is None else f"{conf:.4f}", i, exp,
                            int(valid), int(valid and lab == exp)])

        # per-slot results
        slot_correct = 0
        confusion = defaultdict(Counter)
        per_chord = defaultdict(lambda: [0, 0])  # chord -> [correct_preds, total_preds]
        n_pred_total = n_pred_correct = 0
        with open(base + "_slots.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "expected", "n_valid_preds", "n_correct", "majority_pred",
                        "majority_correct", "mean_confidence"])
            for i, (exp, s) in enumerate(zip(expected, slots)):
                labs = [l for l, _ in s]
                confs = [c for _, c in s if c is not None]
                nc = sum(1 for l in labs if l == exp)
                maj = Counter(labs).most_common(1)[0][0] if labs else ""
                ok = int(maj == exp)
                slot_correct += ok
                for l in labs:
                    confusion[exp][l] += 1
                per_chord[exp][0] += nc
                per_chord[exp][1] += len(labs)
                n_pred_total += len(labs)
                n_pred_correct += nc
                w.writerow([i, exp, len(labs), nc, maj, ok,
                            f"{sum(confs) / len(confs):.4f}" if confs else ""])

        pred_acc = n_pred_correct / n_pred_total if n_pred_total else 0.0
        slot_acc = slot_correct / n_done if n_done else 0.0

        labels = sorted({c for c in expected} | {l for row in confusion.values() for l in row})
        with open(base + "_summary.txt", "w") as f:
            f.write(f"Guitar: {self.guitar}\nSeed: {self.seed}\n"
                    f"Slots scored: {n_done}  ({self.dur}s each, {self.trans}s transition, "
                    f"window {self.win}s, hop {self.hop}s)\n\n")
            f.write(f"Per-prediction accuracy: {pred_acc:.1%}  ({n_pred_correct}/{n_pred_total})\n")
            f.write(f"Per-slot (majority vote) accuracy: {slot_acc:.1%}  ({slot_correct}/{n_done}; "
                    f"slots with no valid prediction count as wrong)\n\nPer-chord (per-prediction):\n")
            for c in sorted(per_chord):
                ok, tot = per_chord[c]
                f.write(f"  {c:>4}: {ok / tot:.1%}  ({ok}/{tot})\n" if tot else f"  {c:>4}: n/a\n")
            f.write("\nConfusion matrix (rows = expected, columns = predicted):\n")
            f.write("      " + "".join(f"{l:>6}" for l in labels) + "\n")
            for e in labels:
                f.write(f"{e:>6}" + "".join(f"{confusion[e][l]:>6}" for l in labels) + "\n")

        return f"per-prediction acc {pred_acc:.1%} | per-slot acc {slot_acc:.1%}"

    # --------------------------------------------------------- loop
    def _tick(self):
        if not self.running:
            return
        if self.model_error:
            self.stop()
            return
        t = time.perf_counter() - self.t0
        total = len(self.seq) * self.dur

        if t < 0:
            self.lbl_status.config(text=f"Get ready... starting in {-t:0.1f}s")
            self.lbl_chord.config(text=self.seq[0], fg="#888888")
            self.lbl_next.config(text="")
            self.lbl_time.config(text="")
        elif t >= total:
            self.stop(finished=True)
            return
        else:
            idx = int(t // self.dur)
            in_slot = t - idx * self.dur
            if idx != self.last_idx:
                self.last_idx = idx
                if self.v_beep.get():
                    self.bell()
            in_transition = in_slot < self.trans
            self.lbl_status.config(
                text=f"{self.guitar}  |  chord {idx + 1}/{len(self.seq)}  |  "
                     + ("CHANGE - move your fingers" if in_transition else "HOLD / STRUM"))
            self.lbl_chord.config(text=self.seq[idx],
                                  fg="#d97706" if in_transition else "#15803d")
            nxt = self.seq[idx + 1] if idx + 1 < len(self.seq) else "end"
            self.lbl_next.config(text=f"Next: {nxt}")
            self.lbl_time.config(text=f"{self.dur - in_slot:0.1f}s left  |  elapsed {t:0.1f}s / {total:0.0f}s")
            self.bar_slot["value"] = in_slot / self.dur
            self.bar_total["value"] = t / total

            if self.use_model:
                self._update_live(idx, in_slot)

        self.after(20, self._tick)

    def _update_live(self, idx, in_slot):
        with self.lock:
            last = self.preds[-1] if self.preds else None
        if last:
            ts, te, lab, conf = last
            rel_start = ts - self.t0_epoch
            s = idx * self.dur
            valid = rel_start >= s + self.trans and (te - self.t0_epoch) <= s + self.dur
            conf_txt = f" ({conf:.0%})" if conf else ""
            if valid:
                ok = lab == self.seq[idx]
                self.lbl_pred.config(text=f"Model hears: {lab}{conf_txt}  {'✓' if ok else '✗'}",
                                     fg="#15803d" if ok else "#b91c1c")
            else:
                self.lbl_pred.config(text=f"Model hears: {lab}{conf_txt}", fg="#666666")
        correct, total = self._live_accuracy()
        if total:
            self.lbl_acc.config(text=f"Running accuracy: {correct / total:.1%}  ({correct}/{total} valid predictions)")

    # --------------------------------------------------------- save
    def _base_path(self):
        os.makedirs("chord_runs", exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.guitar)
        return os.path.join("chord_runs", f"{safe}_seed{self.seed}_{stamp}")

    def _save_schedule(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["guitar", "seed", "index", "chord", "slot_start_s", "stable_start_s",
                        "slot_end_s", "slot_start_epoch", "stable_start_epoch", "slot_end_epoch"])
            for i, chord in enumerate(self.seq):
                s = i * self.dur
                st = s + self.trans
                e = s + self.dur
                w.writerow([self.guitar, self.seed, i, chord,
                            f"{s:.3f}", f"{st:.3f}", f"{e:.3f}",
                            f"{self.t0_epoch + s:.3f}", f"{self.t0_epoch + st:.3f}",
                            f"{self.t0_epoch + e:.3f}"])


if __name__ == "__main__":
    ChordTrainer().mainloop()