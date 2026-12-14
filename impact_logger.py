"""
Live force logger for a drop-weight impact test rig.

Reads a PCB Piezotronics 208C03 ICP force sensor through a 485B39 USB signal
conditioner (which appears to the PC as a sound card), shows the force trace
live, detects each impact automatically and saves the data to CSV.

Usage:
    python impact_logger.py                 # real hardware
    python impact_logger.py --simulate      # no hardware: synthetic impacts
    python impact_logger.py --help          # all options

Each saved test produces two files:
    <name>_<timestamp>.csv          every sample (time, raw, voltage, force)
    <name>_<timestamp>_impacts.csv  one row per detected impact
"""

import argparse
import csv
import queue
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QVBoxLayout, QWidget)
from scipy.signal import lfilter, lfilter_zi

LBF_TO_N = 4.44822


# ============================================================
# SETTINGS (all can be overridden on the command line)
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Live force logger for the impact test rig.")
    p.add_argument("--simulate", action="store_true",
                   help="run without hardware, using synthetic ball-drop impacts")
    p.add_argument("--channel", type=int, default=0, help="0 = CH1, 1 = CH2 on the 485B39")
    p.add_argument("--sample-rate", type=int, default=48000, help="Hz")
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--window", type=float, default=5.0, help="seconds shown on the live plot")
    p.add_argument("--full-scale-volts", type=float, default=10.0,
                   help="volts that correspond to a full-scale (1.0) sample from the 485B39")
    p.add_argument("--sensitivity", type=float, default=10.0,
                   help="sensor sensitivity in mV/lbf; use the value on your 208C03 calibration certificate")
    p.add_argument("--invert", action="store_true", help="flip the sign if the trace is upside down")
    p.add_argument("--display-cutoff", type=float, default=2000.0,
                   help="low-pass cutoff (Hz) for the displayed trace only; 0 turns it off. "
                        "Peaks are always measured on the unfiltered signal")
    p.add_argument("--threshold", type=float, default=20.0,
                   help="force (N) that starts an impact")
    p.add_argument("--run-seconds", type=float, default=0.0,
                   help="start tracing and saving straight away, then quit after this many seconds "
                        "(for unattended runs and testing)")
    p.add_argument("--name", default="force_test", help="test name used in the file names")
    return p.parse_args(argv)


# ============================================================
# SIGNAL PROCESSING (no GUI or hardware code, so it can be tested on its own)
# ============================================================

class ImpactDetector:
    """
    Finds impacts in a stream of force samples.

    An impact starts when force rises above `threshold` and ends when it falls
    below half of it (hysteresis stops noise re-triggering on the falling edge).
    For each impact it reports the peak force, the time of the peak, how long
    the force stayed above the threshold, and the impulse (area under the force
    curve while above the threshold).
    """

    def __init__(self, threshold_n, sample_rate):
        self.on = threshold_n
        self.off = threshold_n / 2.0
        self.dt = 1.0 / sample_rate
        self.active = False
        self.impacts = []
        self._reset_event()

    def _reset_event(self):
        self.peak = 0.0
        self.peak_t = 0.0
        self.start_t = 0.0
        self.impulse = 0.0

    def process(self, t, f):
        """Feed a block of samples; returns a list of impacts completed in this block."""
        done = []
        above_on = f > self.on
        below_off = f < self.off
        i, n = 0, len(f)
        while i < n:
            if not self.active:
                hits = np.flatnonzero(above_on[i:])
                if hits.size == 0:
                    break
                i += hits[0]
                self.active = True
                self._reset_event()
                self.start_t = t[i]
            ends = np.flatnonzero(below_off[i:])
            j = n if ends.size == 0 else i + ends[0]
            seg = f[i:j]
            if seg.size:
                k = int(np.argmax(seg))
                if seg[k] > self.peak:
                    self.peak, self.peak_t = float(seg[k]), float(t[i + k])
                self.impulse += float(np.sum(seg)) * self.dt
            if ends.size == 0:
                break
            impact = {
                "impact": len(self.impacts) + 1,
                "peak_time_s": self.peak_t,
                "peak_force_N": self.peak,
                "duration_ms": (t[j] - self.start_t) * 1e3,
                "impulse_Ns": self.impulse,
            }
            self.impacts.append(impact)
            done.append(impact)
            self.active = False
            i = j
        return done


class SignalChain:
    """Converts raw 485B39 samples into zeroed force, plus a filtered copy for display."""

    def __init__(self, args):
        self.sr = args.sample_rate
        self.full_scale = args.full_scale_volts
        # mV/lbf -> N per volt
        self.n_per_v = 1.0 / (args.sensitivity / 1000.0 / LBF_TO_N)
        self.sign = -1.0 if args.invert else 1.0
        self.cutoff = args.display_cutoff
        if self.cutoff > 0:
            # first-order low-pass (same response as the original RC filter), run as one vectorised call
            dt = 1.0 / self.sr
            rc = 1.0 / (2 * np.pi * self.cutoff)
            a = dt / (rc + dt)
            self.b, self.a = np.array([a]), np.array([1.0, a - 1.0])
        self.reset()

    def reset(self):
        self.baseline = None
        self.zi = None
        self.samples = 0

    def process(self, raw):
        volts = raw * self.full_scale
        if self.baseline is None:
            # median is not thrown off if the very first block happens to contain an impact
            self.baseline = float(np.median(volts))
        v0 = volts - self.baseline
        force = self.sign * v0 * self.n_per_v
        if self.cutoff > 0:
            if self.zi is None:
                self.zi = lfilter_zi(self.b, self.a) * force[0]
            shown, self.zi = lfilter(self.b, self.a, force, zi=self.zi)
        else:
            shown = force
        t = (np.arange(len(raw)) + self.samples) / self.sr
        self.samples += len(raw)
        return t, v0, force, shown


# ============================================================
# INPUT SOURCES
# ============================================================

def find_485b39_device(sd):
    """Finds the 485B39. Prefers WASAPI, then DirectSound, then MME (WDM-KS caused errors)."""
    devices = sd.query_devices()
    for backend in ("Windows WASAPI", "Windows DirectSound", "MME"):
        for i, d in enumerate(devices):
            api = sd.query_hostapis(d["hostapi"])["name"]
            if "485B39" in d["name"] and d["max_input_channels"] > 0 and backend in api:
                print(f"Found 485B39 at device index {i}: {d['name']} [{api}]")
                return i, d["max_input_channels"]
    print("\nAvailable input devices:")
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            print(f"{i}: {d['name']} [{sd.query_hostapis(d['hostapi'])['name']}]")
    raise RuntimeError("Could not find a usable 485B39 input device.")


class SimulatedInput:
    """
    Stands in for the 485B39 when testing without hardware. Produces a small DC
    offset, sensor noise and a ball drop every 1.5 s: a half-sine impact
    followed by two smaller bounces, like a steel ball on a stiff sample.
    """

    def __init__(self, args, callback, seed=1):
        self.args, self.callback = args, callback
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.truth = []          # (time, peak N) of every impact generated, for checking
        self._stop = threading.Event()
        self._thread = None
        n_per_v = 1.0 / (args.sensitivity / 1000.0 / LBF_TO_N)
        self.n_to_units = 1.0 / (n_per_v * args.full_scale_volts)
        self.channels = max(2, args.channel + 1)

    def _block(self, frames):
        sr = self.args.sample_rate
        t = (np.arange(frames) + self.n) / sr
        force = self.rng.normal(0.0, 0.8, frames)
        for k in range(int(t[0] // 1.5), int(t[-1] // 1.5) + 1):
            t0 = 0.4 + 1.5 * k
            if k >= len(self.truth):
                peak = float(self.rng.uniform(150, 450))
                self.truth.append((t0, peak))
            peak = self.truth[k][1]
            for dt0, scale in ((0.0, 1.0), (0.09, 0.35), (0.15, 0.12)):
                dur = 0.3e-3
                tau = t - (t0 + dt0)
                inside = (tau >= 0) & (tau < dur)
                force[inside] += peak * scale * np.sin(np.pi * tau[inside] / dur)
        self.n += frames
        data = np.zeros((frames, self.channels), dtype=np.float32)
        data[:, self.args.channel] = 0.002 + force * self.n_to_units
        return data

    def _run(self):
        frames = self.args.block_size
        period = frames / self.args.sample_rate
        next_t = time.perf_counter()
        while not self._stop.is_set():
            self.callback(self._block(frames), frames, None, None)
            next_t += period
            time.sleep(max(0.0, next_t - time.perf_counter()))

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def close(self):
        pass


# ============================================================
# CSV WRITER (runs on its own thread, so disk writes never stall the audio callback)
# ============================================================

class CsvRecorder:
    def __init__(self):
        self.q = queue.Queue()
        self.saving = False
        self.filename = None
        self._thread = None

    def start(self, name, args):
        if self.saving:
            return False
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cutoff = f"{args.display_cutoff:.0f}Hz" if args.display_cutoff > 0 else "off"
        self.filename = f"{name}_208C03_485B39_{stamp}.csv"
        self.impacts_filename = self.filename.replace(".csv", "_impacts.csv")
        self._f = open(self.filename, "w", newline="")
        self._w = csv.writer(self._f)
        # settings as comment lines, so every data row has the same five columns
        # (read with pandas.read_csv(path, comment="#"))
        for line in (f"sample_rate_Hz={args.sample_rate}",
                     f"sensitivity_mV_per_lbf={args.sensitivity}",
                     f"full_scale_V={args.full_scale_volts}",
                     f"display_low_pass={cutoff}",
                     f"started={datetime.now().isoformat(timespec='seconds')}"):
            self._f.write(f"# {line}\n")
        self._w.writerow(["time_s", "raw_daq_units", "voltage_zeroed_V", "force_N", "force_display_N"])
        self._impacts = []
        self.saving = True
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()
        return True

    def put(self, *cols):
        if self.saving:
            self.q.put(cols)

    def add_impact(self, impact):
        if self.saving:
            self._impacts.append(impact)

    def _drain(self):
        while self.saving or not self.q.empty():
            try:
                cols = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            self._w.writerows(zip(*cols))

    def stop(self):
        if not self.saving:
            return None
        self.saving = False
        self._thread.join()
        self._f.close()
        with open(self.impacts_filename, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["impact", "peak_time_s", "peak_force_N",
                                              "duration_ms", "impulse_Ns"])
            w.writeheader()
            for row in self._impacts:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        return self.filename


# ============================================================
# APPLICATION
# ============================================================

class ImpactLogger:
    def __init__(self, args):
        self.args = args
        self.chain = SignalChain(args)
        self.detector = ImpactDetector(args.threshold, args.sample_rate)
        self.recorder = CsvRecorder()
        self.lock = threading.Lock()
        n = int(args.window * args.sample_rate)
        self.t_buf = np.zeros(n)
        self.f_buf = np.zeros(n)
        self.filled = 0
        self.tracing = False
        self.latest = self.peak = self.minimum = 0.0
        self.last_impact = None
        self.n_impacts = 0

    # ---- audio thread ----
    def callback(self, indata, frames, time_info, status):
        if status:
            print(status)
        if not self.tracing:
            return
        raw = indata[:, self.args.channel].astype(np.float64)
        t, v0, force, shown = self.chain.process(raw)
        impacts = self.detector.process(t, force)
        with self.lock:
            k = len(t)
            self.t_buf = np.roll(self.t_buf, -k); self.t_buf[-k:] = t
            self.f_buf = np.roll(self.f_buf, -k); self.f_buf[-k:] = shown
            self.filled = min(self.filled + k, len(self.t_buf))
            self.latest = float(shown[-1])
            self.peak = max(self.peak, float(force.max()))
            self.minimum = min(self.minimum, float(force.min()))
            for imp in impacts:
                self.last_impact = imp
                self.n_impacts += 1
        for imp in impacts:
            self.recorder.add_impact(imp)
        self.recorder.put(t, raw, v0, force, shown)

    # ---- controls ----
    def start_trace(self):
        self.tracing = True

    def stop_trace(self):
        self.tracing = False

    def reset(self):
        with self.lock:
            self.chain.reset()
            self.detector = ImpactDetector(self.args.threshold, self.args.sample_rate)
            self.filled = 0
            self.latest = self.peak = self.minimum = 0.0
            self.last_impact = None
            self.n_impacts = 0

    def snapshot(self):
        with self.lock:
            n = self.filled
            return (self.t_buf[-n:].copy(), self.f_buf[-n:].copy(), self.latest,
                    self.peak, self.minimum, self.last_impact, self.n_impacts)


def clean_filename(name):
    name = name.strip() or "force_test"
    for ch in '<>:"/\\|?* ':
        name = name.replace(ch, "_")
    return name


def build_window(logger, args):
    window = QWidget()
    window.setWindowTitle("Impact test rig: PCB 208C03 + 485B39" + ("  [SIMULATED]" if args.simulate else ""))
    layout = QVBoxLayout(window)

    force_label = QLabel("Force: 0.00 N"); force_label.setStyleSheet("font-size: 32px; font-weight: bold;")
    stats_label = QLabel(); stats_label.setStyleSheet("font-size: 18px;")
    impact_label = QLabel("Last impact: none yet"); impact_label.setStyleSheet("font-size: 18px;")
    trace_label = QLabel("Trace: stopped")
    save_label = QLabel("CSV: not saving")
    cutoff = f"{args.display_cutoff:.0f} Hz" if args.display_cutoff > 0 else "off"
    info_label = QLabel(f"Display low-pass: {cutoff}    Impact threshold: {args.threshold:.0f} N    "
                        f"Peaks measured on the unfiltered signal")
    name_box = QLineEdit(args.name); name_box.setPlaceholderText("Test name, e.g. laminate_A_400mm")

    plot = pg.PlotWidget()
    plot.setBackground("w")
    plot.setLabel("left", "Force", units="N")
    plot.setLabel("bottom", "Time", units="s")
    plot.showGrid(x=True, y=True)
    plot.setDownsampling(auto=True, mode="peak")   # keeps short impact spikes visible when zoomed out
    plot.setClipToView(True)
    curve = plot.plot([], [], pen=pg.mkPen(width=2))

    buttons = {}
    button_rows = []
    for row in ([("Start Trace", logger.start_trace), ("Stop Trace", logger.stop_trace),
                 ("Reset zero / clear trace", logger.reset)],
                [("Start Save CSV", None), ("Stop Save CSV", None)]):
        h = QHBoxLayout()
        for text, fn in row:
            b = QPushButton(text)
            buttons[text] = b
            h.addWidget(b)
            if fn:
                b.clicked.connect(fn)
        button_rows.append(h)

    def start_save():
        if logger.recorder.start(clean_filename(name_box.text()), args):
            save_label.setText(f"CSV: saving to {logger.recorder.filename}")

    def stop_save():
        f = logger.recorder.stop()
        if f:
            save_label.setText(f"CSV: saved {f} (+ impacts summary)")
            print(f"Saved {f} and {logger.recorder.impacts_filename}")

    buttons["Start Save CSV"].clicked.connect(start_save)
    buttons["Stop Save CSV"].clicked.connect(stop_save)
    buttons["Start Trace"].clicked.connect(lambda: trace_label.setText("Trace: running"))
    buttons["Stop Trace"].clicked.connect(lambda: trace_label.setText("Trace: stopped"))
    buttons["Reset zero / clear trace"].clicked.connect(lambda: trace_label.setText("Trace: zero reset, trace cleared"))

    for w in (force_label, stats_label, impact_label, trace_label, save_label, info_label, name_box, plot):
        layout.addWidget(w)
    for h in button_rows:
        layout.addLayout(h)
    window.resize(1050, 720)

    def update():
        t, f, latest, peak, minimum, last, count = logger.snapshot()
        force_label.setText(f"Force: {latest:.2f} N")
        stats_label.setText(f"Peak: {peak:.1f} N    Min: {minimum:.1f} N    Impacts: {count}")
        if last:
            impact_label.setText(f"Last impact: {last['peak_force_N']:.1f} N peak, "
                                 f"{last['duration_ms']:.2f} ms, {last['impulse_Ns'] * 1000:.2f} mN·s")
        if len(t) == 0:
            return
        curve.setData(t, f)
        plot.setXRange(max(0.0, t[-1] - args.window), max(args.window, t[-1]), padding=0)

    timer = QTimer(window)
    timer.timeout.connect(update)
    timer.start(30)
    return window, start_save, stop_save


def main(argv=None):
    args = parse_args(argv)
    logger = ImpactLogger(args)
    app = QApplication(sys.argv)
    window, start_save, stop_save = build_window(logger, args)

    if args.simulate:
        stream = SimulatedInput(args, logger.callback)
    else:
        import sounddevice as sd   # only needed with real hardware
        index, max_ch = find_485b39_device(sd)
        stream = sd.InputStream(device=index, channels=min(2, max_ch), samplerate=args.sample_rate,
                                blocksize=args.block_size, dtype="float32", callback=logger.callback)

    print(f"Channel: CH{args.channel + 1}    Sensitivity: {args.sensitivity} mV/lbf    "
          f"Threshold: {args.threshold} N")
    print("Press Start Trace to begin, Start Save CSV to record, Stop Save CSV to finish.")

    if args.run_seconds > 0:
        logger.start_trace()
        start_save()
        QTimer.singleShot(int(args.run_seconds * 1000), app.quit)

    try:
        stream.start()
        window.show()
        app.exec()
    finally:
        stream.stop()
        stream.close()
        saved = logger.recorder.stop()
        if saved:
            print(f"Saved {saved} and {logger.recorder.impacts_filename}")
        print("Stopped.")
    return logger, stream


if __name__ == "__main__":
    main()
