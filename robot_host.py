#!/usr/bin/env python3
"""
Jadiktus Robot Control Station  (SEE -> DECIDE -> ACT)

Host-side program. Runs on the PC:
  phone IP camera  ->  YOLO segmentation  ->  lane/line decision (PID)  ->  UDP  ->  ESP32 motors

Run the GUI:        python robot_host.py
Export a fast model: python robot_host.py --export best.pt --imgsz 320 --format openvino
Benchmark a model:   python robot_host.py --bench best.pt --imgsz 320
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "robot_settings.json")
CAPTURE_DIR = os.path.join(HERE, "captures")

DEFAULTS = {
    # connections
    "camera": "10.0.24.229:8080",
    "esp_ip": "",
    "esp_port": 4210,
    "hb_hz": 20,
    # model / vision
    "model": "best.pt",
    "conf": 0.35,
    "imgsz": "320",
    "run_model": True,
    "rotate": "none",
    "roi_top": 0.40,
    "roi_bottom": 1.00,
    "band": 0.35,
    "save_frames": False,
    "save_every": 0.5,
    # decision
    "follow_mode": "lane",
    "lane_half_width": 0.30,
    "base_speed": 140,
    "kp": 0.80,
    "ki": 0.00,
    "kd": 0.05,
    "slow_k": 0.50,
    "lost_t": 0.40,
    "on_lost": "stop",
    "search_speed": 110,
    "invert": False,
    # manual
    "manual_speed": 170,
    "manual_turn": 150,
}

PALETTE = [(0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 160, 0), (0, 0, 255),
           (255, 255, 0), (160, 80, 255), (80, 255, 160)]
MIN_TOTAL_PX = 25
MIN_SIDE_PX = 15


# --------------------------------------------------------------------------- utils
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            s.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    except Exception as e:
        print("could not save settings:", e)


def normalize_source(text):
    """'0' -> webcam 0 | '10.0.24.229' / '10.0.24.229:8080' -> IP Webcam URL | full URL kept."""
    t = str(text).strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    if "://" in t:
        return t
    if "/" in t:
        return "http://" + t
    if ":" not in t:
        t += ":8080"
    return f"http://{t}/video"


# --------------------------------------------------------------------------- camera
class FrameGrabber:
    """Reads the stream in its own thread and always keeps only the newest frame."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None
        self.fid = 0
        self.t = 0.0
        self.fps = 0.0
        self.status = "idle"
        self.thread = None
        self.stop_evt = threading.Event()

    def start(self, source):
        self.stop()
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(source, self.stop_evt), daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread is not None:
            self.stop_evt.set()
            self.thread.join(timeout=3)
            self.thread = None
        self.status = "idle"
        self.fps = 0.0
        with self.cond:
            self.frame = None

    def _run(self, source, stop):
        while not stop.is_set():
            self.status = "connecting..."
            cap = cv2.VideoCapture(source)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if not cap.isOpened():
                cap.release()
                self.status = "cannot open source (retrying)"
                stop.wait(1.0)
                continue
            self.status = "live"
            fails = 0
            times = deque(maxlen=30)
            while not stop.is_set():
                ok, fr = cap.read()
                if not ok or fr is None:
                    fails += 1
                    if fails > 30:
                        break
                    time.sleep(0.02)
                    continue
                fails = 0
                now = time.time()
                with self.cond:
                    self.frame, self.t = fr, now
                    self.fid += 1
                    self.cond.notify_all()
                times.append(now)
                if len(times) > 1 and times[-1] > times[0]:
                    self.fps = (len(times) - 1) / (times[-1] - times[0])
            cap.release()
            if not stop.is_set():
                self.status = "stream lost, reconnecting..."
                stop.wait(0.5)

    def wait_new(self, last_id, timeout=0.3):
        with self.cond:
            if self.fid == last_id:
                self.cond.wait(timeout)
            if self.fid == last_id or self.frame is None:
                return None
            return self.frame, self.fid, self.t


# --------------------------------------------------------------------------- ESP32 link
class RobotLink:
    """Sends the current command to the ESP32 at a fixed rate (heartbeat) and pings it."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.2)
        self.lock = threading.Lock()
        self.addr = None
        self.cmd = (0, 0)
        self.estop = False
        self.hz = 20.0
        self.running = False
        self.ping_t = 0.0
        self.ping_now = False
        self.rtt = None
        self.last_pong = 0.0
        self.info = {}

    def configure(self, ip, port):
        self.addr = (ip, int(port)) if ip else None
        self.last_pong = 0.0
        self.rtt = None
        self.ping_now = True

    def set_cmd(self, left, right):
        with self.lock:
            self.cmd = (int(clamp(left, -255, 255)), int(clamp(right, -255, 255)))

    def get_cmd(self):
        with self.lock:
            return (0, 0) if self.estop else self.cmd

    def online(self):
        return self.addr is not None and (time.time() - self.last_pong) < 2.5

    def start(self):
        self.running = True
        self.ping_now = False
        threading.Thread(target=self._sender, daemon=True).start()
        threading.Thread(target=self._receiver, daemon=True).start()

    def close(self):
        self.running = False
        try:
            if self.addr:
                for _ in range(3):
                    self.sock.sendto(b"S", self.addr)
        except OSError:
            pass
        self.sock.close()

    def _sender(self):
        last_ping = 0.0
        while self.running:
            addr = self.addr
            if addr:
                l, r = self.get_cmd()
                try:
                    self.sock.sendto(b"S" if (l == 0 and r == 0) else f"D,{l},{r}".encode(), addr)
                    now = time.time()
                    if now - last_ping > 1.0 or self.ping_now:
                        self.ping_now = False
                        self.ping_t = now
                        last_ping = now
                        self.sock.sendto(b"P", addr)
                except OSError:
                    pass
            time.sleep(1.0 / max(1.0, self.hz))

    def _receiver(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                if not self.running:
                    break
                time.sleep(0.05)
                continue
            if data.startswith(b"PONG"):
                self.rtt = (time.time() - self.ping_t) * 1000.0
                self.last_pong = time.time()
                parts = data.decode(errors="ignore").strip().split(",")
                try:
                    self.info = {"failsafe": parts[1] == "1", "rssi": int(parts[2]), "up": int(parts[3])}
                except (IndexError, ValueError):
                    self.info = {}


# --------------------------------------------------------------------------- vision
class Vision:
    def __init__(self):
        self.model = None
        self.is_pt = True
        self.names = {}
        self.device = "cpu"

    def load(self, path):
        from ultralytics import YOLO
        path = path.strip().strip('"')
        is_pt = path.lower().endswith(".pt")
        device = "cpu"
        if is_pt:
            try:
                import torch
                if torch.cuda.is_available():
                    device = 0
            except Exception:
                pass
        model = YOLO(path, task="segment")
        self.is_pt, self.device = is_pt, device
        self.names = dict(model.names)
        self.model = model
        self.infer(np.random.randint(0, 255, (192, 640, 3), dtype=np.uint8), 0.35, 320)  # warm-up

    def infer(self, img, conf, imgsz):
        kw = dict(conf=conf, verbose=False, max_det=25)
        if self.is_pt:  # exported models have a fixed size baked in
            kw.update(imgsz=imgsz, device=self.device)
        return self.model.predict(img, **kw)[0]


def extract(r):
    """Result -> list of (class_id, confidence, polygon int32 Nx2) in crop coordinates."""
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    if r.masks is not None:
        for poly, c, s in zip(r.masks.xy, cls, conf):
            if len(poly) >= 3:
                out.append((int(c), float(s), np.round(poly).astype(np.int32)))
    else:  # detection-only model: use the boxes
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), cls, conf):
            out.append((int(c), float(s),
                        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).round().astype(np.int32)))
    return out


def class_kind(name):
    """'lane' is the drivable road area. 'line' is a painted mark. Anything else is ignored by the toggle."""
    n = str(name).lower().replace("_", " ").replace("-", " ")
    if any(w in n for w in ("line", "lanemark", "lane mark", "marking")):
        return "line"
    if n.strip() in ("lane", "road", "ego lane") or any(w in n for w in ("drivable",)):
        return "lane"
    if "lane" in n:
        return "lane"
    return "other"


def analyze(dets, shape, enabled, band, mode, lane_half_width):
    """Find the steering target in the near band of the (cropped) frame.
    Returns None when nothing usable is seen, else dict(err, cx, y0, npx). err in [-1, 1],
    positive = target is to the right of the camera axis.
    mode 'line' follows the painted mark. 'lane_region' centers on the road mask.
    mode 'lane' is the older fallback: steer between the left and right line pixels."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    used = 0
    for c, _s, poly in dets:
        if c in enabled:
            cv2.fillPoly(mask, [poly], 255)
            used += 1
    if used == 0:
        return None
    y0 = int(h * (1.0 - clamp(band, 0.05, 1.0)))
    ys, xs = np.nonzero(mask[y0:])
    if xs.size < MIN_TOTAL_PX:
        return None
    half = w / 2.0
    if mode in ("line", "lane_region"):
        cx = float(np.median(xs))
    else:
        left, right = xs[xs < half], xs[xs >= half]
        hw = lane_half_width * w
        if left.size >= MIN_SIDE_PX and right.size >= MIN_SIDE_PX:
            cx = (float(np.median(left)) + float(np.median(right))) / 2.0
        elif left.size >= MIN_SIDE_PX:
            cx = float(np.median(left)) + hw
        elif right.size >= MIN_SIDE_PX:
            cx = float(np.median(right)) - hw
        else:
            cx = float(xs.mean())
    return {"err": clamp((cx - half) / half, -1.0, 1.0), "cx": cx, "y0": y0, "npx": int(xs.size)}


class PID:
    def __init__(self):
        self.reset()

    def reset(self):
        self.i, self.prev, self.t = 0.0, None, None

    def step(self, err, kp, ki, kd, now):
        dt = 0.05 if self.t is None else max(1e-3, now - self.t)
        self.t = now
        self.i = clamp(self.i + err * dt, -1.0, 1.0)
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        return kp * err + ki * self.i + kd * d


def mix_wheels(u, err_abs, base, slow_k):
    """steering u (+ = turn right) -> (left, right) signed wheel speeds."""
    v = base * (1.0 - slow_k * min(1.0, err_abs))
    diff = u * base
    return int(clamp(v + diff, -255, 255)), int(clamp(v - diff, -255, 255))


# --------------------------------------------------------------------------- CLI helpers
def parse_imgsz(text):
    t = str(text).lower().replace("x", ",")
    parts = [int(p) for p in t.split(",") if p.strip()]
    return parts[0] if len(parts) == 1 else parts


def cli_export(path, imgsz, fmt):
    from ultralytics import YOLO
    m = YOLO(path)
    kw = dict(format=fmt, imgsz=imgsz, half=False)
    if fmt == "onnx":
        kw.update(simplify=True, dynamic=False)
    print("exported to:", m.export(**kw))
    print("Load that file/folder in the app (Vision tab -> Model).")


def cli_bench(path, imgsz, n=60):
    v = Vision()
    v.load(path)
    img = np.random.randint(0, 255, (288, 640, 3), dtype=np.uint8)
    size = imgsz if isinstance(imgsz, int) else imgsz[0]
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        v.infer(img, 0.35, size)
        t.append((time.perf_counter() - t0) * 1000)
    t = t[5:]
    print(f"{path}: {np.mean(t):.1f} ms/frame avg  ->  {1000 / np.mean(t):.1f} FPS max (model only, random-noise image)")


# --------------------------------------------------------------------------- GUI app
class App:
    def __init__(self, root, tk, ttk, filedialog, messagebox, Image, ImageTk):
        self.tk, self.ttk, self.filedialog, self.messagebox = tk, ttk, filedialog, messagebox
        self.Image, self.ImageTk = Image, ImageTk
        self.root = root
        root.title("Jadiktus Robot Control Station")
        root.geometry("1320x780")
        root.minsize(1050, 650)

        self.S = load_settings()
        self.vars = {}
        self.grab, self.link, self.vision = FrameGrabber(), RobotLink(), Vision()
        self.pid = PID()
        self.keys, self._rel = set(), {}
        self.closing = False
        self.P = {}
        self.out = None
        self._shown = -1
        self._photo = None
        self.model_status = "no model loaded"
        self.classes_dirty = False
        self.cls_vars = {}
        self.stat = {"vfps": 0.0, "ms": 0.0, "lat": 0.0, "err": None, "npx": 0}
        self.err_f, self.last_seen, self.last_dir = None, 0.0, 0
        self.snap_req = False
        self.last_save = 0.0
        self.last_frame_t = 0.0

        self.mode = tk.StringVar(value="manual")
        self.build_ui()
        self._sync()
        self.link.start()
        if self.S["esp_ip"]:
            self.apply_esp()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind_all("<KeyPress>", self.on_key_down)
        root.bind_all("<KeyRelease>", self.on_key_up)
        threading.Thread(target=self.vision_loop, daemon=True).start()
        self.tick()

    # ---------- ui helpers
    def V(self, key):
        tk, d = self.tk, self.S[key]
        if isinstance(d, bool):
            v = tk.BooleanVar(value=d)
        elif isinstance(d, int):
            v = tk.IntVar(value=d)
        elif isinstance(d, float):
            v = tk.DoubleVar(value=d)
        else:
            v = tk.StringVar(value=d)
        self.vars[key] = v
        return v

    def scale(self, parent, text, key, lo, hi, res):
        f = self.ttk.Frame(parent)
        f.pack(fill="x", pady=1)
        self.ttk.Label(f, text=text, width=19).pack(side="left")
        self.tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal", variable=self.V(key),
                      length=190, showvalue=True).pack(side="left", fill="x", expand=True)

    def entry_row(self, parent, text, key, width=26):
        f = self.ttk.Frame(parent)
        f.pack(fill="x", pady=2)
        self.ttk.Label(f, text=text, width=14).pack(side="left")
        e = self.ttk.Entry(f, textvariable=self.V(key), width=width)
        e.pack(side="left", fill="x", expand=True)
        return e

    def build_ui(self):
        tk, ttk = self.tk, self.ttk
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.stats_var = tk.StringVar()
        ttk.Label(left, textvariable=self.stats_var, font=("Consolas", 10), justify="left").pack(anchor="w", padx=6, pady=3)

        right = ttk.Frame(main, width=400)
        right.pack(side="right", fill="y", padx=6, pady=6)

        mode = ttk.LabelFrame(right, text="Mode")
        mode.pack(fill="x")
        ttk.Radiobutton(mode, text="Manual", variable=self.mode, value="manual", command=self.on_mode).pack(side="left", padx=8, pady=4)
        ttk.Radiobutton(mode, text="Autonomous", variable=self.mode, value="auto", command=self.on_mode).pack(side="left", padx=8)
        self.estop_btn = tk.Button(mode, text="E-STOP (Space)", bg="#c62828", fg="white", font=("Segoe UI", 11, "bold"),
                                   command=self.toggle_estop)
        self.estop_btn.pack(side="right", padx=6, pady=4)

        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True, pady=6)
        t_conn, t_drive, t_vis, t_auto = (ttk.Frame(nb, padding=6) for _ in range(4))
        nb.add(t_conn, text="Connect")
        nb.add(t_drive, text="Drive")
        nb.add(t_vis, text="Vision")
        nb.add(t_auto, text="Autopilot")

        # --- connect tab
        g = ttk.LabelFrame(t_conn, text="Camera (phone IP Webcam)")
        g.pack(fill="x", pady=4)
        self.entry_row(g, "Camera source", "camera")
        ttk.Label(g, text="e.g. 10.0.24.229:8080  |  full URL  |  0 for a USB webcam",
                  foreground="#666").pack(anchor="w", padx=4)
        b = ttk.Frame(g)
        b.pack(fill="x", pady=4)
        ttk.Button(b, text="Connect camera", command=self.connect_camera).pack(side="left", padx=2)
        ttk.Button(b, text="Disconnect", command=self.grab.stop).pack(side="left", padx=2)
        self.cam_status = tk.StringVar(value="camera: idle")
        ttk.Label(g, textvariable=self.cam_status).pack(anchor="w", padx=4, pady=2)

        g2 = ttk.LabelFrame(t_conn, text="ESP32 (UDP)")
        g2.pack(fill="x", pady=4)
        self.entry_row(g2, "ESP32 IP", "esp_ip")
        self.entry_row(g2, "UDP port", "esp_port", width=8)
        self.scale(g2, "Heartbeat (Hz)", "hb_hz", 5, 40, 1)
        ttk.Button(g2, text="Apply && test connection", command=self.apply_esp).pack(anchor="w", padx=2, pady=4)
        self.esp_status = tk.StringVar(value="ESP32: not configured")
        ttk.Label(g2, textvariable=self.esp_status).pack(anchor="w", padx=4, pady=2)
        ttk.Label(t_conn, foreground="#666", wraplength=360,
                  text="The ESP32 prints its IP on the Serial Monitor (115200). Phone, ESP32 and this PC must be on the same 2.4 GHz network.").pack(anchor="w", pady=6)

        # --- drive tab
        pad = ttk.LabelFrame(t_drive, text="Manual control (hold button or W A S D / arrows)")
        pad.pack(fill="x", pady=4)
        grid = ttk.Frame(pad)
        grid.pack(pady=8)
        for txt, key, r, c in (("▲", "f", 0, 1), ("◄", "l", 1, 0), ("■", "x", 1, 1), ("►", "r", 1, 2), ("▼", "b", 2, 1)):
            btn = tk.Button(grid, text=txt, width=5, height=2, font=("Segoe UI", 12, "bold"))
            btn.grid(row=r, column=c, padx=3, pady=3)
            if key == "x":
                btn.config(command=lambda: self.keys.clear())
            else:
                btn.bind("<ButtonPress-1>", lambda e, k=key: self.keys.add(k))
                btn.bind("<ButtonRelease-1>", lambda e, k=key: self.keys.discard(k))
        self.scale(pad, "Drive speed", "manual_speed", 60, 255, 5)
        self.scale(pad, "Turn speed", "manual_turn", 60, 255, 5)
        ttk.Label(t_drive, foreground="#666", wraplength=360,
                  text="Manual commands only work in Manual mode. For the graded test, use Autonomous mode and do not touch the controls.").pack(anchor="w", pady=6)

        # --- vision tab
        m = ttk.LabelFrame(t_vis, text="Model")
        m.pack(fill="x", pady=4)
        self.entry_row(m, "Model path", "model")
        mb = ttk.Frame(m)
        mb.pack(fill="x", pady=2)
        ttk.Button(mb, text="File…", command=self.browse_file).pack(side="left", padx=2)
        ttk.Button(mb, text="OpenVINO folder…", command=self.browse_dir).pack(side="left", padx=2)
        ttk.Button(mb, text="Load model", command=self.load_model).pack(side="left", padx=2)
        self.model_var = tk.StringVar(value=self.model_status)
        ttk.Label(m, textvariable=self.model_var, wraplength=360).pack(anchor="w", padx=4)
        f = ttk.Frame(m)
        f.pack(fill="x", pady=2)
        ttk.Label(f, text="Input size (.pt)", width=19).pack(side="left")
        ttk.Combobox(f, textvariable=self.V("imgsz"), values=["224", "256", "320", "384", "416", "512", "640"], width=8).pack(side="left")
        self.scale(m, "Confidence", "conf", 0.05, 0.9, 0.05)
        ttk.Checkbutton(m, text="Run model", variable=self.V("run_model")).pack(anchor="w")
        self.cls_frame = ttk.LabelFrame(t_vis, text="Classes to follow")
        self.cls_frame.pack(fill="x", pady=4)
        ttk.Label(self.cls_frame, text="(load a model first)").pack(anchor="w")

        r = ttk.LabelFrame(t_vis, text="Image / region of interest")
        r.pack(fill="x", pady=4)
        f = ttk.Frame(r)
        f.pack(fill="x")
        ttk.Label(f, text="Rotate frame", width=19).pack(side="left")
        ttk.Combobox(f, textvariable=self.V("rotate"), values=["none", "cw", "ccw", "180"], width=8, state="readonly").pack(side="left")
        self.scale(r, "ROI top", "roi_top", 0.0, 0.9, 0.05)
        self.scale(r, "ROI bottom", "roi_bottom", 0.2, 1.0, 0.05)
        self.scale(r, "Steering band (of ROI)", "band", 0.1, 1.0, 0.05)

        d = ttk.LabelFrame(t_vis, text="Collect training images from the robot camera")
        d.pack(fill="x", pady=4)
        ttk.Checkbutton(d, text="Auto-save raw frames to captures/", variable=self.V("save_frames")).pack(anchor="w")
        self.scale(d, "Every (s)", "save_every", 0.2, 5.0, 0.1)
        ttk.Button(d, text="Save snapshot now", command=lambda: setattr(self, "snap_req", True)).pack(anchor="w", pady=2)

        # --- autopilot tab
        a = ttk.LabelFrame(t_auto, text="Steering target")
        a.pack(fill="x", pady=4)
        fm = ttk.Frame(a)
        fm.pack(fill="x")
        ttk.Radiobutton(fm, text="Lane", variable=self.V("follow_mode"), value="lane",
                        command=self.on_follow).pack(side="left", padx=4)
        ttk.Radiobutton(fm, text="Line", variable=self.vars["follow_mode"], value="line",
                        command=self.on_follow).pack(side="left", padx=4)
        self.scale(a, "Half lane width", "lane_half_width", 0.05, 0.5, 0.01)
        ttk.Label(a, foreground="#666", wraplength=360,
                  text="Lane centers on the road mask when the model has a lane/road class. "
                       "Until then it stays between the two lines, and half lane width is used if only one line is visible. "
                       "Line follows the painted mark. On the motorcycle camera, set ROI bottom above the tank.").pack(anchor="w")
        p = ttk.LabelFrame(t_auto, text="Speed & PID")
        p.pack(fill="x", pady=4)
        self.scale(p, "Base speed", "base_speed", 60, 255, 5)
        self.scale(p, "Kp", "kp", 0.0, 3.0, 0.05)
        self.scale(p, "Ki", "ki", 0.0, 1.0, 0.01)
        self.scale(p, "Kd", "kd", 0.0, 1.0, 0.01)
        self.scale(p, "Slow down in turns", "slow_k", 0.0, 1.0, 0.05)
        ttk.Checkbutton(p, text="Invert steering (if it turns away from the line)", variable=self.V("invert")).pack(anchor="w")
        lo = ttk.LabelFrame(t_auto, text="When the line is lost")
        lo.pack(fill="x", pady=4)
        self.scale(lo, "Hold last cmd (s)", "lost_t", 0.0, 2.0, 0.05)
        fl = ttk.Frame(lo)
        fl.pack(fill="x")
        ttk.Radiobutton(fl, text="Stop", variable=self.V("on_lost"), value="stop").pack(side="left", padx=4)
        ttk.Radiobutton(fl, text="Search (spin toward last side)", variable=self.vars["on_lost"], value="search").pack(side="left", padx=4)
        self.scale(lo, "Search speed", "search_speed", 60, 200, 5)

    # ---------- parameters shared with threads (no Tk access from worker threads)
    def _sync(self):
        try:
            g = lambda k: self.vars[k].get()
            try:
                imgsz = int(str(g("imgsz")).strip())
            except ValueError:
                imgsz = 320
            self.P = dict(
                mode=self.mode.get(), run_model=g("run_model"), conf=float(g("conf")), imgsz=imgsz,
                rotate=g("rotate"), roi_top=float(g("roi_top")), roi_bottom=float(g("roi_bottom")),
                band=float(g("band")), follow=self._follow_mode(), lane_hw=float(g("lane_half_width")),
                base=float(g("base_speed")), kp=float(g("kp")), ki=float(g("ki")), kd=float(g("kd")),
                slow_k=float(g("slow_k")), lost_t=float(g("lost_t")), on_lost=g("on_lost"),
                search=float(g("search_speed")), invert=g("invert"),
                save=g("save_frames"), save_every=float(g("save_every")),
                classes={i for i, v in self.cls_vars.items() if v.get()},
            )
            self.link.hz = float(g("hb_hz"))
        except Exception:
            pass

    def collect_settings(self):
        s = dict(self.S)
        for k, v in self.vars.items():
            try:
                s[k] = v.get()
            except Exception:
                pass
        return s

    # ---------- actions
    def connect_camera(self):
        src = normalize_source(self.vars["camera"].get())
        if src is None:
            self.messagebox.showwarning("Camera", "Enter a camera source first.")
            return
        self.grab.start(src)
        save_settings(self.collect_settings())

    def apply_esp(self):
        ip = self.vars["esp_ip"].get().strip()
        try:
            port = int(self.vars["esp_port"].get())
        except Exception:
            port = 4210
        self.link.configure(ip, port)
        self.esp_status.set(f"ESP32: pinging {ip}:{port} ..." if ip else "ESP32: not configured")
        save_settings(self.collect_settings())

    def browse_file(self):
        p = self.filedialog.askopenfilename(filetypes=[("Models", "*.pt *.onnx"), ("All", "*.*")])
        if p:
            self.vars["model"].set(p)

    def browse_dir(self):
        p = self.filedialog.askdirectory()
        if p:
            self.vars["model"].set(p)

    def load_model(self):
        path = self.vars["model"].get()
        self.model_status = "loading..."

        def work():
            try:
                self.vision.load(path)
                name = os.path.basename(os.path.normpath(path))
                kind = "PyTorch" if self.vision.is_pt else "exported"
                self.model_status = f"loaded: {name} | {len(self.vision.names)} classes | {kind}"
                self.classes_dirty = True
            except Exception as e:
                self.model_status = f"load failed: {e}"
        threading.Thread(target=work, daemon=True).start()
        save_settings(self.collect_settings())

    def _rebuild_classes(self):
        self.classes_dirty = False
        for w in self.cls_frame.winfo_children():
            w.destroy()
        self.cls_vars = {}
        for i, name in sorted(self.vision.names.items()):
            v = self.tk.BooleanVar(value=True)
            self.cls_vars[i] = v
            self.ttk.Checkbutton(self.cls_frame, text=f"{i}: {name}", variable=v).pack(anchor="w")
        self.apply_follow_classes()

    def _follow_mode(self):
        """Use the road-mask center only when Lane is selected and every checked class is a lane area."""
        mode = self.vars["follow_mode"].get() if "follow_mode" in self.vars else "lane"
        if mode != "lane" or not getattr(self, "cls_vars", None):
            return mode
        names = getattr(self.vision, "names", None) or {}
        on = [i for i, v in self.cls_vars.items() if v.get()]
        if on and all(class_kind(names.get(i, "")) == "lane" for i in on):
            return "lane_region"
        return mode

    def apply_follow_classes(self):
        if not getattr(self, "cls_vars", None):
            return
        names = getattr(self.vision, "names", None) or {}
        if not names:
            return
        mode = self.vars["follow_mode"].get()
        lane_ids, line_ids = [], []
        for i, name in names.items():
            kind = class_kind(name)
            if kind == "lane":
                lane_ids.append(i)
            elif kind == "line":
                line_ids.append(i)
        if mode == "lane" and lane_ids:
            want = set(lane_ids)
        elif mode == "line" and line_ids:
            want = set(line_ids)
        else:
            return
        for i, v in self.cls_vars.items():
            v.set(i in want)

    def on_follow(self):
        self.apply_follow_classes()
        self.pid.reset()
        self.err_f, self.last_seen = None, 0.0

    def on_mode(self):
        self.link.set_cmd(0, 0)
        self.pid.reset()
        self.err_f, self.last_seen = None, 0.0
        self.keys.clear()

    def toggle_estop(self):
        self.link.estop = not self.link.estop
        if self.link.estop:
            self.link.set_cmd(0, 0)
            self.mode.set("manual")
            self.on_mode()
            self.estop_btn.config(text="RELEASE E-STOP", bg="#f9a825", fg="black")
        else:
            self.estop_btn.config(text="E-STOP (Space)", bg="#c62828", fg="white")

    # ---------- keyboard
    KEYMAP = {"w": "f", "up": "f", "s": "b", "down": "b", "a": "l", "left": "l", "d": "r", "right": "r"}

    def _typing(self):
        w = self.root.focus_get()
        return w is not None and w.winfo_class() in ("TEntry", "Entry", "TCombobox")

    def on_key_down(self, e):
        k = e.keysym.lower()
        if k == "space" and not self._typing():
            self.toggle_estop()
            return
        if k in self.KEYMAP and not self._typing():
            if k in self._rel:
                self.root.after_cancel(self._rel.pop(k))
            self.keys.add(self.KEYMAP[k])

    def on_key_up(self, e):
        k = e.keysym.lower()
        if k in self.KEYMAP:
            d = self.KEYMAP[k]
            self._rel[k] = self.root.after(40, lambda: (self.keys.discard(d), self._rel.pop(k, None)))

    def manual_cmd(self):
        fwd = ("f" in self.keys) - ("b" in self.keys)
        trn = ("r" in self.keys) - ("l" in self.keys)
        sp, ts = float(self.vars["manual_speed"].get()), float(self.vars["manual_turn"].get())
        if fwd == 0:
            return trn * ts, -trn * ts
        return fwd * sp + trn * ts * 0.5, fwd * sp - trn * ts * 0.5

    # ---------- autonomous decision (runs in the vision thread)
    def auto_step(self, res, P, now):
        if res is not None:
            err = -res["err"] if P["invert"] else res["err"]
            self.err_f = err if self.err_f is None else 0.6 * err + 0.4 * self.err_f
            u = self.pid.step(self.err_f, P["kp"], P["ki"], P["kd"], now)
            l, r = mix_wheels(u, abs(self.err_f), P["base"], P["slow_k"])
            self.last_seen, self.last_dir = now, (1 if self.err_f >= 0 else -1)
            self.link.set_cmd(l, r)
        elif now - self.last_seen > P["lost_t"]:
            if P["on_lost"] == "search" and self.last_dir != 0:
                s = P["search"]
                self.link.set_cmd(s * self.last_dir, -s * self.last_dir)
            else:
                self.link.set_cmd(0, 0)
            self.pid.reset()
            self.err_f = None

    ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}

    def vision_loop(self):
        last_id, loop_t = -1, deque(maxlen=30)
        while not self.closing:
            got = self.grab.wait_new(last_id, 0.3)
            P = self.P
            if got is None:
                if P.get("mode") == "auto" and time.time() - self.last_frame_t > 0.5:
                    self.link.set_cmd(0, 0)  # camera stalled -> never keep driving blind
                continue
            frame, last_id, ft = got
            self.last_frame_t = ft
            try:
                if P["rotate"] in self.ROT:
                    frame = cv2.rotate(frame, self.ROT[P["rotate"]])
                h, w = frame.shape[:2]
                y1 = int(h * clamp(P["roi_top"], 0, 0.95))
                y2 = int(h * clamp(P["roi_bottom"], 0.05, 1.0))
                if y2 - y1 < 32:
                    y1, y2 = 0, h
                crop = frame[y1:y2]

                now = time.time()
                if (P["save"] and now - self.last_save > P["save_every"]) or self.snap_req:
                    os.makedirs(CAPTURE_DIR, exist_ok=True)
                    cv2.imwrite(os.path.join(CAPTURE_DIR, time.strftime("%Y%m%d_%H%M%S_") + f"{int(now * 1000) % 1000:03d}.jpg"), frame)
                    self.last_save, self.snap_req = now, False

                dets, res, ms = [], None, 0.0
                if P["run_model"] and self.vision.model is not None:
                    t0 = time.perf_counter()
                    dets = extract(self.vision.infer(crop, P["conf"], P["imgsz"]))
                    ms = (time.perf_counter() - t0) * 1000
                    res = analyze(dets, crop.shape, P["classes"], P["band"], P["follow"], P["lane_hw"])

                if P["mode"] == "auto":
                    self.auto_step(res, P, time.time())

                vis = self.draw(frame, y1, y2, dets, res, P)
                loop_t.append(time.time())
                vfps = (len(loop_t) - 1) / (loop_t[-1] - loop_t[0]) if len(loop_t) > 1 and loop_t[-1] > loop_t[0] else 0.0
                self.stat = {"vfps": vfps, "ms": ms, "lat": (time.time() - ft) * 1000,
                             "err": None if res is None else res["err"], "npx": 0 if res is None else res["npx"]}
                self.out = (last_id, vis)
            except Exception as e:  # keep the loop alive, stop the robot on any vision error
                self.model_status = f"vision error: {e}"
                if P.get("mode") == "auto":
                    self.link.set_cmd(0, 0)
                time.sleep(0.05)

    def draw(self, frame, y1, y2, dets, res, P):
        vis = frame.copy()
        roi = vis[y1:y2]
        if dets:
            layer = roi.copy()
            for c, _s, poly in dets:
                if c in P["classes"]:
                    cv2.fillPoly(layer, [poly], PALETTE[c % len(PALETTE)])
            roi[:] = cv2.addWeighted(layer, 0.55, roi, 0.45, 0)
        h, w = roi.shape[:2]
        cv2.rectangle(vis, (0, y1), (w - 1, y2 - 1), (0, 255, 255), 1)
        yb = y1 + int(h * (1.0 - clamp(P["band"], 0.05, 1.0)))
        cv2.line(vis, (0, yb), (w, yb), (0, 200, 255), 1)
        cv2.line(vis, (w // 2, yb), (w // 2, y2), (255, 255, 255), 1)
        if res is not None:
            cx = int(res["cx"])
            cv2.line(vis, (cx, yb), (cx, y2), (0, 255, 0), 2)
            cv2.circle(vis, (cx, (yb + y2) // 2), 6, (0, 255, 0), -1)
        elif self.vision.model is not None and P["run_model"]:
            lost = "LANE LOST" if str(P.get("follow", "")).startswith("lane") else "LINE LOST"
            cv2.putText(vis, lost, (10, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if self.link.estop:
            cv2.putText(vis, "E-STOP", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        return vis

    # ---------- UI loop
    def tick(self):
        if self.closing:
            return
        self._sync()
        if self.classes_dirty:
            self._rebuild_classes()
        self.model_var.set(self.model_status)
        if self.mode.get() == "manual":
            self.link.set_cmd(*self.manual_cmd())

        cs = f"camera: {self.grab.status}" + (f" ({self.grab.fps:.1f} FPS)" if self.grab.status == "live" else "")
        self.cam_status.set(cs)
        if self.link.addr:
            if self.link.online():
                inf = self.link.info
                extra = ""
                if inf:
                    extra = f" | RSSI {inf.get('rssi', '?')} dBm" + (" | FAILSAFE" if inf.get("failsafe") else "")
                self.esp_status.set(f"ESP32: ONLINE {self.link.rtt:.0f} ms{extra}")
            else:
                self.esp_status.set("ESP32: no reply (check IP / same Wi-Fi / sketch running)")
        l, r = self.link.get_cmd()
        st = self.stat
        err = "--" if st["err"] is None else f"{st['err']:+.2f}"
        self.stats_var.set(
            f"{cs} | vision {st['vfps']:.1f} FPS (model {st['ms']:.0f} ms) | latency {st['lat']:.0f} ms\n"
            f"mode {self.mode.get().upper()}{' [E-STOP]' if self.link.estop else ''} | error {err} | cmd L={l:+d} R={r:+d}")

        o = self.out
        if o is not None and o[0] != self._shown:
            self._shown = o[0]
            vis = o[1]
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw > 20 and ch > 20:
                h, w = vis.shape[:2]
                sc = min(cw / w, ch / h)
                img = cv2.resize(vis, (max(1, int(w * sc)), max(1, int(h * sc))))
                self._photo = self.ImageTk.PhotoImage(self.Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                self.canvas.delete("all")
                self.canvas.create_image(cw // 2, ch // 2, image=self._photo)
        self.root.after(30, self.tick)

    def on_close(self):
        self.closing = True
        self.link.set_cmd(0, 0)
        save_settings(self.collect_settings())
        self.link.close()
        self.grab.stop()
        self.root.destroy()


def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk
    root = tk.Tk()
    App(root, tk, ttk, filedialog, messagebox, Image, ImageTk)
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Jadiktus Robot Control Station")
    ap.add_argument("--export", metavar="MODEL.pt", help="export a trained .pt to a faster format")
    ap.add_argument("--format", default="openvino", choices=["openvino", "onnx"])
    ap.add_argument("--imgsz", default="320", help="e.g. 320 or 192,320 (height,width)")
    ap.add_argument("--bench", metavar="MODEL", help="measure model-only speed")
    a = ap.parse_args()
    if a.export:
        cli_export(a.export, parse_imgsz(a.imgsz), a.format)
    elif a.bench:
        cli_bench(a.bench, parse_imgsz(a.imgsz))
    else:
        run_gui()
