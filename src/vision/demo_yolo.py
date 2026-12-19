"""
demo_yolo.py (v2) - lane / road-mark detection demo, Specialization 7 midterm. Runs on CPU, no Colab needed.

Install once:   pip install ultralytics opencv-python numpy

Usage (source = video, webcam index, one image, or a folder of images):
    python demo_yolo.py --source demo.mp4 --rotate cw --model best.pt
    python demo_yolo.py --source test_frames/ --rotate none --model best.pt --out_dir results/own_test
    python demo_yolo.py --source 0 --model best.pt

Own-footage evaluation: name image files with the true pattern, e.g. straight_01.jpg, left_03.jpg,
right_02.jpg. In folder mode the script then prints a pattern-accuracy table and writes results.csv.
Use the printed 'curv' values to tune --curve_thresh.

Keys (video):  o overlay on/off | space pause | s screenshot | q quit
Keys (images): any key = next image | q = quit

What changed vs v1
  * lane center = nearest line left and right of the vehicle (class-independent), so a mislabeled class
    (e.g. double-yellow tagged solid/random/divider) no longer breaks it
  * default --conf 0.35 (drops the 0.26-0.29 junk detections); --min_label_conf hides low-conf labels
  * curve estimate uses fixed bands over the road crop + smoothing in video mode (images: single frame)
  * prints the raw curvature value for tuning; right panel text no longer clipped
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

PALETTE = [(0, 255, 0), (255, 0, 255), (0, 165, 255), (255, 255, 0), (0, 0, 255), (255, 128, 0)]  # BGR
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def put_text(img, text, org, scale=0.7, color=(0, 255, 0)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_lanes(view, polys, cls_ids, confs, names, sc, off=(0, 0), draw=True, alpha=0.5, label_conf=0.0):
    """Fill lane polygons (model coords + offset) onto `view` scaled by sc.
    Returns (annotated view, binary mask of all lane pixels at view size)."""
    lane_mask = np.zeros(view.shape[:2], np.uint8)
    scaled = []
    for poly, c, cf in zip(polys, cls_ids, confs):
        pts = np.round((np.asarray(poly, np.float32) + np.asarray(off, np.float32)) * sc).astype(np.int32)
        if len(pts) >= 3:
            scaled.append((pts, c, cf))
            cv2.fillPoly(lane_mask, [pts], 1)
    if not draw:
        return view.copy(), lane_mask
    overlay = view.copy()
    for pts, c, _ in scaled:
        cv2.fillPoly(overlay, [pts], PALETTE[c % len(PALETTE)])
    out = cv2.addWeighted(overlay, alpha, view, 1 - alpha, 0)
    for pts, c, cf in scaled:
        col = PALETTE[c % len(PALETTE)]
        cv2.polylines(out, [pts], True, col, 2)
        if cf >= label_conf:
            x, y = pts[pts[:, 1].argmin()]
            put_text(out, f"{names[c][:7]} {cf:.2f}", (int(x) + 4, int(y) + 18), 0.45, col)
    return out, lane_mask


def lane_analysis(mask, y_top, y_bot, min_px=40, curve_thresh=0.03):
    """Lane center + straight/left/right estimate from the lane mask (class-independent).

    The road crop rows [y_top, y_bot) are split into near / mid / far bands (bottom -> top).
    Near band: the left and right boundary are the lane pixels closest to the vehicle axis (image center).
    Mid / far bands: each boundary is TRACKED upward from the band below (nearest pixels to where it was),
    so on a curve the line is followed instead of being cut at the image center.
    Offset = near-band center vs image center (-1..+1, negative = lane center is left of the vehicle).
    curv   = second difference of the three band centers; > 0 means the lane bends right further away.
    """
    h, w = mask.shape
    res = dict(ok=False, offset=None, center_x=None, row_y=None, curve="unknown", curv=None)
    edges = np.linspace(y_bot, y_top, 4).astype(int)
    bands = [(edges[1], edges[0]), (edges[2], edges[1]), (edges[3], edges[2])]
    mid, tol, win = w / 2.0, 0.05 * w, 0.18 * w

    def pixels(a, b):
        return np.nonzero(mask[a:b])[1]

    def cluster(xs, ref):
        """median x of the pixel group nearest to ref (None if too few pixels)."""
        if len(xs) < min_px:
            return None
        p = xs[np.abs(xs - ref).argmin()]
        grp = xs[np.abs(xs - p) <= tol]
        return float(np.median(grp)) if len(grp) >= min_px else None

    xs = pixels(*bands[0])
    left, right = xs[xs < mid], xs[xs >= mid]
    if len(left) < min_px or len(right) < min_px:
        res["row_y"] = int((bands[0][0] + bands[0][1]) / 2)
        return res
    lx, rx = cluster(left, left.max()), cluster(right, right.min())
    res["row_y"] = int((bands[0][0] + bands[0][1]) / 2)
    if lx is None or rx is None or rx - lx < 0.10 * w:
        return res
    centers = [(lx + rx) / 2]
    res.update(ok=True, center_x=centers[0], offset=(centers[0] - mid) / mid)
    pl, pr = lx, rx
    for a, b in bands[1:]:
        xs = pixels(a, b)
        nl = cluster(xs[np.abs(xs - pl) <= win], pl)
        nr = cluster(xs[np.abs(xs - pr) <= win], pr)
        if nl is None or nr is None or nr - nl < 0.02 * w:
            break
        centers.append((nl + nr) / 2)
        pl, pr = nl, nr
    if len(centers) == 3:
        curv = ((centers[2] - centers[1]) - (centers[1] - centers[0])) / mid
        res["curv"] = curv
        res["curve"] = "RIGHT CURVE" if curv > curve_thresh else ("LEFT CURVE" if curv < -curve_thresh else "STRAIGHT")
    return res


def fit(img, W, H):
    """Letterbox img into a W x H canvas."""
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


class LanePipeline:
    def __init__(self, model, args):
        self.model, self.a = model, args
        self.names = model.names
        self.rot = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}
        self.off_ema = self.curv_ema = None

    def run(self, frame, show_overlay=True, fps=None, smooth=False):
        a = self.a
        if a.rotate != "none":                                   # preprocessing 1: make upright
            frame = cv2.rotate(frame, self.rot[a.rotate])
        H, W = frame.shape[:2]
        y0, y1 = (0, H) if a.no_crop else (int(H * a.roi_top), int(H * a.roi_bottom))
        crop = frame[y0:y1]                                      # preprocessing 2: road region only

        t = time.perf_counter()
        r = self.model.predict(crop, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        ms = 1000 * (time.perf_counter() - t)
        if r.masks is not None and len(r.masks.xy):
            polys, cls_ids, confs = r.masks.xy, r.boxes.cls.int().tolist(), r.boxes.conf.tolist()
        else:
            polys, cls_ids, confs = [], [], []

        sc = a.display_height / H
        base = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        view, lane_mask = draw_lanes(base, polys, cls_ids, confs, self.names, sc, (0, y0), draw=show_overlay,
                                     label_conf=a.min_label_conf)
        h, w = view.shape[:2]
        ya, yb = int(y0 * sc), int(y1 * sc)
        cv2.rectangle(view, (0, ya), (w - 1, yb), (0, 255, 255), 1)
        la = lane_analysis(lane_mask, ya, yb, curve_thresh=a.curve_thresh)

        if smooth:                                               # video only: damp frame-to-frame jitter
            for key, attr in (("offset", "off_ema"), ("curv", "curv_ema")):
                if la[key] is not None:
                    old = getattr(self, attr)
                    setattr(self, attr, la[key] if old is None else 0.7 * old + 0.3 * la[key])
            if la["curv"] is not None:
                la["curv"] = self.curv_ema
                la["curve"] = ("RIGHT CURVE" if self.curv_ema > a.curve_thresh else
                               "LEFT CURVE" if self.curv_ema < -a.curve_thresh else "STRAIGHT")
            if la["ok"]:
                la["offset"] = self.off_ema
                la["center_x"] = w / 2 + self.off_ema * w / 2

        cv2.line(view, (w // 2, la["row_y"] - 30), (w // 2, la["row_y"] + 30), (255, 255, 255), 2)
        if la["ok"]:
            cv2.circle(view, (int(la["center_x"]), la["row_y"]), 9, (0, 255, 0), -1)
            off = la["offset"]
            hint = "STRAIGHT" if abs(off) < 0.08 else ("STEER LEFT" if off < 0 else "STEER RIGHT")
            put_text(view, f"offset {off:+.2f}  {hint}", (10, h - 50), 0.8)
        else:
            put_text(view, "lane center: not found", (10, h - 50), 0.8, (0, 165, 255))
        if fps is not None:
            put_text(view, f"FPS {fps:.1f}", (10, h - 14), 0.8)

        RW = 640
        ph = (a.display_height - 200) // 2
        s2 = min(RW / crop.shape[1], ph / crop.shape[0])
        small = cv2.resize(crop, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
        out2, _ = draw_lanes(small, polys, cls_ids, confs, self.names, s2, (0, 0), draw=True,
                             label_conf=a.min_label_conf)
        right = np.zeros((a.display_height, RW, 3), np.uint8)
        put_text(right, "1) Preprocessed input (rotate + road crop)", (8, 22), 0.55)
        right[30:30 + ph] = fit(small, RW, ph)
        put_text(right, "2) Model output (YOLOv8-seg)", (8, 30 + ph + 24), 0.55)
        right[30 + ph + 32:30 + 2 * ph + 32] = fit(out2, RW, ph)
        y = 30 + 2 * ph + 64
        counts = {}
        for c in cls_ids:
            counts[self.names[c]] = counts.get(self.names[c], 0) + 1
        short = ", ".join(f"{n} x{k}" for n, k in counts.items()) or "none"
        put_text(right, "Detected:", (8, y), 0.55)
        put_text(right, short, (8, y + 24), 0.45)               # own line so it never runs off the panel
        cv = "n/a" if la["curv"] is None else f"{la['curv']:+.3f}"
        put_text(right, f"Road pattern (estimate): {la['curve']}  (curv {cv})", (8, y + 52), 0.55)
        put_text(right, f"Model {ms:.0f} ms | {len(polys)} lane(s) | conf >= {a.conf}", (8, y + 80), 0.55)

        info = dict(lanes=len(polys), classes=counts, offset=la["offset"], pattern=la["curve"], curv=la["curv"], ms=ms)
        return np.hstack([view, right]), info


def truth_from_name(name):
    n = name.lower()
    for key, lab in (("straight", "STRAIGHT"), ("left", "LEFT CURVE"), ("right", "RIGHT CURVE")):
        if n.startswith(key) or f"_{key}" in n:
            return lab
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="video file, webcam index, image, or folder of images")
    ap.add_argument("--model", default="best.pt")
    ap.add_argument("--rotate", choices=["none", "cw", "ccw", "180"], default="none")
    ap.add_argument("--roi_top", type=float, default=0.15, help="road crop: top (fraction of height)")
    ap.add_argument("--roi_bottom", type=float, default=0.42, help="road crop: bottom (above the dashboard)")
    ap.add_argument("--no_crop", action="store_true", help="feed the whole frame to the model")
    ap.add_argument("--curve_thresh", type=float, default=0.03,
                    help="lower = more sensitive curve estimate (tune with the printed curv values)")
    ap.add_argument("--imgsz", type=int, default=640, help="smaller (e.g. 480) = faster")
    ap.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    ap.add_argument("--min_label_conf", type=float, default=0.5, help="only print class labels above this")
    ap.add_argument("--display_height", type=int, default=900)
    ap.add_argument("--save", default="", help="optional output .mp4 of the annotated video demo")
    ap.add_argument("--out_dir", default="", help="save annotated images here (image/folder sources)")
    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--no_realtime", action="store_true", help="don't slow video to its fps")
    args = ap.parse_args()

    from ultralytics import YOLO  # imported here so --help works without it
    pipe = LanePipeline(YOLO(args.model), args)
    win = "Team Jadiktus - lane detection"
    Path("results/screens").mkdir(parents=True, exist_ok=True)

    p = Path(args.source)
    if p.is_dir() or p.suffix.lower() in IMG_EXT:
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        if args.out_dir:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        rows = []
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            comp, info = pipe.run(frame)
            truth = truth_from_name(f.name)
            off = "n/a" if info["offset"] is None else format(info["offset"], "+.2f")
            cv = "n/a" if info["curv"] is None else format(info["curv"], "+.3f")
            print(f"{f.name}: {info['lanes']} lane(s) {info['classes']} | offset {off} | curv {cv} | "
                  f"pattern {info['pattern']}" + (f" | truth {truth}" if truth else ""))
            rows.append([f.name, truth or "", info["pattern"], off, cv, info["lanes"]])
            if args.out_dir:
                cv2.imwrite(str(Path(args.out_dir) / f"{f.stem}_annotated.jpg"), comp)
            if not args.no_display:
                cv2.imshow(win, comp)
                if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                    break
        cv2.destroyAllWindows()
        lab = [r for r in rows if r[1]]
        if lab:
            ok = sum(r[1] == r[2] for r in lab)
            print(f"\nroad-pattern accuracy on {len(lab)} named frames: {ok}/{len(lab)} = {100 * ok / len(lab):.0f}%")
            for t in ("STRAIGHT", "LEFT CURVE", "RIGHT CURVE"):
                sub = [r for r in lab if r[1] == t]
                if sub:
                    print(f"  {t:12} {sum(r[2] == t for r in sub)}/{len(sub)}")
        if rows and args.out_dir:
            with open(Path(args.out_dir) / "results.csv", "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["file", "truth", "predicted", "offset", "curv", "lanes"])
                wr.writerows(rows)
        return

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, show_overlay, paused = None, True, False
    fps_ema, n, comp = None, 0, None
    while True:
        t0 = time.perf_counter()
        if not paused or comp is None:
            ok, frame = cap.read()
            if not ok:
                break
            comp, _ = pipe.run(frame, show_overlay, fps_ema, smooth=True)
            n += 1
            if args.save and writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                         (comp.shape[1], comp.shape[0]))
            if writer is not None:
                writer.write(comp)
        if not args.no_display:
            cv2.imshow(win, comp)
            dt = time.perf_counter() - t0
            wait = 1 if args.no_realtime or not isinstance(src, str) else max(1, int((1 / src_fps - dt) * 1000))
            k = cv2.waitKey(wait) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("o"):
                show_overlay = not show_overlay
            elif k == ord(" "):
                paused = not paused
            elif k == ord("s"):
                cv2.imwrite(f"results/screens/screen_{int(time.time())}.png", comp)
        inst = 1.0 / max(time.perf_counter() - t0, 1e-6)
        fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"processed {n} frames")


if __name__ == "__main__":
    main()
