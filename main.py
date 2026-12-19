"""YOLO hand-pose -> gesture-driven 3D hologram.

Usage:
    python main.py --source 0                      # webcam
    python main.py --source clip.mp4 --output out.mp4
"""

import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

import gestures as G
import hologram as H

BONES = [(0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20),
         (0, 17)]


def draw_hands(frame, hands):
    for hd in hands:
        kp = hd.kp.astype(int)
        for a, b in BONES:
            cv2.line(frame, tuple(kp[a]), tuple(kp[b]), (0, 235, 255), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(kp):
            r = 5 if i in G.TIPS else 3
            cv2.circle(frame, (x, y), r, (60, 255, 120), -1, cv2.LINE_AA)
        px, py = hd.palm_center().astype(int)
        cv2.putText(frame, hd.label(), (px - 40, py - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 235, 255), 2, cv2.LINE_AA)


def draw_hud(frame, st, n_hands, fps):
    h = frame.shape[0]
    cv2.putText(frame, "YOLO26 hand-pose  |  arc reactor hologram", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(frame, f"hands: {n_hands}   gesture: {st.status}", (18, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 255, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"explode {st.explode:0.2f}   yaw {st.yaw:0.2f}   fps {fps:0.1f}",
                (18, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (175, 195, 215), 1, cv2.LINE_AA)
    cv2.putText(frame, "pinch = grab/rotate    two hands = zoom    open palm = explode    fist = assemble",
                (18, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (155, 170, 185), 1, cv2.LINE_AA)


def fit_cover(img, width, height):
    """Scale to fill width x height, crop the overflow from the top."""
    ih, iw = img.shape[:2]
    s = max(width / iw, height / ih)
    r = cv2.resize(img, (int(round(iw * s)), int(round(ih * s))), interpolation=cv2.INTER_AREA)
    y = 0 if r.shape[0] > height else (height - r.shape[0]) // 2
    x = (r.shape[1] - width) // 2
    return r[y:y + height, x:x + width]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index or video path")
    ap.add_argument("--output", default="", help="write annotated video here")
    ap.add_argument("--model", default="models/yolo26_hand_pose.pt")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--layout", choices=["overlay", "split"], default="overlay",
                    help="overlay on the camera, or camera on top and a dark hologram panel below")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="preview window (press q to quit)")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"model not found: {args.model}  (run: python download_model.py)")
    model = YOLO(args.model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    W, Hh = cam_w, cam_h
    if args.layout == "split":
        if cam_h > cam_w:
            W, Hh = 1080, 1920
        else:
            W, Hh = 1280, 960
        cam_band = int(Hh * 0.45)
        scene_h = Hh - cam_band
        scale_fix = 0.9
    else:
        scale_fix = 1.0

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, Hh))

    st = G.GestureState(cam_w, cam_h)
    n = 0
    t_prev = time.time()
    fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if args.max_frames and n > args.max_frames:
                break

            res = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            hands = G.parse_hands(res, min_conf=max(0.2, args.conf))
            st.update(hands, cam_w, cam_h, dt=1.0 / fps_in)

            if args.layout == "split":
                cam = fit_cover(frame.copy(), W, cam_band)
                draw_hands(cam, hands)
                scene = H.scene_background(scene_h, W, st.t)
                cx = W * 0.5 + (st.center[0] - cam_w * 0.5) * 0.55
                cy = scene_h * 0.5 + (st.center[1] - cam_h * 0.5) * 0.55
                lim = 0.40 * min(W, scene_h)
                sc = min(st.scale * scale_fix, lim / (1.0 + 0.35 * st.explode))
                cx = float(np.clip(cx, W * 0.3, W * 0.7))
                cy = float(np.clip(cy, scene_h * 0.3, scene_h * 0.7))
                scene = H.render(scene, (cx, cy), sc, st.yaw, st.pitch,
                                 st.roll, st.explode, st.t, bg_dim=1.0)
                canvas = np.vstack([cam, scene])
            else:
                draw_hands(frame, hands)
                lim = 0.34 * min(W, Hh)
                sc = min(st.scale, lim / (1.0 + 0.35 * st.explode))
                canvas = H.render(frame, st.center, sc, st.yaw, st.pitch, st.roll,
                                  st.explode, st.t, bg_dim=0.55)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            draw_hud(canvas, st, len(hands), fps)

            if writer is not None:
                writer.write(canvas)
            if args.show:
                cv2.imshow("hand hologram", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if n % 30 == 0:
                print(f"frame {n}  hands={len(hands)}  gesture={st.status}  fps={fps:0.1f}", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f"done: {n} frames" + (f" -> {args.output}" if args.output else ""))


if __name__ == "__main__":
    main()
