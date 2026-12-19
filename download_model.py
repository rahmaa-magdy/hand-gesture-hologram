"""Download the pretrained YOLO26 hand-pose ONNX model and verify its SHA-256."""

import hashlib
import os
import urllib.request

URL = ("https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/"
       "models/yolo26_hand_pose_fp32.onnx")
SHA256 = "bb30b4fe016db42764dd9fd8a1d809828c3bc897043eae750230545af5e71aaa"
OUT = os.path.join("models", "yolo26_hand_pose_fp32.onnx")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


os.makedirs("models", exist_ok=True)
if os.path.exists(OUT) and digest(OUT) == SHA256:
    print(f"already there and verified: {OUT}")
    raise SystemExit(0)

print(f"downloading {URL}")
urllib.request.urlretrieve(URL, OUT)
got = digest(OUT)
if got != SHA256:
    os.remove(OUT)
    raise SystemExit(f"checksum mismatch\n  expected {SHA256}\n  got      {got}")
print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB, sha256 verified)")
