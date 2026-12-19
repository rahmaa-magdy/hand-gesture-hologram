"""Download the pretrained YOLO26 hand-pose weights (21 keypoints)."""

import os
import urllib.request

URL = ("https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/"
       "checkpoints/yolo26_hand_pose.pt")
OUT = os.path.join("models", "yolo26_hand_pose.pt")

os.makedirs("models", exist_ok=True)
if os.path.exists(OUT):
    print(f"already there: {OUT}")
else:
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
