# Hand-gesture hologram (YOLO26 hand pose)

A YOLO pose model finds the 21 keypoints of each hand; those keypoints drive a
3D arc-reactor hologram that follows the hand, rotates, zooms and explodes.

## Setup

1. Python 3.10 or newer.
2. `pip install -r requirements.txt`
3. `python download_model.py` (fetches the weights, ~25 MB)
4. Run:
   - webcam: `python main.py --source 0`
   - video: `python main.py --source clip.mp4 --output out.mp4`
   - split screen like the demo: `python main.py --source clip.mp4 --layout split --output out.mp4`

## Gestures

| Gesture | Effect |
| --- | --- |
| pinch (thumb + index) | grab the hologram, move to drag, hand tilt rotates it |
| both hands | distance between palms sets the zoom |
| open palm | explode the reactor into its parts |
| fist | assemble it back |

## Files

- `main.py` camera/video loop, drawing, HUD
- `gestures.py` keypoints -> pinch / open palm / fist / roll
- `hologram.py` the 3D model and the software renderer (NumPy + OpenCV only)
- `demo/hologram_demo.mp4` the result on a reference clip

## Model

`yolo26_hand_pose` (YOLO26s-pose, 21 keypoints per hand, single `hand` class),
trained on the Ultralytics Hand Keypoints dataset (18,776 images, MediaPipe labels).
Weights: https://huggingface.co/poptoz/yolo26-hand-pose-face-detection

## Notes

- Runs on CPU. About 3-5 fps at 1080p; `--imgsz 480` is faster but misses more hands.
- Detection confidence defaults to 0.20. Small, blurred or overlapping hands are the weak case.
