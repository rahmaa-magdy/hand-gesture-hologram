# Hand-gesture hologram (YOLO26 hand pose)

A YOLO pose model finds the 21 keypoints of each hand; those keypoints drive a
3D arc-reactor hologram that follows the hand, rotates, zooms and explodes.

## Setup

1. Python 3.10 or newer.
2. `pip install -r requirements.txt` (onnxruntime, OpenCV, NumPy - about 60 MB, no torch)
3. `python download_model.py` (downloads the 43 MB ONNX model and checks its SHA-256)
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
- `hand_pose.py` ONNX inference for the hand-pose model
- `gestures.py` keypoints -> pinch / open palm / fist / roll
- `hologram.py` the 3D model and the software renderer (NumPy + OpenCV only)
- `demo/hologram_demo.mp4` the result on a reference clip

## Model

YOLO26s-pose fine-tuned on hands: 21 keypoints per hand, single `hand` class,
trained on the Ultralytics Hand Keypoints dataset (18,776 images, MediaPipe labels).
Published at https://huggingface.co/poptoz/yolo26-hand-pose-face-detection and used
here as the FP32 ONNX export (`models/yolo26_hand_pose_fp32.onnx`), pinned by
SHA-256 `bb30b4fe016db42764dd9fd8a1d809828c3bc897043eae750230545af5e71aaa`
and run with onnxruntime. No pickle, no torch, nothing unpickled at load time.

## Notes

- Runs on CPU. About 2.5 fps at 1080p on a single core; a normal laptop is faster.
- Detection confidence defaults to 0.20. Small, blurred or overlapping hands are the weak case.
