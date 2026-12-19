"""YOLO26 hand-pose ONNX inference (onnxruntime, no torch)."""

import numpy as np
import cv2
import onnxruntime as ort


class HandPose:
    def __init__(self, path, size=640):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = resized
        return canvas, r, dw, dh

    def predict(self, frame, conf=0.20):
        """Return [{'conf', 'box', 'kps'}] with 21 keypoints in frame pixel coords."""
        lb, r, dw, dh = self._letterbox(frame)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = self.sess.run(None, {self.input_name: x})[0][0]  # (300, 69)

        hands = []
        for row in out:
            c = float(row[4])
            if c < conf:
                continue
            kp = row[6:69].reshape(21, 3)[:, :2].astype(np.float64).copy()
            kp[:, 0] = (kp[:, 0] - dw) / r
            kp[:, 1] = (kp[:, 1] - dh) / r
            box = np.array([(row[0] - dw) / r, (row[1] - dh) / r,
                            (row[2] - dw) / r, (row[3] - dh) / r])
            hands.append({"conf": c, "box": box, "kps": kp})
        return hands
