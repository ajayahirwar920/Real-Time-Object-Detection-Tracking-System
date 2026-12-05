import cv2
import numpy as np
import onnxruntime as ort

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class Detector:
    """Wraps an ONNX YOLOv8 model: preprocess -> inference -> postprocess."""

    def __init__(self, model_path, conf_thres=0.40, iou_thres=0.50,
                 threads=2, allowed_classes=None, agnostic_nms=True):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])

        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.agnostic_nms = agnostic_nms
        self.allowed_classes = (
            None if allowed_classes is None else np.array(allowed_classes, dtype=int)
        )

    def _letterbox(self, img):
        h, w = img.shape[:2]
        ratio = min(self.size / h, self.size / w)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        left = (self.size - new_w) // 2
        top = (self.size - new_h) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas, ratio, left, top

    def detect(self, frame):
        """Returns an array of shape (N, 6): x1, y1, x2, y2, confidence, class_id."""
        H, W = frame.shape[:2]
        canvas, ratio, left, top = self._letterbox(frame)

        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.size, self.size), swapRB=True)
        output = self.session.run(None, {self.input_name: blob})[0]   # (1, 84, 2100)

        preds = output[0].T
        class_scores = preds[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        confs = class_scores[np.arange(len(preds)), class_ids]

        keep = confs >= self.conf_thres
        if self.allowed_classes is not None:
            keep &= np.isin(class_ids, self.allowed_classes)
        preds, class_ids, confs = preds[keep], class_ids[keep], confs[keep]
        if len(preds) == 0:
            return np.empty((0, 6), dtype=np.float32)

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - w / 2 - left) / ratio, 0, W)
        y1 = np.clip((cy - h / 2 - top) / ratio, 0, H)
        x2 = np.clip((cx + w / 2 - left) / ratio, 0, W)
        y2 = np.clip((cy + h / 2 - top) / ratio, 0, H)

        # Agnostic: all classes compete (one box per object). Otherwise shift classes apart.
        offset = 0.0 if self.agnostic_nms else class_ids * 4096.0
        nms_boxes = np.stack([x1 + offset, y1 + offset, x2 - x1, y2 - y1], axis=1)
        idx = cv2.dnn.NMSBoxes(nms_boxes.tolist(), confs.tolist(),
                               float(self.conf_thres), float(self.iou_thres))
        idx = np.array(idx, dtype=int).flatten()
        if len(idx) == 0:
            return np.empty((0, 6), dtype=np.float32)

        return np.stack([x1, y1, x2, y2, confs, class_ids], axis=1)[idx].astype(np.float32)