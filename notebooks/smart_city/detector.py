# -*- coding: utf-8 -*-
"""Nhận diện biển báo và đèn giao thông (YOLOv8, 6 lớp) cho bài Smart City.

Ba điểm khác biệt so với bản `processor.YOLOProcessor` cũ, đều là lỗi thật:

1. **Giải mã vector hoá.** Bản cũ lặp Python qua đủ 8400 anchor mỗi frame; riêng
   vòng lặp đó đã ngốn ~80-150 ms trên Jetson Nano, đủ để thổi bay ngân sách
   300 ms của đề bài (Mục 4.9) trước cả khi mạng chạy. Ở đây toàn bộ bước lọc
   làm bằng NumPy.
2. **Letterbox.** Ultralytics suy luận bằng letterbox (giữ tỉ lệ + đệm 114), còn
   bản cũ resize méo ảnh 640x480 -> 640x640. Biển tròn biến thành elip, khác
   phân phối lúc train.
3. **Ngưỡng theo từng lớp.** Đèn đỏ lấy ngưỡng 0.35, các lớp còn lại 0.50 (báo
   cáo, Mục III-C): bỏ sót đèn đỏ thì hủy lượt, còn báo nhầm chỉ tốn thời gian.

Mỗi detection trả về một dict CHUẨN dùng chung cho FSM, logger và phần vẽ debug:

    {'class_id', 'class_name', 'role', 'confidence',
     'bbox': [x1, y1, x2, y2] pixel trên ảnh gốc,
     'bbox_norm': [x1, y1, x2, y2] trong [0, 1],
     'area', 'area_norm', 'cx_norm', 'cy_norm', 'bottom_norm'}
"""

import numpy as np

try:
    import cv2
except ImportError:                      # cho phép test logic thuần trên máy không có OpenCV
    cv2 = None

from . import config


# ---------------------------------------------------------------------------
# Tiện ích hình học
# ---------------------------------------------------------------------------

def letterbox(image, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize giữ tỉ lệ rồi đệm, giống hệt Ultralytics lúc suy luận.

    Trả về (ảnh đã đệm, tỉ lệ scale r, (dw, dh) đệm mỗi bên).
    """
    height, width = image.shape[:2]
    new_h, new_w = new_shape
    ratio = min(float(new_h) / height, float(new_w) / width)
    unpad_w = int(round(width * ratio))
    unpad_h = int(round(height * ratio))

    if (width, height) != (unpad_w, unpad_h):
        image = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)

    dw = (new_w - unpad_w) / 2.0
    dh = (new_h - unpad_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return image, ratio, (dw, dh)


def nms_numpy(boxes, scores, iou_threshold):
    """NMS thuần NumPy trên box dạng [x1, y1, x2, y2]. Trả về chỉ số giữ lại.

    Viết tay thay vì dùng cv2.dnn.NMSBoxes vì bản OpenCV đi kèm JetPack không
    ổn định với API đó.
    """
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)

        order = rest[iou <= iou_threshold]

    return keep


# ---------------------------------------------------------------------------
# Bộ nhận diện
# ---------------------------------------------------------------------------

class SignDetector(object):
    """YOLOv8 ONNX -> danh sách biển báo/đèn đã lọc theo ngưỡng từng lớp."""

    def __init__(
        self,
        engine,
        classes=None,
        conf_thresholds=None,
        iou_threshold=None,
        input_size=None,
    ):
        self.engine = engine
        self.classes = list(classes or config.DETECTION_CLASSES)
        self.iou_threshold = (
            config.NMS_IOU_THRESHOLD if iou_threshold is None else iou_threshold
        )

        if conf_thresholds is None:
            thresholds = [config.conf_threshold(name) for name in self.classes]
        elif isinstance(conf_thresholds, dict):
            thresholds = [
                conf_thresholds.get(name, config.DEFAULT_CONF_THRESHOLD)
                for name in self.classes
            ]
        else:
            thresholds = list(conf_thresholds)
        self.thresholds = np.asarray(thresholds, dtype=np.float32)
        self.min_threshold = float(self.thresholds.min())

        # Kích thước đầu vào lấy thẳng từ graph, nên đổi imgsz lúc export
        # (ví dụ 640 -> 416 cho nhanh hơn) là chạy được ngay, không sửa code.
        self.input_size = input_size or engine.input_hw(0) or (640, 640)

    # -- tiền xử lý ---------------------------------------------------------

    def preprocess(self, frame_bgr):
        padded, ratio, pad = letterbox(frame_bgr, self.input_size)
        blob = padded[:, :, ::-1]                      # BGR -> RGB
        blob = blob.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(blob)[None], ratio, pad

    # -- hậu xử lý ----------------------------------------------------------

    def postprocess(self, raw_output, ratio, pad, frame_w, frame_h):
        """Giải mã tensor [1, 4+nc, N] của YOLOv8 (chưa có NMS trong graph)."""
        pred = np.asarray(raw_output)
        if pred.ndim == 3:
            pred = pred[0]
        # Ultralytics xuất [4+nc, N]; chuyển về [N, 4+nc].
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        num_classes = len(self.classes)
        if pred.shape[1] < 4 + num_classes:
            raise ValueError(
                'Output có %d cột, cần ít nhất %d cho %d lớp'
                % (pred.shape[1], 4 + num_classes, num_classes)
            )
        scores_all = pred[:, 4:4 + num_classes]

        class_ids = scores_all.argmax(axis=1)
        confidences = scores_all[np.arange(scores_all.shape[0]), class_ids]

        # Lọc một lần bằng ngưỡng thấp nhất rồi mới áp ngưỡng riêng từng lớp:
        # phép so sánh thứ nhất loại bỏ >99% anchor nên rẻ hơn nhiều.
        rough = confidences >= self.min_threshold
        if not rough.any():
            return []
        pred, class_ids, confidences = pred[rough], class_ids[rough], confidences[rough]

        keep = confidences >= self.thresholds[class_ids]
        if not keep.any():
            return []
        pred, class_ids, confidences = pred[keep], class_ids[keep], confidences[keep]

        # cx, cy, w, h (toạ độ trong ảnh đã letterbox) -> x1, y1, x2, y2 (ảnh gốc)
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        dw, dh = pad
        x1 = (cx - 0.5 * bw - dw) / ratio
        y1 = (cy - 0.5 * bh - dh) / ratio
        x2 = (cx + 0.5 * bw - dw) / ratio
        y2 = (cy + 0.5 * bh - dh) / ratio

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, frame_w - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, frame_h - 1)

        # NMS theo từng lớp: đèn đỏ và biển cấm có thể chồng nhau trên ảnh mà
        # vẫn là hai vật thể khác nhau, không được để lớp này đè lớp kia.
        detections = []
        for class_id in np.unique(class_ids):
            mask = class_ids == class_id
            cls_boxes = boxes[mask]
            cls_scores = confidences[mask]
            for index in nms_numpy(cls_boxes, cls_scores, self.iou_threshold):
                detections.append(
                    self._make_detection(
                        int(class_id),
                        float(cls_scores[index]),
                        cls_boxes[index],
                        frame_w,
                        frame_h,
                    )
                )

        detections.sort(key=lambda d: d['confidence'], reverse=True)
        return detections

    def _make_detection(self, class_id, confidence, box, frame_w, frame_h):
        x1, y1, x2, y2 = [float(v) for v in box]
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        name = self.classes[class_id] if class_id < len(self.classes) else str(class_id)
        return {
            'class_id': class_id,
            'class_name': name,
            'role': config.CLASS_ROLES.get(name, 'UNKNOWN'),
            'confidence': confidence,
            'bbox': [x1, y1, x2, y2],
            'bbox_norm': [
                x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h,
            ],
            'area': width * height,
            'area_norm': (width * height) / float(frame_w * frame_h),
            'cx_norm': (x1 + x2) / 2.0 / frame_w,
            'cy_norm': (y1 + y2) / 2.0 / frame_h,
            'bottom_norm': y2 / float(frame_h),
        }

    # -- API chính ----------------------------------------------------------

    def detect(self, frame_bgr):
        frame_h, frame_w = frame_bgr.shape[:2]
        blob, ratio, pad = self.preprocess(frame_bgr)
        raw = self.engine.infer(blob)
        return self.postprocess(raw, ratio, pad, frame_w, frame_h)

    # -- vẽ debug -----------------------------------------------------------

    COLORS = {
        'red-light': (0, 0, 255),
        'green-light': (0, 200, 0),
        'prohibition-sign': (0, 128, 255),
        'left-turn-sign': (255, 128, 0),
        'right-turn-sign': (255, 0, 128),
        'straight-ahead-sign': (255, 255, 0),
    }

    def draw(self, frame, detections, highlight=None):
        """Vẽ bbox lên ảnh (tại chỗ). `highlight` là detection đang chi phối FSM."""
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            color = self.COLORS.get(det['class_name'], (200, 200, 200))
            thickness = 3 if det is highlight else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            label = '%s %.2f' % (det['class_name'], det['confidence'])
            cv2.putText(
                frame, label, (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )
        return frame
