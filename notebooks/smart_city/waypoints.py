# -*- coding: utf-8 -*-
"""Nguồn waypoint cho bộ bám quỹ đạo.

Có hai nguồn:

* `GeometricWaypointSource` - bám làn bằng xử lý ảnh cổ điển (`lane_centre.py`).
  **Đây là đường chính**, không cần dữ liệu huấn luyện.
* `ConditionedWaypointSource` - mô hình ResNet-18 điều kiện hoá theo lệnh trong
  báo cáo (`models/lane_conditioned.onnx`). Dùng nếu về sau đội gán nhãn đủ dữ
  liệu; khi đó nó thường bám đường mượt hơn ở các đoạn cong phức tạp.

`build_waypoint_source()` tự chọn: có file ONNX thì dùng mô hình, không thì dùng
bộ bám làn cổ điển.
"""

import os

import numpy as np

from . import config
from . import lane_model
from .lane_centre import LaneFollower


class ConditionedWaypointSource(object):
    """Suy luận waypoint từ ONNX hai đầu vào (ảnh + lệnh)."""

    name = 'conditioned'

    def __init__(self, engine, input_size=None):
        self.engine = engine
        self.input_size = input_size or config.LANE_INPUT_SIZE
        self.last_confidence = 1.0

        if len(engine.input_names) < 2:
            raise ValueError(
                'Mô hình quỹ đạo phải có 2 đầu vào (ảnh, lệnh) nhưng chỉ thấy %s. '
                'Có vẻ đây là mô hình hồi quy KHÔNG điều kiện hoá - nó sẽ lấy '
                'trung bình các quỹ đạo trái/phải tại giao lộ và đâm thẳng.'
                % engine.input_names
            )
        self.image_input = engine.input_names[0]
        self.command_input = engine.input_names[1]

    def predict(self, frame_bgr, command, turn_strength=0.0):
        tensor = lane_model.preprocess_image(frame_bgr, self.input_size)
        index = np.array(
            [config.COMMAND_TO_INDEX.get(command, 1)], dtype=np.int64
        )
        raw = self.engine.infer(**{
            self.image_input: tensor,
            self.command_input: index,
        })
        return np.asarray(raw, dtype=np.float32).reshape(-1, 2)

    def reset(self):
        pass


class GeometricWaypointSource(object):
    """Waypoint dựng từ hành lang chạy được quan sát bằng xử lý ảnh cổ điển."""

    name = 'geometric'

    def __init__(self, follower=None):
        self.follower = follower or LaneFollower()
        self.last_confidence = 0.0
        self.last_state = None

    def predict(self, frame_bgr, command, turn_strength=0.0):
        state = self.follower.analyse(frame_bgr, command, turn_strength)
        self.last_state = state
        self.last_confidence = state.get('confidence', 0.0)
        return self.follower.waypoints(frame_bgr, command, state=state)

    def reset(self):
        self.follower.reset()
        self.last_confidence = 0.0
        self.last_state = None

    # Tên cũ, giữ để mã đã viết trước đó không hỏng.
    @property
    def tracker(self):
        return self.follower


def build_waypoint_source(model_path=None, engine_factory=None, verbose=True):
    """Chọn nguồn waypoint.

    `engine_factory(path)` cho phép tiêm engine giả khi test; mặc định tạo
    `ONNXEngine` thật.
    """
    model_path = model_path or config.LANE_MODEL

    if os.path.exists(model_path):
        if engine_factory is None:
            from .onnx_engine import ONNXEngine
            engine_factory = ONNXEngine
        try:
            source = ConditionedWaypointSource(engine_factory(model_path))
            if verbose:
                print('[waypoints] mô hình quỹ đạo có điều kiện: %s' % model_path)
            return source
        except Exception as exc:
            print('[waypoints] không nạp được %s (%s), '
                  'chuyển sang bám làn cổ điển.' % (model_path, exc))

    if verbose:
        print('[waypoints] bám làn bằng xử lý ảnh cổ điển (không cần dữ liệu).')
        print('[waypoints] Hãy hiệu chỉnh trên sa bàn thật trước khi thi:')
        print('[waypoints]     python3 -m smart_city.lane_centre <thư_mục_ảnh>')
    return GeometricWaypointSource()
