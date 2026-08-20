# -*- coding: utf-8 -*-
"""Nguồn ảnh camera theo mô hình "frame mới nhất" - báo cáo main.pdf, Mục III-A.

Vấn đề: camera CSI đẩy frame ở 65 FPS, còn một chu kỳ suy luận trên Jetson Nano
tốn hàng chục mili giây. Nếu callback chậm hơn publisher thì hàng đợi ROS phình
ra, RAM cạn dần và - tệ hơn - xe điều khiển theo ảnh đã cũ vài trăm mili giây.

Cách xử lý trong báo cáo:

* `queue_size=1` để ROS không tích luỹ backlog;
* callback được canh bằng mutex `acquire(blocking=False)`: frame nào rơi vào lúc
  đang suy luận thì **bỏ luôn**, không xếp hàng;
* luồng spinner không bao giờ phải chờ suy luận xong.

Cái giá phải trả là tần số điều khiển biến thiên theo thời gian suy luận, nhưng
đổi lại bộ nhớ bị chặn trên và độ cũ của ảnh cũng bị chặn trên - đúng thứ mà
ràng buộc 300 ms của đề bài (Mục 4.9) cần.

`cv_bridge` bị bỏ qua có chủ đích: bản đi kèm image JetPack này biên dịch cho
Python 2, nên ảnh được diễn giải trực tiếp từ buffer bằng NumPy.
"""

import os
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def decode_ros_image(msg):
    """sensor_msgs/Image hoặc CompressedImage -> mảng BGR của OpenCV.

    Dùng `msg.step` chứ không nhân tay width*channels: một số driver đệm thêm
    stride cho thẳng hàng bộ nhớ, và bỏ qua chi tiết đó sẽ làm ảnh bị xé chéo.
    """
    encoding = getattr(msg, 'encoding', '') or ''
    encoding = encoding.lower()

    if hasattr(msg, 'format') or 'compressed' in encoding:
        buffer_array = np.frombuffer(msg.data, np.uint8)
        return cv2.imdecode(buffer_array, cv2.IMREAD_COLOR)

    if 'rgba8' in encoding or 'bgra8' in encoding:
        channels = 4
    elif 'mono8' in encoding or '8uc1' in encoding:
        channels = 1
    else:
        channels = 3

    flat = np.frombuffer(msg.data, dtype=np.uint8)
    step = getattr(msg, 'step', 0)
    if step and step != msg.width * channels:
        image = flat.reshape(msg.height, step)[:, : msg.width * channels]
        image = image.reshape(msg.height, msg.width, channels)
    else:
        image = flat.reshape(msg.height, msg.width, channels)

    if channels == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if 'rgba8' in encoding:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if 'bgra8' in encoding:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if 'rgb8' in encoding:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


class LatestFrameCamera(object):
    """Subscriber chỉ giữ frame mới nhất, không bao giờ xếp hàng."""

    def __init__(self, topic=None, node_name='smart_city_camera',
                 init_node=True, on_frame=None):
        import rospy
        from sensor_msgs.msg import Image

        from . import config

        topic = topic or config.CAMERA_TOPIC

        if init_node:
            try:
                if not rospy.core.is_initialized():
                    rospy.init_node(node_name, anonymous=True,
                                    disable_signals=True)
            except Exception as exc:
                print('[camera] bỏ qua init_node: %s' % exc)

        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self.frames_received = 0
        self.frames_dropped = 0
        self.on_frame = on_frame

        self._sub = rospy.Subscriber(
            topic, Image, self._callback, queue_size=1, buff_size=2 ** 22
        )
        print('[camera] subscribe %s (queue_size=1)' % topic)

    def _callback(self, msg):
        import rospy

        # Không chặn: frame tới trong lúc đang xử lý thì bỏ, đừng xếp hàng.
        if not self._lock.acquire(False):
            self.frames_dropped += 1
            return
        try:
            frame = decode_ros_image(msg)
            if frame is None or frame.size == 0:
                return
            self._frame = frame
            try:
                self._stamp = msg.header.stamp.to_sec()
            except Exception:
                self._stamp = rospy.get_time()
            self.frames_received += 1
            if self.on_frame is not None:
                self.on_frame(frame, self._stamp)
        except Exception as exc:
            rospy.logerr_throttle(2.0, '[camera] lỗi giải mã: %s' % exc)
        finally:
            self._lock.release()

    def get_frame(self):
        """Frame mới nhất kèm mốc thời gian, hoặc (None, 0.0) nếu chưa có."""
        if not self._lock.acquire(False):
            return None, 0.0
        try:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._stamp
        finally:
            self._lock.release()

    def close(self):
        try:
            self._sub.unregister()
        except Exception:
            pass


class ImageFolderCamera(object):
    """Phát lại một thư mục ảnh - chạy thử toàn bộ đường ống trên PC.

    Dùng để kiểm tra tích hợp (nhận diện -> FSM -> quỹ đạo -> điều khiển) mà
    không cần xe, không cần ROS.
    """

    def __init__(self, folder, pattern=('*.jpg', '*.png'), loop=False,
                 fps=20.0, limit=None):
        import glob

        self.paths = []
        for extension in pattern:
            self.paths.extend(glob.glob(os.path.join(folder, extension)))
        self.paths.sort()
        if limit:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise IOError('Không có ảnh nào trong %s' % folder)

        self.loop = loop
        self.frames_received = 0
        self.frames_dropped = 0
        # `exhausted` báo cho runner biết đây là KẾT THÚC nguồn ảnh, khác hẳn
        # với camera ROS trả về None nghĩa là "chưa có frame nào".
        self.exhausted = False
        self._index = 0
        self._dt = 1.0 / max(1.0, fps)

    def __len__(self):
        return len(self.paths)

    def get_frame(self):
        if self._index >= len(self.paths):
            if not self.loop:
                self.exhausted = True
                return None, 0.0
            self._index = 0
        frame = cv2.imread(self.paths[self._index])
        self._index += 1
        self.frames_received += 1
        # Mốc thời gian THỰC lúc đọc, cùng hệ quy chiếu với đồng hồ của runner.
        # Nếu trả về mốc tương đối (index * dt) thì phép trừ now - stamp sẽ ra
        # con số vô nghĩa cỡ hàng tỉ mili giây trong cột latency_ms.
        return frame, time.time()

    def close(self):
        pass


class VideoFileCamera(object):
    """Đọc frame từ file video - để chạy thử toàn bộ đường ống trên PC."""

    def __init__(self, path, loop=False):
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise IOError('Không mở được video: %s' % path)
        self.loop = loop
        self.frames_received = 0
        self.frames_dropped = 0
        self.exhausted = False
        self._index = 0
        fps = self.capture.get(cv2.CAP_PROP_FPS) or 20.0
        self._dt = 1.0 / max(1.0, fps)

    def get_frame(self):
        ok, frame = self.capture.read()
        if not ok:
            if not self.loop:
                self.exhausted = True
                return None, 0.0
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if not ok:
                self.exhausted = True
                return None, 0.0
        self.frames_received += 1
        self._index += 1
        return frame, time.time()

    def close(self):
        self.capture.release()
