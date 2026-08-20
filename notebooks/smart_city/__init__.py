# -*- coding: utf-8 -*-
"""Gói giải bài Smart City - Jetson AI Racer Challenge 2026.

Thứ tự các tầng (báo cáo main.pdf, Hình 1):

    camera -> vạch dừng + nhận diện biển báo -> FSM -> quỹ đạo có điều kiện
           -> Pure Pursuit -> chấp hành,  toàn bộ có ghi log và đo độ trễ.

Dùng nhanh::

    from smart_city import build_stack
    stack = build_stack(dry_run=False)
    stack['runner'].start()
    stack['runner'].spin()

Từng thành phần thì import thẳng từ module của nó::

    from smart_city.detector import SignDetector
    from smart_city.fsm import SmartCityFSM

`__init__` cố tình CHỈ nạp `config` (thuần hằng số, không phụ thuộc gì nặng).
Nạp sẵn cả gói ở đây sẽ kéo theo cv2 và toàn bộ module mỗi lần `import
smart_city` - tốn bộ nhớ vô ích trên Nano - và làm `python -m smart_city.<mod>`
chạy module hai lần, sinh RuntimeWarning của runpy.

Các module cũ `traffic_fsm.py`, `decision.py`, `processor.py` được giữ nguyên để
notebook cũ không hỏng, nhưng đã được thay thế bởi `fsm.py` và `detector.py`
(xem README.md trong thư mục này).
"""

from . import config                                       # noqa: F401

__all__ = ['config', 'build_stack', 'annotate']


def annotate(context, detector=None):
    """Vẽ trạng thái một chu kỳ lên ảnh debug. Xem `runner.annotate`."""
    from .runner import annotate as _annotate

    return _annotate(context, detector)


def build_stack(
    camera=None,
    car=None,
    detector_model=None,
    lane_model_path=None,
    base_throttle=None,
    dry_run=False,
    log_dir=None,
    run_name=None,
    on_frame=None,
    verbose=True,
):
    """Dựng sẵn toàn bộ đường ống với cấu hình mặc định.

    Trả về dict chứa mọi thành phần để notebook có thể chỉnh từng cái một.
    `camera=None` sẽ tự tạo `LatestFrameCamera` trên topic mặc định.
    """
    from .camera import LatestFrameCamera
    from .detector import SignDetector
    from .onnx_engine import ONNXEngine
    from .run_logger import RunLogger
    from .runner import Actuator, SmartCityRunner
    from .waypoints import build_waypoint_source

    detector_model = detector_model or config.DETECTOR_MODEL

    detector = SignDetector(ONNXEngine(detector_model, verbose=verbose))
    waypoint_source = build_waypoint_source(
        lane_model_path or config.LANE_MODEL, verbose=verbose
    )

    if camera is None:
        camera = LatestFrameCamera()

    logger = RunLogger(log_dir=log_dir, run_name=run_name)
    actuator = Actuator(car, dry_run=dry_run)

    runner = SmartCityRunner(
        camera=camera,
        detector=detector,
        waypoint_source=waypoint_source,
        actuator=actuator,
        logger=logger,
        base_throttle=base_throttle,
        on_frame=on_frame,
        verbose=verbose,
    )

    return {
        'camera': camera,
        'detector': detector,
        'waypoint_source': waypoint_source,
        'actuator': actuator,
        'logger': logger,
        'runner': runner,
        'fsm': runner.fsm,
        'tracker': runner.tracker,
        'stop_line': runner.stop_line_detector,
    }
