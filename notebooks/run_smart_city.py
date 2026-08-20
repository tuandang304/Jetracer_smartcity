#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Điểm chạy bài Smart City - Jetson AI Racer Challenge 2026.

Trên xe (Jetson Nano), sau khi đã bật camera::

    roslaunch jetracer csi_camera.launch          # cửa sổ terminal khác
    cd ~/catkin_ws/src/jetracer/notebooks
    python3 run_smart_city.py --signs 5

Chạy khô (nạp mô hình, xử lý ảnh thật, KHÔNG cấp điện cho motor)::

    python3 run_smart_city.py --dry-run

Chạy thử trên PC, phát lại ảnh hoặc video, không cần ROS::

    python3 run_smart_city.py --images ../data/train/images --limit 200 \
        --record ../logs/offline.avi

Xe chỉ lăn bánh sau khi có hiệu lệnh xuất phát: mặc định là gõ ENTER, hoặc dùng
`--start-delay N` để tự chạy sau N giây, hoặc `--auto-start` để chạy ngay.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from smart_city import config                                    # noqa: E402
from smart_city.detector import SignDetector                     # noqa: E402
from smart_city.fsm import SmartCityFSM                          # noqa: E402
from smart_city.pure_pursuit import PurePursuitController        # noqa: E402
from smart_city.run_logger import RunLogger                      # noqa: E402
from smart_city.runner import Actuator, SmartCityRunner, annotate  # noqa: E402
from smart_city.stop_line import StopLineDetector                # noqa: E402
from smart_city.waypoints import build_waypoint_source           # noqa: E402
from smart_city import scoring                                   # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Chạy bài Smart City',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_argument_group('nguồn ảnh')
    source.add_argument('--topic', default=config.CAMERA_TOPIC,
                        help='topic camera ROS')
    source.add_argument('--images', help='chạy ngoại tuyến từ thư mục ảnh')
    source.add_argument('--video', help='chạy ngoại tuyến từ file video')
    source.add_argument('--limit', type=int,
                        help='số frame tối đa khi chạy ngoại tuyến')

    models = parser.add_argument_group('mô hình')
    models.add_argument('--detector-model', default=config.DETECTOR_MODEL)
    models.add_argument('--lane-model', default=config.LANE_MODEL)
    models.add_argument('--cpu', action='store_true',
                        help='ép chạy CPU (bỏ TensorRT/CUDA)')

    driving = parser.add_argument_group('điều khiển')
    driving.add_argument('--throttle', type=float, default=config.BASE_THROTTLE)
    driving.add_argument('--lookahead', type=float, default=config.LOOKAHEAD)
    driving.add_argument('--dry-run', action='store_true',
                         help='không cấp lệnh cho motor')
    driving.add_argument('--time-limit', type=float,
                         default=config.RUN_TIME_LIMIT_S)
    driving.add_argument('--rate', type=float, default=0.0,
                         help='giới hạn tần số vòng lặp (0 = chạy hết sức)')

    run = parser.add_argument_group('lượt chạy')
    run.add_argument('--signs', type=int, default=0,
                     help='tổng số biển báo trên sa bàn, để ước lượng điểm')
    run.add_argument('--auto-start', action='store_true')
    run.add_argument('--start-delay', type=float, default=0.0)
    run.add_argument('--log-dir', default=config.LOG_DIR)
    run.add_argument('--no-log', action='store_true')
    run.add_argument('--record', help='ghi video có chú thích ra file')
    run.add_argument('--show', action='store_true',
                     help='hiện cửa sổ debug (cần màn hình)')
    return parser.parse_args(argv)


def build_camera(args):
    if args.images:
        from smart_city.camera import ImageFolderCamera
        return ImageFolderCamera(args.images, limit=args.limit)
    if args.video:
        from smart_city.camera import VideoFileCamera
        return VideoFileCamera(args.video)
    from smart_city.camera import LatestFrameCamera
    return LatestFrameCamera(topic=args.topic)


def build_engine(path, args):
    from smart_city.onnx_engine import ONNXEngine

    return ONNXEngine(path, force_cpu=args.cpu)


def wait_for_start(args):
    """Chờ hiệu lệnh xuất phát của BTC."""
    if args.auto_start:
        return
    if args.start_delay > 0:
        print('[start] xuất phát sau %.1f s ...' % args.start_delay)
        time.sleep(args.start_delay)
        return
    try:
        input('[start] Nhấn ENTER khi có hiệu lệnh xuất phát ... ')
    except (EOFError, KeyboardInterrupt):
        pass


def main(argv=None):
    args = parse_args(argv)
    offline = bool(args.images or args.video)

    print('=' * 72)
    print(' SMART CITY - Jetson AI Racer Challenge 2026')
    print('=' * 72)
    print(scoring.format_marginal_costs(args.signs or 5))
    print()
    print('  => Ở Smart City, một biển báo bị bỏ sót đắt hơn nhiều so với vài')
    print('     chục giây chạy chậm. Chạy CHẮC, đừng chạy NHANH.')
    print('=' * 72)

    detector = SignDetector(build_engine(args.detector_model, args))
    waypoint_source = build_waypoint_source(
        args.lane_model,
        engine_factory=lambda path: build_engine(path, args),
    )
    camera = build_camera(args)

    car = None
    if not args.dry_run and not offline:
        try:
            from jetracer.nvidia_racecar import NvidiaRacecar
            car = NvidiaRacecar()
        except Exception as exc:
            print('[car] không nạp được NvidiaRacecar (%s) - chuyển sang dry-run.'
                  % exc)

    logger = None if args.no_log else RunLogger(log_dir=args.log_dir)
    writer = [None]                       # list để closure ghi được vào

    def on_frame(context):
        if not (args.record or args.show):
            return
        import cv2

        frame = annotate(context, detector)
        if args.record:
            if writer[0] is None:
                directory = os.path.dirname(os.path.abspath(args.record))
                if directory and not os.path.isdir(directory):
                    os.makedirs(directory)
                writer[0] = cv2.VideoWriter(
                    args.record, cv2.VideoWriter_fourcc(*'MJPG'), 20.0,
                    (context['width'], context['height']),
                )
            writer[0].write(frame)
        if args.show:
            cv2.imshow('smart city', frame)
            cv2.waitKey(1)

    runner = SmartCityRunner(
        camera=camera,
        detector=detector,
        waypoint_source=waypoint_source,
        actuator=Actuator(car, dry_run=args.dry_run or offline),
        fsm=SmartCityFSM(),
        tracker=PurePursuitController(lookahead=args.lookahead),
        stop_line_detector=StopLineDetector(),
        logger=logger,
        base_throttle=args.throttle,
        time_limit_s=args.time_limit,
        on_frame=on_frame,
    )

    if not offline:
        wait_for_start(args)

    runner.start()
    try:
        runner.spin(rate_hz=args.rate or None)
    finally:
        runner.stop('kết thúc')
        camera.close()
        if writer[0] is not None:
            writer[0].release()
            print('[record] đã ghi %s' % args.record)

    summary = runner.summary(num_signs=args.signs or None)
    print()
    print('-' * 72)
    print('KẾT QUẢ LƯỢT CHẠY')
    print('  chu kỳ           : %d' % summary['cycles'])
    print('  thời gian        : %.1f s' % summary['elapsed_s'])
    print('  biển đọc được    : %d' % summary['signs_read'])
    print('  đèn đã tuân thủ  : %d' % summary['lights_obeyed'])
    print('  lỗi cán vạch dừng: %d' % summary['stop_line_violations'])
    if 'score' in summary:
        score = summary['score']
        print('  điểm ước lượng   : %.1f  (biển %.1f + thời gian %.1f - phạt %.1f)'
              % (score['total'], score['sign_score'], score['time_score'],
                 score['penalty']))
        print('  quy về 40%%       : %.2f điểm chung cuộc' % score['weighted'])

    if logger is not None:
        stats = logger.close(extra_summary=summary)
        print('  log              : %s' % logger.path)
        print('  vòng lặp         : trung vị %.1f ms, p99 %.1f ms'
              % (stats['loop_ms_median'], stats['loop_ms_p99']))
        print('  FPS              : trung vị %.1f, phân vị 5 %.1f'
              % (stats['fps_median'], stats['fps_p5']))
        print('  độ trễ đầu-cuối  : p99 %.1f ms / ngân sách %.0f ms  -> %s'
              % (stats['e2e_ms_p99'], stats['e2e_budget_ms'],
                 'ĐẠT' if stats['e2e_within_budget'] else 'VƯỢT NGƯỠNG'))
    print('-' * 72)
    return 0


if __name__ == '__main__':
    sys.exit(main())
