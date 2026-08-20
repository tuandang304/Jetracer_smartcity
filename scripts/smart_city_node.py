#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS node cho bài Smart City - mô hình thực thi "frame mới nhất".

Khác với `notebooks/run_smart_city.py` (vòng lặp tự kéo frame, tiện cho notebook
và chạy ngoại tuyến), node này gắn thẳng vào callback của subscriber với
`queue_size=1`, đúng mô hình thực thi trong báo cáo (main.pdf, Mục III-A): frame
nào tới trong lúc đang suy luận thì bị bỏ, luồng spinner không bao giờ phải chờ.

Chạy::

    roslaunch jetracer smart_city.launch signs:=5 throttle:=0.18

Xuất phát: node chờ tới khi nhận `true` trên `~start` (hoặc đặt `auto_start`)::

    rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"

Theo dõi trong lúc chạy::

    rostopic echo /smart_city/status
"""

import os
import sys

import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PACKAGE_ROOT, 'notebooks'))

from smart_city import config                                      # noqa: E402
from smart_city.detector import SignDetector                       # noqa: E402
from smart_city.fsm import SmartCityFSM                            # noqa: E402
from smart_city.onnx_engine import ONNXEngine                      # noqa: E402
from smart_city.pure_pursuit import PurePursuitController          # noqa: E402
from smart_city.run_logger import RunLogger                        # noqa: E402
from smart_city.runner import Actuator, SmartCityRunner            # noqa: E402
from smart_city.stop_line import StopLineDetector                  # noqa: E402
from smart_city.waypoints import build_waypoint_source             # noqa: E402


def resolve(path):
    """Đường dẫn tương đối được hiểu là so với gốc package, không phải cwd."""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PACKAGE_ROOT, 'notebooks', path))


def main():
    rospy.init_node('smart_city', anonymous=False)

    topic = rospy.get_param('~topic', config.CAMERA_TOPIC)
    throttle = rospy.get_param('~throttle', config.BASE_THROTTLE)
    lookahead = rospy.get_param('~lookahead', config.LOOKAHEAD)
    dry_run = rospy.get_param('~dry_run', False)
    auto_start = rospy.get_param('~auto_start', False)
    num_signs = int(rospy.get_param('~signs', 0))
    time_limit = rospy.get_param('~time_limit', config.RUN_TIME_LIMIT_S)
    detector_model = resolve(rospy.get_param('~detector_model',
                                             config.DETECTOR_MODEL))
    lane_model_path = resolve(rospy.get_param('~lane_model', config.LANE_MODEL))
    log_dir = resolve(rospy.get_param('~log_dir', config.LOG_DIR))

    rospy.loginfo('[smart_city] nạp bộ nhận diện: %s', detector_model)
    detector = SignDetector(ONNXEngine(detector_model))
    waypoint_source = build_waypoint_source(lane_model_path)

    car = None
    if not dry_run:
        try:
            from jetracer.nvidia_racecar import NvidiaRacecar
            car = NvidiaRacecar()
        except Exception as exc:
            rospy.logwarn('[smart_city] không nạp được NvidiaRacecar (%s), '
                          'chuyển sang dry-run.', exc)
            dry_run = True

    logger = RunLogger(log_dir=log_dir)
    status_pub = rospy.Publisher('~status', String, queue_size=1)

    runner = SmartCityRunner(
        camera=None,                      # chế độ callback không cần polling
        detector=detector,
        waypoint_source=waypoint_source,
        actuator=Actuator(car, dry_run=dry_run),
        fsm=SmartCityFSM(),
        tracker=PurePursuitController(lookahead=lookahead),
        stop_line_detector=StopLineDetector(),
        logger=logger,
        base_throttle=throttle,
        time_limit_s=time_limit,
        on_frame=lambda ctx: status_pub.publish(String(
            '%s|cmd=%s|steer=%.2f|thr=%.2f|fps=%.1f|e2e=%.0fms|signs=%d|t=%.0fs'
            % (ctx['decision'].state, ctx['decision'].command, ctx['steering'],
               ctx['throttle'], ctx['fps'], ctx['t_e2e_ms'],
               ctx['decision'].signs_read, ctx['elapsed_s'])
        )),
        verbose=True,
    )

    def shutdown():
        runner.stop('ROS shutdown')
        summary = runner.summary(num_signs=num_signs or None)
        stats = logger.close(extra_summary=summary)
        rospy.loginfo('[smart_city] biển đọc được %d, thời gian %.1f s',
                      summary['signs_read'], summary['elapsed_s'])
        rospy.loginfo('[smart_city] độ trễ đầu-cuối p99 %.1f ms / %.0f ms',
                      stats['e2e_ms_p99'], stats['e2e_budget_ms'])
        rospy.loginfo('[smart_city] log: %s', logger.path)

    rospy.on_shutdown(shutdown)

    def on_start(msg):
        if msg.data and not runner.running:
            rospy.loginfo('[smart_city] nhận hiệu lệnh xuất phát')
            runner.start()

    rospy.Subscriber('~start', Bool, on_start, queue_size=1)

    # queue_size=1 + mutex không chặn trong runner = chính sách "frame mới nhất".
    rospy.Subscriber(topic, Image, runner.ros_callback, queue_size=1,
                     buff_size=2 ** 22)
    rospy.loginfo('[smart_city] subscribe %s', topic)

    if auto_start:
        runner.start()
    else:
        rospy.loginfo('[smart_city] đang chờ: '
                      'rostopic pub -1 %s/start std_msgs/Bool "data: true"',
                      rospy.get_name())

    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
