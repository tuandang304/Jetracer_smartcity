# -*- coding: utf-8 -*-
"""Vòng thực thi bài Smart City - ghép toàn bộ các tầng lại với nhau.

Thứ tự các tầng KHÔNG tuỳ tiện (báo cáo main.pdf, Hình 1 và Mục III):

    vạch dừng (CV cổ điển)  ->  nhận diện biển báo  ->  FSM  ->  mô hình quỹ đạo
                                                                      |
                             chấp hành  <-  Pure Pursuit  <-----------+

FSM phải chạy TRƯỚC mô hình quỹ đạo, vì mô hình quỹ đạo được điều kiện hoá theo
lệnh tuyến đường mà chính FSM vừa chốt. Đảo thứ tự lại thì lệnh dùng để suy luận
sẽ trễ mất một frame - ngay tại giao lộ, chỗ nhạy cảm nhất.

Hai mạng chạy TUẦN TỰ, không song song: Nano chỉ có 4 GB dùng chung và chạy song
song sẽ buộc cả hai workspace TensorRT cùng thường trú (báo cáo, Mục VI). Cái giá
là tần số điều khiển bằng tổng hai thời gian suy luận.

Đo thời gian theo phương trình (3) và (4) của báo cáo:

    T_loop = T_pre + T_det + T_lane + T_ctrl,      f = 1 / T_loop
    T_e2e  <= 2 * T_loop + T_exp

Phương trình (4) mới là cái phải nằm dưới 300 ms, không phải T_loop: một biển
báo xuất hiện ngay sau khi frame vừa được lấy sẽ phải chờ hết chu kỳ đang chạy
rồi mới tới lượt chu kỳ của nó.
"""

import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from . import config
from . import lane_model
from .fsm import SmartCityFSM
from .pure_pursuit import PurePursuitController
from .stop_line import StopLineDetector


# ---------------------------------------------------------------------------
# Chấp hành
# ---------------------------------------------------------------------------

class Actuator(object):
    """Lớp đệm giữa quyết định và phần cứng.

    Nhận `NvidiaRacecar` (có thuộc tính `.steering` / `.throttle`), nhận cả
    `controller.RacecarController` (có `set_steering` / `set_throttle`), và nhận
    `None` để chạy khô trên PC.
    """

    def __init__(self, car=None, dry_run=False):
        self.car = car
        self.dry_run = dry_run or car is None
        self.steering = 0.0
        self.throttle = 0.0

    def apply(self, steering, throttle):
        self.steering = float(np.clip(steering, -1.0, 1.0))
        self.throttle = float(np.clip(throttle, -1.0, 1.0))
        if self.dry_run:
            return
        if hasattr(self.car, 'set_steering'):
            self.car.set_steering(self.steering)
            self.car.set_throttle(self.throttle)
        else:
            self.car.steering = self.steering
            self.car.throttle = self.throttle

    def stop(self):
        """Cắt ga nhưng GIỮ nguyên góc lái.

        Khi dừng đèn đỏ, báo cáo yêu cầu ga về 0 mà bánh lái vẫn hướng theo quỹ
        đạo dự định, để xe đi tiếp đúng hướng ngay khi đèn chuyển xanh.
        """
        self.apply(self.steering, 0.0)

    def emergency_stop(self):
        """Dừng hẳn và trả lái về thẳng - dùng khi kết thúc hoặc gặp lỗi."""
        self.apply(0.0, 0.0)


# ---------------------------------------------------------------------------
# Vòng chạy
# ---------------------------------------------------------------------------

class SmartCityRunner(object):

    def __init__(
        self,
        camera,
        detector,
        waypoint_source,
        actuator=None,
        fsm=None,
        tracker=None,
        stop_line_detector=None,
        logger=None,
        base_throttle=None,
        time_limit_s=None,
        frame_timeout_s=1.0,
        on_frame=None,
        verbose=True,
    ):
        self.camera = camera
        self.detector = detector
        self.waypoint_source = waypoint_source
        self.actuator = actuator or Actuator(None, dry_run=True)
        self.fsm = fsm or SmartCityFSM()
        self.tracker = tracker or PurePursuitController()
        self.stop_line_detector = (
            StopLineDetector() if stop_line_detector is None else stop_line_detector
        )
        self.logger = logger
        self.base_throttle = (
            config.BASE_THROTTLE if base_throttle is None else base_throttle
        )
        self.time_limit_s = (
            config.RUN_TIME_LIMIT_S if time_limit_s is None else time_limit_s
        )
        self.frame_timeout_s = frame_timeout_s
        self.on_frame = on_frame
        self.verbose = verbose

        self.running = False
        self.cycles = 0
        self.last_loop_ms = 0.0
        self.last_context = None
        self._last_frame_at = None

    # -- vòng đời -----------------------------------------------------------

    def start(self):
        """Nhận hiệu lệnh xuất phát của BTC và bắt đầu tính giờ."""
        self.tracker.reset()
        if hasattr(self.waypoint_source, 'reset'):
            # Bộ bám làn nhớ bề rộng làn và tim đường đã làm trơn; mang trạng
            # thái của lượt trước sang lượt sau sẽ làm mấy giây đầu lái sai.
            self.waypoint_source.reset()
        self.fsm.start()
        self.running = True
        self._last_frame_at = time.monotonic()
        if self.verbose:
            print('[runner] XUẤT PHÁT - giới hạn %.0f s' % self.time_limit_s)

    def stop(self, reason='dừng'):
        self.running = False
        self.actuator.emergency_stop()
        if self.fsm.state != config.STATE_FINISHED:
            self.fsm.finish(detail=reason)
        if self.verbose:
            print('\n[runner] %s sau %.1f s, %d chu kỳ'
                  % (reason, self.fsm.elapsed(), self.cycles))

    # -- một chu kỳ ---------------------------------------------------------

    def process_frame(self, frame, stamp=0.0):
        """Chạy đủ một chu kỳ nhận thức -> quyết định -> điều khiển.

        Mọi khoảng thời gian đo bằng `perf_counter` chứ không phải `time.time()`:
        đồng hồ hệ thống của Nano không có pin RTC nên hay nhảy khi máy bắt được
        mạng, và một cú nhảy như thế giữa lượt chạy sẽ làm hỏng cả số đo độ trễ
        lẫn thời gian tính điểm.
        """
        height, width = frame.shape[:2]

        # Một mốc đơn điệu duy nhất cho cả chu kỳ. FSM đo mọi khoảng thời gian
        # bằng đồng hồ đơn điệu, nên trộn `time.time()` vào đây sẽ làm
        # `fsm.elapsed()` ra một con số khổng lồ và lượt chạy bị kết thúc ngay
        # ở chu kỳ đầu tiên vì tưởng đã hết giờ.
        mono_now = time.monotonic()

        # --- T_pre: xử lý ảnh cổ điển ------------------------------------
        t0 = time.perf_counter()
        stop_line = self.stop_line_detector.detect(frame)
        t_pre = (time.perf_counter() - t0) * 1000.0

        # --- T_det: nhận diện biển báo / đèn ------------------------------
        t0 = time.perf_counter()
        try:
            detections = self.detector.detect(frame)
        except Exception as exc:
            detections = []
            print('[runner] lỗi detector: %s' % exc)
        t_det = (time.perf_counter() - t0) * 1000.0

        # --- FSM: chốt luật giao thông và lệnh tuyến đường -----------------
        t0 = time.perf_counter()
        decision = self.fsm.update(
            detections,
            stop_line=stop_line,
            now=mono_now,
            moving=self.actuator.throttle > 0.0,
        )
        t_fsm = (time.perf_counter() - t0) * 1000.0

        # --- T_lane: quỹ đạo, điều kiện hoá theo lệnh vừa chốt ------------
        turn_strength = self._turn_strength(decision, stop_line)
        t0 = time.perf_counter()
        try:
            waypoints = self.waypoint_source.predict(
                frame, decision.command, turn_strength
            )
        except Exception as exc:
            waypoints = np.zeros((0, 2), dtype=np.float32)
            print('[runner] lỗi mô hình quỹ đạo: %s' % exc)
        t_lane = (time.perf_counter() - t0) * 1000.0

        lane_confidence = getattr(self.waypoint_source, 'last_confidence', 1.0)

        # --- T_ctrl: bám quỹ đạo và chấp hành ------------------------------
        t0 = time.perf_counter()
        base = self.base_throttle
        if lane_confidence < config.LANE_CONFIDENCE_MIN:
            # Không quan sát được mép đường: chạy chậm lại thay vì lái mù.
            base *= config.LANE_LOW_CONFIDENCE_THROTTLE
        steering, throttle, target = self.tracker.update(
            waypoints, base_throttle=base
        )
        if decision.must_stop:
            # Ga = 0, góc lái vẫn giữ theo quỹ đạo (báo cáo, Mục III-C).
            self.actuator.apply(steering, 0.0)
            throttle = 0.0
        else:
            self.actuator.apply(steering, throttle)
        t_ctrl = (time.perf_counter() - t0) * 1000.0 + t_fsm

        # --- Đo đạc --------------------------------------------------------
        now = time.time()
        t_loop = t_pre + t_det + t_lane + t_ctrl
        t_e2e = 2.0 * t_loop + config.EXPOSURE_MS
        frame_age_ms = self._frame_age_ms(now, stamp, t_loop)

        self.cycles += 1
        self.last_loop_ms = t_loop
        self._last_frame_at = mono_now

        context = {
            'frame': frame,
            'width': width,
            'height': height,
            'detections': detections,
            'stop_line': stop_line,
            'decision': decision,
            'waypoints': waypoints,
            'target': target,
            'steering': steering,
            'throttle': throttle,
            'fps': 1000.0 / t_loop if t_loop > 0 else 0.0,
            'turn_strength': turn_strength,
            'lane_confidence': lane_confidence,
            't_pre_ms': t_pre,
            't_det_ms': t_det,
            't_lane_ms': t_lane,
            't_ctrl_ms': t_ctrl,
            't_loop_ms': t_loop,
            't_e2e_ms': t_e2e,
            'latency_ms': frame_age_ms,
            'elapsed_s': self.fsm.elapsed(mono_now),
        }
        self.last_context = context

        if self.logger is not None:
            # Ghi log KHÔNG bao giờ được phép làm hỏng một chu kỳ điều khiển.
            # Nếu để lỗi thoát ra đây, handler bao ngoài sẽ gọi emergency_stop
            # và xe đứng chết giữa sa bàn chỉ vì một vấn đề ghi file.
            try:
                self._log(context, now)
            except Exception as exc:
                print('[runner] lỗi ghi log (bỏ qua): %s' % exc)

        if self.on_frame is not None:
            try:
                self.on_frame(context)
            except Exception as exc:
                print('[runner] lỗi on_frame: %s' % exc)

        # Hết giờ thi đấu.
        if context['elapsed_s'] >= self.time_limit_s:
            self.stop('hết thời gian lượt chạy')

        return context

    @staticmethod
    def _turn_strength(decision, stop_line):
        """Mức độ nhắm về phía được lệnh, ∈ [0, 1].

        Đây là chỗ quyết định KHI NÀO xe vào cua, và nó cố ý nằm ở đây chứ không
        nằm trong bộ bám làn: hai tín hiệu dùng để quyết định đều đã được kiểm
        chứng độc lập - FSM chốt lệnh từ biển báo (19 test), và bộ dò vạch dừng
        cho biết xe đã tới giao lộ. Bộ bám làn tự đoán giao lộ theo hình học thì
        đã thử và đo được là không phân biệt nổi (xem `lane_centre.analyse`).

        Vạch dừng chỉ LÀM MẠNH THÊM chứ không phải điều kiện bắt buộc: nếu sa
        bàn không có vạch, hoặc bộ dò trượt, xe vẫn rẽ - chỉ là vào cua sớm và
        thoải hơn một chút.
        """
        if decision.must_stop or decision.command not in ('LEFT', 'RIGHT'):
            return 0.0
        if (stop_line and stop_line.get('found')
                and stop_line['y_norm'] >= config.STOP_LINE_TRIGGER_Y):
            return config.TURN_STRENGTH_AT_STOP_LINE
        return config.TURN_STRENGTH_ON_COMMAND

    @staticmethod
    def _frame_age_ms(now, stamp, fallback_ms):
        """Tuổi của frame lúc phát lệnh, tính bằng ms.

        `stamp` chỉ dùng được khi nó là mốc thời gian tuyệt đối cùng hệ quy chiếu
        với `now` (ROS time). Nguồn ảnh ngoại tuyến đánh mốc tương đối, và trừ hai
        hệ khác nhau sẽ ra con số vô nghĩa cỡ hàng tỉ mili giây - nên có kiểm tra
        tính hợp lý ở đây thay vì tin mù quáng vào `stamp`.
        """
        if not stamp:
            return fallback_ms
        age = (now - stamp) * 1000.0
        if 0.0 <= age <= 10000.0:
            return age
        return fallback_ms

    def _log(self, context, now):
        decision = context['decision']
        active = decision.active
        events = decision.events

        self.logger.log_events(events)
        event_name = events[-1]['type'] if events else ''

        self.logger.log_cycle({
            'timestamp': '%.3f' % now,
            'fps': '%.2f' % context['fps'],
            'sign': active['class_name'] if active else '',
            'confidence': '%.3f' % active['confidence'] if active else '',
            'decision': decision.command if not decision.must_stop else 'STOP',
            'latency_ms': '%.1f' % context['latency_ms'],
            'control_output': 'steer=%.3f,throttle=%.3f'
                              % (context['steering'], context['throttle']),
            'event': event_name,
            'state': decision.state,
            'command': decision.command,
            'steering': '%.4f' % context['steering'],
            'throttle': '%.4f' % context['throttle'],
            'stop_line_y': '%.3f' % context['stop_line']['y_norm']
                           if context['stop_line']['found'] else '',
            'lane_confidence': '%.3f' % context.get('lane_confidence', 1.0),
            'turn_strength': '%.2f' % context.get('turn_strength', 0.0),
            't_pre_ms': '%.2f' % context['t_pre_ms'],
            't_det_ms': '%.2f' % context['t_det_ms'],
            't_lane_ms': '%.2f' % context['t_lane_ms'],
            't_ctrl_ms': '%.2f' % context['t_ctrl_ms'],
            't_loop_ms': '%.2f' % context['t_loop_ms'],
            't_e2e_ms': '%.2f' % context['t_e2e_ms'],
            'num_detections': len(context['detections']),
            'signs_read': decision.signs_read,
            'elapsed_s': '%.2f' % context['elapsed_s'],
        })

    # -- chế độ 1: callback ROS (mô hình trong báo cáo) --------------------

    def ros_callback(self, msg):
        """Gắn trực tiếp vào subscriber ROS với queue_size=1."""
        from .camera import decode_ros_image

        if not self.running:
            return
        frame = decode_ros_image(msg)
        if frame is None:
            return
        try:
            stamp = msg.header.stamp.to_sec()
        except Exception:
            stamp = 0.0
        try:
            self.process_frame(frame, stamp)
        except Exception as exc:
            self.actuator.emergency_stop()
            print('[runner] lỗi trong chu kỳ: %s' % exc)

    # -- chế độ 2: vòng lặp kéo frame (tiện cho notebook) ------------------

    def spin(self, rate_hz=None):
        """Chạy tới khi hết giờ, bị ngắt, hoặc FSM báo kết thúc."""
        period = 1.0 / rate_hz if rate_hz else 0.0

        try:
            while self.running:
                loop_started = time.monotonic()
                frame, stamp = self.camera.get_frame()

                if frame is None:
                    # Nguồn ảnh ngoại tuyến (thư mục ảnh, file video) hết frame
                    # là KẾT THÚC; camera ROS trả về None chỉ nghĩa là "chưa có
                    # frame nào", tuyệt đối không được dừng lượt chạy vì thế.
                    if getattr(self.camera, 'exhausted', False):
                        self.stop('hết nguồn ảnh')
                        break

                    # Mất ảnh quá lâu: cắt ga, tuyệt đối không chạy mù.
                    if (self._last_frame_at is not None
                            and time.monotonic() - self._last_frame_at > self.frame_timeout_s):
                        self.actuator.emergency_stop()
                        print('[runner] mất tín hiệu camera > %.1f s - đã cắt ga'
                              % self.frame_timeout_s)
                        self._last_frame_at = time.monotonic()
                    time.sleep(0.005)
                    continue

                try:
                    self.process_frame(frame, stamp)
                except Exception as exc:
                    self.actuator.emergency_stop()
                    print('[runner] lỗi trong chu kỳ: %s' % exc)

                if period:
                    remaining = period - (time.monotonic() - loop_started)
                    if remaining > 0:
                        time.sleep(remaining)

        except KeyboardInterrupt:
            self.stop('người dùng dừng')
        finally:
            self.actuator.emergency_stop()

        return self.summary()

    # -- kết quả ------------------------------------------------------------

    def summary(self, num_signs=None):
        from . import scoring

        elapsed = self.fsm.elapsed()
        result = {
            'cycles': self.cycles,
            'elapsed_s': elapsed,
            'signs_read': self.fsm.signs_read,
            'lights_obeyed': self.fsm.lights_obeyed,
            'stop_line_violations': self.fsm.stop_line_violations,
        }
        if num_signs:
            result['score'] = scoring.smart_city_score(
                self.fsm.signs_read, num_signs, elapsed,
                stop_line_violations=self.fsm.stop_line_violations,
            )
        return result


# ---------------------------------------------------------------------------
# Vẽ debug
# ---------------------------------------------------------------------------

def annotate(context, detector=None):
    """Vẽ toàn bộ trạng thái lên một bản sao của frame để hiển thị/ghi video."""
    if cv2 is None:
        return context['frame']

    frame = context['frame'].copy()
    height, width = frame.shape[:2]
    decision = context['decision']

    if detector is not None:
        detector.draw(frame, context['detections'], highlight=decision.active)

    if context['stop_line'].get('found'):
        y = int(context['stop_line']['y_norm'] * height)
        colour = (0, 0, 255) if decision.must_stop else (0, 165, 255)
        cv2.line(frame, (0, y), (width - 1, y), colour, 2)

    waypoints = context['waypoints']
    if waypoints is not None and len(waypoints):
        pixels = lane_model.body_to_pixels(waypoints, width, height)
        previous = None
        for point in pixels:
            centre = (int(point[0]), int(point[1]))
            cv2.circle(frame, centre, 4, (255, 255, 0), -1)
            if previous is not None:
                cv2.line(frame, previous, centre, (255, 255, 0), 2)
            previous = centre

        target = context.get('target')
        if target is not None:
            target_px = lane_model.body_to_pixels([target], width, height)[0]
            cv2.circle(
                frame, (int(target_px[0]), int(target_px[1])), 7, (0, 255, 255), 2
            )

    banner = (0, 0, 255) if decision.must_stop else (0, 200, 0)
    cv2.rectangle(frame, (0, 0), (width, 54), (0, 0, 0), -1)
    cv2.putText(
        frame,
        '%s | cmd=%s | %s' % (decision.state, decision.command, decision.reason),
        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, banner, 2,
    )
    cv2.putText(
        frame,
        'fps %.1f | loop %.0fms | e2e %.0fms/%.0f | lan %.0f%% | bien %d | t %.0fs'
        % (context['fps'], context['t_loop_ms'], context['t_e2e_ms'],
           config.LATENCY_BUDGET_MS, context.get('lane_confidence', 1.0) * 100,
           decision.signs_read, context['elapsed_s']),
        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
        (0, 255, 255) if context['t_e2e_ms'] <= config.LATENCY_BUDGET_MS
        else (0, 0, 255),
        1,
    )
    return frame
