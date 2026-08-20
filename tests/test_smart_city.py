# -*- coding: utf-8 -*-
"""Kiểm thử gói Smart City. Chạy được trên PC, không cần ROS / Jetson / torch.

    cd Jetracer_3D && python -m pytest tests/test_smart_city.py -q
    cd Jetracer_3D && python tests/test_smart_city.py        # không cần pytest

Nhóm kiểm thử cuối (`RealModel`) chỉ chạy khi có onnxruntime và
`models/best.onnx`; nó cho mô hình thật chạy trên ảnh thật trong `data/train` và
đối chiếu với nhãn, nên đây là phép kiểm tra có giá trị nhất trong file này.
"""

import csv as csv_module
import io
import os
import sys
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'notebooks'))

from smart_city import config, scoring                      # noqa: E402
from smart_city.detector import SignDetector, letterbox, nms_numpy   # noqa: E402
from smart_city.fsm import SmartCityFSM                     # noqa: E402
from smart_city.lane_model import body_to_pixels, pixels_to_body     # noqa: E402
from smart_city.pure_pursuit import PurePursuitController   # noqa: E402
from smart_city.stop_line import StopLineDetector           # noqa: E402
from smart_city import prohibition                          # noqa: E402


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------

def make_detection(class_name, cx=0.5, cy=0.5, size=0.10, confidence=0.9,
                   frame_w=640.0, frame_h=480.0):
    """Dựng một detection chuẩn để nạp vào FSM."""
    half = size / 2.0
    x1, y1 = (cx - half) * frame_w, (cy - half) * frame_h
    x2, y2 = (cx + half) * frame_w, (cy + half) * frame_h
    return {
        'class_id': config.CLASS_TO_INDEX[class_name],
        'class_name': class_name,
        'role': config.CLASS_ROLES[class_name],
        'confidence': confidence,
        'bbox': [x1, y1, x2, y2],
        'bbox_norm': [x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h],
        'area': (x2 - x1) * (y2 - y1),
        'area_norm': size * size,
        'cx_norm': cx,
        'cy_norm': cy,
        'bottom_norm': cy + half,
    }


class FakeEngine(object):
    """Engine giả trả về một tensor YOLOv8 dựng sẵn."""

    def __init__(self, output, input_size=(640, 640)):
        self.output = output
        self.input_names = ['images']
        self.output_names = ['output0']
        self._hw = input_size
        self.last_latency_ms = 0.0

    def input_hw(self, index=0):
        return self._hw

    def infer(self, *args, **kwargs):
        return self.output


def yolo_output(entries, num_anchors=64, num_classes=6):
    """Dựng tensor [1, 4+nc, N]; `entries` là (cx, cy, w, h, class_id, score)."""
    out = np.zeros((1, 4 + num_classes, num_anchors), dtype=np.float32)
    for index, (cx, cy, w, h, class_id, score) in enumerate(entries):
        out[0, 0, index] = cx
        out[0, 1, index] = cy
        out[0, 2, index] = w
        out[0, 3, index] = h
        out[0, 4 + class_id, index] = score
    return out


# ---------------------------------------------------------------------------
# 1. Mô hình chấm điểm
# ---------------------------------------------------------------------------

class TestScoring(unittest.TestCase):

    def test_brief_smart_city_example(self):
        """Đề bài Mục 8: đọc đủ biển, 80 s, không lỗi -> 92 điểm."""
        result = scoring.smart_city_score(
            signs_read=5, num_signs=5, elapsed_s=80.0
        )
        self.assertAlmostEqual(result['sign_score'], 70.0)
        self.assertAlmostEqual(result['time_score'], 22.0)
        self.assertAlmostEqual(result['total'], 92.0)

    def test_brief_speed_track_example(self):
        """Đề bài Mục 8: 3 checkpoint, 22 FPS, 1 lần lệch lane, 100 s -> 70."""
        result = scoring.speed_track_score(
            checkpoints=3, mean_fps=22.0, elapsed_s=100.0, lane_departures=1
        )
        self.assertAlmostEqual(result['checkpoint_score'], 30.0)
        self.assertAlmostEqual(result['fps_score'], 10.0)
        self.assertAlmostEqual(result['time_score'], 40.0)
        self.assertAlmostEqual(result['penalty'], 10.0)
        self.assertAlmostEqual(result['total'], 70.0)

    def test_literal_reading_contradicts_the_brief(self):
        """Công thức theo mặt chữ không tái tạo được chính ví dụ của đề."""
        literal = scoring.sign_score(5, 5, literal=True)
        self.assertLess(literal, 1.0)                 # ra 0.36 chứ không phải 70
        self.assertAlmostEqual(scoring.sign_score(5, 5, literal=False), 70.0)

    def test_crossing_red_voids_the_run(self):
        result = scoring.smart_city_score(
            signs_read=5, num_signs=5, elapsed_s=40.0, crossed_on_red=True
        )
        self.assertTrue(result['void'])
        self.assertEqual(result['total'], 0.0)

    def test_marginal_costs_match_report_table_1(self):
        """Bảng I của báo cáo, cột "Equiv. time"."""
        table = {row['event']: row for row in scoring.marginal_costs(5)}
        self.assertAlmostEqual(
            table['Lệch lane (-10 điểm, +15 s)']['points'], 13.0
        )
        self.assertAlmostEqual(
            table['Lệch lane (-10 điểm, +15 s)']['equivalent_seconds'], 65.0
        )
        self.assertAlmostEqual(
            table['Xuất phát sớm (-10 điểm, +10 s)']['equivalent_seconds'], 60.0
        )
        self.assertAlmostEqual(
            table['Bỏ lỡ checkpoint']['equivalent_seconds'], 50.0
        )
        self.assertAlmostEqual(
            table['Không dừng trước vạch khi đèn đỏ']['equivalent_seconds'], 100.0
        )
        sign_row = table['Một biển báo không đọc được (N = 5)']
        self.assertAlmostEqual(sign_row['points'], 14.0)
        self.assertAlmostEqual(sign_row['equivalent_seconds'], 140.0)

    def test_sign_cost_scales_with_board_size(self):
        for num_signs, seconds in ((5, 140.0), (7, 100.0), (10, 70.0)):
            row = [
                r for r in scoring.marginal_costs(num_signs)
                if r['event'].startswith('Một biển báo')
            ][0]
            self.assertAlmostEqual(row['equivalent_seconds'], seconds, places=0)

    def test_time_score_never_negative(self):
        self.assertEqual(scoring.time_score(10000.0), 0.0)


# ---------------------------------------------------------------------------
# 2. Bám quỹ đạo
# ---------------------------------------------------------------------------

class TestPurePursuit(unittest.TestCase):

    def setUp(self):
        self.controller = PurePursuitController()

    def test_straight_path_keeps_wheel_centred(self):
        waypoints = [(0.0, y) for y in (0.2, 0.4, 0.6, 0.8, 1.0)]
        for _ in range(10):
            steering, throttle, _ = self.controller.update(waypoints)
        self.assertAlmostEqual(steering, 0.0, places=6)
        self.assertAlmostEqual(throttle, config.BASE_THROTTLE, places=6)

    def test_right_bias_steers_right(self):
        waypoints = [(0.1 * i, 0.2 * i) for i in range(1, 6)]
        for _ in range(20):
            steering, _, _ = self.controller.update(waypoints)
        self.assertGreater(steering, 0.0)

    def test_left_bias_steers_left(self):
        waypoints = [(-0.1 * i, 0.2 * i) for i in range(1, 6)]
        for _ in range(20):
            steering, _, _ = self.controller.update(waypoints)
        self.assertLess(steering, 0.0)

    def test_target_uses_nearest_radius_rule(self):
        waypoints = [(0.0, 0.1), (0.0, 0.45), (0.0, 0.9)]
        target = self.controller.select_target(waypoints, lookahead=0.45)
        self.assertAlmostEqual(target[1], 0.45)

    def test_rearward_waypoint_does_not_blow_up(self):
        """Chặn dưới t_y giữ atan2 không lật dấu khi waypoint nằm sau xe."""
        steering, _, _ = self.controller.update([(0.0, -0.9)])
        self.assertTrue(-1.0 <= steering <= 1.0)
        self.assertFalse(np.isnan(steering))

    def test_throttle_drops_with_steering(self):
        straight = self.controller.update([(0.0, 0.45)])[1]
        self.controller.reset()
        for _ in range(20):
            turning = self.controller.update([(0.9, 0.2)])[1]
        self.assertLess(turning, straight)
        self.assertGreaterEqual(turning, config.THROTTLE_MIN)

    def test_empty_waypoints_hold_last_steering_and_slow_down(self):
        for _ in range(20):
            self.controller.update([(0.6, 0.3)])
        held = self.controller.last_steering
        steering, throttle, _ = self.controller.update([])
        self.assertAlmostEqual(steering, held)
        self.assertLess(throttle, config.BASE_THROTTLE)

    def test_filter_matches_report_coefficients(self):
        """delta_k = 0.6*delta_{k-1} + 0.4*delta_tilde."""
        self.controller.last_steering = 1.0
        waypoints = [(0.0, 0.45)]                # delta_tilde = 0
        steering, _, _ = self.controller.update(waypoints)
        self.assertAlmostEqual(steering, 0.6, places=6)


# ---------------------------------------------------------------------------
# 3. Máy trạng thái
# ---------------------------------------------------------------------------

class TestFSM(unittest.TestCase):

    def setUp(self):
        self.fsm = SmartCityFSM()
        self.fsm.start(now=0.0)

    def test_red_light_stops_on_first_frame(self):
        decision = self.fsm.update([make_detection('red-light')], now=0.1)
        self.assertEqual(decision.state, config.STATE_STOPPED_RED)
        self.assertTrue(decision.must_stop)

    def test_single_frame_dropout_does_not_release_red(self):
        """Đúng cái hạn chế mà báo cáo (Mục VII) nêu - đã được vá."""
        self.fsm.update([make_detection('red-light')], now=0.1)
        decision = self.fsm.update([], now=0.2)          # một frame trượt
        self.assertEqual(decision.state, config.STATE_STOPPED_RED)
        self.assertTrue(decision.must_stop)

    def test_sustained_green_releases_red(self):
        self.fsm.update([make_detection('red-light')], now=0.1)
        green = [make_detection('green-light')]
        released = False
        for index in range(10):
            decision = self.fsm.update(green, now=0.2 + 0.1 * index)
            if decision.state == config.STATE_DRIVING:
                released = True
                break
        self.assertTrue(released)

    def test_release_waits_for_minimum_dwell(self):
        self.fsm.update([make_detection('red-light')], now=0.0)
        green = [make_detection('green-light')]
        for index in range(config.RED_RELEASE_FRAMES):
            decision = self.fsm.update(green, now=0.01 * (index + 1))
        # Đủ số frame nhưng chưa đủ thời gian dừng tối thiểu.
        self.assertEqual(decision.state, config.STATE_STOPPED_RED)

    def test_mandatory_sign_sets_command(self):
        sign = [make_detection('left-turn-sign')]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            decision = self.fsm.update(sign, now=0.1 * (index + 1))
        self.assertEqual(decision.command, 'LEFT')
        self.assertEqual(decision.signs_read, 1)

    def test_sign_counted_once_while_continuously_visible(self):
        sign = [make_detection('right-turn-sign')]
        for index in range(30):
            decision = self.fsm.update(sign, now=0.05 * (index + 1))
        self.assertEqual(decision.signs_read, 1)

    def test_reappearing_sign_after_gap_counts_again(self):
        sign = [make_detection('right-turn-sign')]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            self.fsm.update(sign, now=0.1 * (index + 1))
        base = 0.1 * config.SIGN_CONFIRM_FRAMES + config.SIGN_GAP_S + 1.0
        for index in range(config.SIGN_CONFIRM_FRAMES):
            decision = self.fsm.update(sign, now=base + 0.1 * index)
        self.assertEqual(decision.signs_read, 2)

    def test_prohibition_on_the_left_forbids_left(self):
        sign = [make_detection('prohibition-sign', cx=0.15)]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            decision = self.fsm.update(sign, now=0.1 * (index + 1))
        self.assertEqual(decision.forbidden, 'LEFT')
        self.assertNotEqual(decision.command, 'LEFT')

    def test_prohibition_in_the_centre_forbids_straight(self):
        sign = [make_detection('prohibition-sign', cx=0.5)]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            decision = self.fsm.update(sign, now=0.1 * (index + 1))
        self.assertEqual(decision.forbidden, 'STRAIGHT')
        self.assertIn(decision.command, ('LEFT', 'RIGHT'))

    def test_prohibition_respects_feasible_directions(self):
        sign = [make_detection('prohibition-sign', cx=0.85)]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            decision = self.fsm.update(
                sign, now=0.1 * (index + 1), available={'LEFT'}
            )
        self.assertEqual(decision.forbidden, 'RIGHT')
        self.assertEqual(decision.command, 'LEFT')

    def test_overlapping_prohibition_suppresses_weaker_red(self):
        red = make_detection('red-light', cx=0.5, cy=0.5, confidence=0.40)
        ban = make_detection('prohibition-sign', cx=0.5, cy=0.5, confidence=0.90)
        decision = self.fsm.update([red, ban], now=0.1)
        self.assertEqual(decision.state, config.STATE_DRIVING)

    def test_disjoint_prohibition_does_not_suppress_red(self):
        """Hai bbox rời nhau = hai vật thể khác nhau; đèn đỏ vẫn có hiệu lực."""
        red = make_detection('red-light', cx=0.20, cy=0.30, confidence=0.40)
        ban = make_detection('prohibition-sign', cx=0.80, cy=0.60, confidence=0.95)
        decision = self.fsm.update([red, ban], now=0.1)
        self.assertEqual(decision.state, config.STATE_STOPPED_RED)

    def test_equally_confident_prohibition_loses_to_red(self):
        """Mơ hồ thì phải dừng - vượt đèn đỏ là hủy lượt."""
        red = make_detection('red-light', cx=0.5, cy=0.5, confidence=0.80)
        ban = make_detection('prohibition-sign', cx=0.5, cy=0.5, confidence=0.80)
        decision = self.fsm.update([red, ban], now=0.1)
        self.assertEqual(decision.state, config.STATE_STOPPED_RED)

    def test_far_small_sign_is_ignored(self):
        far = make_detection('left-turn-sign', size=0.01)
        for index in range(10):
            decision = self.fsm.update([far], now=0.1 * (index + 1))
        self.assertEqual(decision.command, config.DEFAULT_COMMAND)
        self.assertEqual(decision.signs_read, 0)

    def test_sign_at_frame_edge_is_ignored(self):
        edge = make_detection('left-turn-sign', cx=0.01)
        for index in range(10):
            decision = self.fsm.update([edge], now=0.1 * (index + 1))
        self.assertEqual(decision.signs_read, 0)

    def test_stop_line_violation_is_recorded(self):
        red = [make_detection('red-light')]
        line = {'found': True, 'y_norm': 0.95, 'width_frac': 0.6,
                'thickness_norm': 0.02}
        self.fsm.update(red, stop_line=line, now=0.1, moving=True)
        self.assertEqual(self.fsm.stop_line_violations, 1)

    def test_stop_line_violation_not_recorded_when_stationary(self):
        red = [make_detection('red-light')]
        line = {'found': True, 'y_norm': 0.95, 'width_frac': 0.6,
                'thickness_norm': 0.02}
        self.fsm.update(red, stop_line=line, now=0.1, moving=False)
        self.assertEqual(self.fsm.stop_line_violations, 0)

    def test_no_movement_before_start_signal(self):
        fsm = SmartCityFSM()
        decision = fsm.update([make_detection('green-light')], now=0.0)
        self.assertEqual(decision.state, config.STATE_WAIT_START)
        self.assertTrue(decision.must_stop)

    def test_command_reverts_after_hold_expires(self):
        sign = [make_detection('left-turn-sign')]
        for index in range(config.SIGN_CONFIRM_FRAMES):
            self.fsm.update(sign, now=0.1 * (index + 1))
        self.assertEqual(self.fsm.command, 'LEFT')
        later = 0.1 * config.SIGN_CONFIRM_FRAMES + config.COMMAND_HOLD_S + 1.0
        decision = self.fsm.update([], now=later)
        self.assertEqual(decision.command, config.DEFAULT_COMMAND)


class TestProhibitionGeometry(unittest.TestCase):

    def test_direction_from_position(self):
        self.assertEqual(
            prohibition.forbidden_direction({'cx_norm': 0.10}), 'LEFT'
        )
        self.assertEqual(
            prohibition.forbidden_direction({'cx_norm': 0.90}), 'RIGHT'
        )
        self.assertEqual(
            prohibition.forbidden_direction({'cx_norm': 0.50}), 'STRAIGHT'
        )

    def test_confidence_is_lowest_near_the_band_edge(self):
        edge = prohibition.direction_confidence(
            {'cx_norm': 0.5 + config.PROHIBITION_CENTER_BAND + 1e-6}
        )
        far = prohibition.direction_confidence({'cx_norm': 0.98})
        self.assertLess(edge, far)


# ---------------------------------------------------------------------------
# 4. Giải mã đầu ra bộ nhận diện
# ---------------------------------------------------------------------------

class TestDetector(unittest.TestCase):

    def test_letterbox_preserves_aspect_ratio(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        padded, ratio, pad = letterbox(image, (640, 640))
        self.assertEqual(padded.shape[:2], (640, 640))
        self.assertAlmostEqual(ratio, 1.0)
        self.assertAlmostEqual(pad[1], 80.0)          # đệm 80 px trên và dưới
        self.assertAlmostEqual(pad[0], 0.0)

    def test_box_survives_letterbox_round_trip(self):
        """Một biển ở giữa ảnh 640x480 phải trở về đúng giữa sau khi giải mã."""
        entries = [(320.0, 320.0, 64.0, 64.0, 1, 0.9)]
        detector = SignDetector(FakeEngine(yolo_output(entries)))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det['class_name'], 'left-turn-sign')
        self.assertAlmostEqual(det['cx_norm'], 0.5, places=2)
        self.assertAlmostEqual(det['cy_norm'], 0.5, places=2)

    def test_per_class_thresholds(self):
        """Đèn đỏ 0.40 được giữ, biển 0.40 bị loại."""
        entries = [
            (320.0, 200.0, 40.0, 40.0, config.CLASS_TO_INDEX['red-light'], 0.40),
            (200.0, 200.0, 40.0, 40.0, config.CLASS_TO_INDEX['left-turn-sign'], 0.40),
        ]
        detector = SignDetector(FakeEngine(yolo_output(entries)))
        names = [
            d['class_name'] for d in detector.detect(
                np.zeros((480, 640, 3), dtype=np.uint8)
            )
        ]
        self.assertIn('red-light', names)
        self.assertNotIn('left-turn-sign', names)

    def test_nms_removes_duplicates_within_a_class(self):
        entries = [
            (320.0, 320.0, 60.0, 60.0, 3, 0.90),
            (322.0, 321.0, 62.0, 61.0, 3, 0.85),
            (324.0, 319.0, 58.0, 63.0, 3, 0.80),
        ]
        detector = SignDetector(FakeEngine(yolo_output(entries)))
        detections = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 1)

    def test_nms_keeps_overlapping_boxes_of_different_classes(self):
        """Đèn đỏ và biển cấm chồng nhau phải được giữ CẢ HAI - FSM cần cả hai
        để gỡ nhập nhằng, NMS toàn cục sẽ nuốt mất một cái."""
        entries = [
            (320.0, 320.0, 60.0, 60.0, config.CLASS_TO_INDEX['red-light'], 0.90),
            (320.0, 320.0, 60.0, 60.0,
             config.CLASS_TO_INDEX['prohibition-sign'], 0.85),
        ]
        detector = SignDetector(FakeEngine(yolo_output(entries)))
        detections = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 2)

    def test_nms_numpy_on_empty_input(self):
        self.assertEqual(nms_numpy(np.zeros((0, 4)), np.zeros((0,)), 0.5), [])

    def test_boxes_are_clipped_to_the_frame(self):
        entries = [(10.0, 10.0, 200.0, 200.0, 3, 0.95)]
        detector = SignDetector(FakeEngine(yolo_output(entries)))
        det = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))[0]
        self.assertGreaterEqual(det['bbox'][0], 0.0)
        self.assertGreaterEqual(det['bbox'][1], 0.0)


# ---------------------------------------------------------------------------
# 5. Quy đổi toạ độ
# ---------------------------------------------------------------------------

class TestCoordinates(unittest.TestCase):

    def test_bottom_centre_pixel_is_origin_of_body_frame(self):
        body = pixels_to_body([[320, 480]], 640, 480)[0]
        self.assertAlmostEqual(body[0], 0.0, places=5)
        self.assertAlmostEqual(body[1], 0.0, places=5)

    def test_top_of_image_is_furthest_ahead(self):
        near = pixels_to_body([[320, 470]], 640, 480)[0]
        far = pixels_to_body([[320, 20]], 640, 480)[0]
        self.assertGreater(far[1], near[1])

    def test_round_trip(self):
        pixels = np.array([[10, 20], [320, 240], [630, 470]], dtype=np.float32)
        body = pixels_to_body(pixels, 640, 480)
        back = body_to_pixels(body, 640, 480)
        np.testing.assert_allclose(back, pixels, atol=1e-3)

    def test_naive_image_coords_would_lock_the_steering(self):
        """Vì sao phải quy đổi: nếu đưa thẳng toạ độ ảnh chuẩn hoá [-1, 1] vào
        Pure Pursuit thì một waypoint ở XA (gần đỉnh ảnh) có y ~ -1, bị kẹp về
        0.01, và atan2 biến một độ lệch ngang nhỏ thành góc lái gần kịch cỡ."""
        far_pixel = [[360, 12]]                   # xa, chỉ lệch phải một chút

        controller = PurePursuitController()
        naive = (2.0 * 360 / 640 - 1.0, 2.0 * 12 / 480 - 1.0)   # KHÔNG quy đổi
        for _ in range(20):
            wrong, _, _ = controller.update([naive])

        controller.reset()
        correct = tuple(pixels_to_body(far_pixel, 640, 480)[0])
        for _ in range(20):
            right, _, _ = controller.update([correct])

        self.assertGreater(abs(wrong), 0.5)       # bẻ lái gần kịch cỡ, vô cớ
        self.assertLess(abs(right), 0.20)         # chỉnh nhẹ, đúng ý


# ---------------------------------------------------------------------------
# 6. Vạch dừng
# ---------------------------------------------------------------------------

class TestStopLine(unittest.TestCase):

    def setUp(self):
        self.detector = StopLineDetector()

    def _board(self, line_row=None, dashed=False):
        """Ảnh giả: nền sàn tối, vạch trắng nằm ngang."""
        frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        if line_row is not None:
            band = frame[line_row:line_row + 8, :, :]
            band[:] = 245
            if dashed:
                for start in range(0, 640, 40):
                    band[:, start + 20:start + 40] = 60
        return frame

    def test_finds_a_solid_line(self):
        result = self.detector.detect(self._board(line_row=380))
        self.assertTrue(result['found'])
        self.assertAlmostEqual(result['y_norm'], 388 / 480.0, places=2)

    def test_finds_a_dashed_crosswalk_band(self):
        """Vạch sang đường trên sa bàn là các nét đứt - vẫn phải bắt được."""
        result = self.detector.detect(self._board(line_row=400, dashed=True))
        self.assertTrue(result['found'])

    def test_empty_road_reports_nothing(self):
        self.assertFalse(self.detector.detect(self._board())['found'])

    def test_longitudinal_dashes_are_not_mistaken_for_a_stop_line(self):
        """Vạch tim đường của bài Speed Track chạy DỌC, không được nhận nhầm."""
        frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        for start in range(260, 480, 40):
            frame[start:start + 20, 310:330] = 245
        self.assertFalse(self.detector.detect(frame)['found'])

    def test_nearest_line_wins(self):
        frame = self._board(line_row=300)
        frame[420:428, :, :] = 245
        result = self.detector.detect(frame)
        self.assertGreater(result['y_norm'], 0.85)


# ---------------------------------------------------------------------------
# 7. Vòng thực thi (tích hợp)
# ---------------------------------------------------------------------------

class ScriptedDetector(object):
    """Trả về danh sách detection dựng sẵn cho từng frame."""

    def __init__(self, script=None):
        self.script = script or []
        self.calls = 0

    def detect(self, frame):
        index = min(self.calls, len(self.script) - 1) if self.script else -1
        self.calls += 1
        return list(self.script[index]) if index >= 0 else []

    def draw(self, frame, detections, highlight=None):
        return frame


class ScriptedCamera(object):
    def __init__(self, count):
        self.count = count
        self.served = 0
        self.exhausted = False

    def get_frame(self):
        if self.served >= self.count:
            self.exhausted = True
            return None, 0.0
        self.served += 1
        return np.zeros((480, 640, 3), dtype=np.uint8), 0.0

    def close(self):
        pass


class SilentCamera(object):
    """Camera trực tiếp chưa có frame nào - KHÔNG phải là hết nguồn ảnh."""

    exhausted = False

    def get_frame(self):
        return None, 0.0

    def close(self):
        pass


class StraightAhead(object):
    """Nguồn waypoint giả: luôn đi thẳng."""

    last_confidence = 1.0

    def __init__(self):
        self.commands = []
        self.turn_strengths = []

    def predict(self, frame, command, turn_strength=0.0):
        self.commands.append(command)
        self.turn_strengths.append(turn_strength)
        return np.array([(0.0, y) for y in (0.2, 0.45, 0.7, 0.9)],
                        dtype=np.float32)


class BearingRight(object):
    """Nguồn waypoint giả: quỹ đạo lệch phải, cho góc lái khác 0."""

    last_confidence = 1.0

    def predict(self, frame, command, turn_strength=0.0):
        return np.array([(0.15, 0.2), (0.35, 0.45), (0.6, 0.7)],
                        dtype=np.float32)


class BlindSource(object):
    """Nguồn waypoint giả không quan sát được mép đường."""

    last_confidence = 0.0

    def predict(self, frame, command, turn_strength=0.0):
        return np.array([(0.0, 0.45)], dtype=np.float32)


from smart_city.runner import SmartCityRunner as SmartCityRunnerClass  # noqa: E402


def build_runner(script=None, frames=5, **kwargs):
    from smart_city.runner import Actuator, SmartCityRunner

    return SmartCityRunner(
        camera=ScriptedCamera(frames),
        detector=ScriptedDetector(script),
        waypoint_source=StraightAhead(),
        actuator=Actuator(None, dry_run=True),
        fsm=SmartCityFSM(),
        stop_line_detector=StopLineDetector(),
        verbose=False,
        **kwargs
    )


class TestRunner(unittest.TestCase):

    def test_run_survives_many_cycles(self):
        """Hồi quy: trộn đồng hồ thực với đồng hồ đơn điệu từng làm lượt chạy
        kết thúc ngay ở chu kỳ ĐẦU TIÊN vì `elapsed` ra hàng tỉ giây."""
        runner = build_runner(frames=25)
        runner.start()
        runner.spin()
        self.assertEqual(runner.cycles, 25)
        self.assertTrue(runner.last_context['elapsed_s'] < 60.0)

    def test_elapsed_time_advances_sensibly(self):
        runner = build_runner(frames=5)
        runner.start()
        runner.spin()
        elapsed = runner.last_context['elapsed_s']
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertLess(elapsed, 30.0)

    def test_throttle_is_zero_but_steering_held_while_stopped(self):
        """Báo cáo Mục III-C: khi dừng, ga = 0 mà góc lái vẫn theo quỹ đạo.

        Kiểm tra trên lệnh của TỪNG CHU KỲ (`last_context`), không phải trên
        actuator sau khi chạy xong - `spin()` luôn kết thúc bằng emergency_stop
        nên lúc đó cả hai giá trị đều bằng 0 dù logic đúng hay sai.
        """
        red = [make_detection('red-light')]
        runner = build_runner(script=[red], frames=6)
        runner.waypoint_source = BearingRight()
        runner.start()
        runner.spin()

        context = runner.last_context
        self.assertTrue(context['decision'].must_stop)
        self.assertEqual(context['throttle'], 0.0)
        self.assertNotEqual(context['steering'], 0.0)
        self.assertEqual(runner.actuator.throttle, 0.0)

    def test_car_drives_when_road_is_clear(self):
        runner = build_runner(frames=3)
        runner.start()
        runner.spin()
        self.assertGreater(runner.last_context['throttle'], 0.0)
        self.assertFalse(runner.last_context['decision'].must_stop)

    def test_actuator_is_stopped_after_the_run(self):
        runner = build_runner(frames=3)
        runner.start()
        runner.spin()
        runner.stop('xong')
        self.assertEqual(runner.actuator.throttle, 0.0)
        self.assertEqual(runner.actuator.steering, 0.0)

    def test_time_limit_ends_the_run(self):
        runner = build_runner(frames=1000, time_limit_s=0.0)
        runner.start()
        runner.spin()
        self.assertFalse(runner.running)
        self.assertEqual(runner.cycles, 1)

    def test_detector_failure_does_not_kill_the_run(self):
        class Exploding(object):
            def detect(self, frame):
                raise RuntimeError('mô phỏng lỗi suy luận')

        runner = build_runner(frames=4)
        runner.detector = Exploding()
        runner.start()
        runner.spin()
        self.assertEqual(runner.cycles, 4)

    def test_timing_fields_are_populated(self):
        runner = build_runner(frames=3)
        runner.start()
        runner.spin()
        context = runner.last_context
        for key in ('t_pre_ms', 't_det_ms', 't_lane_ms', 't_ctrl_ms',
                    't_loop_ms', 't_e2e_ms', 'latency_ms'):
            self.assertIsNotNone(context[key])
            self.assertGreaterEqual(context[key], 0.0)
        expected = (context['t_pre_ms'] + context['t_det_ms']
                    + context['t_lane_ms'] + context['t_ctrl_ms'])
        self.assertAlmostEqual(context['t_loop_ms'], expected, places=6)

    def test_e2e_follows_report_equation_4(self):
        runner = build_runner(frames=3)
        runner.start()
        runner.spin()
        context = runner.last_context
        self.assertAlmostEqual(
            context['t_e2e_ms'],
            2.0 * context['t_loop_ms'] + config.EXPOSURE_MS,
            places=6,
        )

    def test_relative_stamp_does_not_corrupt_latency(self):
        """Nguồn ảnh ngoại tuyến đánh mốc tương đối; latency_ms phải chống lại
        việc trừ hai hệ quy chiếu khác nhau."""
        from smart_city.runner import SmartCityRunner

        age = SmartCityRunner._frame_age_ms(now=1.7e9, stamp=3.0,
                                            fallback_ms=42.0)
        self.assertAlmostEqual(age, 42.0)

    def test_exhausted_offline_source_ends_the_run(self):
        runner = build_runner(frames=4)
        runner.start()
        runner.spin()
        self.assertFalse(runner.running)
        self.assertEqual(runner.cycles, 4)

    def test_silent_live_camera_stops_the_car_without_ending_the_run(self):
        """Camera ROS im lặng nghĩa là "chưa có frame", không phải hết nguồn:
        xe phải bị cắt ga nhưng lượt chạy KHÔNG được kết thúc."""
        runner = build_runner(frames=0, time_limit_s=0.5)
        runner.camera = SilentCamera()
        runner.frame_timeout_s = 0.02
        runner.actuator.apply(0.3, 0.3)
        runner.start()

        # spin() sẽ quay vô hạn với camera trực tiếp, nên chạy có kiểm soát.
        import threading

        thread = threading.Thread(target=runner.spin)
        thread.daemon = True
        thread.start()
        thread.join(timeout=0.4)

        self.assertTrue(runner.running)          # lượt chạy vẫn tiếp tục
        self.assertEqual(runner.actuator.throttle, 0.0)   # nhưng đã cắt ga
        runner.stop('kết thúc test')
        thread.join(timeout=1.0)

    def test_turn_strength_is_zero_on_a_clear_road(self):
        runner = build_runner(frames=4)
        runner.start()
        runner.spin()
        self.assertTrue(
            all(value == 0.0 for value in runner.waypoint_source.turn_strengths)
        )

    def test_turn_command_reaches_the_lane_follower(self):
        """FSM chốt lệnh rẽ -> runner phải truyền cường độ rẽ xuống bám làn."""
        sign = [make_detection('left-turn-sign')]
        runner = build_runner(script=[sign], frames=8)
        runner.start()
        runner.spin()
        self.assertIn('LEFT', runner.waypoint_source.commands)
        self.assertTrue(
            any(value > 0.0 for value in runner.waypoint_source.turn_strengths)
        )

    def test_no_turn_while_stopped_at_a_red_light(self):
        """Đang dừng đèn đỏ thì tuyệt đối không được bẻ lái vào cua."""
        both = [make_detection('left-turn-sign'), make_detection('red-light')]
        runner = build_runner(script=[both], frames=8)
        runner.start()
        runner.spin()
        self.assertTrue(runner.last_context['decision'].must_stop)
        self.assertEqual(runner.last_context['turn_strength'], 0.0)

    def test_stop_line_strengthens_the_turn(self):
        from smart_city.fsm import Decision

        decision = Decision('DRIVING', 'LEFT', False, [], None, '', 0, None)
        far = SmartCityRunnerClass._turn_strength(
            decision, {'found': True, 'y_norm': 0.40}
        )
        near = SmartCityRunnerClass._turn_strength(
            decision, {'found': True, 'y_norm': 0.85}
        )
        self.assertGreater(near, far)
        self.assertGreater(far, 0.0)          # vẫn rẽ dù chưa thấy vạch dừng

    def test_low_lane_confidence_slows_the_car_down(self):
        """Không quan sát được mép đường thì phải chạy chậm lại, đừng lái mù."""
        clear = build_runner(frames=3)
        clear.start()
        clear.spin()
        fast = clear.last_context['throttle']

        blind = build_runner(frames=3)
        blind.waypoint_source = BlindSource()
        blind.start()
        blind.spin()
        slow = blind.last_context['throttle']

        self.assertLess(slow, fast)

    def test_starting_a_run_resets_the_lane_follower(self):
        """Bề rộng làn học được ở lượt trước không được mang sang lượt sau."""
        from smart_city.waypoints import GeometricWaypointSource

        source = GeometricWaypointSource()
        source.follower._lane_width = 0.9
        runner = build_runner(frames=1)
        runner.waypoint_source = source
        runner.start()
        self.assertIsNone(source.follower._lane_width)

    def test_score_estimate_from_a_completed_run(self):
        runner = build_runner(frames=3)
        runner.start()
        runner.spin()
        summary = runner.summary(num_signs=5)
        self.assertIn('score', summary)
        self.assertLessEqual(summary['score']['total'], 100.0)


class TestOnnxOpsetGuard(unittest.TestCase):
    """Opset sai = mô hình không nạp được trên Jetson, và chỗ phát hiện ra sẽ là
    sa bàn thi đấu nếu không chặn ở khâu xuất."""

    MODEL = os.path.join(REPO, 'models', 'best.onnx')

    @unittest.skipUnless(
        os.path.exists(MODEL), 'cần models/best.onnx')
    def test_accepts_the_expected_opset(self):
        try:
            import onnx                                   # noqa: F401
        except ImportError:
            self.skipTest('cần onnx')
        from smart_city.lane_model import verify_onnx_opset

        # best.onnx được Ultralytics xuất ở opset 12.
        self.assertEqual(verify_onnx_opset(self.MODEL, expected=12), 12)

    @unittest.skipUnless(
        os.path.exists(MODEL), 'cần models/best.onnx')
    def test_rejects_a_mismatched_opset(self):
        try:
            import onnx                                   # noqa: F401
        except ImportError:
            self.skipTest('cần onnx')
        from smart_city.lane_model import verify_onnx_opset

        with self.assertRaises(RuntimeError):
            verify_onnx_opset(self.MODEL, expected=11)


class TestLaneFollower(unittest.TestCase):
    """Bám làn bằng xử lý ảnh cổ điển - đường chính khi không có dữ liệu."""

    def _road(self, left_x=140, right_x=500):
        """Ảnh giả: mặt đường tối, vạch biên cam hai bên."""
        frame = np.full((480, 640, 3), (70, 75, 70), dtype=np.uint8)
        for x in (left_x, right_x):
            if x is not None:
                frame[200:, x:x + 12] = (40, 90, 235)      # BGR ~ cam
        return frame

    def _follower(self):
        from smart_city.lane_centre import LaneFollower

        return LaneFollower()

    def test_centre_of_a_straight_road(self):
        waypoints = self._follower().waypoints(self._road(), 'STRAIGHT')
        self.assertTrue(len(waypoints) > 0)
        for x, _ in waypoints:
            self.assertLess(abs(x), 0.20)

    def test_waypoints_use_body_frame_convention(self):
        """y phải TĂNG theo hướng ra xa xe (đáy ảnh = 0, đỉnh ảnh = 1)."""
        waypoints = self._follower().waypoints(self._road(), 'STRAIGHT')
        ys = [y for _, y in waypoints]
        self.assertEqual(ys, sorted(ys))
        self.assertTrue(all(0.0 <= y <= 1.0 for y in ys))

    def test_orange_boundary_bounds_the_corridor(self):
        """Vạch cam phải chặn hành lang - nếu không xe sẽ lái ra ngoài sa bàn."""
        follower = self._follower()
        state = follower.analyse(self._road(left_x=140, right_x=500), 'STRAIGHT')
        bands = [band for band in state['bands'] if band]
        self.assertTrue(bands)
        for band in bands:
            self.assertGreater(band['left_norm'], 140 / 640.0 - 0.06)
            self.assertLess(band['right_norm'], 512 / 640.0 + 0.06)

    def test_turn_only_happens_when_told_to(self):
        """turn_strength = 0 thì lệnh rẽ KHÔNG được tự ý bẻ quỹ đạo."""
        follower = self._follower()
        straight = follower.waypoints(self._road(), 'STRAIGHT', 0.0)
        follower.reset()
        left_idle = follower.waypoints(self._road(), 'LEFT', 0.0)
        np.testing.assert_allclose(straight, left_idle, atol=1e-6)

    def test_turn_strength_bends_the_far_waypoints(self):
        follower = self._follower()
        left = follower.waypoints(self._road(), 'LEFT', 1.0)
        follower.reset()
        right = follower.waypoints(self._road(), 'RIGHT', 1.0)
        self.assertLess(left[-1][0], right[-1][0])

    def test_stronger_turn_bends_further(self):
        follower = self._follower()
        weak = follower.waypoints(self._road(), 'LEFT', 0.4)
        follower.reset()
        strong = follower.waypoints(self._road(), 'LEFT', 1.0)
        self.assertLess(strong[-1][0], weak[-1][0])

    def test_near_waypoints_stay_straight_while_turning(self):
        """Phần gần giữ thẳng để xe tiến vào giữa giao lộ rồi mới cua."""
        follower = self._follower()
        turning = follower.waypoints(self._road(), 'LEFT', 1.0)
        nearest = min(turning, key=lambda p: p[1])
        farthest = max(turning, key=lambda p: p[1])
        self.assertLess(abs(nearest[0]), abs(farthest[0]))

    def test_one_visible_boundary_does_not_produce_a_zigzag(self):
        """Chỉ thấy một mép thì tim đường phải liên tục, không răng cưa."""
        waypoints = self._follower().waypoints(
            self._road(left_x=140, right_x=None), 'STRAIGHT'
        )
        xs = [x for x, _ in waypoints]
        jumps = [abs(b - a) for a, b in zip(xs, xs[1:])]
        self.assertTrue(all(jump < 0.5 for jump in jumps), xs)

    def test_lane_width_is_learned_from_two_sided_bands(self):
        follower = self._follower()
        for _ in range(5):
            follower.analyse(self._road(), 'STRAIGHT')
        self.assertIsNotNone(follower._lane_width)
        self.assertGreater(follower._lane_width, 0.2)
        self.assertLess(follower._lane_width, 0.9)

    def test_confidence_is_low_when_no_edge_is_observed(self):
        """Ảnh trống trơn: không mép nào -> tin cậy thấp, tầng trên giảm ga."""
        blank = np.full((480, 640, 3), (70, 75, 70), dtype=np.uint8)
        state = self._follower().analyse(blank, 'STRAIGHT')
        self.assertLess(state['confidence'], 0.35)

    def test_calibrate_reports_tuning_numbers(self):
        report = self._follower().calibrate(self._road())
        for key in ('seed_a', 'seed_spread', 'bands_found',
                    'measured_lane_width'):
            self.assertIn(key, report)

    def test_reset_clears_learned_state(self):
        follower = self._follower()
        for _ in range(5):
            follower.analyse(self._road(), 'STRAIGHT')
        follower.reset()
        self.assertIsNone(follower._lane_width)
        self.assertIsNone(follower._centres)

    def test_runs_within_the_latency_budget(self):
        """Bám làn phải rẻ: nó chia ngân sách 300 ms với bộ nhận diện."""
        import time as time_module

        follower = self._follower()
        frame = self._road()
        for _ in range(3):
            follower.analyse(frame, 'STRAIGHT')
        start = time_module.perf_counter()
        for _ in range(20):
            follower.analyse(frame, 'STRAIGHT')
        per_call_ms = (time_module.perf_counter() - start) / 20.0 * 1000.0
        self.assertLess(per_call_ms, 20.0, 'bám làn %.1f ms' % per_call_ms)


class TestRunLogger(unittest.TestCase):

    def test_log_has_the_eight_columns_the_brief_requires(self):
        from smart_city.run_logger import FIELDS

        required = ['timestamp', 'fps', 'sign', 'confidence', 'decision',
                    'latency_ms', 'control_output', 'event']
        self.assertEqual(FIELDS[:len(required)], required)

    def test_vietnamese_event_text_survives_the_round_trip(self):
        """Hồi quy: `open()` mặc định dùng bảng mã hệ thống (cp1252 / ASCII), và
        ghi "cấm", "đèn đỏ" vào đó ném UnicodeEncodeError giữa lượt chạy - mất
        đúng cái log mà BTC cần để phân xử."""
        import shutil
        import tempfile

        from smart_city.run_logger import RunLogger

        directory = tempfile.mkdtemp()
        try:
            logger = RunLogger(log_dir=directory, run_name='unicode')
            detail = 'cấm LEFT (chắc chắn 0.98) -> chọn STRAIGHT'
            logger.log_events([
                {'type': 'prohibition_applied', 'detail': detail, 'time': 0.0},
            ])
            logger.log_cycle({
                'timestamp': '1.0', 'decision': 'STOP',
                'event': 'đèn đỏ - dừng trước vạch',
            })
            logger.close()

            with io.open(logger.events_path, encoding='utf-8') as handle:
                rows = list(csv_module.DictReader(handle))
            self.assertEqual(rows[0]['detail'], detail)
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def test_events_are_written_in_wall_clock_time(self):
        import shutil
        import tempfile
        import time as time_module

        from smart_city.run_logger import RunLogger

        directory = tempfile.mkdtemp()
        try:
            logger = RunLogger(log_dir=directory, run_name='unit')
            monotonic_stamp = time_module.monotonic()
            logger.log_events([
                {'type': 'red_stop', 'detail': 'x', 'time': monotonic_stamp},
            ])
            logger.close()

            with io.open(logger.events_path, encoding='utf-8') as handle:
                rows = list(csv_module.DictReader(handle))
            written = float(rows[0]['time'])
            # Mốc đơn điệu là thời gian từ lúc máy khởi động, thường nhỏ hơn
            # 10^9; mốc thời gian thực phải nằm gần time.time().
            self.assertLess(abs(written - time_module.time()), 5.0)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. Mô hình thật trên ảnh thật
# ---------------------------------------------------------------------------

def _real_model_available():
    try:
        import onnxruntime                                  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(os.path.join(REPO, 'models', 'best.onnx'))


@unittest.skipUnless(_real_model_available(),
                     'cần onnxruntime và models/best.onnx')
class TestRealModel(unittest.TestCase):
    """Cho best.onnx chạy trên ảnh có nhãn trong data/train và đối chiếu."""

    @classmethod
    def setUpClass(cls):
        import onnxruntime as ort

        model_path = os.path.join(REPO, 'models', 'best.onnx')
        session = ort.InferenceSession(
            model_path, providers=['CPUExecutionProvider']
        )

        class Engine(object):
            input_names = [i.name for i in session.get_inputs()]
            output_names = [o.name for o in session.get_outputs()]

            @staticmethod
            def input_hw(index=0):
                shape = session.get_inputs()[index].shape
                return (shape[2], shape[3])

            @staticmethod
            def infer(tensor):
                return session.run(None, {Engine.input_names[0]: tensor})[0]

        cls.detector = SignDetector(Engine())

    def _labelled_images(self, class_id, limit=6):
        import glob

        import cv2

        label_dir = os.path.join(REPO, 'data', 'train', 'labels')
        image_dir = os.path.join(REPO, 'data', 'train', 'images')
        found = []
        for label_path in sorted(glob.glob(os.path.join(label_dir, '*.txt'))):
            with open(label_path) as handle:
                rows = [line.split() for line in handle if line.strip()]
            ids = set(int(row[0]) for row in rows)
            if class_id not in ids:
                continue
            stem = os.path.splitext(os.path.basename(label_path))[0]
            image_path = os.path.join(image_dir, stem + '.jpg')
            if not os.path.exists(image_path):
                continue
            # Chỉ lấy ảnh có biển đủ to, giống lúc xe thực sự phải quyết định.
            biggest = max(
                float(row[3]) * float(row[4]) for row in rows
                if int(row[0]) == class_id
            )
            if biggest < 0.004:
                continue
            found.append((cv2.imread(image_path), ids))
            if len(found) >= limit:
                break
        return found

    def test_detects_each_class_on_labelled_frames(self):
        for class_id, class_name in enumerate(config.DETECTION_CLASSES):
            samples = self._labelled_images(class_id)
            self.assertTrue(samples, 'không có ảnh mẫu cho %s' % class_name)

            hits = 0
            for frame, _ in samples:
                names = [d['class_name'] for d in self.detector.detect(frame)]
                if class_name in names:
                    hits += 1
            self.assertGreaterEqual(
                hits, max(1, len(samples) // 2),
                '%s chỉ nhận được %d/%d ảnh' % (class_name, hits, len(samples)),
            )

    def test_no_detections_on_a_blank_frame(self):
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.assertEqual(self.detector.detect(blank), [])

    def test_detection_dicts_are_well_formed(self):
        samples = self._labelled_images(config.CLASS_TO_INDEX['red-light'])
        for frame, _ in samples:
            for det in self.detector.detect(frame):
                self.assertIn(det['class_name'], config.DETECTION_CLASSES)
                self.assertTrue(0.0 <= det['cx_norm'] <= 1.0)
                self.assertTrue(0.0 <= det['bottom_norm'] <= 1.0)
                self.assertTrue(0.0 < det['area_norm'] <= 1.0)
                x1, y1, x2, y2 = det['bbox']
                self.assertLess(x1, x2)
                self.assertLess(y1, y2)

    def test_vectorised_decode_is_fast_enough(self):
        """Giải mã bằng NumPy phải rẻ hơn hẳn suy luận, nếu không thì ngân sách
        300 ms bị chính khâu hậu xử lý ăn mất (lỗi của bản processor.py cũ)."""
        import time

        samples = self._labelled_images(config.CLASS_TO_INDEX['red-light'], limit=1)
        frame = samples[0][0]
        blob, ratio, pad = self.detector.preprocess(frame)
        raw = self.detector.engine.infer(blob)

        start = time.time()
        for _ in range(20):
            self.detector.postprocess(raw, ratio, pad, 640, 480)
        per_call_ms = (time.time() - start) / 20.0 * 1000.0
        self.assertLess(per_call_ms, 15.0, 'hậu xử lý %.1f ms' % per_call_ms)


if __name__ == '__main__':
    unittest.main(verbosity=2)
