# -*- coding: utf-8 -*-
"""Bám quỹ đạo bằng Pure Pursuit - báo cáo main.pdf, phương trình (7).

Đầu vào là chuỗi waypoint trong hệ toạ độ thân xe (x sang phải, y ra trước), đã
chuẩn hoá về [-1, 1] bởi mô hình quỹ đạo có điều kiện. Đầu ra là góc lái và ga
đã chuẩn hoá cho `NvidiaRacecar`.

Ba chi tiết trong báo cáo dễ bị bỏ sót khi cài đặt lại:

* **Luật bán kính gần nhất.** Điểm ngắm là waypoint có chuẩn |w| gần L_d nhất,
  chứ không phải giao điểm của đường đi với đường tròn bán kính L_d như công
  thức Pure Pursuit gốc. Với chỉ 5 waypoint rời rạc, giao điểm đó thường không
  tồn tại.
* **Chặn dưới cho t_y.** `max(0.01, t_y)` giữ cho atan2 không lật dấu khi mô
  hình trả về một waypoint nằm phía sau trục sau xe.
* **L_d là hằng số tinh chỉnh, không phải khoảng cách vật lý.** Waypoint đã được
  chuẩn hoá nên L_d = 0.45 không có đơn vị mét.
"""

import math

from . import config


class PurePursuitController(object):
    """Bộ bám quỹ đạo hình học, có lọc góc lái và luật giảm ga theo góc lái."""

    def __init__(
        self,
        wheelbase=None,
        lookahead=None,
        steer_limit_rad=None,
        filter_alpha=None,
        throttle_steer_gain=None,
    ):
        self.wheelbase = config.WHEELBASE_M if wheelbase is None else wheelbase
        self.lookahead = config.LOOKAHEAD if lookahead is None else lookahead
        self.steer_limit_rad = (
            config.STEER_LIMIT_RAD if steer_limit_rad is None else steer_limit_rad
        )
        self.filter_alpha = (
            config.STEER_FILTER_ALPHA if filter_alpha is None else filter_alpha
        )
        self.throttle_steer_gain = (
            config.THROTTLE_STEER_GAIN
            if throttle_steer_gain is None
            else throttle_steer_gain
        )
        self.last_steering = 0.0

    def reset(self):
        """Xoá trạng thái bộ lọc - gọi khi bắt đầu lượt chạy mới."""
        self.last_steering = 0.0

    @staticmethod
    def _clamp(value, lo, hi):
        return max(lo, min(hi, value))

    def select_target(self, waypoints, lookahead=None):
        """Waypoint có chuẩn gần L_d nhất (luật bán kính gần nhất)."""
        lookahead = self.lookahead if lookahead is None else lookahead
        best, best_error = None, None
        for point in waypoints:
            x, y = float(point[0]), float(point[1])
            error = abs(math.sqrt(x * x + y * y) - lookahead)
            if best_error is None or error < best_error:
                best, best_error = (x, y), error
        return best

    def update(self, waypoints, lookahead=None, base_throttle=None):
        """Tính (steering, throttle, target_point) cho một chu kỳ điều khiển.

        `waypoints` là chuỗi (x, y) trong hệ thân xe. Danh sách rỗng nghĩa là
        mô hình không nói được gì: giữ nguyên góc lái đã lọc và giảm ga.
        """
        lookahead = self.lookahead if lookahead is None else lookahead
        base_throttle = (
            config.BASE_THROTTLE if base_throttle is None else base_throttle
        )
        if lookahead <= 0:
            lookahead = config.LOOKAHEAD

        if waypoints is None or len(waypoints) == 0:
            steering = self.last_steering
            throttle = self._clamp(
                base_throttle * 0.5, config.THROTTLE_MIN, config.THROTTLE_MAX
            )
            return steering, throttle, (0.0, lookahead)

        target_x, target_y = self.select_target(waypoints, lookahead)

        # alpha: góc giữa hướng xe (trục y) và điểm ngắm.
        alpha = math.atan2(target_x, max(config.TY_FLOOR, target_y))

        steering_rad = math.atan2(
            2.0 * self.wheelbase * math.sin(alpha), lookahead
        )
        raw_steering = self._clamp(steering_rad / self.steer_limit_rad, -1.0, 1.0)

        # delta_k = (1-a)*delta_{k-1} + a*delta_tilde, với a = 0.4.
        steering = (
            (1.0 - self.filter_alpha) * self.last_steering
            + self.filter_alpha * raw_steering
        )
        steering = self._clamp(steering, -1.0, 1.0)
        self.last_steering = steering

        throttle = base_throttle - self.throttle_steer_gain * abs(steering)
        throttle = self._clamp(throttle, config.THROTTLE_MIN, config.THROTTLE_MAX)

        return float(steering), float(throttle), (float(target_x), float(target_y))
